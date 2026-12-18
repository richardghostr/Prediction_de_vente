"""Routes de l'application web (`/api/...`) et service de l'interface (`/`).

Toutes les routes prennent l'identifiant d'espace (`demo` ou le slug d'une
entreprise). Les erreurs de données renvoient 422 avec un message lisible ;
une ressource absente renvoie 404 ; jamais de résultat de repli silencieux.
"""
from __future__ import annotations

import contextlib
import csv
import datetime
import json
import os
import sqlite3
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import src.workspace.resources

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.encoders import jsonable_encoder
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from src.data.load import DataValidationError
from src.ingestion import reader
from src.ingestion.assembly import plan as asm_plan
from src.ingestion.quality.quarantine import safe_cell
from src.ingestion import mapping as ingestion_mapping
from src.ingestion import memory as mapping_memory
from src.serve import service as svc
from src.workspace import assemble as asm
from src.workspace import colmatch
from src.workspace import fill as fills
from src.workspace import plan as plans
from src.ingestion.quality.report import QualityError
from src.workspace.ingest import FIELDS, ImportDecisionRequired, QualityDecisionRequired, ingest, set_exclusions, set_unreliable, suggest_mapping, upgrade_config
from src.workspace import import_queue
from src.workspace.import_limits import (
    ImportSlotBusy, ImportWorkerFailure, ImportWorkerTimeout, ImportWorkerUnavailable, import_slot,
    run_import_worker,
)
from src.workspace.jobs import (WorkerCapacityFull, WorkspaceOperationBusy, latest_job_status,
                                persistent_queue, start_job, workspace_operation_lock)
from src.workspace.store import create_workspace, delete_workspace
from src.workspace.settings_guard import ReimportRiskError
from src.workspace import config_migrations, dataset_ops
from src.ingestion import delta as delta_engine
from src.workspace import settings as user_settings
from src.workspace import versions
from src.security import auth

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
router = APIRouter(prefix="/api")


def _authorize_workspace_request(request: Request, space: str, action: str) -> None:
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise HTTPException(401, "Authentication required")
    try:
        context = auth.authorize_workspace(principal, space, action)
    except auth.WorkspaceNotVisible as exc:
        raise HTTPException(404, "Espace introuvable.") from exc
    except auth.PermissionDenied as exc:
        raise HTTPException(403, "Action non autorisée.") from exc
    request.state.organization_id = context["organization_id"]
    request.state.workspace_role = context["role"]


def _require_workspace_read(space: str, request: Request) -> None:
    _authorize_workspace_request(request, space, "read")


def _require_workspace_write(space: str, request: Request) -> None:
    _authorize_workspace_request(request, space, "write")


def _require_workspace_train(space: str, request: Request) -> None:
    _authorize_workspace_request(request, space, "train")


def _require_workspace_simulate(space: str, request: Request) -> None:
    _authorize_workspace_request(request, space, "simulate")


def _require_workspace_export(space: str, request: Request) -> None:
    _authorize_workspace_request(request, space, "export")


def _require_workspace_delete(space: str, request: Request) -> None:
    _authorize_workspace_request(request, space, "delete")


def ctx_or_404(space: str, need_data: bool = True, need_run: bool = False) -> svc.Ctx:
    try:
        c = svc.get_ctx(space)
    except FileNotFoundError:
        raise HTTPException(404, f"Espace inconnu : {space}")
    if need_data and c.cfg is None:
        raise HTTPException(409, "Aucune donnée importée dans cet espace.")
    if need_run and not svc.get_run(c):
        raise HTTPException(409, "Aucun modèle entraîné dans cet espace.")
    return c


def workspace_or_403(c: svc.Ctx):
    if c.ws is None:
        raise HTTPException(403, "L'espace de démonstration est en lecture seule.")
    return c.ws


def _require_training_idle(space: str, request: Request):
    """Authorize mutation, then hold the cross-process lock through config/data changes."""
    _authorize_workspace_request(request, space, "write")
    c = ctx_or_404(space, need_data=False)
    config_path = c.config_path or (c.ws.config_path if c.ws is not None else None)
    if config_path is None:
        yield
        return
    try:
        with workspace_operation_lock(config_path, blocking=False):
            current = latest_job_status(config_path)
            if current and current.get("state") in ("queued", "claimed", "running", "cancelling"):
                raise HTTPException(409, "Un entraînement est en cours pour cet espace.")
            queue = _persistent_queue()
            queued = queue.latest(config_path.parent) if queue is not None else None
            if queued and queued.get("state") in ("queued", "claimed", "running", "cancelling"):
                raise HTTPException(409, "Un entraînement est en cours pour cet espace.")
            yield
    except WorkspaceOperationBusy as exc:
        raise HTTPException(409, "Une opération utilise déjà cet espace.") from exc


# ---------------------------------------------------------------------------
# Espaces
# ---------------------------------------------------------------------------
class NewSpace(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    organization_id: Optional[str] = Field(None, min_length=1, max_length=64)


@router.get("/spaces")
def spaces(request: Request):
    return auth.accessible_spaces(request.state.principal)


@router.post("/spaces", status_code=201)
def new_space(body: NewSpace, request: Request):
    principal = request.state.principal
    eligible = [m for m in auth.memberships_for(principal.id) if m["role"] == "org_admin"]
    organization_id = body.organization_id
    if not organization_id and len(eligible) == 1:
        organization_id = eligible[0]["organization_id"]
    if not organization_id:
        raise HTTPException(422, "Sélectionnez une organisation autorisée.")
    try:
        auth.require_organization_admin(principal, organization_id)
    except auth.WorkspaceNotVisible as exc:
        raise HTTPException(404, "Organisation introuvable.") from exc
    except auth.PermissionDenied as exc:
        raise HTTPException(403, "Action non autorisée.") from exc
    request.state.organization_id = organization_id
    name = body.name.strip()
    if not name:
        raise HTTPException(422, "Le nom de l'espace est obligatoire.")
    ws = create_workspace(name)
    try:
        auth.create_workspace_binding(ws.slug, organization_id, principal.id)
    except auth.SecurityError as exc:
        raise HTTPException(409, "Impossible d'associer l'espace à l'organisation.") from exc
    request.state.workspace_slug = ws.slug
    return {"id": ws.slug, "name": ws.name, "organization_id": organization_id}


class DeleteSpace(BaseModel):
    confirm: str = Field(..., min_length=1, max_length=200)


@router.delete("/spaces/{space}", dependencies=[Depends(_require_workspace_delete), Depends(_require_training_idle)])
def delete_space(space: str, body: DeleteSpace):
    """Efface l'espace et toutes ses données (irréversible). `confirm` : nom exact de l'entreprise,
    tapé par l'utilisateur. Refusé pour la démo et pendant un entraînement."""
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    if body.confirm.strip() != ws.name.strip():
        raise HTTPException(422, f"Pour confirmer, tapez exactement le nom de l'entreprise : « {ws.name} ».")
    # sans configuration (ventes jamais importées), aucun entraînement n'a pu être lancé
    st = latest_job_status(ws.config_path) if ws.config_path.exists() else None
    queue = _persistent_queue()
    queued = queue.latest(ws.config_path.parent) if queue is not None else None
    if (queued and queued["state"] in ("queued", "claimed", "running", "cancelling")) or (st and st.get("state") in ("queued", "running")):
        raise HTTPException(409, "Un entraînement est en cours pour cette entreprise : attendez sa fin "
                                 "avant de supprimer l'espace.")
    svc.invalidate(space)
    try:
        out = delete_workspace(space)
    except FileNotFoundError:
        raise HTTPException(404, "Espace introuvable.")
    except OSError as e:                                  # renommage refusé : rien n'a été effacé
        raise HTTPException(409, f"Suppression impossible, rien n'a été effacé : un fichier de l'espace est "
                                 f"ouvert dans un autre programme ({e.strerror or e}). Fermez-le et réessayez.")
    finally:
        svc.invalidate(space)
    return out


@router.get("/spaces/{space}", dependencies=[Depends(_require_workspace_read)])
def space_summary(space: str):
    return svc.summary(ctx_or_404(space, need_data=False))


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------
def _read_csv(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    """Aperçu d'un CSV : MÊME lecteur et mêmes règles que l'import (M03-L02, ING-03)."""
    if reader.enabled():
        _profile, frame = reader.scan_csv(path, collect=nrows is None, preview_rows=nrows or 0)
        return frame
    return _legacy_read_csv(path, nrows)


def _preview_csv(path: Path, nrows: int, name: Optional[str] = None) -> Tuple["reader.SourceProfile", pd.DataFrame]:
    """Profil complet (une passe sur tout le fichier, limites M02 comprises) et premières lignes ; le profil
    est enregistré côté serveur à côté du dépôt : l'import le relira tel quel."""
    profile, frame = reader.scan_csv(path, name=name, collect=False, preview_rows=nrows,
                                     budget={"rows": 0, "cells": 0})
    profile.save(reader.profile_path(path))
    return profile, frame


def _legacy_read_csv(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    head = path.open("rb").read(65536).decode("utf-8-sig", errors="replace")
    try:
        sep = csv.Sniffer().sniff(head.split("\n", 1)[0] + "\n", delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(path, sep=sep, dtype=str, nrows=nrows, encoding="utf-8-sig", encoding_errors="replace")


def _count_csv_data_rows(path: Path) -> int:
    if reader.enabled():
        return reader.scan_csv(path, collect=False).rows
    with path.open("rb") as handle:
        sample = handle.read(65536)
    text, encoding = asm._decode(sample)
    delimiter = asm._csv_separator(text)
    csv.field_size_limit(asm.MAX_CELL_TEXT_CHARS)
    budget = {"rows": 0, "cells": 0}
    try:
        with path.open("r", encoding=encoding, errors="replace", newline="") as handle:
            for row_number, row in enumerate(csv.reader(handle, delimiter=delimiter), start=1):
                asm._count_cells(row, budget, row_number)
    except csv.Error as exc:
        raise asm.ImportLimitError("Le fichier CSV est mal formé ou contient une cellule trop longue.") from exc
    return max(0, budget["rows"] - 1)


def _pending(ws, upload_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", upload_id):
        raise HTTPException(400, "Identifiant de dépôt invalide.")
    hits = list((ws.path / "upload" / "_pending").glob(f"{upload_id}__*"))
    if not hits:
        raise HTTPException(404, "Fichier déposé introuvable : déposez-le à nouveau.")
    return hits[0]


def _bundle_tables(bundle: Path):
    """Re-read user uploads from disk; never deserialize executable workspace artifacts."""
    received = _bundle_entries(bundle)
    try:
        tables, notes = asm.read_tables(received)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return tables, notes


def _bundle_entries(bundle: Path) -> List[Tuple[str, Path]]:
    """Originaux validés d'un dépôt multiple : (nom affiché, fichier), sans lien ni sortie du dossier."""
    manifest = bundle / "sources.json"
    source_dir = bundle / "originaux"
    if (bundle.is_symlink() or manifest.is_symlink() or source_dir.is_symlink()
            or not manifest.is_file() or not source_dir.is_dir()):
        raise HTTPException(404, "Dépôt introuvable : déposez vos fichiers à nouveau.")
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "Manifeste de dépôt illisible.") from exc
    if not isinstance(entries, list) or len(entries) > MAX_PARTS:
        raise HTTPException(422, "Manifeste de dépôt invalide.")
    root = source_dir.resolve()
    received = []
    for item in entries:
        if not isinstance(item, dict):
            raise HTTPException(422, "Manifeste de dépôt invalide.")
        name, stored = item.get("name"), item.get("stored")
        if (not isinstance(name, str) or len(name) > 200 or not isinstance(stored, str)
                or Path(stored).name != stored or stored in (".", "..")):
            raise HTTPException(422, "Manifeste de dépôt invalide.")
        source = source_dir / stored
        try:
            if source.is_symlink() or not source.is_file() or source.resolve().parent != root:
                raise HTTPException(422, "Fichier de dépôt invalide.")
        except OSError as exc:
            raise HTTPException(422, "Fichier de dépôt indisponible.") from exc
        received.append((name, source))
    return received


# ---------------------------------------------------------------------------
# Mémoire des colonnes : les corrections d'une entreprise servent à ses dépôts suivants
# ---------------------------------------------------------------------------
MEMORY_FILE = "mapping_memory.json"
FIELD_CONCEPT = {"on_promo": "promo"}          # champ d'import → information reconnue (colmatch)


def _memory(ws) -> Dict[str, str]:
    try:
        return json.loads((ws.path / MEMORY_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _learn(ws, pairs) -> None:
    """Ancien apprentissage (`HORIZON_INGESTION_READER=legacy` seulement) : « nom de colonne → information »
    écrit dans `mapping_memory.json`. Le chemin M03-L03 n'écrit plus ce fichier (lecture seule) : la mémoire
    est apprise après publication dans `src/ingestion/memory.py`."""
    mem = _memory(ws)
    new = {colmatch.norm(col): concept for col, concept in pairs if col and concept and colmatch.norm(col)}
    if any(mem.get(k) != v for k, v in new.items()):
        mem.update(new)
        (ws.path / MEMORY_FILE).write_text(json.dumps(mem, ensure_ascii=False, indent=1), encoding="utf-8")


def _memory_payload(request: Request, ws) -> Dict[str, Any]:
    """Mémoire transmise au worker : ancienne mémoire de l'espace (lecture seule) et souvenirs de
    l'organisation et de l'espace (M03-L03). Lue par le processus autorisé, figée pour tout le dépôt."""
    hints: List[Dict[str, Any]] = []
    organization_id = getattr(request.state, "organization_id", None)
    if reader.enabled() and organization_id:
        try:
            hints = mapping_memory.hints_to_payload(mapping_memory.hints(organization_id, ws.slug))
        except (OSError, ValueError, RuntimeError, sqlite3.Error):
            hints = []                 # la mémoire n'est qu'une aide : jamais bloquante
    return {"memory": _memory(ws), "memory_hints": hints}


def _worker_memory(payload: Dict[str, Any]) -> Any:
    """Mémoire reçue par le worker : indices du moteur M03-L03, ou ancienne forme pour le moteur legacy."""
    if not reader.enabled():
        return payload.get("memory")
    return ingestion_mapping.legacy_hints(payload.get("memory")) + \
        mapping_memory.hints_from_payload(payload.get("memory_hints"))


def _mapping_path(upload: Path) -> Path:
    """Propositions serveur d'un dépôt : « <id>.mapping.json », à côté de « <id>.profile.json »."""
    upload = Path(upload)
    return upload.with_name(upload.name.split("__", 1)[0] + ".mapping.json")


def _proposal_view(proposal: "ingestion_mapping.Proposal") -> Dict[str, Any]:
    """Ce que l'interface affiche : niveaux, raisons, alternatives, questions. Jamais de score chiffré."""
    fields = {}
    for fld, d in proposal.fields.items():
        key = "on_promo" if fld == "promo" else fld
        fields[key] = {k: d[k] for k in ("column", "column_id", "concept_label", "level", "origin", "reasons",
                                         "against", "alternatives")}
    checks = {("on_promo" if f == "promo" else f): v for f, v in proposal.checks.items() if v}
    questions = [{**q, "field": "on_promo" if q.get("field") == "promo" else q.get("field")}
                 for q in proposal.questions]
    return {"engine": proposal.engine, "fields": fields, "questions": questions, "checks": checks,
            "columns": [{k: c[k] for k in ("id", "name", "kind", "recognized_label", "used_for", "candidates",
                                           "languages", "currency", "unit")} for c in proposal.columns],
            "relations": [r["text"] for r in proposal.relations], "notes": proposal.notes,
            "memory": proposal.memory, "languages": proposal.languages, "implicit": proposal.implicit,
            "collisions": proposal.collisions}


def _import_mapping(proposal: "ingestion_mapping.Proposal") -> Tuple[Dict[str, Optional[str]], Dict[str, float]]:
    """Propositions du moteur → champs d'import (`on_promo` pour la promotion)."""
    g, conf = proposal.mapping(), proposal.confidence()
    out = {f: g.get(FIELD_CONCEPT.get(f, f)) for f in FIELDS}
    confidence = {f: conf.get(FIELD_CONCEPT.get(f, f), 0.5) for f, c in out.items() if c}
    return out, confidence


def _propose_for_upload(path: Path, profile: "reader.SourceProfile", preview: pd.DataFrame,
                        payload: Dict[str, Any]):
    """Aperçu d'un fichier seul : propositions du moteur, enregistrées côté serveur avec la mémoire utilisée
    (l'import rejoue exactement le même contexte ; le navigateur ne renvoie que des choix)."""
    hints = _worker_memory(payload)
    proposal, _engine = ingestion_mapping.propose_profile(profile.columns, sample=preview, memory=hints)
    record = {"engine": ingestion_mapping.ENGINE_VERSION, "file_sha256": profile.source.get("sha256"),
              "proposal": proposal.to_dict(), "memory_hints": mapping_memory.hints_to_payload(hints)}
    target = _mapping_path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, target)
    return _import_mapping(proposal), _proposal_view(proposal)


def _suggest(preview: pd.DataFrame, memory: Dict[str, str]) -> Tuple[Dict[str, Optional[str]], Dict[str, float]]:
    """Champ d'import → colonne, avec confiance (0-1) : nom mot par mot, contenu, mémoire."""
    g, conf = asm.guess_columns_scored(preview, memory)
    out = {f: g.get(FIELD_CONCEPT.get(f, f)) for f in FIELDS}
    confidence = {f: conf.get(FIELD_CONCEPT.get(f, f), 0.5) for f, c in out.items() if c}
    for f, c in suggest_mapping(list(preview.columns)).items():      # noms exacts historiques, en secours
        if c and not out[f] and c not in out.values():
            out[f], confidence[f] = c, 0.8
    return out, confidence


def _upload_response(uid: str, name: str, path: Path, rows: int, preview: pd.DataFrame,
                     assembly: Optional[Dict[str, Any]] = None, memory: Optional[Dict[str, str]] = None,
                     suggested: Optional[Tuple[Dict[str, Optional[str]], Dict[str, float]]] = None,
                     reading: Optional[Dict[str, Any]] = None,
                     proposal: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if assembly is not None:        # table assemblée : colonnes déjà aux noms canoniques
        mapping = {f: f if f in preview.columns else None for f in FIELDS}
        confidence = {f: 1.0 for f, c in mapping.items() if c}
    elif suggested is not None:
        mapping, confidence = suggested
    else:
        mapping, confidence = _suggest(preview, memory or {})
    return {
        "upload_id": uid, "filename": name, "rows": rows, "size": path.stat().st_size,
        "columns": list(preview.columns), "preview": preview.head(8).fillna("").to_dict("records"),
        "mapping": mapping, "confidence": confidence,
        "fields": [{"key": k, "label": lbl, "required": req} for k, (lbl, req, _) in FIELDS.items()],
        "assembly": assembly, "reading": reading, "mapping_proposal": proposal,
    }


CONCEPT_LABELS = {"date": "Date", "start": "Début de période", "end": "Fin de période", "quantity": "Quantité vendue",
                  "stock": "Stock", "price": "Prix", "promo": "Promotion", "store_id": "Magasin",
                  "product_id": "Produit (code ou nom)", "product_label": "Nom du produit",
                  "store_label": "Nom du magasin"}


def _atomic_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    # Octets écrits tels quels (M03-L08) : en mode texte, Windows traduisait le « \r\n » déjà produit
    # par `DataFrame.to_csv()` en « \r\r\n » — un enregistrement vide après chaque ligne, compté dans le
    # budget de lignes et de cellules à la relecture (dépôt assemblé de 500 000 lignes refusé à tort).
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(text.encode(encoding))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _run_assembly(d: Path, uid: str, overrides: Optional[Dict[str, Any]] = None,
                  memory: Optional[Dict[str, str]] = None, *, workspace: Optional[str] = None,
                  organization_id: Optional[str] = None) -> Dict[str, Any]:
    """Assemble les fichiers déposés dans `d` ; écrit la table de ventes `<uid>__assemblage.csv`, ses lignes
    mises de côté (`set_aside.csv`) et le rapport avec son PLAN (M03-L05) : empreintes des sources et de la
    table, décisions, conflits, bilan de conservation. Écritures atomiques, rapport en dernier : un
    assemblage interrompu ou concurrent laisse un plan qui ne correspond pas à la table, et l'import le refuse."""
    bundle = d / uid
    tables, notes = _bundle_tables(bundle)
    extra = dict(notes=notes, overrides=overrides or {}, roles=asm.ROLES, uses=asm.USES, labels_ui=CONCEPT_LABELS)
    try:
        table, report = asm.assemble(tables, overrides, memory)
    except asm.NoSalesError as e:
        # le dépôt est gardé : l'utilisateur peut désigner son fichier de ventes (POST /assemble)
        raise HTTPException(422, {"code": "no_sales", "message": str(e), "upload_id": uid,
                                  "assembly": {**e.report, **extra, "labels": CONCEPT_LABELS}})
    except ValueError as e:
        raise HTTPException(422, str(e))
    ledger = table.attrs.pop("set_aside", None)
    report.update(extra)
    path = d / f"{uid}__assemblage.csv"
    (bundle / "report.json").unlink(missing_ok=True)       # plus de plan valide pendant l'écriture
    _atomic_text(path, table.to_csv(index=False))
    if ledger is not None and len(ledger):
        _atomic_text(bundle / "set_aside.csv", ledger.map(safe_cell).to_csv(index=False, sep=";"), "utf-8-sig")
    else:
        (bundle / "set_aside.csv").unlink(missing_ok=True)
    report["plan"] = asm_plan.build(bundle=bundle, report=report, output=path, overrides=overrides or {},
                                    workspace=workspace, organization_id=organization_id)
    _atomic_text(bundle / "report.json", json.dumps(asm_plan.strict(report), ensure_ascii=False, allow_nan=False))
    n = len({t["name"].split(" › ")[0] for t in report["tables"]})
    shown = {k: v for k, v in report.items() if k != "labels"}
    shown["labels"] = CONCEPT_LABELS                     # libellés des concepts (interface)
    shown["display_labels"] = {k: len(v) for k, v in report.get("labels", {}).items()}
    preview = table.drop(columns=[c for c in asm.PROVENANCE if c in table.columns]).head(8)
    return _upload_response(uid, f"{n} fichier{'s' if n > 1 else ''} assemblé{'s' if n > 1 else ''}", path,
                            len(table), preview.astype(str).replace({"nan": ""}), asm_plan.strict(shown))


def _bounded_limit(name: str, default: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not 1 <= value <= maximum:
        raise RuntimeError(f"{name} must be between 1 and {maximum}")
    return value


def _bounded_import(operation: str, payload: Dict[str, Any], *, slot_held: bool = False,
                    slot_fd: Optional[int] = None) -> Any:
    try:
        return run_import_worker(operation, payload, acquire_slot=not slot_held, lock_fd=slot_fd)
    except ImportSlotBusy as exc:
        raise HTTPException(409, "Un autre import utilise déjà le budget de ressources de l’hôte.") from exc
    except ImportWorkerTimeout as exc:
        raise HTTPException(504, "Le traitement a dépassé sa durée maximale; les fichiers sources sont conservés.") from exc
    except ImportWorkerUnavailable as exc:
        raise HTTPException(503, "Les limites système requises pour l’import ne sont pas disponibles.") from exc
    except ImportWorkerFailure as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


MAX_UPLOAD = _bounded_limit("HORIZON_MAX_UPLOAD_BYTES", 256 * 1024 ** 2, 4 * 1024 ** 3)
PENDING_TTL = 24 * 3600
MAX_PARTS = _bounded_limit("HORIZON_MAX_UPLOAD_PARTS", 10_000, 100_000)
MAX_FORM_FIELDS = _bounded_limit("HORIZON_MAX_FORM_FIELDS", 100, 10_000)


# ---------------------------------------------------------------------------
# File d'imports équitable (M03-L08-F, ING-17) : un ticket attend son tour au lieu d'un refus 409
# ---------------------------------------------------------------------------
def _queue_http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, import_queue.ImportQueueFull):
        return HTTPException(429, {"code": exc.code, "message": str(exc)})
    if isinstance(exc, import_queue.ImportCancelled):
        return HTTPException(409, {"code": exc.code, "message": str(exc)})
    if isinstance(exc, import_queue.ImportQueueExpired):
        return HTTPException(503, {"code": exc.code, "message": str(exc)})
    if isinstance(exc, ImportWorkerUnavailable):
        return HTTPException(503, "Les limites système requises pour l’import ne sont pas disponibles.")
    return HTTPException(503, {"code": "import_queue", "message": "La file d'imports est indisponible."})


def _check_declared_length(request: Request) -> int:
    """Refus d'un dépôt trop gros AVANT de le recevoir (et avant de prendre une place dans la file). Rend les
    octets à réserver pendant l'attente : la taille annoncée, ou le maximum autorisé si elle est inconnue."""
    length = request.headers.get("content-length")
    if length is None:
        return MAX_UPLOAD + 16 * 1024 ** 2
    try:
        declared = int(length)
    except ValueError:
        raise HTTPException(400, "Content-Length invalide.")
    if declared < 0:
        raise HTTPException(400, "Content-Length invalide.")
    if declared > MAX_UPLOAD + 16 * 1024 ** 2:
        raise HTTPException(413, "Dépôt trop volumineux.")
    return declared


def _enqueue(request: Request, space: str, operation: str, reserved_bytes: int = 0) -> "import_queue.Ticket":
    """Ticket de file. `reserved_bytes` : dépôt reçu pendant l'attente, compté dans le quota de l'organisation
    dès l'admission (les octets déjà stockés + ceux des dépôts en attente + celui-ci)."""
    principal = getattr(request.state, "principal", None)
    organization_id = getattr(request.state, "organization_id", None) or ""
    quota = (lambda pending: auth.enforce_storage_quota(organization_id, pending)) \
        if reserved_bytes and organization_id else None
    try:
        return import_queue.get_queue().enqueue(organization_id, space, operation, getattr(principal, "id", None),
                                                reserved_bytes=reserved_bytes, quota_check=quota)
    except import_queue.ImportQueueError as exc:
        raise _queue_http_error(exc) from exc
    except auth.StorageQuotaExceeded as exc:     # même réponse qu'avant L08 (contrat public inchangé)
        raise HTTPException(413, "Quota de stockage de l'organisation dépassé.") from exc


def _wait_turn(request: Request, space: str, ticket: "import_queue.Ticket") -> "import_queue.Ticket":
    """Attend le tour du ticket ; au démarrage effectif, les droits d'écriture sont revérifiés."""
    try:
        return import_queue.get_queue().wait(
            ticket, recheck=lambda: _authorize_workspace_request(request, space, "write"))
    except (import_queue.ImportQueueError, ImportWorkerUnavailable) as exc:
        raise _queue_http_error(exc) from exc


def _admit(request: Request, space: str, operation: str) -> "import_queue.Ticket":
    return _wait_turn(request, space, _enqueue(request, space, operation))


async def _admit_async(request: Request, space: str, operation: str, *, receive_form: bool = True
                       ) -> "import_queue.Ticket":
    """Place dans la file AVANT la réception (refus immédiat si la file est pleine), réception du dépôt
    pendant l'attente (hors créneau : un envoi lent ne bloque plus les autres imports), puis attente du tour
    hors de la boucle d'événements."""
    reserved = _check_declared_length(request) if receive_form else 0
    ticket = await run_in_threadpool(_enqueue, request, space, operation, reserved)
    try:
        if receive_form:
            await request.form(max_files=MAX_PARTS, max_fields=MAX_FORM_FIELDS)
    except BaseException:
        ticket.abandon("réception du dépôt interrompue")
        raise
    # M03-L08 : attente asynchrone, aucun fil occupé pendant les pauses ; droits revérifiés au démarrage
    started = False
    try:
        await import_queue.get_queue().wait_async(
            ticket, recheck=lambda: _authorize_workspace_request(request, space, "write"))
        started = True
        return ticket
    except (import_queue.ImportQueueError, ImportWorkerUnavailable) as exc:
        raise _queue_http_error(exc) from exc
    finally:
        if not started and ticket._slot_cm is not None:            # requête annulée juste après le créneau
            ticket.finish("cancelled", "requête interrompue")


@contextlib.contextmanager
def _ticket_scope(ticket: "import_queue.Ticket"):
    """Créneau tenu pendant le traitement ; état final : `succeeded` si une réponse a été produite (y compris un
    refus métier 4xx), `failed` pour une erreur serveur ou une interruption."""
    try:
        yield ticket.slot_fd
    except HTTPException as exc:
        ticket.finish("succeeded" if exc.status_code < 500 else "failed", f"HTTP {exc.status_code}")
        raise
    except BaseException as exc:
        ticket.finish("failed", import_queue._public(exc))
        raise
    else:
        ticket.finish("succeeded")


@router.get("/imports/queue")
def import_queue_status(request: Request):
    """Tickets d'import visibles par l'appelant (espaces de ses organisations) et compteurs anonymes de l'hôte."""
    # espaces d'organisation seulement (l'espace « demo » des administrateurs n'a ni organisation ni import)
    visible = [s for s in auth.accessible_spaces(request.state.principal) if s.get("organization_id")]
    organizations = sorted({s["organization_id"] for s in visible})
    return import_queue.get_queue().snapshot(organizations, [s["id"] for s in visible])


@router.delete("/imports/queue/{ticket_id}")
def import_queue_cancel(ticket_id: str, request: Request):
    """Annule un import EN ATTENTE (droit d'écriture sur son espace) ; un traitement en cours n'est pas
    interrompu : sa publication reste atomique."""
    if not re.fullmatch(r"[0-9a-f]{32}", ticket_id):
        raise HTTPException(404, "Import introuvable.")
    queue = import_queue.get_queue()
    found = queue.get(ticket_id)
    if found is None:
        raise HTTPException(404, "Import introuvable.")
    _authorize_workspace_request(request, found["workspace"], "write")
    if request.state.organization_id != found["organization_id"]:
        raise HTTPException(404, "Import introuvable.")
    try:
        state = queue.cancel(ticket_id, found["organization_id"])
    except KeyError as exc:
        raise HTTPException(404, "Import introuvable.") from exc
    if state != "cancelled":
        raise HTTPException(409, {"code": "import_not_cancellable",
                                  "message": "Cet import n'est plus en attente : il ne peut pas être annulé."})
    return {"id": ticket_id, "state": state}


def _format_upload_size(size_bytes: int) -> str:
    if size_bytes < 1024 ** 2:
        return f"{size_bytes:,}".replace(",", " ") + " octets"
    mib = size_bytes / 1024 ** 2
    if size_bytes % (1024 ** 2) == 0:
        value = f"{int(mib):,}".replace(",", " ")
    else:
        whole, fraction = f"{mib:,.1f}".split(".")
        value = f"{whole.replace(',', ' ')},{fraction}"
    return value + " Mio"


def _upload_size_error(actual_bytes: int) -> HTTPException:
    return HTTPException(
        413,
        f"Votre dépôt dépasse la limite autorisée de {_format_upload_size(MAX_UPLOAD)} "
        f"({_format_upload_size(actual_bytes)} reçus). Réduisez le volume des fichiers avant de réessayer; "
        "les données précédentes ne sont pas modifiées.",
    )


def _purge_pending(d: Path) -> None:
    """Efface les copies de dépôts abandonnés (jamais importés). Les originaux restent chez le client ;
    ceux d'un dépôt importé sont conservés dans le stockage brut de l'espace (raw/, M03-L06)."""
    limit = time.time() - PENDING_TTL
    for p in d.glob("*") if d.is_dir() else []:
        try:
            if p.stat().st_mtime < limit:
                shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
        except OSError:
            pass


async def _receive_upload(space: str, request: Request, ws, slot_fd: int):
    """Receive and stage one deposit while the host import slot is held."""
    length = request.headers.get("content-length")
    if length is not None:
        try:
            declared = int(length)
        except ValueError:
            raise HTTPException(400, "Content-Length invalide.")
        if declared < 0:
            raise HTTPException(400, "Content-Length invalide.")
        if declared > MAX_UPLOAD + 16 * 1024 ** 2:
            raise HTTPException(413, "Dépôt trop volumineux.")
    form = await request.form(max_files=MAX_PARTS, max_fields=MAX_FORM_FIELDS)
    items = [f for k in ("file", "files") for f in form.getlist(k) if isinstance(f, UploadFile)]
    if not items:
        raise HTTPException(400, "Aucun fichier reçu.")
    total = sum(f.size or 0 for f in items)
    if total > MAX_UPLOAD:
        raise _upload_size_error(total)
    try:
        auth.enforce_storage_quota(request.state.organization_id, total)
    except auth.StorageQuotaExceeded as exc:
        raise HTTPException(413, "Quota de stockage de l'organisation dépassé.") from exc
    d = ws.path / "upload" / "_pending"
    d.mkdir(parents=True, exist_ok=True)
    _purge_pending(d)
    uid = uuid.uuid4().hex
    single = items[0].filename or "ventes.csv"
    if len(items) == 1 and single.lower().endswith((".csv", ".txt")):
        name = re.sub(r"[^\w.\-]", "_", single)[:80]
        path = d / f"{uid}__{name}"
        try:
            with path.open("wb") as fh:
                while chunk := await items[0].read(1 << 20):
                    fh.write(chunk)
            result = await run_in_threadpool(
                _bounded_import, "preview", {"path": str(path), **_memory_payload(request, ws)},
                slot_held=True, slot_fd=slot_fd,
            )
            preview = pd.DataFrame(result["preview"], columns=result["columns"])
            return _upload_response(
                uid, name, path, result["rows"], preview,
                suggested=(result["mapping"], result["confidence"]), reading=result.get("reading"),
                proposal=result.get("mapping_proposal"),
            )
        except HTTPException:
            path.unlink(missing_ok=True)
            reader.profile_path(path).unlink(missing_ok=True)
            _mapping_path(path).unlink(missing_ok=True)
            raise
        except Exception as exc:  # noqa: BLE001
            path.unlink(missing_ok=True)
            reader.profile_path(path).unlink(missing_ok=True)
            _mapping_path(path).unlink(missing_ok=True)
            raise HTTPException(422, f"Lecture impossible : {exc}") from exc
        except BaseException:
            path.unlink(missing_ok=True)
            reader.profile_path(path).unlink(missing_ok=True)
            _mapping_path(path).unlink(missing_ok=True)
            raise

    # Plusieurs fichiers : originaux conservés tels quels, puis assemblage
    bundle = d / uid
    src = bundle / "originaux"
    preserve_pending = False
    try:
        src.mkdir(parents=True)
        manifest = []
        for i, f in enumerate(items):
            shown = (f.filename or f"fichier_{i + 1}").replace("\\", "/").strip("/")[:200]
            safe = re.sub(r"[^\w.\-]", "_", shown.split("/")[-1])[:80]
            dest = src / f"{i:06d}_{safe}"
            with dest.open("wb") as fh:
                while chunk := await f.read(1 << 20):
                    fh.write(chunk)
            manifest.append({"name": shown, "stored": dest.name})
        (bundle / "sources.json").write_text(
            json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        try:
            return await run_in_threadpool(
                _bounded_import,
                "assemble",
                {"pending_dir": str(d), "upload_id": uid, **_memory_payload(request, ws),
                 "workspace_slug": ws.slug, "organization_id": getattr(request.state, "organization_id", None)},
                slot_held=True, slot_fd=slot_fd,
            )
        except HTTPException as exc:
            no_sales = isinstance(exc.detail, dict) and exc.detail.get("code") == "no_sales"
            assembly_report = exc.detail.get("assembly", {}) if no_sales else {}
            if no_sales and assembly_report.get("tables"):
                preserve_pending = True
            elif no_sales:
                notes = " ".join(assembly_report.get("notes", []))
                raise HTTPException(
                    422, "Aucun tableau lisible (CSV ou Excel) dans ce dépôt. " + notes,
                ) from exc
            raise
    except BaseException:
        if not preserve_pending:
            shutil.rmtree(bundle, ignore_errors=True)
        raise


@router.post("/spaces/{space}/upload", dependencies=[Depends(_require_workspace_write)])
async def upload(space: str, request: Request):
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    try:
        with _ticket_scope(await _admit_async(request, space, "upload")) as slot_fd:
            return await _receive_upload(space, request, ws, slot_fd)
    except ImportSlotBusy as exc:
        raise HTTPException(409, "Un autre import utilise déjà le budget de ressources de l’hôte.") from exc
    except ImportWorkerUnavailable as exc:
        raise HTTPException(503, "Les limites système requises pour l’import ne sont pas disponibles.") from exc


class AssembleBody(BaseModel):
    upload_id: str
    overrides: Dict[str, Any] = {}


CONFIRM_VALUES = {"yes", "", "point", "comma", "day_first", "month_first"}


@router.post("/spaces/{space}/assemble", dependencies=[Depends(_require_workspace_write)])
def reassemble(space: str, body: AssembleBody, request: Request):
    """Refait l'assemblage avec les corrections de l'utilisateur (rôle d'un fichier, colonnes, question)."""
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    if not re.fullmatch(r"[0-9a-f]{32}", body.upload_id):
        raise HTTPException(400, "Identifiant de dépôt invalide.")
    d = ws.path / "upload" / "_pending"
    if not (d / body.upload_id / "sources.json").is_file():
        raise HTTPException(404, "Dépôt introuvable : déposez vos fichiers à nouveau.")
    roles = body.overrides.get("roles", {})
    if any(r not in asm.ROLES for r in roles.values()):
        raise HTTPException(422, "Rôle de fichier inconnu.")
    # réponses aux questions de l'assemblage, chacune propre à un fichier ou à une famille de fichiers
    # (M03-L03, décision 2) : « <fichier>:number:<colonne> » → point|comma, « <famille>:role:… » → yes|c<n>|""
    confirm = body.overrides.get("confirm") or {}
    if not isinstance(confirm, dict) or len(confirm) > 500 or any(
            not isinstance(k, str) or len(k) > 300 or not isinstance(v, str)
            or not (v in CONFIRM_VALUES or re.fullmatch(r"c\d{1,4}", v)) for k, v in confirm.items()):
        raise HTTPException(422, "Réponse inattendue à une question de l'assemblage.")
    if "numbers" in body.overrides:
        raise HTTPException(422, "Les séparateurs décimaux se précisent fichier par fichier (questions de "
                                 "l'assemblage).")
    # aucune correspondance n'est apprise ici : la mémoire n'apprend qu'après publication (M03-L03)
    with _ticket_scope(_admit(request, space, "reassemble")) as slot_fd:
        return _bounded_import(
            "reassemble",
            {"pending_dir": str(d), "upload_id": body.upload_id,
             "overrides": body.overrides, **_memory_payload(request, ws),
             "workspace_slug": ws.slug, "organization_id": getattr(request.state, "organization_id", None)},
            slot_held=True, slot_fd=slot_fd,
        )


class CorrectionScope(BaseModel):
    """Portée d'une correction (M03-L07) : période (jours inclus), magasins, séries visées."""
    start: Optional[str] = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    end: Optional[str] = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    stores: Optional[List[str]] = Field(None, max_length=10000)
    series_scope: str = Field("series", pattern="^(series|stores)$")


class IdentityLinks(BaseModel):
    """Correspondances d'identifiants CONFIRMÉES par l'utilisateur (ancien → nouveau), M03-L07."""
    stores: Dict[str, str] = Field(default_factory=dict, max_length=1000)
    products: Dict[str, str] = Field(default_factory=dict, max_length=10000)


class ImportBody(BaseModel):
    upload_id: str
    mapping: Dict[str, Optional[str]]
    # None = politique déjà retenue pour l'espace, sinon « unknown » (M03-L04 : un jour absent n'est pas un zéro)
    missing_days: Optional[str] = Field(None, pattern="^(zero|unknown)$")
    # None = pays déjà retenu pour l'espace (M03-L07 : un réimport ne le remet jamais à « FR »), sinon « FR »
    holidays: Optional[str] = Field(None, pattern="^([A-Z]{2}|none)$")     # code pays ISO (bibliothèque holidays)
    # M03-L07 : mode d'import. « auto » : ajout ou aucun changement, sinon décision demandée (409) ;
    # « correction » et « replace » exigent `confirm` et le jeton `plan` reçu avec l'aperçu.
    mode: str = Field("auto", pattern="^(auto|append|correction|replace)$")
    correction: Optional[CorrectionScope] = None
    confirm: bool = False
    plan: Optional[str] = Field(None, pattern="^[0-9a-f]{40}$")
    identity_links: Optional[IdentityLinks] = None
    keep_absent_settings: bool = False
    # réponses aux questions du profil de lecture (« number:<colonne> » → point|comma,
    # « date:<colonne> » → day_first|month_first) ; contrôlées contre le profil SERVEUR
    conventions: Dict[str, str] = Field(default_factory=dict, max_length=200)
    # décisions de qualité (M03-L04) : identifiant d'anomalie du QualityReport SERVEUR → option. Le serveur
    # recalcule le rapport et refuse toute clé ou option qu'il n'a pas proposée (policy.check_decisions).
    quality_decisions: Dict[str, str] = Field(default_factory=dict, max_length=500)


QUALITY_DECISION_KEY = re.compile(r"^[a-z_]{2,20}\.[a-z_]{2,40}:[0-9a-f]{10}$")
QUALITY_DECISION_VALUE = re.compile(r"^[a-z_]{2,30}$")


def _quality_decisions(body: "ImportBody") -> Dict[str, str]:
    for k, v in body.quality_decisions.items():
        if not QUALITY_DECISION_KEY.fullmatch(k) or not QUALITY_DECISION_VALUE.fullmatch(v):
            raise HTTPException(422, "Décision de qualité illisible : relisez le diagnostic et recommencez.")
    return dict(body.quality_decisions)


ROLE_ANSWER = re.compile(r"^role:[a-z_]{2,20}:c\d{1,4}$")


def _split_answers(conventions: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(réponses de lecture L02, confirmations de mapping « role:<champ>:c<n> » → yes)."""
    reading_answers, role_answers = {}, {}
    for k, v in (conventions or {}).items():
        if k.startswith("role:"):
            if not ROLE_ANSWER.fullmatch(k) or v != "yes":
                raise HTTPException(422, "Réponse inattendue à une question sur les colonnes.")
            role_answers[k] = v
        else:
            reading_answers[k] = v
    return reading_answers, role_answers


def _assembly_checked(ws, path: Path, bundle: Path, mapping: Dict[str, Optional[str]],
                      organization_id: Optional[str]) -> Dict[str, Any]:
    """Contrôle d'un assemblage AVANT publication (M03-L05), quel que soit le lecteur (legacy compris) :
    plan présent, lisible, intact, lié à cet espace et à ces sources, table identique à celle du plan, bilan
    de conservation complet, aucune question bloquante ouverte. La correspondance des colonnes d'une table
    assemblée est fixée par le serveur : le navigateur ne peut que l'omettre, jamais la changer."""
    try:
        report = asm_plan.verify(bundle=bundle, output=path, workspace=ws.slug, organization_id=organization_id)
    except asm_plan.AssemblyPlanError as e:
        raise HTTPException(422, {"code": e.code, "message": str(e), "questions": e.questions}) from e
    columns = (report.get("plan") or {}).get("output", {}).get("columns") or []
    for field, col in mapping.items():
        if col is not None and (field not in FIELDS or col != field or col not in columns):
            raise HTTPException(422, {"code": "invalid_mapping", "message": "La correspondance des colonnes d'un "
                                      "assemblage est fixée par le serveur : relancez l'import depuis l'assistant."})
    return report


def _import_workspace(ws, space: str, body: ImportBody, *, organization_id: Optional[str] = None,
                      user_id: Optional[str] = None) -> Dict[str, Any]:
    path = _pending(ws, body.upload_id)
    numbers: Dict[str, str] = {}
    orders: Dict[str, str] = {}
    reading: Optional[Dict[str, Any]] = None
    spec: Optional["ingestion_mapping.MappingSpec"] = None
    engine: Optional["ingestion_mapping.Engine"] = None
    assembled = path.name.endswith("__assemblage.csv")
    bundle = path.parent / body.upload_id
    assembly_report: Optional[Dict[str, Any]] = None
    if assembled:
        assembly_report = _assembly_checked(ws, path, bundle, body.mapping, organization_id)
    try:
        if not reader.enabled():
            raw, _encoding = asm.read_csv_path(path, {"rows": 0, "cells": 0})
        else:
            reading_answers, role_answers = _split_answers(body.conventions)
            raw, profile = _read_for_import(path)
            numbers, orders, pending = reader.resolve_confirmations(profile, body.mapping, reading_answers)
            hints: List[Any] = []
            if assembled:
                validation = ingestion_mapping.Validation([], [], {})
            else:
                stored = _mapping_path(path)
                try:
                    record = json.loads(stored.read_text(encoding="utf-8"))
                    if record.get("file_sha256") != profile.source.get("sha256"):
                        raise ValueError("propositions d'un autre fichier")
                    hints = mapping_memory.hints_from_payload(record.get("memory_hints"))
                except FileNotFoundError:
                    hints = []                     # dépôt antérieur à L03 : moteur sans mémoire
                except (OSError, ValueError) as exc:
                    raise HTTPException(422, "Propositions de colonnes illisibles : déposez le fichier à "
                                             "nouveau.") from exc
            engine = ingestion_mapping.Engine(profile.columns, sample=raw.head(200), memory=hints)
            if not assembled:
                # le serveur reste l'autorité : chaque colonne choisie est contrôlée sur le profil serveur
                validation = ingestion_mapping.validate(engine, body.mapping, role_answers)
                if validation.refused:
                    raise HTTPException(422, {
                        "code": "invalid_mapping",
                        "message": "Correspondance refusée : " + " ".join(
                            p["reason"][0].upper() + p["reason"][1:] + "." for p in validation.refused),
                        "problems": validation.refused})
                pending += validation.pending
            if pending:
                raise HTTPException(422, {
                    "code": "confirmation_required",
                    "message": "Votre fichier demande une précision avant l'import : "
                               + " ".join(q.get("question") or q.get("text", "") for q in pending),
                    "questions": pending})
            profile.confirmations = {k: v for k, v in body.conventions.items()}
            reading = profile.to_dict()
            proposal = engine.propose()
            spec = ingestion_mapping.build_spec(
                engine, proposal, body.mapping, validation, numbers=numbers, orders=orders,
                source={"file_sha256": str(profile.source.get("sha256") or ""),
                        "profile_version": profile.profile_version, "reader_version": profile.reader_version,
                        "kind": "assemblage" if assembled else "fichier"},
                audit={"validated_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
                       .isoformat(), "validated_by": user_id or "", "workspace": ws.slug,
                       "organization_id": organization_id or "", "upload_id": body.upload_id})
        raw_sources, logical_sources, sources_meta, cleaning = _import_sources(path, bundle, assembled)
        if body.mode in ("correction", "replace") and (not body.confirm or body.plan is None):
            raise HTTPException(422, {"code": "plan_required", "message": "Ce mode remplace des ventes déjà "
                                      "importées : relisez l'aperçu et confirmez-le."})
        res = ingest(ws, raw, body.mapping, missing_days=body.missing_days, holidays=body.holidays,
                     mode=body.mode, confirm=body.confirm, plan=body.plan,
                     correction=body.correction.model_dump() if body.correction is not None else None,
                     identity_links=body.identity_links.model_dump() if body.identity_links is not None else None,
                     keep_absent_settings=body.keep_absent_settings,
                     upload_name=path.name.split("__", 1)[1], upload_path=path,
                     number_conventions=numbers, date_orders=orders, reading=reading,
                     mapping_spec=spec.to_dict() if spec is not None else None,
                     decisions=_quality_decisions(body), assembly=assembly_report,
                     assembly_set_aside=(bundle / "set_aside.csv") if assembled else None,
                     raw_sources=raw_sources, logical_sources=logical_sources, sources_meta=sources_meta,
                     audit={"actor": user_id or "", "organization_id": organization_id,
                            "upload_id": body.upload_id},
                     storage_check=(lambda needed: auth.enforce_storage_quota(organization_id, needed))
                     if organization_id else None)
    except ReimportRiskError as e:
        raise HTTPException(409, {"code": "reimport_risk", "message": str(e), "problems": e.problems}) from e
    except ImportDecisionRequired as e:
        # M03-L07 : rien n'est publié ; l'aperçu (avant/après) et le jeton du plan permettent de décider
        raise HTTPException(409, {"code": e.code, "message": str(e), **e.payload}) from e
    except (user_settings.SettingsUnreadable, config_migrations.ConfigUnreadable) as e:
        raise HTTPException(409, {"code": getattr(e, "code", "settings_unreadable"), "message": str(e)}) from e
    except delta_engine.DeltaError as e:
        raise HTTPException(422, {"code": e.code, "message": str(e)}) from e
    except versions.VersionError as e:
        raise HTTPException(507 if e.code == "storage_full" else 409,
                            {"code": e.code, "message": str(e)}) from e
    except auth.StorageQuotaExceeded as e:
        raise HTTPException(413, {"code": "storage_quota", "message": "Quota de stockage de l'organisation "
                                  "dépassé : la nouvelle version n'a pas été publiée."}) from e
    except QualityDecisionRequired as e:
        # rien n'est publié : le rapport (strictement JSON) liste les décisions attendues et leurs options
        raise HTTPException(422, {"code": "quality_decisions_required", "message": str(e),
                                  "report": e.report}) from e
    except QualityError as e:
        raise HTTPException(422, {"code": "invalid_quality_decision", "message": str(e)}) from e
    except (DataValidationError, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    path.unlink(missing_ok=True)
    reader.profile_path(path).unlink(missing_ok=True)
    _mapping_path(path).unlink(missing_ok=True)
    if res.get("outcome") in ("unchanged", "already_imported"):
        # M03-L07 : rien n'est publié (aucune nouvelle version) ; le dépôt en attente est retiré
        bundle = path.parent / body.upload_id
        if bundle.is_dir():
            shutil.rmtree(bundle, ignore_errors=True)
        return {"outcome": res["outcome"], "message": res["message"], "delta": res["delta"],
                "dataset_version_id": res["dataset_version_id"], "notes": res["notes"],
                "model_status": dataset_ops.model_status(ws.path)}
    # Import PUBLIÉ : la correspondance validée peut être retenue (M03-L03). Un échec ici ne défait pas
    # l'import : la mémoire n'est qu'une aide, et le résultat le dit.
    memory_note: Optional[str] = None
    if spec is not None and organization_id:
        try:
            items = ingestion_mapping.learnable(spec, engine) if not assembled else _assembly_learnable(bundle)
            mapping_memory.remember(organization_id, ws.slug, items, spec.fingerprint)
        except Exception:  # noqa: BLE001 — publication faite ; mémoire non mise à jour, signalé
            memory_note = "Import publié, mais la correspondance des colonnes n'a pas pu être mémorisée."
    elif not reader.enabled() and not assembled:     # ancien chemin (legacy) : ancien apprentissage
        _learn(ws, [(col, FIELD_CONCEPT.get(f, f)) for f, col in body.mapping.items()])
    bundle = path.parent / body.upload_id
    future_plan = _plan_from_bundle(ws, space, bundle)
    if bundle.is_dir():
        # M03-L06 : les originaux sont déjà conservés, octet pour octet, dans le stockage brut de l'espace
        # (publiés avec la version) ; la copie de dépôt peut partir.
        shutil.rmtree(bundle, ignore_errors=True)
    svc.invalidate(space)
    q = res["quality"]
    return {"plan": {k: v for k, v in res["plan"].items() if k != "overrides"}, "stats": res["stats"],
            # la table assemblée est réécrite en AAAA-MM-JJ : son « format de date » ne dit rien du fichier
            "notes": cleaning + [n for n in res["notes"] if not (cleaning and n.startswith("Format de date"))]
            + ([memory_note] if memory_note else []),
            "mapping_fingerprint": spec.fingerprint if spec is not None else None,
            "corrupted": q["corrupted"], "inactive": q["inactive"],
            "collapsed": len(q.get("collapsed_periods", [])), "future_plan": future_plan,
            # M03-L07 : ce que l'import a fait (mode, avant/après, empreintes série × mois)
            "outcome": res["outcome"], "mode": res["mode"], "delta": res["delta"], "applied": res["applied"],
            "fingerprints": _public_fingerprints(res.get("fingerprints")),
            "dataset_version_id": res["dataset_version_id"], "model_status": dataset_ops.model_status(ws.path)}


def _public_fingerprints(fp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not fp:
        return None
    return {k: fp[k] for k in ("identical", "changed", "new", "removed")}


@router.post("/spaces/{space}/import", dependencies=[Depends(_require_training_idle)])
def do_import(space: str, body: ImportBody, request: Request):
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    principal = getattr(request.state, "principal", None)
    with _ticket_scope(_admit(request, space, "import")) as slot_fd:
        result = _bounded_import(
            "import",
            {"workspace_slug": ws.slug, "workspace_path": str(ws.path), "body": body.model_dump(),
             "organization_id": getattr(request.state, "organization_id", None),
             "user_id": getattr(principal, "id", None)},
            slot_held=True, slot_fd=slot_fd,
        )
    svc.invalidate(space)
    return result


def _import_sources(path: Path, bundle: Path, assembled: bool):
    """Sources d'un import (M03-L06) : octets exacts reçus (fichier seul, ou originaux d'un dépôt multiple :
    archives et classeurs compris), sources logiques lues (fichiers extraits, feuilles) et métadonnées
    affichées. Une table assemblée par Horizon n'est jamais présentée comme un fichier de l'entreprise."""
    if not assembled:
        name = path.name.split("__", 1)[1]
        return ([{"path": path, "name": name, "kind": "upload", "provenance": "fichier déposé"}], [], None, [])
    raw_sources = []
    for name, stored in _bundle_entries(bundle):
        ext = Path(name).suffix.lower()
        raw_sources.append({"path": stored, "name": name,
                            "kind": "archive" if ext in (".zip",) else ("workbook" if ext in (".xlsx", ".xls")
                                                                       else "upload"),
                            "provenance": "dépôt de plusieurs fichiers"})
    rep = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    logical = [{k: t.get(k) for k in ("name", "role", "rows", "used")} for t in rep.get("tables", [])]
    meta = {"raw": [s["name"] for s in raw_sources], "findings": rep.get("findings", []),
            "tables": [{k: t.get(k) for k in ("name", "role", "role_label", "rows", "used", "period")}
                       for t in rep.get("tables", [])]}
    return raw_sources, logical, meta, rep.get("cleaning", [])


def _assembly_learnable(bundle: Path) -> List[Tuple[str, str, Dict[str, Any], str]]:
    """Correspondances d'un assemblage publié : colonnes utilisées par les fichiers retenus, avec la signature
    de contenu relevée à l'assemblage."""
    from src.ingestion import concepts
    try:
        rep = json.loads((bundle / "report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    for t in rep.get("tables", []):
        if t.get("role") in (None, "other") or t.get("problem"):
            continue
        sigs = t.get("signatures") or {}
        for fld, col in (t.get("used") or {}).items():
            if isinstance(col, str) and col in sigs and fld in concepts.FIELDS:
                out.append((concepts.memory_key(col), fld, sigs[col], col))
    return out


@router.get("/spaces/{space}/mapping-memory", dependencies=[Depends(_require_workspace_read)])
def mapping_memory_list(space: str, request: Request):
    """Correspondances retenues visibles depuis cet espace (les siennes et celles de l'organisation)."""
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    organization_id = getattr(request.state, "organization_id", None)
    if not organization_id:
        raise HTTPException(404, "Espace introuvable.")
    legacy = _memory(ws)
    return {"entries": mapping_memory.entries(organization_id, ws.slug),
            "legacy": {"count": len(legacy), "read_only": True},
            "can_edit_workspace": request.state.workspace_role in ("analyst", "org_admin"),
            "can_edit_organization": request.state.workspace_role == "org_admin"}


class ForgetBody(BaseModel):
    scope: str = Field(..., pattern="^(workspace|organization)$")
    key: Optional[str] = Field(None, max_length=200)
    field: Optional[str] = Field(None, max_length=30)


@router.post("/spaces/{space}/mapping-memory/forget", dependencies=[Depends(_require_workspace_write)])
def mapping_memory_forget(space: str, body: ForgetBody, request: Request):
    """Oublie des correspondances : celles de l'espace (analyste, administrateur), celles de toute
    l'organisation (administrateur de l'organisation seulement)."""
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    organization_id = getattr(request.state, "organization_id", None)
    if not organization_id:
        raise HTTPException(404, "Espace introuvable.")
    if body.scope == "organization" and request.state.workspace_role != "org_admin":
        raise HTTPException(403, "Action non autorisée.")
    try:
        n = mapping_memory.forget(organization_id, ws.slug, body.scope, body.key, body.field)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"forgotten": n}


def _read_for_import(path: Path) -> Tuple[pd.DataFrame, "reader.SourceProfile"]:
    """Lecture de l'import : le profil SERVEUR de l'aperçu, rejoué tel quel (empreinte vérifiée).

    La table assemblée (« __assemblage.csv ») est écrite par Horizon lui-même : elle est relue par le
    lecteur et ses nombres sont au point décimal (écriture pandas), sans question à poser."""
    stored = reader.profile_path(path)
    if path.name.endswith("__assemblage.csv") or not stored.is_file():
        profile, frame = reader.scan_csv(path, name=path.name.split("__", 1)[-1], collect=True,
                                         budget={"rows": 0, "cells": 0})
        if path.name.endswith("__assemblage.csv"):
            profile.ambiguities = []
        return frame, profile
    try:
        profile = reader.SourceProfile.load(stored)
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "Profil de lecture illisible : déposez le fichier à nouveau.") from exc
    return reader.read_with_profile(path, profile, budget={"rows": 0, "cells": 0}), profile


AUTO_ORIGIN = "repris de l'import des ventes"


def _plan_from_bundle(ws, space: str, bundle: Path) -> Optional[Dict[str, Any]]:
    """Promotions / prix datés APRÈS les ventes, présents dans les fichiers importés : enregistrés
    comme plan (ils remplacent ceux d'un import précédent). Jamais bloquant pour l'import."""
    if not (bundle / "sources.json").is_file():
        return None
    try:
        svc.invalidate(space)
        c = svc.get_ctx(space)
        h = svc.history(c)
        end = h["date"].max()
        tables, notes = _bundle_tables(bundle)
        rows, _, _ = plans.from_tables(tables, _memory(ws), notes, data_end=end)
        last = pd.concat([rows[k] for k in ("date", "start", "end") if k in rows], axis=1).max(axis=1)
        rows = rows[last > end]
        if rows.empty:
            return None
        plan, findings, stats = plans.resolve(rows, h, end, svc.plannable(c))
    except Exception:  # noqa: BLE001 — aucun plan exploitable : l'import reste valable
        return None
    for s in plans.load_meta(ws.path)["sources"]:
        if s.get("origin") == AUTO_ORIGIN:
            plans.remove_source(ws.path, s["id"])
    return plans.add_source(ws.path, plan, findings, stats, "Promotions à venir de vos fichiers", origin=AUTO_ORIGIN)


# ---------------------------------------------------------------------------
# Qualité, quarantaine, périodes non fiables
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Réponses JSON volumineuses : converties une fois par résultat mis en cache
# ---------------------------------------------------------------------------
_encoded: "OrderedDict[int, Tuple[Any, bytes]]" = OrderedDict()
_encoded_lock = threading.Lock()


def _json_response(obj: Any) -> Response:
    """Le service renvoie le même objet tant que rien ne change (cache) : sa conversion en JSON
    (plusieurs centaines de ms pour des milliers de lignes) est donc faite une seule fois."""
    with _encoded_lock:
        hit = _encoded.get(id(obj))
    if hit is None or hit[0] is not obj:
        try:                                # types Python natifs (cas courant) : direct
            body = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except TypeError:                   # sinon : conversion générique de FastAPI
            body = json.dumps(jsonable_encoder(obj), ensure_ascii=False, allow_nan=False,
                              separators=(",", ":"))
        body = body.encode("utf-8")
        hit = (obj, body)
        with _encoded_lock:
            _encoded[id(obj)] = hit
            while len(_encoded) > 32:
                _encoded.popitem(last=False)
    return Response(hit[1], media_type="application/json")


@router.get("/spaces/{space}/data-quality", dependencies=[Depends(_require_workspace_read)])
def data_quality_report(space: str):
    """QualityReport du dernier import publié (M03-L04) : comptes, anomalies, décisions, politique."""
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    try:
        doc = json.loads((ws.path / "data_quality.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        doc = None
    if not isinstance(doc, dict) or "schema_version" not in doc:
        raise HTTPException(404, "Aucun rapport de qualité : l'historique a été importé avant M03-L04.")
    return doc


@router.get("/spaces/{space}/assembly", dependencies=[Depends(_require_workspace_read)])
def assembly_report(space: str):
    """Rapport d'assemblage publié (M03-L05) : plan vérifié, sources, conflits et décisions, rattachements,
    bilan de conservation. Les libellés d'affichage sont comptés, pas listés."""
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    try:
        doc = json.loads((ws.path / "assembly.json").read_text(encoding="utf-8"))
        labels = json.loads((ws.path / "labels.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise HTTPException(404, "Aucun rapport d'assemblage : l'historique a été importé avant M03-L05.")
    except (OSError, ValueError) as exc:
        raise HTTPException(500, "Rapport d'assemblage illisible.") from exc
    return {**doc, "labels": {k: len(v) for k, v in (labels or {}).items()}}


@router.get("/spaces/{space}/quarantine.csv", dependencies=[Depends(_require_workspace_export)])
def quarantine_csv(space: str):
    """Lignes mises en quarantaine au dernier import, avec leur motif. Export protégé contre les formules
    (cellules =, +, -, @ préfixées d'une apostrophe) ; réservé au rôle autorisé à exporter."""
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    path = ws.path / "quarantine.csv"
    if not path.is_file():
        raise HTTPException(404, "Aucune quarantaine pour cet espace.")
    return Response(path.read_bytes(), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="quarantaine_{space}.csv"'})


@router.get("/spaces/{space}/quality", dependencies=[Depends(_require_workspace_read)])
def quality(space: str):
    c = ctx_or_404(space)
    return _json_response(svc.cached_page("quality", c, lambda: _quality(c)))


def _quality(c: svc.Ctx) -> Dict[str, Any]:
    if c.ws is not None and (c.ws.path / "quality.json").exists():
        q = svc.load_json(c.ws.path / "quality.json")
        meta = c.ws.meta
    else:
        r = svc.get_run(c)
        q = svc.load_json(r[0] / "data_quality.json") if r else None
        meta = {}
    if q is None:
        raise HTTPException(404, "Audit qualité indisponible.")
    periods = q.get("collapsed_periods", [])
    summary = (pd.DataFrame(periods).groupby(["start", "end"]).size().rename("series").reset_index()
               .sort_values("start").to_dict("records")) if periods else []
    cols = c.cfg.data.series_cols
    rows = [{"key": " / ".join(str(r[k]) for k in cols), "store": str(r[cols[0]]), "product": str(r[cols[-1]]),
             **{k: svc._f(r.get(k)) for k in ("rows", "median", "max", "zero_share", "level_vs_peers",
                                              "growth_ratio", "missing_target")},
             "corrupted": bool(r.get("flag_corrupted")), "inactive": bool(r.get("flag_inactive")),
             "start": r.get("start"), "end": r.get("end")} for r in q["series"]]
    if "non_products" not in q:      # audit d'une version antérieure : calculé à la volée
        from src.data.quality import non_product_codes
        bad = set(non_product_codes(r["product"] for r in rows))
        q["non_products"] = [r["key"] for r in rows if r["product"] in bad]
    return {"period": q.get("period"), "rows": rows, "corrupted": q["corrupted"], "inactive": q["inactive"],
            "non_products": q["non_products"],
            "excluded": [" / ".join(k) for k in c.cfg.data.excluded_keys()],
            "proposed_exclusions": meta.get("proposed_exclusions", q["corrupted"]),
            "collapsed_summary": summary, "collapsed_total": len(periods),
            "collapsed_series": len({tuple(str(p.get(k)) for k in cols) for p in periods}),
            # exemples concrets (les plus longues périodes) pour formuler la question à l'utilisateur
            "collapsed_examples": [{"store": str(p.get(cols[0])), "product": str(p.get(cols[-1])), "start": p["start"],
                                    "end": p["end"]} for p in sorted(
                periods, key=lambda p: pd.Timestamp(p["start"]) - pd.Timestamp(p["end"]))[:3]],
            "unreliable_applied": len(c.cfg.data.unreliable_periods), "editable": c.ws is not None}


class Exclusions(BaseModel):
    keys: List[str]


@router.put("/spaces/{space}/exclusions", dependencies=[Depends(_require_training_idle)])
def put_exclusions(space: str, body: Exclusions):
    c = ctx_or_404(space)
    set_exclusions(workspace_or_403(c), body.keys)
    svc.invalidate(space)
    return {"excluded": body.keys}


class Unreliable(BaseModel):
    apply: bool


@router.put("/spaces/{space}/unreliable", dependencies=[Depends(_require_training_idle)])
def put_unreliable(space: str, body: Unreliable):
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    set_unreliable(ws, ws.meta.get("proposed_unreliable", []) if body.apply else [])
    svc.invalidate(space)
    return {"applied": len(svc.get_ctx(space).cfg.data.unreliable_periods)}


# ---------------------------------------------------------------------------
# Versions de données (M03-L06) : consultation, différences, retour arrière, inventaire de rétention
# ---------------------------------------------------------------------------
_VERSION_STATUS = {"unversioned": 409, "stale_current": 409, "already_active": 409, "version_corrupted": 409,
                   "storage_full": 507, "unknown_version": 404, "pointer_unreadable": 409,
                   "pointer_invalid": 409, "manifest_missing": 404, "historical_unverifiable": 409}


def _version_error(exc: versions.VersionError) -> HTTPException:
    return HTTPException(_VERSION_STATUS.get(exc.code, 409), {"code": exc.code, "message": str(exc)})


def _version_id_or_404(ws, vid: str) -> str:
    if not versions.VERSION_RE.fullmatch(vid or "") or vid not in versions.version_ids(ws.path):
        raise HTTPException(404, {"code": "unknown_version", "message": "Version de données introuvable."})
    return vid


@router.get("/spaces/{space}/versions", dependencies=[Depends(_require_workspace_read)])
def list_dataset_versions(space: str, verify: bool = Query(False)):
    """Versions de l'espace (récentes d'abord) : active, provenance, modèles liés, intégrité (`verify=1` :
    empreintes de tous les fichiers recalculées), restauration possible. Aucun chemin interne."""
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    try:
        doc = versions.list_versions(ws.path, deep=verify)
    except versions.VersionError as exc:
        raise _version_error(exc) from exc
    doc["model_status"] = dataset_ops.model_status(ws.path)
    doc["retention_limit"] = versions.retention_limit()
    doc["events"] = [{k: e.get(k) for k in ("event_id", "type", "dataset_version_id", "previous", "activated_at", "reason")}
                     for e in versions.audit_events(ws.path)[-20:]][::-1]
    return doc


@router.get("/spaces/{space}/versions/retention", dependencies=[Depends(_require_workspace_read)])
def dataset_retention(space: str):
    """Inventaire de rétention, simulation seulement (aucune suppression en L06)."""
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    return versions.retention_report(ws.path)


@router.get("/spaces/{space}/versions/{vid}", dependencies=[Depends(_require_workspace_read)])
def dataset_version(space: str, vid: str):
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    vid = _version_id_or_404(ws, vid)
    try:
        item = versions.describe(ws.path, vid)
        problems = versions.verify_version(ws.path, vid, deep=True)
        info = versions.lineage(ws.path)
        current = info.get("dataset_version_id")
        item.update(current=vid == current, integrity="ok" if not problems else "corrupted",
                    problems=[p["code"] for p in problems][:10],
                    models=[r["run_id"] for r in versions._runs(ws.path) if r["dataset_version_id"] == vid],
                    diff_from_current=(versions.diff(ws.path, current, vid)
                                       if current and current != vid and info["status"] == "versioned" else None))
    except versions.VersionError as exc:
        raise _version_error(exc) from exc
    return item


class ActivateVersion(BaseModel):
    expected_current: Optional[str] = Field(None, max_length=40)
    confirm: bool = False


@router.post("/spaces/{space}/versions/{vid}/activate", dependencies=[Depends(_require_training_idle)])
def activate_dataset_version(space: str, vid: str, body: ActivateVersion, request: Request):
    """Retour arrière vers une version conservée. Exige une confirmation explicite et la version active vue
    par l'utilisateur (refus si elle a changé entre-temps). Le modèle en service n'est jamais changé : son
    écart éventuel avec la version active est renvoyé (`model_status`)."""
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    vid = _version_id_or_404(ws, vid)
    if not body.confirm:
        raise HTTPException(422, {"code": "confirmation_required",
                                  "message": "Confirmez le retour à cette version de données."})
    principal = getattr(request.state, "principal", None)
    actor = str(getattr(principal, "id", "") or "")
    try:
        result = dataset_ops.activate(ws, vid, actor=actor, expected_current=body.expected_current)
    except versions.VersionError as exc:
        raise _version_error(exc) from exc
    svc.invalidate(space)
    return result


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
@router.get("/holidays/countries")
def holiday_countries():
    """Pays dont les jours fériés sont connus (codes ISO ; noms affichés par le navigateur)."""
    from src.features.calendar import supported_countries
    return {"countries": supported_countries(), "detailed": ["FR", "EC"]}


def _persistent_queue():
    return persistent_queue()


@router.post("/spaces/{space}/train", status_code=202, dependencies=[Depends(_require_workspace_train)])
def train(space: str, request: Request):
    c = ctx_or_404(space)
    principal = request.state.principal
    organization_id = request.state.organization_id
    upgraded = False
    try:
        queue = _persistent_queue()
        if queue is None:
            jid = uuid.uuid4().hex
            auth.register_training_context(jid, principal, organization_id, space)

            def prepare():
                nonlocal upgraded
                if c.ws is not None:
                    upgraded = upgrade_config(c.ws)
                    upgraded = user_settings.reconcile(c.ws) or upgraded
            jid = start_job(c.config_path, job_id=jid, security_context_id=jid, prepare=prepare)
        else:
            with workspace_operation_lock(c.config_path, blocking=False):
                current = latest_job_status(c.config_path)
                if current and current.get("state") in ("queued", "claimed", "running", "cancelling"):
                    raise HTTPException(409, "Un entraînement est déjà en cours.")
                existing = queue.latest(c.config_path.parent)
                if existing and existing.get("state") in ("queued", "claimed", "running", "cancelling"):
                    raise HTTPException(409, "Un entraînement est déjà en cours.")
                if c.ws is not None:
                    upgraded = upgrade_config(c.ws)
                    upgraded = user_settings.reconcile(c.ws) or upgraded
                    # M03-L06 : version de données épinglée à la demande (vues vérifiées)
                    pinned = versions.require_consistent(c.ws.path)
                else:
                    pinned = None
                jid = queue.enqueue(c.config_path.parent, c.config_path, dataset_version_id=pinned)
                try:
                    auth.register_training_context(jid, principal, organization_id, space)
                except Exception:
                    queue.cancel(jid, workspace=c.config_path.parent)
                    raise
    except WorkspaceOperationBusy as exc:
        raise HTTPException(409, "Une opération utilise déjà cet espace.") from exc
    except Exception as exc:
        from src.workspace.queue import QueueConflict, QueueFull
        import sqlite3
        if isinstance(exc, auth.WorkspaceNotVisible):
            raise HTTPException(404, "Espace introuvable.") from exc
        if isinstance(exc, auth.PermissionDenied):
            raise HTTPException(403, "Action non autorisée.") from exc
        if isinstance(exc, QueueFull):
            raise HTTPException(429, str(exc)) from exc
        if isinstance(exc, QueueConflict):
            raise HTTPException(409, str(exc)) from exc
        if isinstance(exc, WorkerCapacityFull):
            raise HTTPException(429, str(exc)) from exc
        if isinstance(exc, sqlite3.OperationalError):
            raise HTTPException(503, "La file d'entraînement est temporairement indisponible.") from exc
        if isinstance(exc, HTTPException):
            raise
        if isinstance(exc, (user_settings.SettingsUnreadable, config_migrations.ConfigUnreadable)):
            raise HTTPException(409, {"code": exc.code, "message": str(exc)}) from exc
        if isinstance(exc, RuntimeError):
            raise HTTPException(409, str(exc)) from exc
        raise
    if upgraded:
        svc.invalidate(space)
    return {"job": jid, "id": jid, "state": "queued"}


@router.get("/spaces/{space}/job", dependencies=[Depends(_require_workspace_read)])
def job(space: str):
    c = ctx_or_404(space)
    status = latest_job_status(c.config_path)
    if status and status.get("state") == "done":
        svc.invalidate(space)
    return status or {}


@router.post("/spaces/{space}/job/cancel", dependencies=[Depends(_require_workspace_train)])
def cancel_job(space: str):
    c = ctx_or_404(space, need_data=False)
    queue = _persistent_queue()
    if queue is None:
        raise HTTPException(409, "L'annulation est disponible uniquement avec la file persistante.")
    request = queue.latest(c.config_path.parent)
    if request is None:
        raise HTTPException(404, "Aucune tâche à annuler.")
    if request["state"] not in ("queued", "claimed", "running"):
        raise HTTPException(409, "Cette tâche ne peut plus être annulée.")
    if not queue.cancel(request["id"], workspace=c.config_path.parent):
        latest = queue.latest(c.config_path.parent) or {}
        if latest.get("publication_started"):
            raise HTTPException(409, "La publication du modèle a commencé ; l’annulation est trop tardive.")
        raise HTTPException(409, "La tâche a changé d'état ; actualisez son statut.")
    status = queue.latest(c.config_path.parent)
    svc.invalidate(space)
    return {"id": request["id"], "state": status["state"] if status else "cancelled"}


# ---------------------------------------------------------------------------
# Tableau de bord, prévisions, séries
# ---------------------------------------------------------------------------
H = Query(7, ge=1, le=56)


@router.get("/spaces/{space}/dashboard", dependencies=[Depends(_require_workspace_read)])
def dashboard(space: str, horizon: int = H):
    return _json_response(svc.dashboard(ctx_or_404(space, need_run=True), horizon))


@router.get("/spaces/{space}/forecasts", dependencies=[Depends(_require_workspace_read)])
def forecasts(space: str, horizon: int = H):
    return _json_response(svc.forecast_table(ctx_or_404(space, need_run=True), horizon))


@router.get("/spaces/{space}/forecasts.csv", dependencies=[Depends(_require_workspace_export)])
def forecasts_csv(space: str, horizon: int = H):
    c = ctx_or_404(space, need_run=True)
    data = "\ufeff" + svc.export_csv(c, horizon)
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="previsions_{space}_{horizon}j.csv"'})


@router.get("/spaces/{space}/series", dependencies=[Depends(_require_workspace_read)])
def series(space: str, store: str, product: str, horizon: int = H):
    try:
        return svc.series_detail(ctx_or_404(space, need_run=True), store, product, horizon)
    except KeyError as e:
        raise HTTPException(404, str(e))


class PlanDay(BaseModel):
    date: str
    price: Optional[float] = Field(None, gt=0)
    on_promo: Optional[float] = Field(None, ge=0)


class Simulation(BaseModel):
    store: str
    product: str
    horizon: int = Field(7, ge=1, le=56)
    plan: List[PlanDay]


@router.post("/spaces/{space}/simulate", dependencies=[Depends(_require_workspace_simulate)])
def simulate(space: str, body: Simulation):
    c = ctx_or_404(space, need_run=True)
    plan = [{k: v for k, v in p.model_dump().items() if v is not None} for p in body.plan]
    try:
        return svc.series_detail(c, body.store, body.product, body.horizon, plan=plan or None)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except (DataValidationError, ValueError) as e:
        raise HTTPException(422, str(e))


@router.get("/spaces/{space}/performance", dependencies=[Depends(_require_workspace_read)])
def performance(space: str, run: Optional[str] = None):
    try:
        return _json_response(svc.performance(ctx_or_404(space, need_run=True), run))
    except KeyError as e:
        raise HTTPException(404, str(e))


@router.get("/spaces/{space}/tracking", dependencies=[Depends(_require_workspace_read)])
def tracking(space: str):
    """Suivi des prévisions depuis la mise en service (calcul en arrière-plan : « computing »)."""
    return svc.tracking(ctx_or_404(space, need_run=True))


# ---------------------------------------------------------------------------
# Plan futur (promotions et prix décidés à l'avance) — src/workspace/plan.py
# ---------------------------------------------------------------------------
@router.get("/spaces/{space}/plan", dependencies=[Depends(_require_workspace_read)])
def plan_get(space: str):
    return svc.plan_summary(ctx_or_404(space))


@router.post("/spaces/{space}/plan", dependencies=[Depends(_require_training_idle)])
async def plan_upload(space: str, request: Request):
    """Dépôt d'un plan traité sous le budget mémoire global de l'hôte."""
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    try:
        with _ticket_scope(await _admit_async(request, space, "plan")) as slot_fd:
            form = await request.form(max_files=MAX_PARTS, max_fields=MAX_FORM_FIELDS)
            items = [f for key in ("file", "files") for f in form.getlist(key) if isinstance(f, UploadFile)]
            if not items:
                raise HTTPException(400, "Aucun fichier reçu.")
            total = sum(f.size or 0 for f in items)
            if total > MAX_UPLOAD:
                raise _upload_size_error(total)
            try:
                auth.enforce_storage_quota(request.state.organization_id, total)
            except auth.StorageQuotaExceeded as exc:
                raise HTTPException(413, "Quota de stockage de l'organisation dépassé.") from exc
            tmp = ws.path / "plan" / "_pending" / uuid.uuid4().hex
            tmp.mkdir(parents=True)
            try:
                received = []
                for index, file in enumerate(items):
                    shown = (file.filename or f"fichier_{index + 1}").replace("\\", "/").strip("/")[:200]
                    safe = re.sub(r"[^\w.\-]", "_", shown.split("/")[-1])[:80]
                    dest = tmp / f"{index:04d}_{safe}"
                    with dest.open("wb") as output:
                        while chunk := await file.read(1 << 20):
                            output.write(chunk)
                    received.append((shown, dest))
                prepared = tmp / "resolved-plan.csv"
                payload = {"workspace_slug": ws.slug, "files": [
                    {"name": name, "path": str(path)} for name, path in received
                ], "prepared_path": str(prepared), "name": ", ".join(name for name, _ in received[:3])
                    + (f" (+{len(received) - 3})" if len(received) > 3 else "")}
                result = await run_in_threadpool(
                    _bounded_import, "plan", payload, slot_held=True, slot_fd=slot_fd,
                )
                _authorize_workspace_request(request, space, "write")
                src = plans.add_prepared_source(
                    ws.path, prepared,
                    result["findings"] + [{"level": "info", "text": note} for note in result["notes"]],
                    result["stats"], result["name"], [path for _, path in received],
                )
                src["files"] = result["descriptions"]
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    except ImportSlotBusy as exc:
        raise HTTPException(409, "Un autre import utilise déjà le budget de ressources de l’hôte.") from exc
    svc.invalidate(space)
    return {"source": src, "plan": svc.plan_summary(c)}


@router.delete("/spaces/{space}/plan/{source_id}", dependencies=[Depends(_require_training_idle)])
def plan_remove(space: str, source_id: str):
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    if not plans.remove_source(ws.path, source_id):
        raise HTTPException(404, "Plan introuvable.")
    svc.invalidate(space)
    return svc.plan_summary(c)


@router.delete("/spaces/{space}/plan", dependencies=[Depends(_require_training_idle)])
def plan_clear(space: str):
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    plans.remove_source(ws.path, None)
    svc.invalidate(space)
    return svc.plan_summary(c)


@router.get("/spaces/{space}/plan/modele.csv", dependencies=[Depends(_require_workspace_read)])
def plan_template(space: str):
    c = ctx_or_404(space)
    h = svc.history(c)
    can = svc.plannable(c) or ["on_promo"]
    data = "\ufeff" + plans.template(h, h["date"].max(), can)
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="plan_promotions_modele.csv"'})


# ---------------------------------------------------------------------------
# Votre fichier complété avec nos prévisions — src/workspace/fill.py
# ---------------------------------------------------------------------------
def _fill_dir(ws, fid: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", fid):
        raise HTTPException(404, "Fichier introuvable.")
    d = ws.path / "fills" / fid
    if not (d / "report.json").exists():
        raise HTTPException(404, "Fichier introuvable.")
    return d


@router.post("/spaces/{space}/fill", dependencies=[Depends(_require_training_idle)])
async def fill_upload(space: str, request: Request, horizon: int = Query(7, ge=1, le=fills.MAX_DAYS)):
    """Fill uploaded files in a bounded worker and stage outputs on disk."""
    c = ctx_or_404(space, need_run=True)
    ws = workspace_or_403(c)
    try:
        with _ticket_scope(await _admit_async(request, space, "fill")) as slot_fd:
            form = await request.form(max_files=MAX_PARTS, max_fields=MAX_FORM_FIELDS)
            items = [f for key in ("file", "files") for f in form.getlist(key) if isinstance(f, UploadFile)]
            if not items:
                raise HTTPException(400, "Aucun fichier reçu.")
            total = sum(f.size or 0 for f in items)
            if total > MAX_UPLOAD:
                raise _upload_size_error(total)
            try:
                auth.enforce_storage_quota(request.state.organization_id, total)
            except auth.StorageQuotaExceeded as exc:
                raise HTTPException(413, "Quota de stockage de l'organisation dépassé.") from exc
            fid = uuid.uuid4().hex
            directory = ws.path / "fills" / fid
            (directory / "original").mkdir(parents=True)
            received = []
            try:
                for index, file in enumerate(items):
                    shown = (file.filename or f"fichier_{index + 1}").replace("\\", "/").strip("/")[:200]
                    safe = re.sub(r"[^\w.\-]", "_", shown.split("/")[-1])[:80]
                    destination = directory / "original" / f"{index:04d}_{safe}"
                    with destination.open("wb") as output:
                        while chunk := await file.read(1 << 20):
                            output.write(chunk)
                    received.append((shown, destination))
                result = await run_in_threadpool(
                    _bounded_import,
                    "fill",
                    {"workspace_slug": ws.slug,
                     "files": [{"name": name, "path": str(path)} for name, path in received],
                     "horizon": horizon, "output_dir": str(directory / "result")},
                    slot_held=True, slot_fd=slot_fd,
                )
                _authorize_workspace_request(request, space, "write")
                run = svc.get_run(c)[1]
                report = result["report"]
                report.update(id=fid, created_at=time.strftime("%Y-%m-%dT%H:%M:%S"), run_id=run["run_id"],
                              evaluated_horizon=int(run["spec"]["horizon"]),
                              received=[name for name, _ in received], outputs=result["outputs"])
                (directory / "report.json").write_text(
                    json.dumps(jsonable_encoder(report), ensure_ascii=False, indent=1), encoding="utf-8",
                )
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
    except ImportSlotBusy as exc:
        raise HTTPException(409, "Un autre import utilise déjà le budget de ressources de l’hôte.") from exc
    return _json_response(report)


@router.get("/spaces/{space}/fill/modele.csv", dependencies=[Depends(_require_workspace_read)])
def fill_template(space: str, horizon: int = Query(7, ge=1, le=fills.MAX_DAYS)):
    c = ctx_or_404(space, need_run=True)
    fc = svc.fill_context(c)
    data = fills.template(fc["series"], fc["data_end"], horizon)
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="previsions_a_completer.csv"'})


@router.get("/spaces/{space}/fill/{fid}/download", dependencies=[Depends(_require_workspace_export)])
def fill_download(space: str, fid: str):
    c = ctx_or_404(space)
    d = _fill_dir(workspace_or_403(c), fid)
    files = sorted((d / "result").iterdir())
    if len(files) == 1:
        return FileResponse(files[0], filename=files[0].name)
    import io
    import zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.name)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="fichiers_previsions.zip"'})


# ---------------------------------------------------------------------------
# Interface
# ---------------------------------------------------------------------------
def mount_ui(app) -> None:
    from fastapi.staticfiles import StaticFiles

    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon():
        return FileResponse(WEB_DIR / "favicon.svg")

    @app.exception_handler(KeyError)
    def _keyerror(_, exc: Any):  # pragma: no cover
        return PlainTextResponse(str(exc), status_code=404)
