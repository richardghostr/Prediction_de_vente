"""Orchestration de l'ingestion, sans transport HTTP (M03-L09, ING-23).

Ce module porte ce qui se trouvait dans `src/serve/web.py` :
- lecture et aperçu d'un dépôt ;
- manifeste d'un dépôt de plusieurs fichiers ;
- mémoire des correspondances et propositions du moteur de mapping ;
- assemblage ;
- contrôle et publication d'un import ;
- sources conservées ;
- promotions à venir.

Il ne dépend ni de FastAPI ni de `src.serve`. Le worker borné l'appelle directement (`src/workspace/import_worker.py`).
L'API le traduit en réponses HTTP : `IngestionError` porte le code et le détail, à l'identique des anciennes
réponses.

Responsabilités séparées :
- `src/serve/web.py` : transport, authentification et autorisation, file d'imports, ressources de l'hôte ;
- ici : orchestration d'un import ;
- `src/ingestion/reader.py`, `profiler.py` : lecture et profils ;
- `mapping.py`, `memory.py` : correspondance et mémoire ;
- `quality/` : qualité ;
- `src/workspace/assemble.py`, `assembly/` : assemblage ;
- `delta.py` : comparaison ;
- `src/workspace/ingest.py`, `publish.py`, `versions.py` : normalisation, publication et historique ;
- `imports.py` : machine à états d'un import (L09-C).
"""
from __future__ import annotations

import csv
import datetime
import json
import logging
import os
import re
import shutil
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from src.data.load import DataValidationError
from src.ingestion import delta as delta_engine
from src.ingestion import mapping as ingestion_mapping
from src.ingestion import memory as mapping_memory
from src.ingestion import reader
from src.ingestion.assembly import plan as asm_plan
from src.ingestion.quality.quarantine import safe_cell
from src.ingestion.quality.report import QualityError
from src.security import auth
from src.workspace import assemble as asm
from src.workspace import colmatch
from src.workspace import config_migrations, dataset_ops
from src.workspace import plan as plans
from src.workspace import settings as user_settings
from src.workspace import versions
from src.workspace.ingest import (FIELDS, ImportDecisionRequired, QualityDecisionRequired, ingest,
                                  suggest_mapping)
from src.workspace.settings_guard import ReimportRiskError

log = logging.getLogger("horizon.ingestion")


class IngestionError(Exception):
    """Refus ou échec d'une étape de l'ingestion. `status_code` est celui de la réponse HTTP correspondante
    (400, 404, 409, 413, 422, 507…) ; `detail` est un texte ou un objet `{code, message, …}`. Il ne contient
    jamais de chemin interne ni de donnée brute."""

    def __init__(self, status_code: int, detail: Any = None):
        super().__init__(detail if isinstance(detail, str) else (detail or {}).get("message", ""))
        self.status_code = int(status_code)
        self.detail = detail


def memory_payload(organization_id: Optional[str], ws) -> Dict[str, Any]:
    """Mémoire transmise au worker :
    - l'ancienne mémoire de l'espace, en lecture seule ;
    - les souvenirs de l'organisation et de l'espace (M03-L03).

    Elle est lue par le processus autorisé et reste figée pendant tout le dépôt."""
    hints: List[Dict[str, Any]] = []
    if reader.enabled() and organization_id:
        try:
            hints = mapping_memory.hints_to_payload(mapping_memory.hints(organization_id, ws.slug))
        except (OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
            # La mémoire n'est qu'une aide, jamais bloquante. Son absence est tracée (ING-26), sans donnée.
            log.warning("mémoire des correspondances indisponible (%s) : propositions sans mémoire",
                        type(exc).__name__)
            hints = []
    return {"memory": _memory(ws), "memory_hints": hints}


def check_overrides(overrides: Dict[str, Any]) -> None:
    """Corrections d'un assemblage (rôle d'un fichier, colonnes, réponses aux questions), contrôlées avant tout
    calcul. Les réponses sont propres à un fichier ou à une famille de fichiers (M03-L03, décision 2) :
    - « <fichier>:number:<colonne> » → point|comma ;
    - « <famille>:role:… » → yes|c<n>|""."""
    if not isinstance(overrides, dict):
        raise IngestionError(422, "Corrections d'assemblage illisibles.")
    roles = overrides.get("roles", {}) or {}
    if not isinstance(roles, dict) or any(r not in asm.ROLES for r in roles.values()):
        raise IngestionError(422, "Rôle de fichier inconnu.")
    confirm = overrides.get("confirm") or {}
    if not isinstance(confirm, dict) or len(confirm) > 500 or any(
            not isinstance(k, str) or len(k) > 300 or not isinstance(v, str)
            or not (v in CONFIRM_VALUES or re.fullmatch(r"c\d{1,4}", v)) for k, v in confirm.items()):
        raise IngestionError(422, "Réponse inattendue à une question de l'assemblage.")
    if "numbers" in overrides:
        raise IngestionError(422, "Les séparateurs décimaux se précisent fichier par fichier (questions de "
                                  "l'assemblage).")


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
        raise IngestionError(400, "Identifiant de dépôt invalide.")
    hits = list((ws.path / "upload" / "_pending").glob(f"{upload_id}__*"))
    if not hits:
        raise IngestionError(404, "Fichier déposé introuvable : déposez-le à nouveau.")
    return hits[0]


def _bundle_tables(bundle: Path):
    """Re-read user uploads from disk; never deserialize executable workspace artifacts."""
    received = _bundle_entries(bundle)
    try:
        tables, notes = asm.read_tables(received)
    except ValueError as exc:
        raise IngestionError(422, str(exc)) from exc
    return tables, notes


def _bundle_entries(bundle: Path) -> List[Tuple[str, Path]]:
    """Originaux validés d'un dépôt multiple : (nom affiché, fichier), sans lien ni sortie du dossier."""
    manifest = bundle / "sources.json"
    source_dir = bundle / "originaux"
    if (bundle.is_symlink() or manifest.is_symlink() or source_dir.is_symlink()
            or not manifest.is_file() or not source_dir.is_dir()):
        raise IngestionError(404, "Dépôt introuvable : déposez vos fichiers à nouveau.")
    try:
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise IngestionError(422, "Manifeste de dépôt illisible.") from exc
    if not isinstance(entries, list) or len(entries) > MAX_PARTS:
        raise IngestionError(422, "Manifeste de dépôt invalide.")
    root = source_dir.resolve()
    received = []
    for item in entries:
        if not isinstance(item, dict):
            raise IngestionError(422, "Manifeste de dépôt invalide.")
        name, stored = item.get("name"), item.get("stored")
        if (not isinstance(name, str) or len(name) > 200 or not isinstance(stored, str)
                or Path(stored).name != stored or stored in (".", "..")):
            raise IngestionError(422, "Manifeste de dépôt invalide.")
        source = source_dir / stored
        try:
            if source.is_symlink() or not source.is_file() or source.resolve().parent != root:
                raise IngestionError(422, "Fichier de dépôt invalide.")
        except OSError as exc:
            raise IngestionError(422, "Fichier de dépôt indisponible.") from exc
        received.append((name, source))
    return received


MEMORY_FILE = "mapping_memory.json"


FIELD_CONCEPT = {"on_promo": "promo"}          # champ d'import → information reconnue (colmatch)


MEMORY_LOCK = ".mapping_memory.lock"
MEMORY_LOCK_TIMEOUT = 5.0


def _read_memory(ws) -> Optional[Dict[str, str]]:
    """Ancienne mémoire : {} si absente ; None si présente mais illisible (à CONSERVER telle quelle)."""
    path = ws.path / MEMORY_FILE
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        log.warning("Ancienne mémoire de correspondances illisible (%s) dans l'espace %s : ignorée, conservée.",
                    type(exc).__name__, getattr(ws, "slug", "?"))
        return None
    if not isinstance(doc, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in doc.items()):
        log.warning("Ancienne mémoire de correspondances invalide dans l'espace %s : ignorée, conservée.",
                    getattr(ws, "slug", "?"))
        return None
    return doc


def _memory(ws) -> Dict[str, str]:
    return _read_memory(ws) or {}


def _learn(ws, pairs) -> bool:
    """Ancien apprentissage (`HORIZON_INGESTION_READER=legacy` seulement) : « nom de colonne → information »
    écrit dans `mapping_memory.json`. Le chemin M03-L03 n'écrit plus ce fichier (lecture seule) : la mémoire
    est apprise après publication dans `src/ingestion/memory.py`.

    ING-29 (M03-L09) : lecture-modification-écriture sous un verrou de fichier PAR ESPACE (inter-processus :
    API et worker), écriture atomique (fichier temporaire puis `os.replace`) : une interruption laisse
    l'ancien fichier entier, deux apprentissages simultanés ne s'écrasent pas. Une mémoire illisible n'est
    jamais remplacée (rien n'est perdu) ; un verrou indisponible n'apprend rien. Rend True si écrit.
    L'import est déjà publié quand on arrive ici : un échec n'est que journalisé (la mémoire n'est qu'une aide)."""
    from src.workspace.import_queue import _try_lock
    new = {colmatch.norm(col): concept for col, concept in pairs if col and concept and colmatch.norm(col)}
    if not new:
        return False
    deadline = time.monotonic() + MEMORY_LOCK_TIMEOUT
    while True:
        with _try_lock(ws.path / MEMORY_LOCK) as handle:
            if handle is not None:
                mem = _read_memory(ws)
                if mem is None or all(mem.get(k) == v for k, v in new.items()):
                    return False
                mem.update(new)
                _atomic_text(ws.path / MEMORY_FILE, json.dumps(mem, ensure_ascii=False, indent=1))
                return True
        if time.monotonic() > deadline:
            log.warning("Ancienne mémoire de correspondances occupée dans l'espace %s : non mise à jour.",
                        getattr(ws, "slug", "?"))
            return False
        time.sleep(0.05)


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
        raise IngestionError(422, {"code": "no_sales", "message": str(e), "upload_id": uid,
                                  "assembly": {**e.report, **extra, "labels": CONCEPT_LABELS}})
    except ValueError as e:
        raise IngestionError(422, str(e))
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


MAX_PARTS = _bounded_limit("HORIZON_MAX_UPLOAD_PARTS", 10_000, 100_000)


CONFIRM_VALUES = {"yes", "", "point", "comma", "day_first", "month_first"}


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
            raise IngestionError(422, "Décision de qualité illisible : relisez le diagnostic et recommencez.")
    return dict(body.quality_decisions)


ROLE_ANSWER = re.compile(r"^role:[a-z_]{2,20}:c\d{1,4}$")


def _split_answers(conventions: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """(réponses de lecture L02, confirmations de mapping « role:<champ>:c<n> » → yes)."""
    reading_answers, role_answers = {}, {}
    for k, v in (conventions or {}).items():
        if k.startswith("role:"):
            if not ROLE_ANSWER.fullmatch(k) or v != "yes":
                raise IngestionError(422, "Réponse inattendue à une question sur les colonnes.")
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
        raise IngestionError(422, {"code": e.code, "message": str(e), "questions": e.questions}) from e
    columns = (report.get("plan") or {}).get("output", {}).get("columns") or []
    for field, col in mapping.items():
        if col is not None and (field not in FIELDS or col != field or col not in columns):
            raise IngestionError(422, {"code": "invalid_mapping", "message": "La correspondance des colonnes d'un "
                                      "assemblage est fixée par le serveur : relancez l'import depuis l'assistant."})
    return report


def _import_workspace(ws, space: str, body: ImportBody, *, organization_id: Optional[str] = None,
                      user_id: Optional[str] = None, dry_run: bool = False) -> Dict[str, Any]:
    """Contrôle complet d'un dépôt, puis publication (ou, avec `dry_run`, l'aperçu de ce qui serait publié :
    rien n'est écrit, le dépôt en attente est conservé, aucune correspondance n'est mémorisée)."""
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
                    raise IngestionError(422, "Propositions de colonnes illisibles : déposez le fichier à "
                                             "nouveau.") from exc
            engine = ingestion_mapping.Engine(profile.columns, sample=raw.head(200), memory=hints)
            if not assembled:
                # le serveur reste l'autorité : chaque colonne choisie est contrôlée sur le profil serveur
                validation = ingestion_mapping.validate(engine, body.mapping, role_answers)
                if validation.refused:
                    raise IngestionError(422, {
                        "code": "invalid_mapping",
                        "message": "Correspondance refusée : " + " ".join(
                            p["reason"][0].upper() + p["reason"][1:] + "." for p in validation.refused),
                        "problems": validation.refused})
                pending += validation.pending
            if pending:
                raise IngestionError(422, {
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
        if not dry_run and body.mode in ("correction", "replace") and (not body.confirm or body.plan is None):
            raise IngestionError(422, {"code": "plan_required", "message": "Ce mode remplace des ventes déjà "
                                      "importées : relisez l'aperçu et confirmez-le."})
        # aperçu (M03-L09) : la conséquence d'une correction ou d'un remplacement est CALCULÉE pour être montrée ;
        # sa publication exigera la confirmation explicite et le jeton de cet aperçu
        res = ingest(ws, raw, body.mapping, missing_days=body.missing_days, holidays=body.holidays,
                     mode=body.mode, confirm=body.confirm or dry_run, plan=body.plan,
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
                     if organization_id else None, dry_run=dry_run)
    except ReimportRiskError as e:
        raise IngestionError(409, {"code": "reimport_risk", "message": str(e), "problems": e.problems}) from e
    except ImportDecisionRequired as e:
        # M03-L07 : rien n'est publié ; l'aperçu (avant/après) et le jeton du plan permettent de décider
        raise IngestionError(409, {"code": e.code, "message": str(e), **e.payload}) from e
    except (user_settings.SettingsUnreadable, config_migrations.ConfigUnreadable) as e:
        raise IngestionError(409, {"code": getattr(e, "code", "settings_unreadable"), "message": str(e)}) from e
    except delta_engine.DeltaError as e:
        raise IngestionError(422, {"code": e.code, "message": str(e)}) from e
    except versions.VersionError as e:
        raise IngestionError(507 if e.code == "storage_full" else 409,
                            {"code": e.code, "message": str(e)}) from e
    except auth.StorageQuotaExceeded as e:
        raise IngestionError(413, {"code": "storage_quota", "message": "Quota de stockage de l'organisation "
                                  "dépassé : la nouvelle version n'a pas été publiée."}) from e
    except QualityDecisionRequired as e:
        # rien n'est publié : le rapport (strictement JSON) liste les décisions attendues et leurs options
        raise IngestionError(422, {"code": "quality_decisions_required", "message": str(e),
                                  "report": e.report}) from e
    except QualityError as e:
        raise IngestionError(422, {"code": "invalid_quality_decision", "message": str(e)}) from e
    except (DataValidationError, ValueError) as e:
        raise IngestionError(422, str(e)) from e
    if res.get("outcome") == "preview":
        # M03-L09 : aperçu seulement ; le dépôt reste en attente jusqu'à la publication (ou son abandon)
        return {**res, "mapping_fingerprint": spec.fingerprint if spec is not None else None,
                "model_status": dataset_ops.model_status(ws.path)}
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
        try:
            _learn(ws, [(col, FIELD_CONCEPT.get(f, f)) for f, col in body.mapping.items()])
        except OSError as exc:      # ING-29 : publication faite ; ancienne mémoire intacte, échec signalé
            log.warning("Ancienne mémoire de correspondances non écrite (%s) dans l'espace %s.",
                        type(exc).__name__, ws.slug)
            memory_note = "Import publié, mais la correspondance des colonnes n'a pas pu être mémorisée."
    bundle = path.parent / body.upload_id
    future_plan, future_plan_issue = _plan_from_bundle(ws, space, bundle)
    if bundle.is_dir():
        # M03-L06 : les originaux sont déjà conservés, octet pour octet, dans le stockage brut de l'espace
        # (publiés avec la version) ; la copie de dépôt peut partir.
        shutil.rmtree(bundle, ignore_errors=True)
    q = res["quality"]
    return {"plan": {k: v for k, v in res["plan"].items() if k != "overrides"}, "stats": res["stats"],
            # la table assemblée est réécrite en AAAA-MM-JJ : son « format de date » ne dit rien du fichier
            "notes": cleaning + [n for n in res["notes"] if not (cleaning and n.startswith("Format de date"))]
            + ([memory_note] if memory_note else [])
            + ([future_plan_issue["message"]] if future_plan_issue else []),
            "mapping_fingerprint": spec.fingerprint if spec is not None else None,
            "corrupted": q["corrupted"], "inactive": q["inactive"],
            "collapsed": len(q.get("collapsed_periods", [])), "future_plan": future_plan,
            "future_plan_issue": future_plan_issue,
            # M03-L07 : ce que l'import a fait (mode, avant/après, empreintes série × mois)
            "outcome": res["outcome"], "mode": res["mode"], "delta": res["delta"], "applied": res["applied"],
            "fingerprints": _public_fingerprints(res.get("fingerprints")),
            "dataset_version_id": res["dataset_version_id"], "base_version": res.get("base_version"),
            "model_status": dataset_ops.model_status(ws.path)}


def _public_fingerprints(fp: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not fp:
        return None
    return {k: fp[k] for k in ("identical", "changed", "new", "removed")}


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
        raise IngestionError(422, "Profil de lecture illisible : déposez le fichier à nouveau.") from exc
    return reader.read_with_profile(path, profile, budget={"rows": 0, "cells": 0}), profile


AUTO_ORIGIN = "repris de l'import des ventes"


FUTURE_PLAN_UNREADABLE = ("Des promotions ou des prix à venir ont été trouvés dans vos fichiers, mais ils n'ont pas "
                          "pu être lus : ils n'ont PAS été enregistrés comme plan. Vos ventes, elles, sont bien "
                          "importées. Déposez ce fichier seul dans « Plan des promotions » pour voir le détail.")
FUTURE_PLAN_FAILED = ("Les promotions ou prix à venir de vos fichiers n'ont pas pu être enregistrés à cause d'une "
                      "erreur interne : ils n'ont PAS été pris en compte. Vos ventes, elles, sont bien importées. "
                      "Réessayez en déposant ce fichier dans « Plan des promotions ».")


def _plan_from_bundle(ws, space: str, bundle: Path) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Promotions et prix datés APRÈS les ventes, trouvés dans les fichiers importés : ils sont enregistrés
    comme plan et remplacent ceux d'un import précédent.

    L'import est déjà publié à cette étape : un problème ici est une anomalie à SIGNALER, jamais bloquante.
    ING-26 (M03-L09) : elle n'est plus ignorée en silence. Rend `(plan, diagnostic)`, avec :
    - `diagnostic` = {code, severity, message} affiché à l'utilisateur ;
    - une trace dans le journal d'audit de l'espace (type d'erreur, sans donnée) ;
    - une ligne de journal technique.
    `(None, None)` : rien à planifier (fichier seul, aucune promotion postérieure aux ventes)."""
    if not (bundle / "sources.json").is_file():
        return None, None
    stage = "lecture"
    try:
        cfg = ws.config()
        h = plans.history_frame(cfg)
        end = h["date"].max()
        tables, notes = _bundle_tables(bundle)
        rows, _, _ = plans.from_tables(tables, _memory(ws), notes, data_end=end)
        last = pd.concat([rows[k] for k in ("date", "start", "end") if k in rows], axis=1).max(axis=1)
        rows = rows[last > end]
        if rows.empty:
            return None, None
        stage = "résolution"
        plan, findings, stats = plans.resolve(rows, h, end, plans.plannable_columns(cfg, h))
        stage = "enregistrement"
        for s in plans.load_meta(ws.path)["sources"]:
            if s.get("origin") == AUTO_ORIGIN:
                plans.remove_source(ws.path, s["id"])
        added = plans.add_source(ws.path, plan, findings, stats, "Promotions à venir de vos fichiers",
                                 origin=AUTO_ORIGIN)
        return added, None
    except (ValueError, KeyError, IngestionError) as exc:      # contenu illisible : anomalie signalée
        diagnostic = {"code": "future_plan_unreadable", "severity": "warning", "message": FUTURE_PLAN_UNREADABLE}
        reason = type(exc).__name__
    except Exception as exc:  # noqa: BLE001 — import publié : signalé et tracé, jamais silencieux (ING-26)
        diagnostic = {"code": "future_plan_failed", "severity": "warning", "message": FUTURE_PLAN_FAILED}
        reason = type(exc).__name__
    log.warning("plan des promotions à venir non enregistré (%s, étape %s, espace %s)", reason, stage, ws.slug)
    try:
        versions.append_audit(ws.path, {"type": "future_plan_ignored", "event_id": uuid.uuid4().hex,
                                         "at": versions._now(), "code": diagnostic["code"], "stage": stage,
                                         "error": reason})
    except OSError:
        pass                     # le diagnostic reste dans la réponse et le journal technique
    return None, diagnostic
