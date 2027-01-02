"""Routes de l'application web (`/api/...`) et service de l'interface (`/`).

Toutes les routes prennent l'identifiant d'espace (`demo` ou le slug d'une
entreprise). Les erreurs de données renvoient 422 avec un message lisible ;
une ressource absente renvoie 404 ; jamais de résultat de repli silencieux.
"""
from __future__ import annotations

import contextlib
import functools
import json
import logging
import re
import shutil
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import src.workspace.resources  # noqa: F401 — plafonds de fils numériques posés avant pandas

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.encoders import jsonable_encoder
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from src.data.load import DataValidationError
from src.ingestion import reader
from src.ingestion import memory as mapping_memory
from src.ingestion import imports as import_sessions
from src.ingestion import service as ingestion
from src.ingestion.service import (CONFIRM_VALUES, FIELD_CONCEPT, MAX_PARTS, MEMORY_FILE,  # noqa: F401 (compat.)
                                   CorrectionScope, IdentityLinks, ImportBody, IngestionError)
from src.models.published import PublishedRunUnreadable, missing_text
from src.serve import service as svc
from src.workspace import fill as fills
from src.workspace import plan as plans
from src.workspace.ingest import FIELDS, set_exclusions, set_unreliable, upgrade_config  # noqa: F401 (compat.)
from src.workspace import import_queue
from src.workspace.import_limits import (
    ImportSlotBusy, ImportWorkerFailure, ImportWorkerTimeout, ImportWorkerUnavailable, run_import_worker,
)
from src.workspace.jobs import (WorkerCapacityFull, WorkspaceOperationBusy, latest_job_status,
                                persistent_queue, start_job, workspace_operation_lock)
from src.workspace.store import create_workspace, delete_workspace, discard_new_workspace
from src.workspace import config_migrations, dataset_ops
from src.workspace import settings as user_settings
from src.workspace import training_consent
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
        raise HTTPException(409, missing_text(c.cfg.runs_dir))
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


def _discard(ws) -> None:
    """Création refusée : dossier retiré, sauf s'il a été rattaché entre-temps. Base indisponible : il reste, sans
    accès pour personne, et `src.security.orphans` le signale."""
    try:
        auth.if_unbound(ws.slug, lambda: discard_new_workspace(ws))
    except sqlite3.Error:
        logging.getLogger("horizon.spaces").warning("création refusée : dossier conservé (base indisponible)")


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
    ws = create_workspace(name, reserved=auth.workspace_slug_known)
    try:
        auth.create_workspace_binding(ws.slug, organization_id, principal.id,
                                      request_id=getattr(request.state, "request_id", None))
    except auth.AuditUnavailable as exc:
        _discard(ws)
        raise HTTPException(503, "Journal d'audit indisponible : l'espace n'a pas été associé à l'organisation. "
                                 "Réessayez plus tard.") from exc
    except auth.SecurityError as exc:
        _discard(ws)
        raise HTTPException(409, "Impossible d'associer l'espace à l'organisation.") from exc
    except BaseException:
        _discard(ws)
        raise
    request.state.workspace_slug = ws.slug
    return {"id": ws.slug, "name": ws.name, "organization_id": organization_id}


class DeleteSpace(BaseModel):
    confirm: str = Field(..., min_length=1, max_length=200)


@router.delete("/spaces/{space}", dependencies=[Depends(_require_workspace_delete), Depends(_require_training_idle)])
def delete_space(space: str, body: DeleteSpace, request: Request):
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
    from src.inventory import compute_job
    computing = compute_job.lock_for(space)
    if not computing.acquire(blocking=False):             # il écrirait dans un dossier disparu
        raise HTTPException(409, "Un calcul de recommandations est en cours pour cette entreprise : attendez sa fin "
                                 "avant de supprimer l'espace.")
    svc.invalidate(space)
    try:
        out = delete_workspace(space, release=lambda: auth.release_workspace_binding(
            space, request.state.organization_id, request.state.principal.id,
            request_id=getattr(request.state, "request_id", None)))
    except (FileNotFoundError, auth.WorkspaceNotVisible):
        raise HTTPException(404, "Espace introuvable.")
    except auth.PermissionDenied as exc:
        raise HTTPException(403, "Action non autorisée.") from exc
    except (auth.AuditUnavailable, sqlite3.Error) as exc:
        raise HTTPException(503, "Journal d'audit indisponible : rien n'a été supprimé. Réessayez plus tard.") from exc
    except OSError as e:                                  # renommage refusé : rien n'a été effacé
        raise HTTPException(409, f"Suppression impossible, rien n'a été effacé : un fichier de l'espace est "
                                 f"ouvert dans un autre programme ({e.strerror or e}). Fermez-le et réessayez.")
    finally:
        computing.release()
        svc.invalidate(space)
    return out


@router.get("/spaces/{space}", dependencies=[Depends(_require_workspace_read)])
def space_summary(space: str):
    return svc.summary(ctx_or_404(space, need_data=False))


@router.get("/spaces/{space}/stores", dependencies=[Depends(_require_workspace_read)])
def space_stores(space: str, q: str = Query("", max_length=120), limit: int = Query(50, ge=1, le=200)):
    """M06-L03 : recherche de magasins au-delà des 2 000 codes du résumé (lecture seule)."""
    c = ctx_or_404(space, need_data=False)
    if c.cfg is None:
        return {"query": q, "n_stores": 0, "n_matches": 0, "stores": [], "partial": False, "exact": False}
    return svc.store_search(c, q, limit)


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Mémoire des colonnes : les corrections d'une entreprise servent à ses dépôts suivants
# ---------------------------------------------------------------------------


def _memory_payload(request: Request, ws) -> Dict[str, Any]:
    """Mémoire transmise au worker, lue pour l'organisation de la requête autorisée (service d'ingestion)."""
    return ingestion.memory_payload(getattr(request.state, "organization_id", None), ws)


# ---------------------------------------------------------------------------
# Façades de compatibilité (M03-L09, ING-23) : l'orchestration vit dans `src/ingestion/service.py` ; ces noms
# restent pour les appelants existants, avec les MÊMES réponses HTTP qu'avant (IngestionError → HTTPException).
# ---------------------------------------------------------------------------
@contextlib.contextmanager
def _http_errors():
    try:
        yield
    except IngestionError as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc


def _http(fn):
    @functools.wraps(fn)
    def call(*args, **kwargs):
        with _http_errors():
            return fn(*args, **kwargs)
    return call


_read_csv = _http(ingestion._read_csv)
_preview_csv = _http(ingestion._preview_csv)
_count_csv_data_rows = _http(ingestion._count_csv_data_rows)
_pending = _http(ingestion._pending)
_bundle_tables = _http(ingestion._bundle_tables)
_bundle_entries = _http(ingestion._bundle_entries)
_memory = ingestion._memory
_learn = ingestion._learn
_worker_memory = ingestion._worker_memory
_mapping_path = ingestion._mapping_path
_proposal_view = ingestion._proposal_view
_propose_for_upload = _http(ingestion._propose_for_upload)
_suggest = ingestion._suggest
_upload_response = ingestion._upload_response
_atomic_text = ingestion._atomic_text
_run_assembly = _http(ingestion._run_assembly)
_bounded_limit = ingestion._bounded_limit
_assembly_checked = _http(ingestion._assembly_checked)
_import_sources = _http(ingestion._import_sources)
_read_for_import = _http(ingestion._read_for_import)
_public_fingerprints = ingestion._public_fingerprints


def _import_workspace(ws, space: str, body: ImportBody, **kwargs) -> Dict[str, Any]:
    """Import dans le processus appelant (tests, outils) : même réponse qu'avant ; le cache des pages est
    invalidé ici, côté API (le worker n'y a pas accès)."""
    with _http_errors():
        try:
            return ingestion._import_workspace(ws, space, body, **kwargs)
        finally:
            svc.invalidate(space)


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


async def _admit_async(request: Request, space: str, operation: str, *, receive_form: bool = True,
                       on_ticket=None) -> "import_queue.Ticket":
    """Place dans la file AVANT la réception (refus immédiat si la file est pleine), réception du dépôt
    pendant l'attente (hors créneau : un envoi lent ne bloque plus les autres imports), puis attente du tour
    hors de la boucle d'événements."""
    reserved = _check_declared_length(request) if receive_form else 0
    ticket = await run_in_threadpool(_enqueue, request, space, operation, reserved)
    if on_ticket is not None:
        await run_in_threadpool(on_ticket, ticket)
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


async def _receive_upload(space: str, request: Request, ws, slot_fd: int, uid: Optional[str] = None):
    """Receive and stage one deposit while the host import slot is held (`uid` : identifiant imposé par le
    parcours guidé, M03-L09 ; sinon nouveau)."""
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
    uid = uid or uuid.uuid4().hex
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


def _deprecated(response: Response, space: str, route: str) -> None:
    """M03-L10 (D76) : anciennes routes d'import conservées comme façades de compatibilité (mêmes services,
    protections, transactions et droits que le parcours guidé). Signalées comme dépréciées ; l'usage est
    journalisé (nom de la route seulement) pour permettre de décider de leur retrait sur des données réelles."""
    response.headers["Deprecation"] = "true"
    response.headers["Link"] = f'</api/spaces/{space}/imports>; rel="successor-version"'
    logging.getLogger("horizon.deprecated").info("deprecated import route used: %s", route)


@router.post("/spaces/{space}/upload", dependencies=[Depends(_require_workspace_write)])
async def upload(space: str, request: Request, response: Response):
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    _deprecated(response, space, "upload")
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


@router.post("/spaces/{space}/assemble", dependencies=[Depends(_require_workspace_write)])
def reassemble(space: str, body: AssembleBody, request: Request, response: Response):
    """Refait l'assemblage avec les corrections de l'utilisateur (rôle d'un fichier, colonnes, question)."""
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    _deprecated(response, space, "assemble")
    if not re.fullmatch(r"[0-9a-f]{32}", body.upload_id):
        raise HTTPException(400, "Identifiant de dépôt invalide.")
    d = ws.path / "upload" / "_pending"
    if not (d / body.upload_id / "sources.json").is_file():
        raise HTTPException(404, "Dépôt introuvable : déposez vos fichiers à nouveau.")
    with _http_errors():
        ingestion.check_overrides(body.overrides)
    # aucune correspondance n'est apprise ici : la mémoire n'apprend qu'après publication (M03-L03)
    with _ticket_scope(_admit(request, space, "reassemble")) as slot_fd:
        return _bounded_import(
            "reassemble",
            {"pending_dir": str(d), "upload_id": body.upload_id,
             "overrides": body.overrides, **_memory_payload(request, ws),
             "workspace_slug": ws.slug, "organization_id": getattr(request.state, "organization_id", None)},
            slot_held=True, slot_fd=slot_fd,
        )


@router.post("/spaces/{space}/import", dependencies=[Depends(_require_training_idle)])
def do_import(space: str, body: ImportBody, request: Request, response: Response):
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    _deprecated(response, space, "import")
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


# ---------------------------------------------------------------------------
# Parcours d'import guidé (M03-L09) : /api/spaces/{space}/imports…
#
# Chaque étape est une transition de la machine à états (`src/ingestion/imports.py`), contrôlée côté serveur :
# - droit sur l'espace (dépendances FastAPI, revérifié au démarrage effectif d'une étape mise en file) ;
# - organisation ;
# - état de départ ;
# - révision vue par l'utilisateur (double soumission).
# Les anciennes routes `upload`, `assemble` et `import` restent des façades compatibles (décision finale en L10).
# ---------------------------------------------------------------------------
DECISION_CODES = {"import_mode_required", "import_confirmation_required", "policy_changed", "append_conflict",
                  "deposit_outside_scope", "series_unrelated"}


def _session_error(exc: Exception) -> HTTPException:
    return HTTPException(exc.status_code, exc.detail)


def _actor(request: Request) -> str:
    return str(getattr(getattr(request.state, "principal", None), "id", "") or "")


def _organization(request: Request) -> str:
    organization_id = getattr(request.state, "organization_id", None)
    if not organization_id:                      # espace de démonstration : aucune organisation, aucun import
        raise HTTPException(404, "Espace introuvable.")
    return organization_id


def _allowed(request: Request, space: str, action: str) -> bool:
    try:
        _authorize_workspace_request(request, space, action)
        return True
    except HTTPException:
        return False


def _public_import(doc: Dict[str, Any], request: Request, space: str) -> Dict[str, Any]:
    return import_sessions.public(doc, can_write=_allowed(request, space, "write"))


def _error_view(exc: HTTPException) -> Dict[str, Any]:
    detail = exc.detail
    if isinstance(detail, dict):
        return {"status": exc.status_code, "code": detail.get("code"), "message": detail.get("message", "")}
    return {"status": exc.status_code, "code": None, "message": str(detail)}


class ImportStep(BaseModel):
    revision: Optional[int] = Field(None, ge=0)


class AssemblyStep(ImportStep):
    overrides: Dict[str, Any] = Field(default_factory=dict)


class MappingStep(ImportStep):
    mapping: Dict[str, Optional[str]] = Field(..., max_length=20)
    conventions: Dict[str, str] = Field(default_factory=dict, max_length=200)


class CheckStep(ImportStep):
    missing_days: Optional[str] = Field(None, pattern="^(zero|unknown)$")
    holidays: Optional[str] = Field(None, pattern="^([A-Z]{2}|none)$")
    mode: str = Field("auto", pattern="^(auto|append|correction|replace)$")
    correction: Optional[CorrectionScope] = None
    identity_links: Optional[IdentityLinks] = None
    keep_absent_settings: bool = False
    quality_decisions: Dict[str, str] = Field(default_factory=dict, max_length=500)


class PublishStep(ImportStep):
    plan: str = Field(..., pattern="^[0-9a-f]{40}$")
    confirm: bool = False


class RollbackStep(ImportStep):
    confirm: bool = False


class ConsentBody(BaseModel):
    # None uniquement avec `initialize_historical` : espace antérieur sans version de données (M03-L10)
    dataset_version_id: Optional[str] = Field(None, min_length=1, max_length=80)
    confirm: bool = False
    initialize_historical: bool = False


def _claim(ws, iid: str, action: str, request: Request, revision: Optional[int]) -> Dict[str, Any]:
    try:
        return import_sessions.claim(ws.path, iid, action, organization_id=_organization(request),
                                     expected_revision=revision, actor=_actor(request))
    except import_sessions.ImportStateError as exc:
        raise _session_error(exc) from exc


def _finish(ws, iid: str, request: Request, action: str, to=None, code=None, update=None) -> Dict[str, Any]:
    return import_sessions.finish(ws.path, iid, organization_id=_organization(request), actor=_actor(request),
                                  action=action, to=to, code=code, update=update)


def _run_step(request: Request, space: str, ws, iid: str, operation: str, payload: Dict[str, Any]) -> Any:
    """Étape longue : ticket de file (visible par l'utilisateur, annulable tant qu'il attend), droits revérifiés au
    démarrage effectif, exécution dans le worker borné."""
    ticket = _enqueue(request, space, operation)
    import_sessions.attach_ticket(ws.path, iid, ticket.id)
    with _ticket_scope(_wait_turn(request, space, ticket)) as slot_fd:
        return _bounded_import(operation, payload, slot_held=True, slot_fd=slot_fd)


def _guarded(ws, iid: str, request: Request, action: str, run, on_error):
    """Exécute `run()` ; une HTTPException passe par `on_error` (transition ou simple levée de la réservation),
    toute autre interruption libère la session sans changer son état (reprise possible)."""
    try:
        return run()
    except HTTPException as exc:
        on_error(exc)
        raise
    except BaseException:
        import_sessions.release(ws.path, iid)
        raise


def _keep_error(exc: HTTPException):
    def update(doc):
        doc["error"] = _error_view(exc)
    return update


def _imports_ws(space: str):
    return workspace_or_403(ctx_or_404(space, need_data=False))


def _deposit_state(view: Dict[str, Any]) -> str:
    """Après lecture : `mapping_pending` si une information obligatoire manque ou si une question bloquante de
    l'assemblage attend sa réponse ; sinon `profiled` (colonnes à vérifier et confirmer par l'utilisateur)."""
    asm_report = view.get("assembly")
    if asm_report:
        if any(q.get("blocking") and q.get("value") in (None, "refuse") for q in asm_report.get("questions") or []):
            return "mapping_pending"
        return "profiled"
    required = [f["key"] for f in view.get("fields", []) if f.get("required")]
    return "mapping_pending" if any(not (view.get("mapping") or {}).get(k) for k in required) else "profiled"


@router.post("/spaces/{space}/imports", status_code=201, dependencies=[Depends(_require_workspace_write)])
async def import_deposit(space: str, request: Request):
    """Étape 1 : dépôt (un fichier, plusieurs, un dossier, un ZIP, un classeur) et aperçu. Crée l'import."""
    ws = _imports_ws(space)
    organization_id, actor = _organization(request), _actor(request)
    iid = uuid.uuid4().hex
    try:
        await run_in_threadpool(lambda: import_sessions.create(ws.path, iid, organization_id=organization_id,
                                                               workspace=space, actor=actor, kind="deposit",
                                                               filename="", busy="deposit"))
    except import_sessions.ImportStateError as exc:
        raise _session_error(exc) from exc

    def attach(ticket):
        import_sessions.attach_ticket(ws.path, iid, ticket.id)

    def failed(to, code, update=None):
        return import_sessions.finish(ws.path, iid, organization_id=organization_id, actor=actor, action="deposit",
                                      to=to, code=code, update=update)
    try:
        with _ticket_scope(await _admit_async(request, space, "upload", on_ticket=attach)) as slot_fd:
            view = await _receive_upload(space, request, ws, slot_fd, uid=iid)
    except HTTPException as exc:
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        if detail.get("code") == "no_sales" and (detail.get("assembly") or {}).get("tables"):
            # fichiers gardés : l'utilisateur désigne son fichier de ventes (étape « assemblage »)
            view = {"upload_id": iid, "assembly": detail["assembly"], "no_sales": True}
            import_sessions.save_view(ws.path, iid, "upload", view)
            doc = await run_in_threadpool(failed, ["mapping_pending"], "no_sales", _keep_error(exc))
            raise HTTPException(422, {**detail, "import": _public_import(doc, request, space)}) from exc
        rejected = exc.status_code in (400, 413, 422)
        await run_in_threadpool(failed, ["rejected" if rejected else "abandoned"],
                                detail.get("code") or f"http_{exc.status_code}", _keep_error(exc))
        raise
    except (ImportSlotBusy, ImportWorkerUnavailable) as exc:
        await run_in_threadpool(failed, ["abandoned"], "host_unavailable")
        raise HTTPException(409 if isinstance(exc, ImportSlotBusy) else 503,
                            "Un autre import utilise déjà le budget de ressources de l’hôte."
                            if isinstance(exc, ImportSlotBusy)
                            else "Les limites système requises pour l’import ne sont pas disponibles.") from exc
    except BaseException:
        await run_in_threadpool(failed, ["abandoned"], "interrupted")
        raise
    import_sessions.save_view(ws.path, iid, "upload", view)

    def done(doc):
        doc["kind"] = "bundle" if view.get("assembly") else "file"
        doc["filename"], doc["rows"], doc["error"] = view.get("filename") or "", view.get("rows"), None
    doc = await run_in_threadpool(lambda: import_sessions.finish(
        ws.path, iid, organization_id=organization_id, actor=actor, action="deposit",
        to=[_deposit_state(view)], update=done))
    return {"import": _public_import(doc, request, space), "upload": view}


@router.get("/spaces/{space}/imports", dependencies=[Depends(_require_workspace_read)])
def import_history(space: str, request: Request):
    """Historique des imports de l'espace (états, résultats, sans donnée brute) et import en cours éventuel."""
    ws = _imports_ws(space)
    docs = import_sessions.list_imports(ws.path, organization_id=_organization(request))
    items = [_public_import(d, request, space) for d in docs]
    return {"imports": items, "open": next((i for i in items if i["state"] in import_sessions.OPEN), None)}


@router.get("/spaces/{space}/imports/{iid}", dependencies=[Depends(_require_workspace_read)])
def import_detail(space: str, iid: str, request: Request):
    """État d'un import et vues de reprise (aperçu du dépôt, résultat des contrôles) : une page rechargée reprend
    exactement là où l'utilisateur en était."""
    ws = _imports_ws(space)
    try:
        doc = import_sessions.load(ws.path, iid, organization_id=_organization(request))
        upload_view = import_sessions.read_view(ws.path, iid, "upload")
        check_view = import_sessions.read_view(ws.path, iid, "check")
    except import_sessions.ImportStateError as exc:
        raise _session_error(exc) from exc
    return {"import": _public_import(doc, request, space), "upload": upload_view, "check": check_view}


@router.post("/spaces/{space}/imports/{iid}/assembly", dependencies=[Depends(_require_workspace_write)])
def import_assembly(space: str, iid: str, body: AssemblyStep, request: Request):
    """Étapes 2-4 d'un dépôt de plusieurs fichiers : rôle d'un fichier, colonnes, réponses aux questions."""
    ws = _imports_ws(space)
    with _http_errors():
        ingestion.check_overrides(body.overrides)
    doc = _claim(ws, iid, "assembly", request, body.revision)
    if doc["kind"] not in ("bundle", "deposit") or import_sessions.read_view(ws.path, iid, "upload") is None \
            or not (ws.path / "upload" / "_pending" / iid / "sources.json").is_file():
        import_sessions.release(ws.path, iid)
        raise HTTPException(409, {"code": "not_an_assembly", "message": "Cet import ne contient pas plusieurs "
                                  "fichiers à assembler."})
    d = ws.path / "upload" / "_pending"

    def on_error(exc: HTTPException):
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        if detail.get("code") == "no_sales":
            import_sessions.save_view(ws.path, iid, "upload", {"upload_id": iid, "assembly": detail.get("assembly"),
                                                               "no_sales": True})
            _finish(ws, iid, request, "assembly", ["mapping_pending"], "no_sales", _keep_error(exc))
        else:
            _finish(ws, iid, request, "assembly", None, None, _keep_error(exc))
    view = _guarded(ws, iid, request, "assembly", lambda: _run_step(
        request, space, ws, iid, "reassemble",
        {"pending_dir": str(d), "upload_id": iid, "overrides": body.overrides, **_memory_payload(request, ws),
         "workspace_slug": ws.slug, "organization_id": _organization(request)}), on_error)
    import_sessions.save_view(ws.path, iid, "upload", view)
    import_sessions.save_view(ws.path, iid, "check", None)

    def reset(doc):
        doc.update(kind="bundle", filename=view.get("filename") or "", rows=view.get("rows"), mapping=None,
                   plan=None, error=None)
    doc = _finish(ws, iid, request, "assembly", [_deposit_state(view)], update=reset)
    return {"import": _public_import(doc, request, space), "upload": view}


@router.post("/spaces/{space}/imports/{iid}/mapping", dependencies=[Depends(_require_workspace_write)])
def import_mapping(space: str, iid: str, body: MappingStep, request: Request):
    """Étapes 2-4 : correspondance des colonnes choisie (ou confirmée) et réponses aux questions de lecture.
    Contrôles immédiats ici ; le moteur de mapping la revalide entièrement sur le profil serveur à l'étape
    suivante (`check`), qui ramène à `mapping_pending` si une précision manque."""
    ws = _imports_ws(space)
    doc = _claim(ws, iid, "mapping", request, body.revision)
    view = import_sessions.read_view(ws.path, iid, "upload") or {}
    problems = []
    unknown = [k for k in body.mapping if k not in FIELDS]
    columns = set(view.get("columns") or [])
    chosen = {k: v for k, v in body.mapping.items() if v}
    if unknown:
        problems.append("Information inconnue : " + ", ".join(sorted(unknown)[:5]) + ".")
    missing = [lbl for k, (lbl, req, _) in FIELDS.items() if req and not chosen.get(k)]
    if missing:
        problems.append("Il manque : " + ", ".join(m.lower() for m in missing) + ".")
    if any(not isinstance(v, str) or len(v) > 200 or v not in columns for v in chosen.values()):
        problems.append("Une colonne choisie n'existe pas dans ce dépôt.")
    if len(set(chosen.values())) != len(chosen):
        problems.append("Une même colonne est choisie pour deux informations différentes.")
    if view.get("assembly") and any(v != k for k, v in chosen.items()):
        problems.append("La correspondance des colonnes d'un assemblage est fixée par le serveur.")
    if any(len(k) > 300 or len(v) > 40 for k, v in body.conventions.items()):
        problems.append("Réponse inattendue à une question sur la lecture.")
    try:
        with _http_errors():
            ingestion._split_answers(body.conventions)
    except HTTPException as exc:
        problems.append(str(exc.detail))
    if problems:
        exc = HTTPException(422, {"code": "invalid_mapping", "message": " ".join(problems)})
        _finish(ws, iid, request, "mapping", ["mapping_pending"], "invalid_mapping", _keep_error(exc))
        raise exc
    import_sessions.save_view(ws.path, iid, "check", None)

    def keep(doc):
        doc.update(mapping={k: body.mapping.get(k) for k in FIELDS}, conventions=dict(body.conventions), plan=None,
                   error=None)
    doc = _finish(ws, iid, request, "mapping", ["mapped"], update=keep)
    return {"import": _public_import(doc, request, space)}


def _import_body(doc: Dict[str, Any], options: Dict[str, Any], **extra) -> ImportBody:
    return ImportBody(upload_id=doc["id"], mapping=doc["mapping"] or {}, conventions=doc.get("conventions") or {},
                      **{k: v for k, v in options.items() if v is not None}, **extra)


def _decision_view(exc: HTTPException) -> Optional[Dict[str, Any]]:
    """Refus qui demandent une DÉCISION de l'utilisateur (étapes 5 à 7) : rien n'est publié, l'import attend."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    code = detail.get("code")
    if exc.status_code == 422 and code == "quality_decisions_required":
        return {"kind": "quality", "code": code, "message": detail.get("message"), "report": detail.get("report")}
    if exc.status_code == 409 and code in DECISION_CODES:
        return {"kind": "mode", **detail}
    if exc.status_code == 409 and code == "reimport_risk":
        return {"kind": "settings", **detail}
    return None


def _after_failure(ws, iid: str, request: Request, action: str, exc: HTTPException) -> None:
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    code = detail.get("code")
    decision = _decision_view(exc)
    if decision is not None:
        import_sessions.save_view(ws.path, iid, "check", {"status": "decisions_required", "decision": decision})
        _finish(ws, iid, request, action, ["proposals_ready", "decisions_pending"] if action == "check"
                else ["decisions_pending"], code, lambda d: d.update(plan=None, error=None))
    elif exc.status_code == 422 and code in ("confirmation_required", "invalid_mapping"):
        _finish(ws, iid, request, action, ["mapping_pending"], code, _keep_error(exc))
    elif code == "plan_stale":
        _finish(ws, iid, request, action, ["mapped"], code, lambda d: d.update(plan=None, error=_error_view(exc)))
    elif exc.status_code == 422 and not isinstance(exc.detail, dict):
        # données refusées telles quelles (historique trop court, dates illisibles…) : message explicite
        _finish(ws, iid, request, action, ["rejected"], "data_rejected", _keep_error(exc))
    else:
        _finish(ws, iid, request, action, None, None, _keep_error(exc))     # erreur temporaire : réessayable


def _check_view(res: Dict[str, Any]) -> Dict[str, Any]:
    # `plan` : jeton de l'aperçu, à présenter tel quel à la publication (refusé si l'espace a changé depuis)
    keys = ("would", "mode", "mode_requested", "applied", "rows", "period", "delta", "proposed_scope", "notes",
            "stats", "model_status", "active_version", "seen", "data_quality", "quarantine", "plan")
    return {"status": "ready", **{k: res.get(k) for k in keys}}


@router.post("/spaces/{space}/imports/{iid}/check", dependencies=[Depends(_require_training_idle)])
def import_check(space: str, iid: str, body: CheckStep, request: Request):
    """Étapes 5 à 7 : contrôles complets SANS publication. Rendus :
    - qualité : erreurs, avertissements, lignes acceptées et mises en quarantaine ;
    - comparaison avec la version active (delta) ;
    - mode retenu et conséquences ;
    - jeton `plan` à présenter à la publication.
    Une décision encore nécessaire laisse l'import en `decisions_pending`, avec ses options."""
    ws = _imports_ws(space)
    doc = _claim(ws, iid, "check", request, body.revision)
    options = body.model_dump(exclude={"revision"})
    if options.get("correction") is not None:
        options["correction"] = body.correction.model_dump()
    if options.get("identity_links") is not None:
        options["identity_links"] = body.identity_links.model_dump()
    try:
        with _http_errors():
            import_body = _import_body(doc, options)
            ingestion._quality_decisions(import_body)
    except BaseException:
        import_sessions.release(ws.path, iid)
        raise
    principal = getattr(request.state, "principal", None)
    try:
        res = _guarded(ws, iid, request, "check", lambda: _run_step(
            request, space, ws, iid, "check",
            {"workspace_slug": ws.slug, "workspace_path": str(ws.path), "body": import_body.model_dump(),
             "organization_id": _organization(request), "user_id": getattr(principal, "id", None)}),
            lambda exc: _after_failure(ws, iid, request, "check", exc))
    except HTTPException as exc:
        if _decision_view(exc) is None:
            raise
        # Une décision à prendre n'est pas une erreur : l'import attend la réponse (`decisions_pending`).
        doc = import_sessions.load(ws.path, iid, organization_id=_organization(request))
        return {"import": _public_import(doc, request, space),
                "check": import_sessions.read_view(ws.path, iid, "check")}
    view = _check_view(res)
    import_sessions.save_view(ws.path, iid, "check", view)

    def keep(d):
        d.update(plan=res["plan"], options=options, error=None)
    doc = _finish(ws, iid, request, "check", ["proposals_ready", "ready"], update=keep)
    return {"import": _public_import(doc, request, space), "check": view}


@router.post("/spaces/{space}/imports/{iid}/publish", dependencies=[Depends(_require_training_idle)])
def import_publish(space: str, iid: str, body: PublishStep, request: Request):
    """Étapes 8-9 : publication de EXACTEMENT ce qui a été contrôlé et confirmé (jeton `plan` du récapitulatif ;
    tout changement depuis est refusé : `plan_stale`). Publication atomique ; en cas d'échec, la version publiée
    précédente reste intacte."""
    ws = _imports_ws(space)
    doc = _claim(ws, iid, "publish", request, body.revision)
    if not body.confirm:
        import_sessions.release(ws.path, iid)
        raise HTTPException(422, {"code": "confirmation_required",
                                  "message": "Relisez le récapitulatif et confirmez la publication."})
    if body.plan != doc.get("plan"):
        import_sessions.release(ws.path, iid)
        raise HTTPException(409, {"code": "plan_mismatch", "message": "Ce récapitulatif n'est plus celui de cet "
                                  "import : relisez-le avant de confirmer."})
    options = dict(doc.get("options") or {})
    import_body = _import_body(doc, options, plan=doc["plan"],
                               confirm=options.get("mode") in ("correction", "replace"))
    principal = getattr(request.state, "principal", None)
    res = _guarded(ws, iid, request, "publish", lambda: _run_step(
        request, space, ws, iid, "import",
        {"workspace_slug": ws.slug, "workspace_path": str(ws.path), "body": import_body.model_dump(),
         "organization_id": _organization(request), "user_id": getattr(principal, "id", None)}),
        lambda exc: _after_failure(ws, iid, request, "publish", exc))
    svc.invalidate(space)
    unchanged = res.get("outcome") in ("unchanged", "already_imported")
    result = {"outcome": res.get("outcome"), "mode": res.get("mode"), "message": res.get("message"),
              "dataset_version_id": res.get("dataset_version_id"), "base_version": res.get("base_version"),
              "applied": res.get("applied"), "stats": res.get("stats"), "notes": res.get("notes"),
              "model_status": res.get("model_status"), "future_plan_issue": res.get("future_plan_issue"),
              "published_at": import_sessions.now()}
    doc = _finish(ws, iid, request, "publish", ["unchanged" if unchanged else "published"],
                  update=lambda d: d.update(result=result, error=None))
    if not unchanged:
        import_sessions.supersede_others(ws.path, iid, organization_id=_organization(request), actor=_actor(request))
        try:
            training_consent.require(ws.path, _actor(request))
        except training_consent.ConsentError:
            pass                 # registre illisible : l'entraînement le refusera (jamais d'autorisation déduite)
    return {"import": _public_import(doc, request, space), "result": result,
            "training_consent": _consent_status(ws, request)}


@router.delete("/spaces/{space}/imports/{iid}", dependencies=[Depends(_require_workspace_write)])
def import_abandon(space: str, iid: str, request: Request, revision: Optional[int] = Query(None, ge=0)):
    """Abandon d'un import non publié : les copies de dépôt sont effacées (les originaux restent chez
    l'utilisateur), la version publiée n'est jamais touchée."""
    ws = _imports_ws(space)
    _claim(ws, iid, "abandon", request, revision)
    pending = ws.path / "upload" / "_pending"
    for p in pending.glob(f"{iid}*") if pending.is_dir() else []:
        shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink(missing_ok=True)
    doc = _finish(ws, iid, request, "abandon", ["abandoned"], "user")
    return {"import": _public_import(doc, request, space)}


@router.post("/spaces/{space}/imports/{iid}/rollback", dependencies=[Depends(_require_training_idle)])
def import_rollback(space: str, iid: str, body: RollbackStep, request: Request):
    """Retour arrière d'un import publié : la version active redevient celle d'avant cet import (conservée,
    intacte). Exige une confirmation et que cet import soit toujours la version active."""
    ws = _imports_ws(space)
    doc = _claim(ws, iid, "rollback", request, body.revision)
    result = doc.get("result") or {}
    current = (versions.read_current(ws.path) or {}).get("dataset_version_id")
    problem = None
    if not body.confirm:
        problem = HTTPException(422, {"code": "confirmation_required",
                                      "message": "Confirmez le retour à la version précédente."})
    elif current != result.get("dataset_version_id"):
        problem = HTTPException(409, {"code": "rollback_not_current", "message": "Cet import n'est plus la version "
                                      "active : utilisez « Versions de vos données »."})
    elif not result.get("base_version"):
        problem = HTTPException(409, {"code": "no_previous_version", "message": "Cet import est le premier : il "
                                      "n'y a pas de version précédente."})
    if problem is not None:
        import_sessions.release(ws.path, iid)
        raise problem
    try:
        out = dataset_ops.activate(ws, result["base_version"], actor=_actor(request), expected_current=current)
    except versions.VersionError as exc:
        import_sessions.release(ws.path, iid)
        raise _version_error(exc) from exc
    except BaseException:
        import_sessions.release(ws.path, iid)
        raise
    svc.invalidate(space)
    doc = _finish(ws, iid, request, "rollback", ["superseded"], "rolled_back",
                  update=lambda d: d["result"].update(rolled_back_to=result["base_version"]))
    return {"import": _public_import(doc, request, space), "versions": out}


def _needs_initialization(ws, current: Optional[str]) -> bool:
    """Espace antérieur à L06 qui a des données mais aucune version : une version historique doit être créée
    (tracée, sans modifier les données) avant de pouvoir être autorisée."""
    return current is None and ws.config_path.exists()


def _consent_status(ws, request: Request) -> Dict[str, Any]:
    current = (versions.read_current(ws.path) or {}).get("dataset_version_id")
    try:
        out = training_consent.status(ws.path, current_version=current, workspace=ws.slug,
                                      organization_id=getattr(request.state, "organization_id", None))
    except training_consent.ConsentError as exc:
        out = {"policy": "required", "registry": "unreadable", "dataset_version_id": current, "granted": False,
               "error": exc.detail}
    out["needs_initialization"] = _needs_initialization(ws, current)
    return out


@router.get("/spaces/{space}/training-consent", dependencies=[Depends(_require_workspace_read)])
def training_consent_status(space: str, request: Request):
    return _consent_status(_imports_ws(space), request)


@router.post("/spaces/{space}/training-consent", dependencies=[Depends(_require_workspace_train)])
def training_consent_grant(space: str, body: ConsentBody, request: Request):
    """Étape 10 : autorisation explicite d'utiliser la version ACTIVE pour l'entraînement (jamais transférée à une
    autre version)."""
    ws = _imports_ws(space)
    if not body.confirm:
        raise HTTPException(422, {"code": "confirmation_required",
                                  "message": "Cochez l'autorisation pour l'enregistrer."})
    actor = _actor(request)
    current = (versions.read_current(ws.path) or {}).get("dataset_version_id")
    target = body.dataset_version_id
    if target is None:
        if not (body.initialize_historical and _needs_initialization(ws, current)):
            raise HTTPException(422, {"code": "dataset_version_required",
                                      "message": "Indiquez la version de données à autoriser."})
        # M03-L10 : espace antérieur sans version. Version historique créée à la demande explicite de
        # l'utilisateur : données, réglages, modèles et rapports inchangés ; événement tracé dans l'audit.
        try:
            with workspace_operation_lock(ws.config_path, blocking=False):
                current = dataset_ops.initialize_historical(ws, actor=actor or "system")
        except WorkspaceOperationBusy as exc:
            raise HTTPException(409, {"code": "workspace_busy",
                                      "message": "Une opération utilise déjà cet espace : réessayez."}) from exc
        except versions.VersionError as exc:
            raise _version_error(exc) from exc
        if current is None:
            raise HTTPException(409, {"code": "no_dataset_version", "message": "Cet espace n'a pas de données."})
        target = current
    try:
        entry = training_consent.grant(ws.path, dataset_version_id=target, current_version=current,
                                       organization_id=_organization(request), workspace=ws.slug, actor=actor)
    except training_consent.ConsentError as exc:
        raise _session_error(exc) from exc
    versions.append_audit(ws.path, {"type": "training_consent_granted", "dataset_version_id": target,
                                    "actor": actor or "", "at": entry["at"],
                                    "replaced_unreadable": entry["replaced_unreadable"]})
    return _consent_status(ws, request)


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
    return {**doc, "labels": {k: len(v) for k, v in (labels or {}).items() if k != "units"}}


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
# Calendrier d'activité (consolidation métier M04, ML-55) : fermetures DÉCLARÉES, jamais devinées
# ---------------------------------------------------------------------------
def _calendar_view(c: svc.Ctx) -> Dict[str, Any]:
    from src.forecasting import calendar as cal_mod
    cfg = c.cfg
    try:
        doc = cal_mod.from_config(cfg)
    except cal_mod.CalendarError as exc:
        raise HTTPException(409, {"code": "calendar_unreadable", "message": str(exc)}) from exc
    try:
        hist = svc.history(c)
        proposals = cal_mod.proposals(hist, cfg.data.date_col, cfg.data.series_cols, cfg.data.target, doc)
    except Exception as exc:                 # noqa: BLE001 — propositions facultatives, jamais bloquantes
        logging.getLogger("horizon.calendar").warning("calendrier : propositions indisponibles (%s)", exc)
        proposals = None
    return {"calendar": doc, "sha256": cal_mod.fingerprint(doc), "proposals": proposals,
            "proposals_note": "Une absence de ventes n'est pas une preuve de fermeture : chaque proposition "
                              "doit être confirmée avant d'être appliquée.",
            "kinds": list(cal_mod.KINDS), "scope_columns": list(cfg.data.series_cols),
            "editable": c.ws is not None}


@router.get("/spaces/{space}/calendar", dependencies=[Depends(_require_workspace_read)])
def get_calendar(space: str):
    c = ctx_or_404(space)
    return _json_response(_calendar_view(c))


class CalendarBody(BaseModel):
    calendar: Optional[Dict[str, Any]] = None


@router.put("/spaces/{space}/calendar", dependencies=[Depends(_require_training_idle)])
def put_calendar(space: str, body: CalendarBody, request: Request):
    """Écrit le calendrier déclaré (`settings.yaml`, puis configuration effective) ; null = aucun calendrier.
    Validé côté serveur (422) ; jamais appliqué aux données publiées, seulement à leur lecture."""
    from src.forecasting import calendar as cal_mod
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    try:
        doc = cal_mod.validate(body.calendar, c.cfg.data.series_cols)
    except cal_mod.CalendarError as exc:
        raise HTTPException(422, {"code": "calendar_invalid", "message": str(exc)}) from exc
    user_settings.write(ws, {user_settings.CALENDAR: doc}, _actor(request))
    svc.invalidate(space)
    return _json_response(_calendar_view(svc.get_ctx(space)))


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


# ---------------------------------------------------------------- M06-L08 : centre de données (lecture seule)
@router.get("/spaces/{space}/data/overview", dependencies=[Depends(_require_workspace_read)])
def data_overview(space: str, request: Request):
    """Vue d'ensemble des données (`donnees-interface/1`) : domaines réellement fournis, version active, modèle,
    autorisation, comptes de qualité publiés, lots d'inventaire. Aucun score global, aucune donnée brute."""
    from src.serve import data_view
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    return _json_response(data_view.overview(c, _consent_status(ws, request)))


@router.get("/spaces/{space}/data/imports", dependencies=[Depends(_require_workspace_read)])
def data_import_catalog(space: str):
    """Types d'import acceptés (formats, limites effectives, colonnes du contrat, règles de mise à jour)."""
    from src.serve import data_view
    workspace_or_403(ctx_or_404(space, need_data=False))
    return _json_response(data_view.import_catalog())


@router.get("/spaces/{space}/data/compare", dependencies=[Depends(_require_workspace_read)])
def data_compare(space: str, a: str = Query(..., max_length=40), b: str = Query(..., max_length=40)):
    """Comparaison descriptive de deux versions de ventes (aucune réécriture, aucune restauration)."""
    from src.serve import data_view
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    a, b = _version_id_or_404(ws, a), _version_id_or_404(ws, b)
    try:
        return _json_response(data_view.compare_versions(Path(ws.path), a, b))
    except versions.VersionError as exc:
        raise _version_error(exc) from exc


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
            if c.ws is not None:
                training_consent.check(c.ws.path, organization_id=organization_id, workspace=c.ws.slug,
                                       dataset_version_id=versions.require_consistent(c.ws.path))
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
                    # M03-L06 : version de données épinglée à la demande (vues vérifiées)
                    pinned = versions.require_consistent(c.ws.path)
                    # M03-L09/L10 : autorisation liée à CETTE version, cette organisation, cet espace ; contrôlée
                    # AVANT toute mise à jour de configuration (un refus ne modifie rien)
                    training_consent.check(c.ws.path, dataset_version_id=pinned, organization_id=organization_id,
                                           workspace=c.ws.slug)
                    upgraded = upgrade_config(c.ws)
                    upgraded = user_settings.reconcile(c.ws) or upgraded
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
        if isinstance(exc, training_consent.ConsentError):
            detail = exc.detail
            if c.ws is not None and exc.code == "training_consent_required":
                detail["needs_initialization"] = _needs_initialization(c.ws, detail.get("dataset_version_id"))
            raise HTTPException(exc.status_code, detail) from exc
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


def _class_filters(request: Request, c) -> Tuple[Dict[str, str], Optional[Dict[str, Any]], Any]:
    """M06-L10-F : filtres descriptifs par classification (`department`, `aisle`, `family`, `category`, `brand` ;
    `__non_classe__` = non classé), lus sur la version ACTIVE du référentiel. Filtre d'affichage seulement."""
    from src.catalog import contract as CC
    from src.catalog import query as CQ
    raw = {d: request.query_params.get(d) for d in CQ.FILTER_DIMENSIONS if d in request.query_params}
    try:
        f = CQ.parse_filters(raw)
    except CC.CatalogError as e:
        raise HTTPException(422, str(e))
    if not f:
        return {}, None, None
    if c.ws is None:
        raise HTTPException(422, "Le référentiel produits n'est pas disponible dans l'espace de démonstration.")
    info, keep = CQ.selector(c.ws, f)
    return f, info, keep


@router.get("/spaces/{space}/forecasts", dependencies=[Depends(_require_workspace_read)])
def forecasts(space: str, request: Request, horizon: int = H):
    c = ctx_or_404(space, need_run=True)
    tab = svc.forecast_table(c, horizon)
    f, info, keep = _class_filters(request, c)
    if c.ws is not None and request.query_params.get("facets") == "1":
        from src.catalog import query as CQ
        tab = {**tab, "classification_facets": CQ.facet_values(c.ws, [r["product"] for r in tab["rows"]])}
    if f:
        rows = tab["rows"]
        m = keep([r["product"] for r in rows])
        tab = {**tab, "rows": [r for r, k in zip(rows, m) if k],
               "classification": {**info, "population": len(rows), "kept": int(m.sum())}}
    return _json_response(tab)


@router.get("/spaces/{space}/forecasts.csv", dependencies=[Depends(_require_workspace_export)])
def forecasts_csv(space: str, request: Request, horizon: int = H):
    c = ctx_or_404(space, need_run=True)
    f, _, keep = _class_filters(request, c)
    data = "\ufeff" + svc.export_csv(c, horizon, keep=keep)
    name = f"previsions_{space}_{horizon}j{'_filtre' if f else ''}.csv"
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@router.get("/spaces/{space}/series", dependencies=[Depends(_require_workspace_read)])
def series(space: str, store: str, product: str, horizon: int = H):
    try:
        return svc.series_detail(ctx_or_404(space, need_run=True), store, product, horizon)
    except KeyError as e:
        raise HTTPException(404, str(e))


# M06-L07 : lectures de présentation de l'univers Prévoir (aucun calcul scientifique nouveau, aucun entraînement)
@router.get("/spaces/{space}/forecasts/overview", dependencies=[Depends(_require_workspace_read)])
def forecasts_overview(space: str, request: Request, horizon: int = H,
                       store: Optional[str] = Query(None, max_length=200)):
    from src.serve import forecast_view
    c = ctx_or_404(space, need_run=True)
    f, info, keep = _class_filters(request, c)
    try:
        return _json_response(forecast_view.overview(c, horizon, store or None,
                                                     classes=(f, info, keep) if f else None))
    except KeyError:
        raise HTTPException(404, "Magasin inconnu dans cet espace.")


@router.get("/spaces/{space}/forecasts/card", dependencies=[Depends(_require_workspace_read)])
def forecasts_card(space: str, store: str = Query(..., max_length=200), product: str = Query(..., max_length=200),
                   horizon: int = H):
    from src.serve import forecast_view
    try:
        return _json_response(forecast_view.series_card(ctx_or_404(space, need_run=True), store, product, horizon))
    except KeyError:
        raise HTTPException(404, "Série inconnue dans cet espace.")


@router.get("/spaces/{space}/forecasts/issued", dependencies=[Depends(_require_workspace_read)])
def forecasts_issued(space: str, limit: int = Query(20, ge=1, le=100)):
    from src.serve import forecast_view
    return _json_response(forecast_view.issued(ctx_or_404(space, need_run=True), limit))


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
        return _json_response(svc.performance(ctx_or_404(space, need_run=not run), run))
    except KeyError as e:
        raise HTTPException(404, str(e))


@router.get("/spaces/{space}/explain", dependencies=[Depends(_require_workspace_read)])
def explain_model(space: str, run: Optional[str] = Query(None, max_length=40, pattern=r"^[0-9A-Za-z_-]+$")):
    """M04-L10 : fiche explicative du modèle (lecture métier et lecture experte), lue dans les artefacts du run."""
    try:
        return _json_response(svc.explain(ctx_or_404(space, need_run=not run), run))
    except KeyError:
        raise HTTPException(404, "Aucun modèle entraîné pour cet espace.")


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
    import mimetypes

    from fastapi.staticfiles import StaticFiles

    # M06-L08 : modèles de fichiers (assets/exemples) servis en text/csv sur tous les systèmes (le registre Windows
    # associe .csv à application/vnd.ms-excel). Aucune autre extension n'est modifiée.
    mimetypes.add_type("text/csv", ".csv")
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon():
        return FileResponse(WEB_DIR / "favicon.svg")

    @app.exception_handler(PublishedRunUnreadable)
    def _unreadable_model(_, exc: Any):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(KeyError)
    def _keyerror(_, exc: Any):  # pragma: no cover
        return PlainTextResponse(str(exc), status_code=404)
