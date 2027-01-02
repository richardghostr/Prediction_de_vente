"""Routes de l'inventaire et des recommandations de stock (`/api/spaces/{space}/inventory/...`, M05-L09-B).

Contrat : `docs/module_05/CONTRAT_API_INVENTAIRE.md`. Couche de présentation seulement : toute règle métier vit dans
`src/inventory/` (contrat, stockage, chaîne de décision, recommandations) et `src/inventory/views.py` (lectures
paginées). Les protections M02 s'appliquent telles quelles : authentification, rôle par action (`read`, `write`,
`simulate`, `export`), contrôle d'organisation et d'espace (404 hors périmètre), CSRF (middleware), limites de corps,
verrou de publication de l'espace pour toute écriture. Aucune route ne transmet de commande à un fournisseur.
"""
from __future__ import annotations

import json
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from src.inventory import compute_job as CJ
from src.inventory import contract as C
from src.inventory import decision_settings as DS
from src.inventory import journal as J
from src.inventory import recommend as R
from src.inventory import views as V
from src.serve import web as W

router = APIRouter(prefix="/api")
MAX_INVENTORY_UPLOAD = 64 * 1024 ** 2          # 64 Mio par fichier d'inventaire (lecture en mémoire bornée)
PENDING_TTL_S = 24 * 3600
_compute_locks = CJ._locks          # un verrou par espace, partagé entre calcul synchrone et tâche de fond

READ = [Depends(W._require_workspace_read)]
WRITE = [Depends(W._require_workspace_write)]
SIMULATE = [Depends(W._require_workspace_simulate)]
EXPORT = [Depends(W._require_workspace_export)]


def _ws(space: str):
    c = W.ctx_or_404(space, need_data=False)
    return W.workspace_or_403(c)


def _json(obj, status: int = 200) -> Response:
    r = W._json_response(obj)
    r.status_code = status
    return r


def _err(exc: Exception) -> HTTPException:
    if isinstance(exc, R.RecommendationError):
        return HTTPException(exc.status, {"code": exc.code, "message": str(exc)})
    if isinstance(exc, DS.SettingsError):
        return HTTPException(422, {"code": "reglages_invalides", "message": str(exc)})
    if isinstance(exc, C.ContractError):
        return HTTPException(422, {"code": "inventaire_invalide", "message": str(exc)})
    if isinstance(exc, (V.ViewError, J.JournalError)):
        return HTTPException(exc.status, {"code": exc.code, "message": str(exc)})
    raise exc


# ------------------------------------------------------------------------------------------------ lectures
@router.get("/spaces/{space}/inventory/summary", dependencies=READ)
def inventory_summary(space: str, request: Request):
    ws = _ws(space)
    try:
        return W._json_response(V.summary(ws, W._organization(request)))
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)


@router.get("/spaces/{space}/inventory/items", dependencies=READ)
def inventory_items(space: str, request: Request,
                    q: Optional[str] = Query(None, max_length=120), store: Optional[str] = Query(None, max_length=120),
                    supplier: Optional[str] = Query(None, max_length=120),
                    level: Optional[str] = Query(None, pattern="^(A|B|C|aucun)$"),
                    flag: Optional[str] = Query(None, max_length=40),
                    sort: str = Query("attention", max_length=40), page: int = Query(1, ge=1, le=100000),
                    size: int = Query(50, ge=1, le=200), state: Optional[str] = Query(None, max_length=20),
                    seen: Optional[str] = Query(None, pattern="^(oui|non)$"),
                    fresh: Optional[str] = Query(None, max_length=20)):
    ws = _ws(space)
    from src.catalog import contract as CC
    from src.catalog import query as CQ
    raw = {d: request.query_params.get(d) for d in CQ.FILTER_DIMENSIONS if d in request.query_params}
    try:
        cls = CQ.parse_filters(raw)
    except CC.CatalogError as exc:
        raise HTTPException(422, str(exc))
    kw = dict(q=q, store=store, supplier=supplier, level=level, flag=flag, sort=sort, state=state, seen=seen,
              fresh=fresh, actor=W._actor(request))
    try:
        if not cls:
            out = V.items(ws, W._organization(request), page=page, size=size, **kw)
        else:
            # M06-L10-F : filtre descriptif par classification appliqué à la population COMPLÈTE (mêmes filtres et
            # même tri que le moteur M05, non modifié), puis pagination. Aucune recommandation ni niveau ne change.
            full = V.items(ws, W._organization(request), page=1, size=10 ** 9, **kw)
            info, keep = CQ.selector(ws, cls)
            before = full["rows"]
            m = keep([r["product_id"] for r in before])
            rows = [r for r, k in zip(before, m) if k]
            start = (page - 1) * size
            out = {**full, "total": len(rows), "page": page, "size": size, "pages": max(1, -(-len(rows) // size)),
                   "rows": rows[start:start + size],
                   "classification": {**info, "population": len(before), "kept": len(rows)}}
        if request.query_params.get("facets") == "1":
            # valeurs proposées : comptées sur toute la file (références), indépendamment des autres filtres
            ix = V.items(ws, W._organization(request), page=1, size=10 ** 9, sort="produit")
            out = {**out, "classification_facets": CQ.facet_values(ws, [r["product_id"] for r in ix["rows"]])}
        return W._json_response(out)
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)


@router.get("/spaces/{space}/inventory/items/{store}/{product}", dependencies=READ)
def inventory_item(space: str, store: str, product: str, request: Request):
    ws = _ws(space)
    org = W._organization(request)
    try:
        out = V.item(ws, org, store, product)
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)
    sid = R.current_id(Path(ws.path))
    if sid and out.get("recommendation"):          # trace de consultation (une par utilisateur, décision et jour)
        try:
            J.consulted(ws.path, organization_id=org, actor=W._actor(request), set_id=sid,
                        series_key=out["recommendation"]["series_key"])
        except (OSError, J.JournalError):
            out["journal_warning"] = "Consultation non journalisée (journal indisponible)."
    return W._json_response(out)


@router.get("/spaces/{space}/inventory/suppliers", dependencies=READ)
def inventory_suppliers(space: str, request: Request):
    ws = _ws(space)
    return W._json_response(V.suppliers(ws, W._organization(request)))


@router.get("/spaces/{space}/inventory/readiness", dependencies=READ)
def inventory_readiness(space: str, request: Request):
    ws = _ws(space)
    return W._json_response(V.readiness(ws, W._organization(request)))


@router.get("/spaces/{space}/inventory/schema", dependencies=READ)
def inventory_schema(space: str):
    _ws(space)
    return W._json_response(V.schema())


# ------------------------------------------------------------------------------------------------ réglages
class SettingsBody(BaseModel):
    review: str = Field(..., max_length=20)
    review_weekday: Optional[int] = Field(None, ge=0, le=6)
    review_period_days: Optional[int] = Field(None, ge=1, le=60)
    stock_mode: str = Field(..., max_length=30)
    service_level: float = DS.QUALIFIED_LEVEL
    refit_every_days: Optional[int] = Field(None, ge=7, le=365)


@router.get("/spaces/{space}/inventory/settings", dependencies=READ)
def get_settings(space: str):
    ws = _ws(space)
    try:
        doc = DS.read(ws.path)
    except DS.SettingsError as exc:
        raise _err(exc)
    return W._json_response({"settings": doc, "description": DS.describe(doc), "history": DS.history(ws.path)[-20:],
                             "qualified_level": DS.QUALIFIED_LEVEL})


@router.put("/spaces/{space}/inventory/settings", dependencies=WRITE)
def put_settings(space: str, body: SettingsBody, request: Request):
    ws = _ws(space)
    from src.workspace.publish import publication_lock
    try:
        with publication_lock(ws.path, blocking=False) as acquired:
            if not acquired:
                raise HTTPException(409, {"code": "espace_occupe",
                                          "message": "Une publication est en cours dans cet espace."})
            doc = DS.write(ws.path, body.model_dump(), W._actor(request))
    except DS.SettingsError as exc:
        raise _err(exc)
    V.invalidate(ws.slug)
    return W._json_response({"settings": doc, "description": DS.describe(doc)})


# ------------------------------------------------------------------------------------------------ imports
def _pending_dir(ws) -> Path:
    return Path(ws.path) / "inventory" / "pending"


def _sweep_pending(ws) -> None:
    d = _pending_dir(ws)
    if not d.exists():
        return
    now = time.time()
    for p in d.iterdir():
        if p.is_dir() and now - p.stat().st_mtime > PENDING_TTL_S:
            shutil.rmtree(p, ignore_errors=True)


@router.post("/spaces/{space}/inventory/imports/preview", dependencies=WRITE)
async def inventory_import_preview(space: str, request: Request, kind: str = Query(..., max_length=40)):
    """Dépôt d'un fichier d'inventaire (CSV ou Excel) : lecture stricte (lecteur M03), correspondance de colonnes
    proposée, rien n'est publié. Un fichier de ventes n'est jamais lu comme un inventaire : la table est choisie."""
    ws = _ws(space)
    if kind not in C.TABLES:
        raise HTTPException(422, {"code": "table_inconnue", "message": "Table d'inventaire inconnue."})
    declared = int(request.headers.get("content-length") or 0)
    if declared > MAX_INVENTORY_UPLOAD + 1024 ** 2:
        raise HTTPException(413, {"code": "fichier_trop_gros", "message": "Fichier d'inventaire limité à 64 Mio."})
    form = await request.form()
    files = [f for f in form.getlist("file") if isinstance(f, UploadFile)]
    if len(files) != 1:
        raise HTTPException(422, {"code": "un_fichier", "message": "Déposez un seul fichier par table."})
    f = files[0]
    name = re.sub(r"[^\w.\-]", "_", (f.filename or "inventaire.csv").replace("\\", "/").split("/")[-1])[:80]
    if not name.lower().endswith((".csv", ".txt", ".tsv", ".xlsx", ".xlsm")):
        raise HTTPException(422, {"code": "format_non_pris_en_charge",
                                  "message": "Formats acceptés : CSV ou Excel (.xlsx)."})
    _sweep_pending(ws)
    uid = uuid.uuid4().hex
    d = _pending_dir(ws) / uid
    d.mkdir(parents=True)
    dest = d / name
    total = 0
    try:
        with dest.open("wb") as fh:
            while chunk := await f.read(1 << 20):
                total += len(chunk)
                if total > MAX_INVENTORY_UPLOAD:
                    raise HTTPException(413, {"code": "fichier_trop_gros",
                                              "message": "Fichier d'inventaire limité à 64 Mio."})
                fh.write(chunk)
        (d / "meta.json").write_text(json.dumps({"kind": kind, "name": name, "by": W._actor(request),
                                                 "organization_id": W._organization(request)}), encoding="utf-8")
        return W._json_response(await run_in_threadpool(V.preview, ws, uid, kind))
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except (V.ViewError, C.ContractError, ValueError) as exc:
        shutil.rmtree(d, ignore_errors=True)
        if isinstance(exc, (V.ViewError, C.ContractError)):
            raise _err(exc)
        raise HTTPException(422, {"code": "lecture_impossible", "message": f"Lecture impossible : {exc}"}) from exc


class PublishBody(BaseModel):
    upload_id: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    mapping: Dict[str, Optional[str]]
    constants: Dict[str, str] = Field(default_factory=dict)
    known_at: Optional[str] = Field(None, max_length=32)


@router.post("/spaces/{space}/inventory/imports/publish", dependencies=WRITE)
def inventory_import_publish(space: str, body: PublishBody, request: Request):
    """Validation serveur complète (contrat `horizon.inventory`), puis publication transactionnelle (idempotente)."""
    ws = _ws(space)
    try:
        out = V.publish(ws, body.upload_id, body.mapping, body.constants, body.known_at,
                        organization_id=W._organization(request), actor=W._actor(request))
    except (V.ViewError, C.ContractError) as exc:
        raise _err(exc)
    V.invalidate(ws.slug)
    return W._json_response(out)


@router.get("/spaces/{space}/inventory/imports", dependencies=READ)
def inventory_imports(space: str):
    ws = _ws(space)
    return W._json_response(V.imports(ws))


class EntryBody(BaseModel):
    table: str = Field(..., max_length=40)
    values: Dict[str, Optional[str]]
    reason: Optional[str] = Field(None, max_length=300)


@router.post("/spaces/{space}/inventory/entries", dependencies=WRITE)
def inventory_entry(space: str, body: EntryBody, request: Request):
    """Saisie manuelle : une information nouvelle et traçable (auteur, date, origine), jamais un effacement."""
    ws = _ws(space)
    try:
        out = V.manual_entry(ws, body.table, body.values, body.reason, organization_id=W._organization(request),
                             actor=W._actor(request))
    except (V.ViewError, C.ContractError) as exc:
        raise _err(exc)
    V.invalidate(ws.slug)
    return W._json_response(out)


# ------------------------------------------------------------------------------------------------ recommandations
class ComputeBody(BaseModel):
    decision_date: Optional[str] = Field(None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    background: bool = False


def _journal_after_compute(ws, head, actor: str, previous: Optional[str]) -> Optional[str]:
    """Instantané des décisions et événements de calcul / publication (L10-E). Le jeu est déjà publié : un échec
    du journal est signalé, jamais masqué."""
    try:
        doc = R.load(Path(ws.path), head["set_id"])
        J.on_compute(ws.path, doc, actor=actor, previous_set=previous)
    except (OSError, ValueError) as exc:
        return f"Décisions non journalisées : {type(exc).__name__}"
    return None


@router.post("/spaces/{space}/inventory/recommendations/compute", dependencies=WRITE)
async def compute_recommendations(space: str, body: ComputeBody, request: Request):
    """Calcul d'un jeu de recommandations. `background` : tâche de fond (202, progression, annulation) ; sinon
    synchrone. Un seul calcul par espace : un double clic renvoie la tâche en cours."""
    ws = _ws(space)
    org, actor = W._organization(request), W._actor(request)
    previous = R.current_id(Path(ws.path))
    if body.background:
        def done(head):
            warn = _journal_after_compute(ws, head, actor, previous)
            V.invalidate(ws.slug)
            if warn:
                raise RuntimeError(warn)
        try:
            job = CJ.start(ws, organization_id=org, actor=actor, decision_date=body.decision_date, on_done=done)
        except R.RecommendationError as exc:
            raise _err(exc)
        return _json(job, 202)
    lock = CJ.lock_for(ws.slug)
    if not lock.acquire(blocking=False):
        raise HTTPException(409, {"code": "calcul_en_cours", "message": "Un calcul est déjà en cours pour cet "
                                                                        "espace."})
    try:
        out = await run_in_threadpool(R.compute, ws, organization_id=org, actor=actor,
                                      decision_date=body.decision_date)
        warn = await run_in_threadpool(_journal_after_compute, ws, out, actor, previous)
    except R.RecommendationError as exc:
        raise _err(exc)
    finally:
        lock.release()
    V.invalidate(ws.slug)
    if warn:
        out = {**out, "journal_warning": warn}
    return W._json_response(out)


@router.get("/spaces/{space}/inventory/recommendations/job", dependencies=READ)
def compute_job_status(space: str):
    ws = _ws(space)
    return W._json_response({"job": CJ.status(ws)})


@router.post("/spaces/{space}/inventory/recommendations/job/cancel", dependencies=WRITE)
def compute_job_cancel(space: str):
    ws = _ws(space)
    try:
        return W._json_response({"job": CJ.cancel(ws)})
    except R.RecommendationError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/inventory/recommendations", dependencies=READ)
def recommendations(space: str, request: Request, set_id: Optional[str] = Query(None, max_length=60)):
    ws = _ws(space)
    try:
        return W._json_response(V.recommendation_set(ws, W._organization(request), set_id))
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)


class VerifyBody(BaseModel):
    set_id: str = Field(..., max_length=60)
    series_key: Optional[str] = Field(None, max_length=300)
    digest: Optional[str] = Field(None, max_length=80)


@router.post("/spaces/{space}/inventory/recommendations/verify", dependencies=WRITE)
def verify_recommendation(space: str, body: VerifyBody, request: Request):
    """Réutilisation comme décision actuelle : refusée (409 `recommandation_perimee`) si une entrée a changé."""
    ws = _ws(space)
    try:
        return W._json_response(V.verify(ws, W._organization(request), body.set_id, body.series_key, body.digest))
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)


class ScenarioBody(BaseModel):
    store: str = Field(..., max_length=120)
    product: str = Field(..., max_length=120)
    quantity: Optional[float] = Field(None, ge=0, le=1e9)
    lead_days: Optional[int] = Field(None, ge=0, le=365)
    receipt_delay_days: Optional[int] = Field(None, ge=0, le=365)
    stock: Optional[float] = Field(None, ge=-1e9, le=1e9)
    pack_size: Optional[float] = Field(None, gt=0, le=1e9)
    minimum_stock: Optional[float] = Field(None, ge=0, le=1e9)


@router.post("/spaces/{space}/inventory/simulate", dependencies=SIMULATE)
def simulate_scenario(space: str, body: ScenarioBody, request: Request):
    """Scénario « et si… » : aucune donnée, aucun modèle, aucune commande ni décision enregistrée n'est modifié."""
    ws = _ws(space)
    try:
        return W._json_response(V.simulate(ws, W._organization(request), body.model_dump()))
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)


@router.get("/spaces/{space}/inventory/export.csv", dependencies=EXPORT)
def export_csv(space: str, request: Request, kind: str = Query("recommandations",
                                                               pattern="^(recommandations|inventaire)$")):
    ws = _ws(space)
    try:
        data, name = V.export(ws, W._organization(request), kind)
    except (V.ViewError, R.RecommendationError) as exc:
        raise _err(exc)
    return Response("\ufeff" + data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "Cache-Control": "no-store"})


# ------------------------------------------------------------------------------------------------ suivi (L10-E)
_ISO = r"^\d{4}-\d{2}-\d{2}$"


@router.get("/spaces/{space}/inventory/journal", dependencies=READ)
def journal_list(space: str, request: Request, start: Optional[str] = Query(None, pattern=_ISO),
                 end: Optional[str] = Query(None, pattern=_ISO), store: Optional[str] = Query(None, max_length=120),
                 product: Optional[str] = Query(None, max_length=120),
                 supplier: Optional[str] = Query(None, max_length=120),
                 status: Optional[str] = Query(None, max_length=30),
                 level: Optional[str] = Query(None, pattern="^(A|B|C)$"),
                 profile: Optional[str] = Query(None, max_length=60),
                 page: int = Query(1, ge=1, le=100000), size: int = Query(50, ge=1, le=200)):
    ws = _ws(space)
    return W._json_response(V.journal_list(ws, W._organization(request), start=start, end=end, store=store,
                                           product=product, supplier=supplier, status=status, level=level,
                                           profile=profile, page=page, size=size))


@router.get("/spaces/{space}/inventory/journal/items/{store}/{product}", dependencies=READ)
def journal_item(space: str, store: str, product: str, request: Request):
    ws = _ws(space)
    return W._json_response(V.journal_item(ws, W._organization(request), store, product))


@router.get("/spaces/{space}/inventory/journal/metrics", dependencies=READ)
def journal_metrics(space: str, request: Request, start: Optional[str] = Query(None, pattern=_ISO),
                    end: Optional[str] = Query(None, pattern=_ISO), store: Optional[str] = Query(None, max_length=120),
                    product: Optional[str] = Query(None, max_length=120),
                    supplier: Optional[str] = Query(None, max_length=120),
                    status: Optional[str] = Query(None, max_length=30),
                    level: Optional[str] = Query(None, pattern="^(A|B|C)$")):
    ws = _ws(space)
    return W._json_response(V.journal_metrics(ws, W._organization(request), start=start, end=end, store=store,
                                              product=product, supplier=supplier, status=status, level=level))


@router.get("/spaces/{space}/inventory/journal/alerts", dependencies=READ)
def journal_alerts(space: str, request: Request, store: Optional[str] = Query(None, max_length=120),
                   product: Optional[str] = Query(None, max_length=120),
                   supplier: Optional[str] = Query(None, max_length=120)):
    ws = _ws(space)
    return W._json_response(V.journal_alerts(ws, W._organization(request), store=store, product=product,
                                             supplier=supplier))


class FeedbackBody(BaseModel):
    decision_id: str = Field(..., pattern=r"^[0-9a-f]{20}$")
    status: str = Field(..., max_length=30)
    quantity: Optional[float] = Field(None, ge=0, le=1e9)
    motif: Optional[str] = Field(None, max_length=40)
    comment: Optional[str] = Field(None, max_length=300)
    corrects: Optional[str] = Field(None, pattern=r"^[0-9a-f]{20}$")
    request_id: Optional[str] = Field(None, pattern=r"^[0-9a-f]{16,32}$")


@router.post("/spaces/{space}/inventory/journal/feedback", dependencies=WRITE)
def journal_feedback(space: str, body: FeedbackBody, request: Request):
    """Retour sur une décision : aucune commande n'est passée ni transmise ; une correction ne remplace rien."""
    ws = _ws(space)
    org = W._organization(request)
    fresh = None
    try:
        doc = R.load(Path(ws.path))
        if doc is not None and doc.get("organization_id") == org:
            fresh = R.staleness(ws, doc)["freshness"]
    except R.RecommendationError:
        fresh = None
    try:
        out = J.feedback(ws.path, organization_id=org, actor=W._actor(request), decision=body.decision_id,
                         status=body.status, quantity=body.quantity, motif=body.motif, comment=body.comment,
                         corrects=body.corrects, request_id=body.request_id, freshness=fresh)
    except J.JournalError as exc:
        raise _err(exc)
    return _json(out, 201 if out.get("written") else 200)


class LinkBody(BaseModel):
    decision_id: str = Field(..., pattern=r"^[0-9a-f]{20}$")
    order_id: str = Field(..., min_length=1, max_length=120)
    line_id: str = Field(..., min_length=1, max_length=120)


class UnlinkBody(BaseModel):
    event_id: str = Field(..., pattern=r"^[0-9a-f]{20}$")


@router.post("/spaces/{space}/inventory/journal/links", dependencies=WRITE)
def journal_link(space: str, body: LinkBody, request: Request):
    """Rapprochement EXPLICITE décision ↔ ligne de commande déclarée (identifiants exacts, jamais deviné)."""
    ws = _ws(space)
    org = W._organization(request)
    try:
        out = J.link(ws.path, V._org_frames(ws, org), organization_id=org, actor=W._actor(request),
                     decision=body.decision_id, order_id=body.order_id, line_id=body.line_id, now=R._today())
    except J.JournalError as exc:
        raise _err(exc)
    return _json(out, 201 if out.get("written") else 200)


@router.post("/spaces/{space}/inventory/journal/links/cancel", dependencies=WRITE)
def journal_unlink(space: str, body: UnlinkBody, request: Request):
    ws = _ws(space)
    try:
        out = J.unlink(ws.path, organization_id=W._organization(request), actor=W._actor(request),
                       event_id=body.event_id)
    except J.JournalError as exc:
        raise _err(exc)
    return _json(out, 201)


def include(app) -> None:
    app.include_router(router)


__all__: List[str] = ["router", "include"]
