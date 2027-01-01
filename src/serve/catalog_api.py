"""Routes du référentiel produits (`/api/spaces/{space}/catalog…`, M06-L09-BIS).

Contrat : `docs/module_06/CONTRAT_REFERENTIEL_PRODUITS.md`. Protections M02 inchangées : authentification, rôle par
action (`read` pour consulter, `write` pour déposer / publier / réactiver, `export` pour le CSV), contrôle
d'organisation et d'espace (404 hors périmètre), CSRF (middleware) sur toute écriture, limites de corps. Un dépôt est lié
à son organisation ; la publication recalcule tout côté serveur (le client n'envoie jamais de résultat). Publication
et réactivation auditées (`catalog.publish`, `catalog.reactivate`) AVANT la bascule : audit impossible = 503, rien
n'est publié. Aucun paramètre ni aucune valeur du fichier n'est journalisé.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile

from src.catalog import contract as C
from src.catalog import query as Q
from src.catalog import store as S
from src.serve import web as W

router = APIRouter(prefix="/api")
READ = [Depends(W._require_workspace_read)]
WRITE = [Depends(W._require_workspace_write)]
EXPORT = [Depends(W._require_workspace_export)]
_VID = r"^[A-Za-z0-9_-]{1,80}$"
_UID = r"^[0-9a-f]{32}$"


def _ws(space: str):
    c = W.ctx_or_404(space, need_data=False)
    if c.ws is None:
        raise HTTPException(409, {"code": "demonstration", "message": "Référentiel produits indisponible pour "
                                                                      "l'espace de démonstration."})
    return c.ws


def _err(exc: C.CatalogError) -> HTTPException:
    body: Dict[str, Any] = {"code": exc.code, "message": str(exc)}
    if exc.details:
        body["details"] = exc.details
    return HTTPException(exc.status, body, headers={"Cache-Control": "no-store"} if exc.status == 503 else None)


def _filters(request: Request) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for key in request.query_params.keys():
        if not key.startswith("f_"):
            continue
        dim = key[2:]
        if dim not in C.DIMENSIONS:
            raise HTTPException(422, {"code": "dimension_inconnue", "message": "Classification inconnue."})
        vals = [v for v in request.query_params.getlist(key) if v]
        if len(vals) > 200 or any(len(v) > C.MAX_VALUE for v in vals):
            raise HTTPException(422, {"code": "filtre_trop_long", "message": "200 valeurs au plus par filtre."})
        if vals:
            out[dim] = vals
    return out


# ------------------------------------------------------------------------------------------------ lecture
@router.get("/spaces/{space}/catalog", dependencies=READ)
def catalog_list(space: str, request: Request, version: Optional[str] = Query(None, pattern=_VID),
                 q: Optional[str] = Query(None, max_length=120),
                 status: str = Query("all", pattern="^(all|catalog|unclassified|incomplete|not_sold)$"),
                 sort: str = Query("code", pattern="^(code|label|" + "|".join(C.DIMENSIONS) + ")$"),
                 page: int = Query(1, ge=1, le=100000), size: int = Query(50, ge=1, le=Q.MAX_PAGE)):
    ws = _ws(space)
    try:
        return W._json_response(Q.listing(ws, version=version, q=q, filters=_filters(request), status=status,
                                          page=page, size=size, sort=sort))
    except C.CatalogError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/catalog/product", dependencies=READ)
def catalog_product(space: str, code: str = Query(..., min_length=1, max_length=C.MAX_CODE),
                    version: Optional[str] = Query(None, pattern=_VID)):
    ws = _ws(space)
    try:
        return W._json_response(Q.product(ws, code, version=version))
    except C.CatalogError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/catalog/lookup", dependencies=READ)
def catalog_lookup(space: str, code: List[str] = Query(...)):
    if any(len(c) > C.MAX_CODE for c in code):
        raise HTTPException(422, {"code": "code_trop_long", "message": "Code trop long."})
    ws = _ws(space)
    try:
        return W._json_response(Q.lookup(ws, code))
    except C.CatalogError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/catalog/history", dependencies=READ)
def catalog_history(space: str):
    ws = _ws(space)
    try:
        return W._json_response(S.history(ws.path))
    except C.CatalogError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/catalog/compare", dependencies=READ)
def catalog_compare(space: str, a: str = Query(..., pattern=_VID), b: str = Query(..., pattern=_VID),
                    change: Optional[str] = Query(None, pattern="^(ajout|modification|retrait)$"),
                    page: int = Query(1, ge=1, le=100000), size: int = Query(50, ge=1, le=Q.MAX_PAGE)):
    ws = _ws(space)
    try:
        return W._json_response(Q.compare(ws.path, a, b, page=page, size=size, change=change))
    except C.CatalogError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/catalog/export.csv", dependencies=EXPORT)
def catalog_export(space: str, version: Optional[str] = Query(None, pattern=_VID)):
    ws = _ws(space)
    try:
        data, name = Q.export_csv(ws, version)
    except C.CatalogError as exc:
        raise _err(exc)
    return Response("\ufeff" + data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


TEMPLATE = ("Code produit;Libellé commercial;Département;Rayon;Famille;Sous-famille;Catégorie;Marque\n"
            "00123;Yaourt nature 4x125 g;Produits frais;Crèmerie;Yaourts;Yaourts nature;Ultra-frais;Laiterie du Val\n"
            "00124;Lait demi-écrémé 1 L;Produits frais;Crèmerie;Laits;Laits UHT;Ultra-frais;Laiterie du Val\n"
            "A-778;Café moulu 250 g;Épicerie;Épicerie sucrée;Cafés;Cafés moulus;Boissons chaudes;Maison Kora\n"
            "B991;Éponge grattante x3;Droguerie;Entretien;Éponges;;;\n")


@router.get("/spaces/{space}/catalog/template.csv", dependencies=READ)
def catalog_template(space: str):
    _ws(space)
    return Response("\ufeff" + TEMPLATE, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="modele_referentiel_produits.csv"',
                             "Cache-Control": "no-store"})


# ------------------------------------------------------------------------------------------------ import
@router.post("/spaces/{space}/catalog/imports", dependencies=WRITE)
async def catalog_upload(space: str, request: Request):
    """Étape 1 : dépôt (CSV ou Excel, une feuille). Lecture stricte par le lecteur M03 ; correspondance de colonnes
    proposée (jamais appliquée d'office) ; rien n'est publié."""
    ws = _ws(space)
    declared = int(request.headers.get("content-length") or 0)
    if declared > S.MAX_UPLOAD + 1024 ** 2:
        raise HTTPException(413, {"code": "fichier_trop_gros", "message": "Référentiel limité à 64 Mio."})
    form = await request.form()
    files = [f for f in form.getlist("file") if isinstance(f, UploadFile)]
    if len(files) != 1:
        raise HTTPException(422, {"code": "un_fichier", "message": "Déposez un seul fichier."})
    f = files[0]
    name = re.sub(r"[^\w.\-]", "_", (f.filename or "referentiel.csv").replace("\\", "/").split("/")[-1])[:80]
    if not name.lower().endswith((".csv", ".txt", ".tsv", ".xlsx", ".xlsm")):
        raise HTTPException(422, {"code": "format_non_pris_en_charge",
                                  "message": "Formats acceptés : CSV ou Excel (.xlsx)."})
    S.sweep_pending(ws.path)
    uid = uuid.uuid4().hex
    d = S.pending_dir(ws.path) / uid
    d.mkdir(parents=True)
    dest = d / name
    total = 0
    h = hashlib.sha256()
    try:
        with dest.open("wb") as fh:
            while chunk := await f.read(1 << 20):
                total += len(chunk)
                if total > S.MAX_UPLOAD:
                    raise HTTPException(413, {"code": "fichier_trop_gros", "message": "Référentiel limité à 64 Mio."})
                h.update(chunk)
                fh.write(chunk)
        if total == 0:
            raise HTTPException(422, {"code": "fichier_vide", "message": "Le fichier est vide."})
        meta = {"name": name, "sha256": h.hexdigest(), "by": W._actor(request),
                "organization_id": W._organization(request)}
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        raw = await run_in_threadpool(S.read_pending, d, meta)
        cols = [str(c) for c in raw.columns]
        if len(raw) > C.MAX_ROWS:
            raise C.CatalogError("trop_de_lignes", f"{C.MAX_ROWS} références au plus par fichier.", 413)
        return W._json_response({"upload_id": uid, "file": {"name": name, "rows": int(len(raw)), "bytes": total},
                                 "columns": cols, "proposals": C.propose(cols),
                                 "fields": [{"id": k, "label": C.LABELS[k], "required": k == "product_id"}
                                            for k in C.FIELDS]})
    except HTTPException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    except C.CatalogError as exc:
        shutil.rmtree(d, ignore_errors=True)
        raise _err(exc)


class PreviewBody(BaseModel):
    mapping: Dict[str, Optional[str]]
    intent: str = Field("update", pattern="^(update|replace)$")


class PublishBody(PreviewBody):
    token: str = Field(..., pattern=r"^[0-9a-f]{32}$")
    confirm_replace: bool = False
    confirm_massive: bool = False


def _check_mapping(m: Dict[str, Optional[str]]) -> None:
    if len(m) > len(C.FIELDS) or any(v is not None and len(v) > 200 for v in m.values()):
        raise HTTPException(422, {"code": "association_invalide", "message": "Association de colonnes invalide."})


@router.post("/spaces/{space}/catalog/imports/{uid}/preview", dependencies=WRITE)
def catalog_preview(space: str, uid: str, body: PreviewBody, request: Request):
    """Étapes 3 et 4 : vérification (contrôles) et aperçu (effectifs, changements) recalculés par le serveur."""
    if not re.match(_UID, uid):
        raise HTTPException(404, {"code": "depot_inconnu", "message": "Dépôt introuvable."})
    _check_mapping(body.mapping)
    ws = _ws(space)
    try:
        return W._json_response(S.public(S.build_preview(ws, uid, body.mapping, body.intent,
                                                         W._organization(request))))
    except C.CatalogError as exc:
        raise _err(exc)


def _auditor(request: Request, space: str, action: str):
    from src.security import auth

    def audit(e: Dict[str, Any]) -> None:
        try:
            auth.audit_event(actor_id=W._actor(request), action=action, result="success",
                             request_id=getattr(request.state, "request_id", None),
                             organization_id=W._organization(request), workspace_slug=space,
                             resource_type="catalog_version", resource_id=e["id"],
                             details={"intent": e["intent"], "previous": e["previous"],
                                      "references_after": (e.get("stats") or {}).get("references_after"),
                                      "reactivated_from": e.get("reactivated_from")})
        except Exception as exc:                              # noqa: BLE001 — aucune publication sans trace
            raise C.CatalogError("audit_indisponible", "Journal d'activité indisponible : rien n'a été publié. "
                                                       "Réessayez plus tard.", 503) from exc
    return audit


@router.post("/spaces/{space}/catalog/imports/{uid}/publish", dependencies=WRITE)
def catalog_publish(space: str, uid: str, body: PublishBody, request: Request):
    """Étape 5 : publication explicite. Aperçu recalculé sous le verrou de publication ; jeton comparé (aperçu périmé =
    409) ; remplacement et changement massif confirmés explicitement."""
    if not re.match(_UID, uid):
        raise HTTPException(404, {"code": "depot_inconnu", "message": "Dépôt introuvable."})
    _check_mapping(body.mapping)
    ws = _ws(space)
    try:
        out = S.publish(ws, uid, body.mapping, body.intent, body.token, organization_id=W._organization(request),
                        actor=W._actor(request), confirm_replace=body.confirm_replace,
                        confirm_massive=body.confirm_massive, audit=_auditor(request, space, "catalog.publish"))
    except C.CatalogError as exc:
        raise _err(exc)
    Q.invalidate()
    return W._json_response(out)


class ReactivateBody(BaseModel):
    expected_current: Optional[str] = Field(None, pattern=_VID)


@router.post("/spaces/{space}/catalog/versions/{vid}/reactivate", dependencies=WRITE)
def catalog_reactivate(space: str, vid: str, body: ReactivateBody, request: Request):
    if not re.match(_VID, vid):
        raise HTTPException(404, {"code": "version_inconnue", "message": "Version introuvable."})
    ws = _ws(space)
    try:
        out = S.reactivate(ws, vid, body.expected_current, actor=W._actor(request),
                           audit=_auditor(request, space, "catalog.reactivate"))
    except C.CatalogError as exc:
        raise _err(exc)
    Q.invalidate()
    return W._json_response(out)


def include(app) -> None:
    app.include_router(router)


__all__: List[str] = ["router", "include"]
