"""Routes des analyses commerciales (`/api/spaces/{space}/analytics/...`, M06-L06).

Contrat : `docs/module_06/CONTRAT_ANALYSES_COMMERCIALES.md` §9. Lecture seule des ventes publiées ; protections M02
inchangées : authentification, rôle par action (`read` pour l'analyse et les vues personnelles, `export` pour le CSV),
contrôle d'organisation et d'espace (404 hors périmètre), CSRF (middleware) sur toute écriture de vue, limites de
corps. Aucune donnée n'est transmise à un service externe ; aucun paramètre n'est journalisé.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from src.analytics import sales as A
from src.analytics import saved_views as SV
from src.serve import web as W

router = APIRouter(prefix="/api")
READ = [Depends(W._require_workspace_read)]
EXPORT = [Depends(W._require_workspace_export)]
_ISO = r"^\d{4}-\d{2}-\d{2}$"


def _ws(space: str):
    c = W.ctx_or_404(space, need_data=False)
    if c.ws is None:
        raise HTTPException(409, {"code": "demonstration", "message": "Analyses des ventes indisponibles pour "
                                                                      "l'espace de démonstration."})
    return c.ws


def _err(exc: Exception) -> HTTPException:
    if isinstance(exc, (A.AnalyticsError, SV.ViewsError)):
        return HTTPException(exc.status, {"code": exc.code, "message": str(exc)})
    raise exc


def _params(period, start, end, compare, cstart, cend, store, product, q, unit, currency, measure, grain,
            dimension, sort, page, size, tq) -> Dict[str, Any]:
    return dict(period=period, start=start, end=end, compare=compare, cstart=cstart, cend=cend,
                stores=[s for s in (store or []) if s] or None, products=[p for p in (product or []) if p] or None,
                q=q or None, unit=unit or None, currency=currency or None, measure=measure, grain=grain,
                dimension=dimension, sort=sort, page=page, size=size, table_q=tq or None)


_P = dict(
    period=Query("last28", pattern="^(" + "|".join(A.PERIODS) + ")$"),
    start=Query(None, pattern=_ISO), end=Query(None, pattern=_ISO),
    compare=Query("previous", pattern="^(" + "|".join(A.COMPARES) + ")$"),
    cstart=Query(None, pattern=_ISO), cend=Query(None, pattern=_ISO),
    q=Query(None, max_length=120), unit=Query(None, max_length=120), currency=Query(None, max_length=120),
    measure=Query("quantity", pattern="^(quantity|revenue)$"), grain=Query("day", pattern="^(day|week|month)$"),
    dimension=Query("product", pattern="^(" + "|".join(A.DIMENSIONS) + ")$"),
    catalog_version=Query(None, max_length=80, pattern=r"^[A-Za-z0-9_-]+$"),
    sort=Query("contribution", pattern="^(" + "|".join(A.SORTS) + ")$"),
    tq=Query(None, max_length=120),
)


def _cat_filters(request: Request) -> Optional[Dict[str, List[str]]]:
    """Filtres de classification `cat_<dimension>=valeur` (répétables ; `__non_classe__` = non classés)."""
    out: Dict[str, List[str]] = {}
    for key in request.query_params.keys():
        if not key.startswith("cat_"):
            continue
        dim = key[4:]
        if dim not in A.CAT_DIMENSIONS:
            raise HTTPException(422, {"code": "dimension_inconnue", "message": "Classification inconnue."})
        vals = [v for v in request.query_params.getlist(key) if v]
        if len(vals) > A.MAX_CAT_VALUES or any(len(v) > 120 for v in vals):
            raise HTTPException(422, {"code": "filtre_trop_long", "message": f"{A.MAX_CAT_VALUES} valeurs au plus, "
                                                                            "120 caractères chacune."})
        if vals:
            out[dim] = vals
    return out or None


def _lists(store: Optional[List[str]], product: Optional[List[str]]):
    for v in (store or []) + (product or []):
        if len(v) > 120:
            raise HTTPException(422, {"code": "filtre_invalide", "message": "Identifiant trop long."})
    if len(store or []) > A.MAX_LIST or len(product or []) > A.MAX_LIST:
        raise HTTPException(422, {"code": "filtre_trop_long", "message": f"{A.MAX_LIST} valeurs au plus."})


@router.get("/spaces/{space}/analytics/sales", dependencies=READ)
def sales_analysis(space: str, request: Request, period: str = _P["period"], start: Optional[str] = _P["start"],
                   end: Optional[str] = _P["end"], compare: str = _P["compare"], cstart: Optional[str] = _P["cstart"],
                   cend: Optional[str] = _P["cend"], store: Optional[List[str]] = Query(None),
                   product: Optional[List[str]] = Query(None), q: Optional[str] = _P["q"],
                   unit: Optional[str] = _P["unit"], currency: Optional[str] = _P["currency"],
                   measure: str = _P["measure"], grain: str = _P["grain"], dimension: str = _P["dimension"],
                   sort: str = _P["sort"], page: int = Query(1, ge=1, le=100000), size: int = Query(50, ge=1, le=200),
                   tq: Optional[str] = _P["tq"], catalog_version: Optional[str] = _P["catalog_version"]):
    _lists(store, product)
    cats = _cat_filters(request)
    ws = _ws(space)
    try:
        return W._json_response(A.analyze(ws, **_params(period, start, end, compare, cstart, cend, store, product,
                                                          q, unit, currency, measure, grain, dimension, sort, page,
                                                          size, tq), catalog_version=catalog_version,
                                          cat_filters=cats))
    except A.AnalyticsError as exc:
        raise _err(exc)


@router.get("/spaces/{space}/analytics/sales/export.csv", dependencies=EXPORT)
def sales_export(space: str, request: Request, period: str = _P["period"], start: Optional[str] = _P["start"],
                 end: Optional[str] = _P["end"], compare: str = _P["compare"], cstart: Optional[str] = _P["cstart"],
                 cend: Optional[str] = _P["cend"], store: Optional[List[str]] = Query(None),
                 product: Optional[List[str]] = Query(None), q: Optional[str] = _P["q"],
                 unit: Optional[str] = _P["unit"], currency: Optional[str] = _P["currency"],
                 measure: str = _P["measure"], dimension: str = _P["dimension"], sort: str = _P["sort"],
                 tq: Optional[str] = _P["tq"], catalog_version: Optional[str] = _P["catalog_version"]):
    _lists(store, product)
    cats = _cat_filters(request)
    ws = _ws(space)
    try:
        p = _params(period, start, end, compare, cstart, cend, store, product, q, unit, currency, measure, "day",
                    dimension, sort, 1, 200, tq)
        p.pop("page"), p.pop("size"), p.pop("grain")
        p.update(catalog_version=catalog_version, cat_filters=cats)
        data, name = A.export_csv(ws, **p)
    except A.AnalyticsError as exc:
        raise _err(exc)
    return Response("\ufeff" + data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})


# ------------------------------------------------------------------------------------------------ vues enregistrées
class ViewBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=SV.MAX_NAME)
    params: Dict[str, Any]


class ViewPatch(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=SV.MAX_NAME)
    params: Optional[Dict[str, Any]] = None


def _who(request: Request):
    return W._actor(request), W._organization(request)


@router.get("/spaces/{space}/analytics/views", dependencies=READ)
def views_list(space: str, request: Request):
    _ws(space)
    user, org = _who(request)
    try:
        return {"views": SV.list_views(user, org, space), "limit": SV.MAX_VIEWS}
    except SV.ViewsError as exc:
        raise _err(exc)


@router.post("/spaces/{space}/analytics/views", dependencies=READ, status_code=201)
def views_create(space: str, body: ViewBody, request: Request):
    _ws(space)
    user, org = _who(request)
    try:
        return SV.create(user, org, space, body.name, body.params)
    except SV.ViewsError as exc:
        raise _err(exc)


@router.put("/spaces/{space}/analytics/views/{view_id}", dependencies=READ)
def views_update(space: str, view_id: str, body: ViewPatch, request: Request):
    _ws(space)
    user, org = _who(request)
    try:
        return SV.update(user, org, space, view_id, body.name, body.params)
    except SV.ViewsError as exc:
        raise _err(exc)


@router.delete("/spaces/{space}/analytics/views/{view_id}", dependencies=READ, status_code=204)
def views_delete(space: str, view_id: str, request: Request):
    _ws(space)
    user, org = _who(request)
    try:
        SV.delete(user, org, space, view_id)
    except SV.ViewsError as exc:
        raise _err(exc)
    return Response(status_code=204)
