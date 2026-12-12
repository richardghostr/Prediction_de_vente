"""Routes de l'application web (`/api/...`) et service de l'interface (`/`).

Toutes les routes prennent l'identifiant d'espace (`demo` ou le slug d'une
entreprise). Les erreurs de données renvoient 422 avec un message lisible ;
une ressource absente renvoie 404 ; jamais de résultat de repli silencieux.
"""
from __future__ import annotations

import csv
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response
from pydantic import BaseModel, Field

from src.data.load import DataValidationError
from src.serve import service as svc
from src.workspace.ingest import FIELDS, ingest, set_exclusions, set_unreliable, suggest_mapping
from src.workspace.jobs import job_status, start_job
from src.workspace.store import create_workspace

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
router = APIRouter(prefix="/api")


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


# ---------------------------------------------------------------------------
# Espaces
# ---------------------------------------------------------------------------
class NewSpace(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)


@router.get("/spaces")
def spaces():
    return svc.list_spaces()


@router.post("/spaces", status_code=201)
def new_space(body: NewSpace):
    ws = create_workspace(body.name.strip())
    return {"id": ws.slug, "name": ws.name}


@router.get("/spaces/{space}")
def space_summary(space: str):
    return svc.summary(ctx_or_404(space, need_data=False))


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------
def _read_csv(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    head = path.open("rb").read(65536).decode("utf-8-sig", errors="replace")
    try:
        sep = csv.Sniffer().sniff(head.split("\n", 1)[0] + "\n", delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    return pd.read_csv(path, sep=sep, dtype=str, nrows=nrows, encoding="utf-8-sig", encoding_errors="replace")


def _pending(ws, upload_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", upload_id):
        raise HTTPException(400, "Identifiant de dépôt invalide.")
    hits = list((ws.path / "upload" / "_pending").glob(f"{upload_id}__*"))
    if not hits:
        raise HTTPException(404, "Fichier déposé introuvable : déposez-le à nouveau.")
    return hits[0]


@router.post("/spaces/{space}/upload")
async def upload(space: str, file: UploadFile = File(...)):
    ws = workspace_or_403(ctx_or_404(space, need_data=False))
    name = re.sub(r"[^\w.\-]", "_", file.filename or "ventes.csv")[:80]
    if not name.lower().endswith((".csv", ".txt")):
        raise HTTPException(415, "Format non pris en charge : exportez vos ventes en CSV.")
    d = ws.path / "upload" / "_pending"
    d.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    path = d / f"{uid}__{name}"
    with path.open("wb") as fh:
        while chunk := await file.read(1 << 20):
            fh.write(chunk)
    try:
        preview = _read_csv(path, nrows=200)
    except Exception as e:  # noqa: BLE001
        path.unlink(missing_ok=True)
        raise HTTPException(422, f"Lecture impossible : {e}")
    with path.open("rb") as fh:
        rows = max(0, sum(buf.count(b"\n") for buf in iter(lambda: fh.read(1 << 20), b"")) - 1)
    return {
        "upload_id": uid, "filename": name, "rows": rows, "size": path.stat().st_size,
        "columns": list(preview.columns), "preview": preview.head(8).fillna("").to_dict("records"),
        "mapping": suggest_mapping(list(preview.columns)),
        "fields": [{"key": k, "label": lbl, "required": req} for k, (lbl, req, _) in FIELDS.items()],
    }


class ImportBody(BaseModel):
    upload_id: str
    mapping: Dict[str, Optional[str]]
    missing_days: str = Field("zero", pattern="^(zero|unknown)$")
    holidays: str = Field("FR", pattern="^(FR|none)$")


@router.post("/spaces/{space}/import")
def do_import(space: str, body: ImportBody):
    c = ctx_or_404(space, need_data=False)
    ws = workspace_or_403(c)
    path = _pending(ws, body.upload_id)
    try:
        raw = _read_csv(path)
        res = ingest(ws, raw, body.mapping, missing_days=body.missing_days, holidays=body.holidays,
                     upload_name=path.name.split("__", 1)[1], upload_bytes=path.read_bytes())
    except (DataValidationError, ValueError) as e:
        raise HTTPException(422, str(e))
    path.unlink(missing_ok=True)
    svc.invalidate(space)
    q = res["quality"]
    return {"plan": {k: v for k, v in res["plan"].items() if k != "overrides"}, "stats": res["stats"],
            "notes": res["notes"], "corrupted": q["corrupted"], "inactive": q["inactive"],
            "collapsed": len(q.get("collapsed_periods", []))}


# ---------------------------------------------------------------------------
# Qualité, quarantaine, périodes non fiables
# ---------------------------------------------------------------------------
@router.get("/spaces/{space}/quality")
def quality(space: str):
    c = ctx_or_404(space)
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
    return {"period": q.get("period"), "rows": rows, "corrupted": q["corrupted"], "inactive": q["inactive"],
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


@router.put("/spaces/{space}/exclusions")
def put_exclusions(space: str, body: Exclusions):
    c = ctx_or_404(space)
    set_exclusions(workspace_or_403(c), body.keys)
    svc.invalidate(space)
    return {"excluded": body.keys}


class Unreliable(BaseModel):
    apply: bool


@router.put("/spaces/{space}/unreliable")
def put_unreliable(space: str, body: Unreliable):
    c = ctx_or_404(space)
    ws = workspace_or_403(c)
    set_unreliable(ws, ws.meta.get("proposed_unreliable", []) if body.apply else [])
    svc.invalidate(space)
    return {"applied": len(svc.get_ctx(space).cfg.data.unreliable_periods)}


# ---------------------------------------------------------------------------
# Entraînement
# ---------------------------------------------------------------------------
@router.post("/spaces/{space}/train", status_code=202)
def train(space: str):
    c = ctx_or_404(space)
    try:
        jid = start_job(c.config_path)
    except RuntimeError as e:
        raise HTTPException(409, str(e))
    return {"job": jid}


@router.get("/spaces/{space}/job")
def job(space: str):
    c = ctx_or_404(space)
    st = job_status(c.config_path)
    if st and st.get("state") == "done":
        svc.invalidate(space)
    return st or {}


# ---------------------------------------------------------------------------
# Tableau de bord, prévisions, séries
# ---------------------------------------------------------------------------
H = Query(7, ge=1, le=56)


@router.get("/spaces/{space}/dashboard")
def dashboard(space: str, horizon: int = H):
    return svc.dashboard(ctx_or_404(space, need_run=True), horizon)


@router.get("/spaces/{space}/forecasts")
def forecasts(space: str, horizon: int = H):
    return svc.forecast_table(ctx_or_404(space, need_run=True), horizon)


@router.get("/spaces/{space}/forecasts.csv")
def forecasts_csv(space: str, horizon: int = H):
    c = ctx_or_404(space, need_run=True)
    data = "﻿" + svc.export_csv(c, horizon)
    return Response(data, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="previsions_{space}_{horizon}j.csv"'})


@router.get("/spaces/{space}/series")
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


@router.post("/spaces/{space}/simulate")
def simulate(space: str, body: Simulation):
    c = ctx_or_404(space, need_run=True)
    plan = [{k: v for k, v in p.model_dump().items() if v is not None} for p in body.plan]
    try:
        return svc.series_detail(c, body.store, body.product, body.horizon, plan=plan or None)
    except KeyError as e:
        raise HTTPException(404, str(e))
    except (DataValidationError, ValueError) as e:
        raise HTTPException(422, str(e))


@router.get("/spaces/{space}/performance")
def performance(space: str, run: Optional[str] = None):
    try:
        return svc.performance(ctx_or_404(space, need_run=True), run)
    except KeyError as e:
        raise HTTPException(404, str(e))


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
