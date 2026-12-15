"""API REST de prévision (FastAPI). Même code que la CLI et l'interface :
`src.inference.predict.forecast`. Aucune prévision de repli silencieuse : si le
modèle est absent ou les données invalides, l'API renvoie une erreur explicite.

    uvicorn src.serve.api:app --port 8000      # interface : http://localhost:8000

    GET  /health      état et run chargé
    GET  /model-info  modèle retenu, règle de sélection, métriques validation et test
    GET  /metrics     métriques de tous les candidats (validation et test)
    POST /predict     prévision multi-séries
"""
from __future__ import annotations

import os
import threading
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

import src.workspace.resources

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.gzip import GZipMiddleware

from src.config import load_config
from src.data.load import DataValidationError
from src.inference.predict import forecast, load_forecaster
from src.models.registry import get_run, load_json
from src.serve.schemas import ForecastRequest, ForecastResponse
from src.utils.logging import get_logger

logger = get_logger("serve.api")


@asynccontextmanager
async def _lifespan(_app):
    """Au démarrage : préparation en arrière-plan des pages de tous les espaces, pour que la
    première visite soit immédiate (désactivable : HORIZON_WARMUP=0, utilisé par les tests).
    Termine aussi les suppressions d'espaces interrompues (fichiers qui étaient bloqués)."""
    from src.workspace.store import purge_leftovers
    purge_leftovers()
    if os.environ.get("HORIZON_WARMUP", "1") != "0":
        from src.serve import service
        service.start_keeper()
    yield


app = FastAPI(title="API de prévision des ventes", version="3.0.0", lifespan=_lifespan)

_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _loaded():
    """Charge (ou recharge si un nouveau run est apparu) le modèle courant."""
    cfg = load_config()
    try:
        run_dir = get_run(cfg)
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    with _lock:
        if _cache.get("run_dir") != run_dir:
            model, run, path = load_forecaster(cfg, run_dir.name)
            _cache.update(run_dir=run_dir, model=model, run=run, path=path, cfg=cfg)
            logger.info("modèle chargé : %s", path)
        return _cache


def _report(run: Dict[str, Any], cfg) -> Optional[Dict[str, Any]]:
    p = cfg.reports_dir / run["run_id"] / "metrics_test.json"
    return load_json(p) if p.exists() else None


@app.get("/health")
def health():
    try:
        c = _loaded()
    except HTTPException as e:
        return {"status": "no_model", "detail": e.detail}
    return {"status": "ok", "run_id": c["run"]["run_id"], "model": c["run"]["selected"],
            "artifact": c["path"].name}


@app.get("/model-info")
def model_info():
    c = _loaded()
    run, cfg = c["run"], c["cfg"]
    val = load_json(c["run_dir"] / "validation_metrics.json")[run["selected"]]
    test = _report(run, cfg)
    return {
        "run_id": run["run_id"], "model": run["selected"], "stage": run.get("stage"),
        "artifact": c["path"].name, "spec": run["spec"], "periods": run["periods"],
        "selection": load_json(c["run_dir"] / "selection.json"),
        "validation": val.get("overall", val),
        "test": (test["results"][run["selected"]].get("overall") if test else None),
        "excluded_series": run.get("excluded_series"),
        "versions": run.get("versions"),
    }


@app.get("/metrics")
def metrics():
    c = _loaded()
    val = load_json(c["run_dir"] / "validation_metrics.json")
    test = _report(c["run"], c["cfg"])
    out = {}
    for name, v in val.items():
        out[name] = {"validation": v.get("overall", v),
                     "test": test["results"][name].get("overall") if test and name in test["results"] else None}
    return {"run_id": c["run"]["run_id"], "selected": c["run"]["selected"], "candidates": out}


@app.post("/predict", response_model=ForecastResponse)
def predict(req: ForecastRequest):
    c = _loaded()
    hist = pd.DataFrame([r.model_dump() for r in req.records])
    fut = pd.DataFrame([r.model_dump() for r in req.future]) if req.future else None
    if fut is not None:
        fut = fut.dropna(axis=1, how="all")
    try:
        res = forecast(hist, req.horizon, fut, cfg=c["cfg"], model=c["model"], run=c["run"])
    except (DataValidationError, ValueError) as e:
        raise HTTPException(422, str(e))
    cfg = c["cfg"]
    rows = res.per_series.rename(columns={f"{cfg.data.target}_pred": "quantity_pred"})
    total = res.total.rename(columns={f"{cfg.data.target}_pred": "quantity_pred"})
    return {"per_series": rows.to_dict("records"), "total": total.to_dict("records"),
            "warnings": res.warnings, "model_info": res.model_info}


# Application web (interface + routes /api) : voir src/serve/web.py
from src.serve.web import mount_ui, router as web_router  # noqa: E402

app.include_router(web_router)
mount_ui(app)
# réponses JSON compressées (le tableau des prévisions passe de plusieurs Mo à quelques centaines de Ko)
app.add_middleware(GZipMiddleware, minimum_size=1024)

# Optional single-operator gate covers API, docs and static UI.
from src.serve.access import OperatorAccess

app.add_middleware(OperatorAccess)
