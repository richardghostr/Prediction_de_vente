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
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.security import auth
from src.security.middleware import RequestBodyLimitMiddleware, SecurityHeadersMiddleware, SecurityMiddleware

from src.config import load_config
from src.data.load import DataValidationError
from src.inference.predict import forecast, load_forecaster
from src.models.published import PublishedRunUnreadable
from src.models.registry import get_run, load_json
from src.serve.schemas import ForecastRequest, ForecastResponse
from src.utils.logging import get_logger

logger = get_logger("serve.api")


@asynccontextmanager
async def _lifespan(_app):
    """Validate security/runtime settings before serving requests."""
    auth.validate_production_security_config()
    auth.initialize_database()
    settings = src.workspace.resources.training_settings()
    if settings.persistent_queue:
        from src.workspace.jobs import persistent_queue
        persistent_queue()
    from src.workspace.store import purge_leftovers
    purge_leftovers(auth.workspace_deletion_recorded)
    if os.environ.get("HORIZON_WARMUP", "1") != "0":
        from src.serve import service
        service.start_keeper()
    yield


app = FastAPI(title="API Horizon", version="3.1.0", docs_url=None, redoc_url=None, openapi_url=None,
              lifespan=_lifespan)

_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _loaded():
    """Charge (ou recharge si un nouveau run est apparu) le modèle courant."""
    cfg = load_config()
    try:
        run_dir = get_run(cfg, require_production=True)
    except (FileNotFoundError, PublishedRunUnreadable) as e:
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


@app.get("/health/live")
def liveness():
    return {"status": "ok"}


@app.get("/health/ready")
def readiness():
    """Minimal public readiness probe: never return build, queue, filesystem, or model details."""
    try:
        settings = src.workspace.resources.training_settings()
        from src.workspace.runtime import runtime_build_id
        from src.workspace.queue import TrainingQueue
        from src.workspace.store import workspaces_dir

        build_id = runtime_build_id()
        if settings.persistent_queue:
            from src.workspace.jobs import persistent_queue
            queue = persistent_queue()
        else:
            queue_path = workspaces_dir() / ".training-queue.sqlite"
            if not queue_path.is_file():
                return {"status": "ready"}
            queue = TrainingQueue(queue_path, max_pending=settings.max_queue_length,
                                  history_limit=settings.queue_history_limit)
        dispatcher = queue.dispatcher_status(expected_build_id=build_id)
        if (settings.persistent_queue and not dispatcher["ready"]) or (
                not settings.persistent_queue and dispatcher["available"] and dispatcher["persistent_mode"]):
            logger.warning("Readiness check failed: %s", dispatcher.get("reason", "runtime_not_ready"))
            raise HTTPException(status_code=503, detail={"status": "not_ready"})
        return {"status": "ready"}
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Application readiness check failed")
        raise HTTPException(status_code=503, detail={"status": "not_ready"}) from exc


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
    hist = hist.drop(columns=[c for c in ("unit", "currency") if c in hist and hist[c].isna().all()])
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
    # M04-L08 (ML-30) : valeur inconnue (prix absent) sérialisée null, jamais NaN ni 0
    rows, total = (f.astype(object).where(f.notna(), None) for f in (rows, total))
    return {"per_series": rows.to_dict("records"), "total": total.to_dict("records"),
            "warnings": res.warnings, "model_info": res.model_info}


# Application web and security endpoints are mounted on the same same-origin server.
from src.security.api import admin_router as security_admin_router, router as security_router  # noqa: E402
from src.serve.web import mount_ui, router as web_router  # noqa: E402

app.include_router(security_router)
app.include_router(security_admin_router)
app.include_router(web_router)
from src.serve.inventory_api import router as inventory_router  # noqa: E402  (M05-L09-B)
app.include_router(inventory_router)
from src.serve.analytics_api import router as analytics_router  # noqa: E402  (M06-L06)
app.include_router(analytics_router)
from src.serve.catalog_api import router as catalog_router  # noqa: E402  (M06-L09-BIS)
app.include_router(catalog_router)
from src.serve.admin_view import router as admin_view_router  # noqa: E402  (M06-L09, lectures seules)
app.include_router(admin_view_router)
mount_ui(app)
from src.serve.stable_reads import StableReadMiddleware  # noqa: E402
app.add_middleware(StableReadMiddleware)          # le plus interne : après l'authentification (M03-L06)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(RequestBodyLimitMiddleware)
app.add_middleware(SecurityMiddleware)
app.add_middleware(SecurityHeadersMiddleware)
if auth.trusted_hosts():
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=auth.trusted_hosts())
