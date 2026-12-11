"""Compatibility shim: the UI historically imported `src.models.predictor`.

All inference now lives in `src.models.predict` (single code path shared by the
API and the Streamlit apps). This module only re-exposes it.
"""
from typing import Any, Dict, List, Optional

from src.models import predict as _predict

list_models = _predict.list_models
SUPPORTED_MODELS = _predict.SUPPORTED_MODELS


def predict(series: List[Dict[str, Any]], horizon: int = 7, model_name: str = "Auto") -> Dict[str, Any]:
    return _predict.predict_series(series, horizon=horizon, model_name=model_name)


def load_model_for(tag: str = "Auto") -> Dict[str, Any]:
    model, cfg = _predict.load_model(tag)
    if model is None:
        raise FileNotFoundError("No model artifact found")
    return {"model": model, "path": cfg["_model_path"], "config": cfg}


def get_model_path(tag: str = "Auto") -> Optional[str]:
    return _predict.get_model_path(tag)
