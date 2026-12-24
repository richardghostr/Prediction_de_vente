"""JSON strict des artefacts (M04-L01) : une valeur non finie devient `null`, jamais `NaN` ni `Infinity`.

Le motif d'une valeur indisponible est publié à côté (ex. `unavailable` dans `metrics.summarize`), jamais
encodé dans la valeur elle-même.
"""
from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd


def json_compatible(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_compatible(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_compatible(value.tolist())
    if isinstance(value, np.generic):
        return json_compatible(value.item())
    if value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def dumps_strict(obj: Any, **kw) -> str:
    kw.setdefault("ensure_ascii", False)
    return json.dumps(json_compatible(obj), allow_nan=False, default=str, **kw)
