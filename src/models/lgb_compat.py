"""Réserve d'early stopping de LightGBM selon la version installée (M04-L05, ML-07).

LightGBM 4.7 (version verrouillée, `requirements.lock`) déprécie `eval_set=[(X, y)]` au profit de `eval_X`,
`eval_y` et `eval_sample_weight` ; il convertit lui-même la nouvelle forme en l'ancienne
(`sklearn._validate_eval_set_Xy`), donc l'apprentissage est identique. `requirements.txt` accepte encore
`lightgbm>=4.0` : la nouvelle forme n'est employée que si la signature de `fit` la propose. L'avertissement de
dépréciation n'est jamais filtré.
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, Optional


def supports_eval_xy(estimator) -> bool:
    try:
        return "eval_X" in inspect.signature(type(estimator).fit).parameters
    except (TypeError, ValueError):
        return False


def eval_kwargs(estimator, X, y, sample_weight: Optional[Any] = None) -> Dict[str, Any]:
    """Arguments de `fit` désignant UNE réserve (X, y, poids optionnels)."""
    if supports_eval_xy(estimator):
        out: Dict[str, Any] = {"eval_X": X, "eval_y": y}
        if sample_weight is not None:
            out["eval_sample_weight"] = [sample_weight]
        return out
    out = {"eval_set": [(X, y)]}
    if sample_weight is not None:
        out["eval_sample_weight"] = [sample_weight]
    return out
