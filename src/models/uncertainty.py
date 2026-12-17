"""Quantiles de prévision : « 90 % de chances que la demande ne dépasse pas X ».

Méthode (mesurée contre Poisson et un rapport global, voir docs/methodology.md) : on apprend,
sur les prévisions de VALIDATION du modèle retenu, la distribution du rapport réel / prévu par
tranche de niveau prévu. Les tranches s'adaptent à l'échelle (un produit à 2 unités/jour et un
autre à 2 000 n'ont pas la même dispersion relative). Les prévisions nulles ont leur propre
quantile (en unités). Deux tables : au jour, et à la semaine (somme des 7 jours d'une origine),
car une commande se décide souvent sur la semaine.

Le test sert ensuite à VÉRIFIER la promesse (couverture : part des cas où réel ≤ quantile),
jamais à étalonner.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import numpy as np
import pandas as pd

LEVELS = (0.1, 0.5, 0.9, 0.95)
N_BINS = 10
MIN_ROWS = 30
MIN_PER_BIN = 20       # au moins 20 cas par tranche : moins de tranches quand il y a peu de données


def weekly(preds: pd.DataFrame) -> pd.DataFrame:
    """Somme par série et par origine : la quantité d'une semaine de commande."""
    p = preds.dropna(subset=["y_true", "y_pred"])
    p = p[p["h"].isin(range(1, 8))]
    groups = p.groupby(["series_key", "origin"])
    complete = groups.filter(lambda g: len(g) == 7 and g["h"].nunique() == 7)
    return complete.groupby(["series_key", "origin"], as_index=False)[["y_true", "y_pred"]].sum()


def _fit(df: pd.DataFrame, levels: Iterable[float], n_bins: int) -> Optional[Dict[str, Any]]:
    df = df.dropna(subset=["y_true", "y_pred"])
    if len(df) < MIN_ROWS:
        return None
    y, p = df["y_true"].to_numpy(float), df["y_pred"].to_numpy(float)
    pos = p > 0
    zero = {str(a): float(np.quantile(y[~pos], a)) if (~pos).any() else 0.0 for a in levels}
    if pos.sum() < MIN_PER_BIN:
        return None  # insufficient positive forecasts: do not invent calibrated quantiles
    r = y[pos] / p[pos]
    n_bins = max(1, min(n_bins, int(pos.sum()) // MIN_PER_BIN))
    edges = np.unique(np.quantile(p[pos], np.linspace(0, 1, n_bins + 1))[1:-1])
    b = np.digitize(p[pos], edges)
    ratios = {str(a): [float(np.quantile(r[b == i], a)) if (b == i).any() else float(np.quantile(r, a))
                       for i in range(len(edges) + 1)] for a in levels}
    return {"edges": [float(e) for e in edges], "ratios": ratios,
            "fallback": {str(a): float(np.quantile(r, a)) for a in levels}, "zero": zero, "n": int(len(df))}


def fit_tables(preds: pd.DataFrame, levels: Iterable[float] = LEVELS, n_bins: int = N_BINS,
               source: str = "validation") -> Dict[str, Any]:
    """`preds` : series_key, origin, h, y_true, y_pred d'UN modèle (backtest)."""
    levels = tuple(levels)
    return {"levels": list(levels), "source": source, "method": "rapport réel/prévu par tranche de niveau",
            "day": _fit(preds, levels, n_bins), "week": _fit(weekly(preds), levels, n_bins)}


def quantile(table: Optional[Dict[str, Any]], pred, level: float) -> np.ndarray:
    """Quantile `level` pour des prévisions moyennes `pred` (unités), selon une table jour ou semaine."""
    p = np.asarray(pred, float)
    if not table:
        return np.full_like(p, np.nan)
    k = str(level)
    if k not in table["zero"]:
        raise KeyError(f"Niveau {level} non étalonné ({sorted(table['zero'])}).")
    if table["ratios"]:
        f = np.asarray(table["ratios"][k])[np.digitize(p, np.asarray(table["edges"]))]
    else:
        f = np.full_like(p, table["fallback"][k])
    return np.where(p > 0, np.maximum(p * f, 0.0), table["zero"][k])


def coverage(tables: Dict[str, Any], preds: pd.DataFrame) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Vérification sur des prévisions jamais vues (test) : couverture et perte pinball par niveau."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    frames = {"day": preds.dropna(subset=["y_true"]), "week": weekly(preds)}
    for lvl, df in frames.items():
        t = tables.get(lvl)
        if not t or df.empty:
            continue
        y = df["y_true"].to_numpy(float)
        out[lvl] = {}
        for a in tables["levels"]:
            q = quantile(t, df["y_pred"], a)
            out[lvl][str(a)] = {"coverage": float((y <= q).mean()),
                                "pinball": float(np.mean(np.maximum(a * (y - q), (a - 1) * (y - q)))),
                                "n": int(len(y))}
    return out
