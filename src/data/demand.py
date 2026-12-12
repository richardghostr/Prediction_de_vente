"""Profil de demande de chaque série (classement de Syntetos et Boylan), calculé sur le train.

  ADI  = nombre moyen de jours entre deux ventes (1 = vend tous les jours)
  CV²  = variabilité des quantités vendues les jours de vente

                     CV² < 0,49            CV² ≥ 0,49
  ADI < 1,32         régulier (smooth)     irrégulier (erratic)
  ADI ≥ 1,32         intermittent          rare et par gros volumes (lumpy)

Plus « sparse » (moins de MIN_SALES jours de vente : pas assez pour juger) et « new » (série
absente du train). Pour les profils autres que « régulier », la prévision au jour est par nature
peu précise : on la lit à la semaine (mesuré : voir docs/methodology.md).
"""
from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd

ADI_CUT, CV2_CUT, MIN_SALES = 1.32, 0.49, 5
CLASSES = ("smooth", "erratic", "intermittent", "lumpy", "sparse", "new")
DAILY_OK = ("smooth",)          # profils dont la prévision se lit au jour


def classify_values(q: np.ndarray) -> Dict[str, float]:
    q = q[~np.isnan(q)]
    nz = q[q > 0]
    if len(nz) < MIN_SALES:
        return {"class": "sparse", "adi": float(len(q) / len(nz)) if len(nz) else float("inf"),
                "cv2": float("nan"), "sale_days": int(len(nz))}
    adi = len(q) / len(nz)
    cv2 = float((nz.std() / nz.mean()) ** 2)
    if adi < ADI_CUT:
        c = "smooth" if cv2 < CV2_CUT else "erratic"
    else:
        c = "intermittent" if cv2 < CV2_CUT else "lumpy"
    return {"class": c, "adi": float(adi), "cv2": cv2, "sale_days": int(len(nz))}


def classify(train: pd.DataFrame, series_cols: Iterable[str], date_col: str, target: str) -> pd.DataFrame:
    """Une ligne par série du train : classe, ADI, CV², jours de vente, volume."""
    cols = list(series_cols)
    rows = []
    for k, g in train.sort_values(date_col).groupby(cols):
        k = k if isinstance(k, tuple) else (k,)
        r = classify_values(g[target].to_numpy(float))
        r["series_key"] = " / ".join(map(str, k))
        r["volume"] = float(np.nansum(g[target].to_numpy(float)))
        rows.append(r)
    return pd.DataFrame(rows, columns=["series_key", "class", "adi", "cv2", "sale_days", "volume"])


def summary(table: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Part des séries et du volume par profil."""
    tot_n, tot_v = max(len(table), 1), table["volume"].sum() or 1.0
    g = table.groupby("class").agg(n=("series_key", "size"), volume=("volume", "sum"))
    return {c: {"n": int(r.n), "share_series": float(r.n / tot_n), "share_volume": float(r.volume / tot_v)}
            for c, r in g.iterrows()}


def to_json(table: pd.DataFrame) -> Dict[str, object]:
    return {"thresholds": {"adi": ADI_CUT, "cv2": CV2_CUT, "min_sales": MIN_SALES},
            "series": {r.series_key: r["class"] for _, r in table.iterrows()},
            "summary": summary(table)}
