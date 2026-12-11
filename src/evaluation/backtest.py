"""Backtest à origine glissante, commun à tous les modèles.

Pour chaque origine o : le modèle reçoit l'historique (ventes <= o) et les
jours à prévoir o+1..o+H dont la cible est EFFACÉE ; seules les colonnes
autorisées (date, identifiants, variables connues à l'avance) sont transmises.
Il est donc matériellement impossible qu'une vente future soit utilisée.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.data.split import forecast_window
from src.features.build import FeatureSpec
from src.models.base import Forecaster


def allowed_future_columns(spec: FeatureSpec) -> List[str]:
    return [spec.date_col, *spec.series_cols, spec.target, *spec.known_future]


def backtest(model: Forecaster, panel: pd.DataFrame, origins, horizon: int,
             period_end, spec: FeatureSpec) -> pd.DataFrame:
    s = spec
    cols = allowed_future_columns(s)
    out = []
    for o in origins:
        first, last = forecast_window(o, horizon, period_end)
        history = panel[panel[s.date_col] <= o]
        mask = (panel[s.date_col] >= first) & (panel[s.date_col] <= last)
        truth = panel.loc[mask]
        if truth.empty:
            continue
        future = truth[cols].copy()
        future[s.target] = np.nan
        yhat = model.predict(history[[c for c in panel.columns if c != "split"]], future)
        res = truth[[s.date_col, *s.series_cols, *s.known_future]].copy()
        res["series_key"] = truth[s.series_cols].astype(str).agg(" / ".join, axis=1)
        res["origin"] = o
        res["h"] = (truth[s.date_col] - o).dt.days
        res["y_true"] = truth[s.target].to_numpy(float)
        res["y_pred"] = yhat.reindex(truth.index).to_numpy(float)
        out.append(res)
    df = pd.concat(out, ignore_index=True)
    if df["y_pred"].isna().any():
        raise RuntimeError(f"{model.name} : {int(df['y_pred'].isna().sum())} prévision(s) manquante(s)")
    return df
