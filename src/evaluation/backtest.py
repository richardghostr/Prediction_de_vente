"""Backtest à origine glissante, commun à tous les modèles.

Pour chaque origine o : le modèle reçoit l'historique (ventes <= o) et les
jours à prévoir o+1..o+H dont la cible est EFFACÉE ; seules les colonnes
autorisées (date, identifiants, variables connues à l'avance) sont transmises.
Il est donc matériellement impossible qu'une vente future soit utilisée.

Variables « reportées » (`carried_forward`, ex. prix tiré des tickets de caisse) : leur valeur
future n'est pas connue au moment de prévoir. Elle est remplacée par la dernière valeur connue à
l'origine, exactement comme en production (`src.inference.predict`).
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from src.data.split import forecast_window
from src.features.build import FeatureSpec
from src.models.base import Forecaster
from src.data.keys import join_key
from src.forecasting.target import EVAL_TARGET


def allowed_future_columns(spec: FeatureSpec) -> List[str]:
    return [spec.date_col, *spec.series_cols, spec.target, *spec.known_future]


def backtest(model: Forecaster, panel: pd.DataFrame, origins, horizon: int,
             period_end, spec: FeatureSpec) -> pd.DataFrame:
    s = spec
    cols = allowed_future_columns(s)
    # M04-L01 : vérité = valeur d'évaluation (masque d'évaluation) si la cible a été préparée ; le modèle ne
    # voit jamais cette colonne.
    truth_col = EVAL_TARGET if EVAL_TARGET in panel.columns else s.target
    hidden = {"split", EVAL_TARGET}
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
        for c in getattr(s, "carried_forward", []):
            last = history.dropna(subset=[c]).sort_values(s.date_col).groupby(s.series_cols)[c].last()
            k = pd.MultiIndex.from_frame(future[s.series_cols]) if len(s.series_cols) > 1 else future[s.series_cols[0]]
            future[c] = last.reindex(k).to_numpy()
        yhat = model.predict(history[[c for c in panel.columns if c not in hidden]], future)
        res = truth[[s.date_col, *s.series_cols, *s.known_future]].copy()
        res["series_key"] = join_key(truth, s.series_cols)
        res["origin"] = o
        res["h"] = (truth[s.date_col] - o).dt.days
        res["y_true"] = truth[truth_col].to_numpy(float)
        res["y_pred"] = yhat.reindex(truth.index).to_numpy(float)
        out.append(res)
    df = pd.concat(out, ignore_index=True)
    if df["y_pred"].isna().any():
        raise RuntimeError(f"{model.name} : {int(df['y_pred'].isna().sum())} prévision(s) manquante(s)")
    return df


class ProductionDefaults:
    """Enveloppe d'un modèle : les variables connues à l'avance des jours prévus sont remplacées
    par ce que la production suppose SANS plan de l'entreprise (src.inference.predict) : dernier
    prix connu, aucune promotion. Sert à mesurer ce que coûte l'absence de plan, sur les mêmes
    origines et les mêmes lignes que le test."""

    def __init__(self, model: Forecaster, spec: FeatureSpec):
        self.model, self.spec = model, spec
        self.name = getattr(model, "name", "modèle") + " (sans plan)"

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        s, f = self.spec, future.copy()
        carried = set(getattr(s, "carried_forward", []))
        for c in s.known_future:
            if c in carried or c not in f:
                continue                      # déjà remplacée par le backtest
            if c == "price":
                last = history.dropna(subset=[c]).sort_values(s.date_col).groupby(s.series_cols)[c].last()
                k = pd.MultiIndex.from_frame(f[s.series_cols]) if len(s.series_cols) > 1 else f[s.series_cols[0]]
                f[c] = last.reindex(k).to_numpy()
            else:
                f[c] = 0.0
        return self.model.predict(history, f)
