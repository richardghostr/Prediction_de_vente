"""Modèles de référence (baselines).

Un modèle de ML n'a de valeur que s'il bat clairement ces références simples :
- `naive`          : dernière vente connue répétée.
- `seasonal_naive` : vente du même jour de la semaine précédente (t - 7).
- `weekday_mean`   : moyenne des N derniers mêmes jours de semaine.
- `ets`            : lissage exponentiel (Holt-Winters amorti, saisonnalité
                     hebdomadaire additive), ajusté série par série à chaque
                     origine sur la dernière année. Remplace Prophet : plus
                     simple, plus rapide, référence statistique classique.
Pour un jour t <= origine + 7, t - 7 est toujours dans l'historique.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.models.base import Forecaster


def _history_series(model: Forecaster, history: pd.DataFrame) -> pd.Series:
    s = model.spec
    idx = pd.MultiIndex.from_arrays([model._key(history), history[s.date_col]])
    return pd.Series(history[s.target].to_numpy(dtype=float), index=idx)


def _lookup(model: Forecaster, history: pd.DataFrame, future: pd.DataFrame, days: int) -> pd.Series:
    hist = _history_series(model, history)
    idx = pd.MultiIndex.from_arrays([model._key(future), future[model.spec.date_col] - pd.Timedelta(days=days)])
    return pd.Series(hist.reindex(idx).to_numpy(), index=future.index)


def _last_value(model: Forecaster, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
    s = model.spec
    last = history.dropna(subset=[s.target]).sort_values(s.date_col).groupby(model._key(history))[s.target].last()
    return pd.Series(model._key(future).map(last).to_numpy(dtype=float), index=future.index)


class NaiveForecaster(Forecaster):
    name = "naive"

    def predict(self, history, future):
        return _last_value(self, history, future).fillna(0.0)


class SeasonalNaiveForecaster(Forecaster):
    name = "seasonal_naive"

    def predict(self, history, future):
        pred = _lookup(self, history, future, 7)
        return pred.fillna(_last_value(self, history, future)).fillna(0.0)


class WeekdayMeanForecaster(Forecaster):
    name = "weekday_mean"

    def predict(self, history, future):
        weeks = int(self.params.get("weeks", 4))
        cols = [_lookup(self, history, future, 7 * k) for k in range(1, weeks + 1)]
        pred = pd.concat(cols, axis=1).mean(axis=1)
        return pred.fillna(_last_value(self, history, future)).fillna(0.0)


class ETSForecaster(Forecaster):
    name = "ets"

    def predict(self, history, future):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        s = self.spec
        window = int(self.params.get("fit_window_days", 365))
        fallback = SeasonalNaiveForecaster(self.spec).predict(history, future)
        out = pd.Series(np.nan, index=future.index)
        hkey, fkey = self._key(history), self._key(future)
        for key, fut in future.groupby(fkey):
            hist = history[hkey == key].sort_values(s.date_col)
            hist = hist[hist[s.date_col] > hist[s.date_col].max() - pd.Timedelta(days=window)]
            y = hist.set_index(s.date_col)[s.target].astype(float).asfreq("D")
            if len(y) < 28 or y.isna().all():
                continue
            y = y.interpolate(limit_direction="both")  # pour l'ajustement seulement
            if y.max() == 0:
                out.loc[fut.index] = 0.0
                continue
            steps = int((fut[s.date_col].max() - y.index.max()).days)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fitted = ExponentialSmoothing(
                        y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                        initialization_method="estimated",
                    ).fit()
                    fc = fitted.forecast(steps)
            except Exception:
                continue
            out.loc[fut.index] = fc.reindex(fut[s.date_col]).to_numpy()
        return out.fillna(fallback).clip(lower=0.0)
