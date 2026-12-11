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
from typing import Optional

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


def _ets_forecast(y: pd.Series, steps: int) -> Optional[np.ndarray]:
    """Ajuste Holt-Winters sur une série quotidienne et prévoit `steps` jours (None si échec)."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    if len(y) < 28 or y.isna().all():
        return None
    y = y.interpolate(limit_direction="both")  # pour l'ajustement seulement
    if y.max() == 0:
        return np.zeros(steps)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = ExponentialSmoothing(
                y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                initialization_method="estimated",
            ).fit()
            return np.asarray(fitted.forecast(steps), dtype=float)
    except Exception:
        return None


_POOL = None


def _pool(n_jobs: int):
    """Groupe de processus créé une fois puis réutilisé (le démarrage coûte plusieurs
    secondes sous Windows : le recréer à chaque origine annulerait le gain)."""
    global _POOL
    import atexit
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = (os.cpu_count() or 1) if n_jobs < 1 else n_jobs
    if _POOL is None or _POOL[1] != workers:
        if _POOL is not None:
            _POOL[0].shutdown()
        _POOL = (ProcessPoolExecutor(max_workers=workers), workers)
        atexit.register(_POOL[0].shutdown)
    return _POOL


class ETSForecaster(Forecaster):
    """Holt-Winters par série. Les séries sont indépendantes : au-delà de
    `parallel_min_series` séries, les ajustements sont répartis sur `n_jobs`
    processus (résultat identique, calcul plus rapide)."""
    name = "ets"

    def predict(self, history, future):
        s = self.spec
        window = int(self.params.get("fit_window_days", 365))
        fallback = SeasonalNaiveForecaster(self.spec).predict(history, future)
        out = pd.Series(np.nan, index=future.index)
        hkey, fkey = self._key(history), self._key(future)
        hist_by_key = dict(tuple(history.groupby(hkey)))
        tasks = []
        for key, fut in future.groupby(fkey):
            hist = hist_by_key.get(key)
            if hist is None:
                continue
            hist = hist.sort_values(s.date_col)
            hist = hist[hist[s.date_col] > hist[s.date_col].max() - pd.Timedelta(days=window)]
            y = hist.set_index(s.date_col)[s.target].astype(float).asfreq("D")
            steps = int((fut[s.date_col].max() - y.index.max()).days)
            tasks.append((fut, y, steps))

        n_jobs = int(self.params.get("n_jobs", -1))
        if len(tasks) >= int(self.params.get("parallel_min_series", 50)) and n_jobs != 1:
            ex, workers = _pool(n_jobs)
            results = list(ex.map(_ets_forecast, [y for _, y, _ in tasks], [st for _, _, st in tasks],
                                  chunksize=max(1, len(tasks) // (4 * workers))))
        else:
            results = [_ets_forecast(y, st) for _, y, st in tasks]

        for (fut, y, steps), fc in zip(tasks, results):
            if fc is None or steps < 1:
                continue
            idx = pd.date_range(y.index.max() + pd.Timedelta(days=1), periods=steps, freq="D")
            out.loc[fut.index] = pd.Series(fc, index=idx).reindex(fut[s.date_col]).to_numpy()
        return out.fillna(fallback).clip(lower=0.0)
