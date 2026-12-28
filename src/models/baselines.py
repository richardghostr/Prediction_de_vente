"""Modèles de référence (baselines).

Un modèle de ML n'a de valeur que s'il bat clairement ces références simples :
- `naive`          : dernière vente OBSERVÉE répétée.
- `seasonal_naive` : vente du même jour de la semaine, dans la dernière semaine observable à l'origine.
- `weekday_mean`   : moyenne des N dernières semaines observables, même jour de la semaine.
- `ets`            : lissage exponentiel (Holt-Winters amorti, saisonnalité hebdomadaire additive), ajusté série
                     par série à chaque origine sur la dernière année.

M04-L05 :
- horizons longs (ML-25) : pour un jour t à h jours de l'origine, les semaines lues sont t − 7k avec
  k ≥ ⌈h/7⌉ (dernière semaine antérieure ou égale à l'origine) ; un même jour de semaine inconnu est remplacé
  par celui de la semaine observée précédente (au plus `SEASONAL_LOOKBACK` semaines), jamais par une autre
  journée ni par 0 ;
- séries sans information utilisable (ML-05) : repli explicable de `src.forecasting.fallback` (historique
  de la série, même produit dans d'autres magasins) ou abstention (NaN) ; chaque ligne déclare sa méthode dans
  `self.last_fallback` ;
- ETS (ML-26) : ajusté seulement si la fenêtre compte assez de jours observés ; tout échec (exception, non-
  convergence, prévision non finie) est tracé ; ML-27 : processus parallèles bornés par la RAM disponible.
"""
from __future__ import annotations

import warnings
from typing import Optional, Union

import numpy as np
import pandas as pd

from src.forecasting import fallback as fb
from src.models.base import Forecaster

SEASONAL_LOOKBACK = 4          # semaines remontées au-delà de ⌈h/7⌉ pour trouver un même jour observé
ETS_MIN_OBSERVED = 56          # 8 semaines observées : ≥ 4 fois les ~14 paramètres et états initiaux estimés
ETS_MIN_SHARE = 0.5            # au plus la moitié de la fenêtre interpolée
ETS_WORKER_MIB = 160           # coût mémoire mesuré d'un processus ETS (M04-L05, voir RAPPORT_L05)
ETS_RAM_RESERVE_MIB = 1024     # mémoire laissée libre au reste de la machine


def _history_series(model: Forecaster, history: pd.DataFrame) -> pd.Series:
    s = model.spec
    idx = pd.MultiIndex.from_arrays([model._key(history), history[s.date_col]])
    return pd.Series(history[s.target].to_numpy(dtype=float), index=idx)


def _origin(model: Forecaster, future: pd.DataFrame) -> pd.Timestamp:
    return fb.origin_of(future, model.spec.date_col)


def _past(model: Forecaster, history: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    return history[history[model.spec.date_col] <= origin]


def _weeks_back(model: Forecaster, future: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    """k0 = ⌈h/7⌉ : la plus récente semaine dont le même jour est antérieur ou égal à l'origine."""
    h = (future[model.spec.date_col] - origin).dt.days.to_numpy()
    return np.maximum(1, -(-h // 7))


def _week_values(model: Forecaster, history: pd.DataFrame, future: pd.DataFrame, k: np.ndarray) -> np.ndarray:
    return _week_lookup(model, history, future, [k])[0]


def _week_lookup(model: Forecaster, history: pd.DataFrame, future: pd.DataFrame, ks) -> list:
    """Valeurs du même jour `k` semaines plus tôt, pour chaque `k` de `ks`, en une seule indexation (M05-L10-BIS,
    STK-23). Seuls les jours réellement lus (entre le plus ancien et le plus récent jour visé) sont indexés : la
    recherche `reindex` ne consulte que ces jours, le résultat est donc identique à une indexation de tout
    l'historique (clé série × jour unique, garantie M03), pour un coût indépendant de la profondeur d'historique."""
    s = model.spec
    fdates = future[s.date_col]
    days = [fdates - pd.to_timedelta(7 * k, unit="D") for k in ks]
    dc = history[s.date_col]
    if len(fdates):
        lo, hi = min(d.min() for d in days), max(d.max() for d in days)
        history = history[(dc >= lo) & (dc <= hi)]
    else:
        history = history.iloc[:0]
    hist = _history_series(model, history)
    fkey = model._key(future)
    return [hist.reindex(pd.MultiIndex.from_arrays([fkey, d])).to_numpy(dtype=float) for d in days]


def _last_value(model: Forecaster, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
    s = model.spec
    last = history.dropna(subset=[s.target]).sort_values(s.date_col).groupby(model._key(history))[s.target].last()
    return pd.Series(model._key(future).map(last).to_numpy(dtype=float), index=future.index)


def _with_fallback(model: Forecaster, history: pd.DataFrame, future: pd.DataFrame, pred: pd.Series,
                   motif: str) -> pd.Series:
    """Lignes sans prévision du modèle : repli explicable ou abstention ; trace dans `model.last_fallback`."""
    s = model.spec
    missing = pred.isna().to_numpy()
    trace = fb.frame(future.index)
    if missing.any():
        rp, rt = fb.resolve(history, future, missing, s.series_cols, s.date_col, s.target, motif,
                            units=getattr(model, "series_units", None))
        pred = pred.where(~missing, rp)
        trace.loc[missing] = rt.loc[missing].to_numpy()
    model.last_fallback = trace
    return pred


class NaiveForecaster(Forecaster):
    name = "naive"

    def predict(self, history, future):
        o = _origin(self, future)
        past = _past(self, history, o)
        return _with_fallback(self, past, future, _last_value(self, past, future),
                              "aucun jour observé pour cette série avant l'origine")


class SeasonalNaiveForecaster(Forecaster):
    name = "seasonal_naive"

    def predict(self, history, future):
        o = _origin(self, future)
        past = _past(self, history, o)
        k0 = _weeks_back(self, future, o)
        pred = np.full(len(future), np.nan)
        for vals in _week_lookup(self, past, future, [k0 + j for j in range(SEASONAL_LOOKBACK)]):
            # semaine observable la plus récente d'abord
            take = np.isnan(pred) & ~np.isnan(vals)
            pred[take] = vals[take]
        return _with_fallback(self, past, future, pd.Series(pred, index=future.index),
                              f"même jour de semaine inconnu sur les {SEASONAL_LOOKBACK} dernières semaines "
                              "observables")


class WeekdayMeanForecaster(Forecaster):
    name = "weekday_mean"

    def predict(self, history, future):
        weeks = int(self.params.get("weeks", 4))
        o = _origin(self, future)
        past = _past(self, history, o)
        k0 = _weeks_back(self, future, o)
        vals = np.column_stack(_week_lookup(self, past, future, [k0 + j for j in range(weeks)]))
        n = (~np.isnan(vals)).sum(axis=1)
        with np.errstate(invalid="ignore"):
            pred = np.where(n > 0, np.nansum(vals, axis=1) / np.maximum(n, 1), np.nan)
        return _with_fallback(self, past, future, pd.Series(pred, index=future.index),
                              f"même jour de semaine inconnu sur les {weeks} dernières semaines observables")


# --------------------------------------------------------------------------- ETS
EtsResult = Union[np.ndarray, str, None]


def _ets_forecast(y: pd.Series, steps: int) -> EtsResult:
    """Ajuste Holt-Winters sur une série quotidienne et prévoit `steps` jours.

    Renvoie la prévision, ou un motif (str) quand l'ajustement est écarté (non-convergence, prévision non finie),
    ou None si l'ajustement lève une exception. Les jours inconnus sont interpolés linéairement entre jours
    observés POUR L'AJUSTEMENT SEULEMENT (Holt-Winters exige une grille régulière) ; l'appelant a vérifié qu'ils
    sont minoritaires (`ETS_MIN_SHARE`)."""
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = y.interpolate(limit_direction="both")
    if float(y.max()) == 0.0:
        return np.zeros(steps)                     # zéro justifié : uniquement des ventes nulles observées
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitted = ExponentialSmoothing(
                y, trend="add", damped_trend=True, seasonal="add", seasonal_periods=7,
                initialization_method="estimated",
            ).fit()
            fc = np.asarray(fitted.forecast(steps), dtype=float)
    except Exception:                              # noqa: BLE001 - tracé par l'appelant (« échec de l'ajustement »)
        return None
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        return "ajustement ETS non convergé"
    if not np.isfinite(fc).all():
        return "ajustement ETS : prévision non finie"
    return fc


_POOL = None


def ets_workers(n_jobs: int, n_tasks: int, available: Optional[int] = None) -> int:
    """Processus ETS autorisés (ML-27) : demande (`n_jobs` < 1 → nombre de cœurs), bornée par le nombre de séries
    et par la RAM disponible (réserve `ETS_RAM_RESERVE_MIB`, `ETS_WORKER_MIB` par processus). RAM non mesurable :
    au plus 2 processus."""
    import os
    wanted = (os.cpu_count() or 1) if n_jobs < 1 else int(n_jobs)
    if available is None:
        from src.utils.memory import available_bytes
        available = available_bytes()
    if available is None:
        by_ram = 2
    else:
        by_ram = int((available / 2 ** 20 - ETS_RAM_RESERVE_MIB) // ETS_WORKER_MIB)
    return max(1, min(wanted, n_tasks, by_ram))


def _pool(workers: int):
    """Groupe de processus créé une fois puis réutilisé (le démarrage coûte plusieurs secondes sous Windows) ;
    recréé plus petit si la RAM disponible a baissé, réutilisé tel quel s'il est déjà assez petit."""
    global _POOL
    import atexit
    from concurrent.futures import ProcessPoolExecutor

    if _POOL is not None and _POOL[1] <= workers:
        return _POOL
    if _POOL is not None:
        _POOL[0].shutdown()
    _POOL = (ProcessPoolExecutor(max_workers=workers), workers)
    atexit.register(_POOL[0].shutdown)
    return _POOL


class ETSForecaster(Forecaster):
    """Holt-Winters par série. Les séries sont indépendantes : au-delà de `parallel_min_series` séries, les
    ajustements sont répartis sur des processus (résultat identique), en nombre borné par la RAM."""
    name = "ets"

    def predict(self, history, future):
        s = self.spec
        window = int(self.params.get("fit_window_days", 365))
        o = _origin(self, future)
        past = _past(self, history, o)
        past = past[past[s.date_col] > o - pd.Timedelta(days=window)]
        out = pd.Series(np.nan, index=future.index)
        motifs = pd.Series(None, index=future.index, dtype=object)
        hkey, fkey = self._key(past), self._key(future)
        hist_by_key = dict(tuple(past.groupby(hkey)))
        tasks = []
        for key, fut in future.groupby(fkey):
            hist = hist_by_key.get(key)
            obs = hist[hist[s.target].notna()] if hist is not None else None
            if obs is None or obs.empty:
                motifs.loc[fut.index] = "ETS non ajusté : aucun jour observé dans la fenêtre"
                continue
            y = obs.set_index(s.date_col)[s.target].astype(float).sort_index()
            y = y.reindex(pd.date_range(y.index.min(), o, freq="D"))
            n_obs, span = int(y.notna().sum()), len(y)
            if n_obs < ETS_MIN_OBSERVED or n_obs < ETS_MIN_SHARE * span:
                motifs.loc[fut.index] = (f"ETS non ajusté : {n_obs} jour(s) observé(s) sur {span} (minimum "
                                         f"{ETS_MIN_OBSERVED} et au moins {ETS_MIN_SHARE:.0%} de la fenêtre)")
                continue
            steps = int((fut[s.date_col].max() - o).days)
            tasks.append((fut, y, steps))

        n_jobs = int(self.params.get("n_jobs", -1))
        workers = ets_workers(n_jobs, len(tasks)) if n_jobs != 1 else 1
        self.last_workers = workers
        if len(tasks) >= int(self.params.get("parallel_min_series", 50)) and workers > 1:
            ex, w = _pool(workers)
            results = list(ex.map(_ets_forecast, [y for _, y, _ in tasks], [st for _, _, st in tasks],
                                  chunksize=max(1, len(tasks) // (4 * w))))
        else:
            results = [_ets_forecast(y, st) for _, y, st in tasks]

        for (fut, y, steps), fc in zip(tasks, results):
            if fc is None:
                motifs.loc[fut.index] = "échec de l'ajustement ETS (exception)"
                continue
            if isinstance(fc, str):
                motifs.loc[fut.index] = fc
                continue
            idx = pd.date_range(o + pd.Timedelta(days=1), periods=steps, freq="D")
            out.loc[fut.index] = np.clip(pd.Series(fc, index=idx).reindex(fut[s.date_col]).to_numpy(), 0.0, None)

        # repli : naïve saisonnière de la série (avec ses propres replis), motif ETS conservé
        trace = fb.frame(future.index)
        miss = out.isna().to_numpy()
        if miss.any():
            sn = SeasonalNaiveForecaster(self.spec, self.params, self.seed)
            sub = future.loc[miss]
            sp = sn.predict(history, sub)
            st = sn.last_fallback
            own = (st["fallback_method"] == fb.MODEL).to_numpy()
            st.loc[own, "fallback_method"] = fb.OWN
            st.loc[own, "fallback_source"] = "naïve saisonnière de la série (dernier même jour de semaine observé)"
            m = motifs.loc[sub.index].fillna("ETS non ajusté")
            prev = st["fallback_motif"]
            st["fallback_motif"] = np.where(prev.isna(), m, m + " ; " + prev.astype(str))
            out.loc[sub.index] = sp.to_numpy()
            trace.loc[sub.index] = st.to_numpy()
        self.last_fallback = trace
        return out
