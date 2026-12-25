"""Modèles globaux de gradient boosting (LightGBM, XGBoost).

Un seul modèle pour toutes les séries (les identifiants sont des features),
objectif de Poisson (ventes = comptages >= 0 avec des zéros ; prédit
directement la moyenne, sans transformation log à inverser ni correction de
biais).

Hyperparamètres : petite grille explicite (configs/pipeline.yaml) évaluée sur
les `inner_holdout_days` derniers jours du TRAIN avec early stopping. La
période de validation n'est donc pas utilisée pour régler le modèle : elle
reste réservée à la comparaison entre modèles. Le modèle est ensuite
ré-entraîné sur tout le train avec le nombre d'arbres retenu.
"""
from __future__ import annotations

import itertools
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.evaluation.metrics import wape
from src.features.build import FeatureSpec, build_features, feature_names, fit_encoders
from src.models.base import Forecaster


class GBMForecaster(Forecaster):
    uses_planned_variables = True
    recursive_beyond_horizon = True
    kind = "lightgbm"

    def __init__(self, spec: FeatureSpec, params: Dict[str, Any] | None = None, seed: int = 42,
                 inner_holdout_days: int = 56):
        params = dict(params or {})
        self.base_params = dict(params.get("params", {}))
        self.grid = dict(params.get("grid", {}))
        super().__init__(spec, params, seed)
        self.inner_holdout_days = inner_holdout_days
        self.best_params: Optional[Dict[str, Any]] = None
        self.best_iteration: Optional[int] = None
        self.grid_results: List[Dict[str, Any]] = []
        self.encoders: Dict[str, Any] = {}
        self.model = None
        self.feature_names = feature_names(spec)

    @property
    def name(self) -> str:  # type: ignore[override]
        return self.kind

    # --- estimator factory ----------------------------------------------------
    def _estimator(self, params: Dict[str, Any], early_stopping: bool):
        if self.kind == "lightgbm":
            from lightgbm import LGBMRegressor
            return LGBMRegressor(**params, random_state=self.seed, deterministic=True,
                                 force_row_wise=True, n_jobs=4, verbosity=-1)
        from xgboost import XGBRegressor
        extra = {"early_stopping_rounds": 100} if early_stopping else {}
        return XGBRegressor(**params, **extra, random_state=self.seed, n_jobs=4)

    def _fit_es(self, params, X_tr, y_tr, X_ho, y_ho):
        est = self._estimator(params, early_stopping=True)
        if self.kind == "lightgbm":
            import lightgbm as lgb
            from src.models.lgb_compat import eval_kwargs
            est.fit(X_tr, y_tr, **eval_kwargs(est, X_ho, y_ho), callbacks=[lgb.early_stopping(100, verbose=False)])
            best = int(est.best_iteration_ or params["n_estimators"])
        else:
            est.fit(X_tr, y_tr, eval_set=[(X_ho, y_ho)], verbose=False)
            best = int(est.best_iteration) + 1
        return est, max(best, 1)

    # --- training ---------------------------------------------------------------
    def _design(self, train: pd.DataFrame):
        s = self.spec
        X = build_features(train, s, self.encoders)
        y = train[s.target].astype(float)
        usable = y.notna() & X[f"lag_{max(s.lags)}"].notna()  # fin du préchauffage
        return X[usable], y[usable], train.loc[usable, s.date_col]

    def fit(self, train: pd.DataFrame) -> "GBMForecaster":
        t0 = time.time()
        self.encoders = fit_encoders(train, self.spec)
        X, y, dates = self._design(train)
        if self.best_params is None:
            cut = dates.max() - pd.Timedelta(days=self.inner_holdout_days)
            tr, ho = dates <= cut, dates > cut
            combos = [dict(zip(self.grid, v)) for v in itertools.product(*self.grid.values())] or [{}]
            best = None
            for combo in combos:
                params = {**self.base_params, **combo}
                est, n_iter = self._fit_es(params, X[tr], y[tr], X[ho], y[ho])
                score = wape(y[ho].to_numpy(), np.clip(est.predict(X[ho]), 0, None))
                self.grid_results.append({"params": combo, "best_iteration": n_iter, "holdout_WAPE": score})
                if best is None or score < best[0]:
                    best = (score, params, n_iter)
            _, self.best_params, self.best_iteration = best
        self.model = self._estimator({**self.best_params, "n_estimators": self.best_iteration}, early_stopping=False)
        self.model.fit(X, y)
        self.fit_seconds = round(time.time() - t0, 2)
        self.trained_through = str(dates.max().date())
        return self

    def refit(self, train: pd.DataFrame) -> "GBMForecaster":
        """Mêmes hyperparamètres et même nombre d'arbres, encodeurs ré-appris sur `train`."""
        return self.fit(train)

    # --- prediction -------------------------------------------------------------
    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        s = self.spec
        fut = future.copy()
        fut[s.target] = np.nan
        frame = pd.concat([history, fut], keys=["h", "f"])
        X = build_features(frame, s, self.encoders).loc["f"]
        pred = np.clip(self.model.predict(X.loc[future.index]), 0, None)
        return pd.Series(pred, index=future.index)

    def describe(self) -> Dict[str, Any]:
        imp = getattr(self.model, "feature_importances_", None)
        return {
            "name": self.name,
            "best_params": self.best_params,
            "best_iteration": self.best_iteration,
            "grid_results": self.grid_results,
            "n_features": len(self.feature_names),
            "feature_importance": (
                sorted(zip(self.feature_names, map(float, imp)), key=lambda t: -t[1]) if imp is not None else None
            ),
            "trained_through": getattr(self, "trained_through", None),
        }


class LightGBMForecaster(GBMForecaster):
    kind = "lightgbm"


class XGBoostForecaster(GBMForecaster):
    kind = "xgboost"
