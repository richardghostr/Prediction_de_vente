"""Combinaison de prévisions : moyenne simple de plusieurs candidats.

Résultat classique et robuste (compétitions M3, M4, M5) : la moyenne de méthodes de natures
différentes (profil hebdomadaire, lissage exponentiel, modèle global) se trompe moins que
chacune, car leurs erreurs ne vont pas dans le même sens. Pas de poids appris : ils
seraient réglés sur la validation, qui doit rester une mesure honnête.

Mesuré sur Favorita (13 origines de validation) : 0,151 contre 0,158 pour le meilleur seul.

L'ensemble est un candidat comme les autres, soumis à la même règle de sélection (le plus
simple à tolérance près). Au backtest, sa prévision est la moyenne des prévisions déjà
calculées de ses membres, sur les mêmes lignes : aucun calcul refait, aucun écart possible.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.features.build import FeatureSpec
from src.models.base import Forecaster

DEFAULT_MEMBERS = ["weekday_mean", "ets", "lightgbm"]


class EnsembleForecaster(Forecaster):
    name = "ensemble"

    def __init__(self, spec: FeatureSpec, params: Dict[str, Any] | None = None, seed: int = 42,
                 members: Dict[str, Forecaster] | None = None):
        super().__init__(spec, params, seed)
        self.member_names: List[str] = list(self.params.get("members") or DEFAULT_MEMBERS)
        self.members: Dict[str, Forecaster] = dict(members or {})

    def fit(self, train: pd.DataFrame) -> "EnsembleForecaster":
        for m in self.members.values():
            m.fit(train)
        return self

    def refit(self, train: pd.DataFrame) -> "EnsembleForecaster":
        self.members = {n: m.refit(train) for n, m in self.members.items()}
        return self

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        preds = [m.predict(history, future).reindex(future.index).astype(float) for m in self.members.values()]
        return pd.concat(preds, axis=1).mean(axis=1)

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "members": self.member_names}


def combine(preds: List[pd.DataFrame]) -> pd.DataFrame:
    """Moyenne de résultats de backtest (mêmes lignes : date, série, origine)."""
    keys = ["origin", "series_key", "h"]
    base = preds[0].drop(columns=["y_pred", "model"], errors="ignore").copy()
    idx = pd.MultiIndex.from_frame(base[keys])
    vals = [pd.Series(p["y_pred"].to_numpy(float), index=pd.MultiIndex.from_frame(p[keys])).reindex(idx).to_numpy()
            for p in preds]
    base["y_pred"] = np.mean(np.vstack(vals), axis=0)
    return base
