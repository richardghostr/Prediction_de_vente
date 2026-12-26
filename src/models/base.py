"""Interface commune à tous les modèles de prévision.

Tous les modèles (baselines comprises) sont entraînés et évalués par le même
code (`src.evaluation.backtest`) : mêmes données, mêmes origines, mêmes
métriques. C'est ce qui rend la comparaison équitable.

- `fit(train)` : apprend sur un panel (toutes séries) dont la cible est connue.
- `predict(history, future)` : `history` contient les ventes connues jusqu'à
  l'origine ; `future` les jours à prévoir (cible vide, variables connues à
  l'avance renseignées). Renvoie une Series alignée sur `future.index`.
"""
from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from src.features.build import FeatureSpec
from src.data.keys import join_key


class Forecaster:
    name = "base"
    # M04-L07 : le modèle lit-il les variables planifiables des jours prévus (promotions…) ? Les modèles
    # statistiques n'en lisent aucune : un plan simulé n'a alors aucun effet, et l'application le dit.
    uses_planned_variables = False
    # M04-L08 : stratégie au-delà de l'horizon d'entraînement H. False (références, ETS, intermittents) : prévision
    # DIRECTE depuis la vraie origine sur tout l'horizon, en un appel, sans réinjection. True (modèles à décalages) :
    # blocs de H jours, prévisions réinjectées comme décalages seulement (`src.inference.predict.predict_path`).
    recursive_beyond_horizon = False

    def __init__(self, spec: FeatureSpec, params: Dict[str, Any] | None = None, seed: int = 42):
        self.spec = spec
        self.params = dict(params or {})
        self.seed = seed

    def fit(self, train: pd.DataFrame) -> "Forecaster":
        return self

    def refit(self, train: pd.DataFrame) -> "Forecaster":
        """Ré-entraîne sur plus de données avec les hyperparamètres déjà choisis."""
        return self.fit(train)

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "params": self.params}

    # helpers -----------------------------------------------------------------
    def _key(self, df: pd.DataFrame) -> pd.Series:
        return join_key(df, self.spec.series_cols)
