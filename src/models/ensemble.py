"""Combinaison de prévisions : moyenne simple de plusieurs candidats.

Résultat classique et robuste (compétitions M3, M4, M5) : la moyenne de méthodes de natures
différentes (profil hebdomadaire, lissage exponentiel, modèle global) se trompe moins que
chacune, car leurs erreurs ne vont pas dans le même sens. Pas de poids appris : ils
seraient réglés sur la validation, qui doit rester une mesure honnête.

Mesuré sur Favorita (13 origines de validation) : 0,151 contre 0,158 pour le meilleur seul.

L'ensemble est un candidat comme les autres, soumis à la même règle de sélection (le plus
simple à tolérance près). Au backtest, sa prévision est la moyenne des prévisions déjà
calculées de ses membres, sur les mêmes lignes : aucun calcul refait, aucun écart possible.

M04-L05 (ML-05) : une ligne pour laquelle un membre s'abstient n'est pas moyennée sur les seuls membres restants
(ce serait un autre modèle) : l'ensemble s'abstient aussi. Une ligne dont un membre a utilisé un repli est
déclarée `repli_membre`, avec la méthode de chaque membre en source.
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.features.build import FeatureSpec
from src.forecasting import fallback as fb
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
        preds, traces = [], {}
        for n, m in self.members.items():
            preds.append(m.predict(history, future).reindex(future.index).astype(float))
            t = getattr(m, "last_fallback", None)
            traces[n] = t.reindex(future.index) if t is not None else fb.frame(future.index, "non_declare")
        out = pd.concat(preds, axis=1).mean(axis=1, skipna=False)
        self.last_fallback = member_trace(traces, out.isna().to_numpy(), future.index)
        return out

    @property
    def uses_planned_variables(self) -> bool:          # type: ignore[override]
        return any(getattr(m, "uses_planned_variables", False) for m in self.members.values())

    @property
    def recursive_beyond_horizon(self) -> bool:        # type: ignore[override]
        return any(getattr(m, "recursive_beyond_horizon", False) for m in self.members.values())

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "members": self.member_names}


def combine(preds: List[pd.DataFrame]) -> pd.DataFrame:
    """Moyenne de résultats de backtest (mêmes lignes : date, série, origine)."""
    keys = ["origin", "series_key", "h"]
    base = preds[0].drop(columns=["y_pred", "model"], errors="ignore").copy()
    idx = pd.MultiIndex.from_frame(base[keys])
    vals = [pd.Series(p["y_pred"].to_numpy(float), index=pd.MultiIndex.from_frame(p[keys])).reindex(idx).to_numpy()
            for p in preds]
    base["y_pred"] = np.mean(np.vstack(vals), axis=0)          # NaN si un membre s'abstient
    if all("fallback_method" in p.columns for p in preds):
        traces = {}
        for i, p in enumerate(preds):
            t = p[list(fb.COLUMNS)].set_axis(pd.MultiIndex.from_frame(p[keys])).reindex(idx)
            traces[str(p["model"].iloc[0]) if "model" in p.columns and len(p) else str(i)] = t.set_axis(base.index)
        tr = member_trace(traces, base["y_pred"].isna().to_numpy(), base.index)
        for c in fb.COLUMNS:
            base[c] = tr[c].to_numpy(object)
    return base


def member_trace(traces: Dict[str, pd.DataFrame], abstain: np.ndarray, index) -> pd.DataFrame:
    """Traçabilité d'une combinaison : `modele` si tous les membres ont prévu eux-mêmes, `abstention` si l'un
    s'abstient, `repli_membre` sinon ; source = méthode de chaque membre."""
    out = fb.frame(index)
    if not traces:
        return out
    meth = pd.DataFrame({n: t["fallback_method"].to_numpy(object) for n, t in traces.items()}, index=index)
    all_model = (meth == fb.MODEL).all(axis=1).to_numpy()
    src = meth.apply(lambda r: ", ".join(f"{n}={v}" for n, v in r.items()), axis=1)
    out.loc[~all_model, "fallback_method"] = "repli_membre"
    out.loc[~all_model, "fallback_source"] = src[~all_model]
    out.loc[~all_model, "fallback_motif"] = "au moins un membre a utilisé un repli"
    out.loc[abstain, "fallback_method"] = fb.ABSTAIN
    out.loc[abstain, "fallback_motif"] = "au moins un membre s'abstient : moyenne non calculée"
    from src.forecasting import calendar as cal_mod   # ML-55 : jour fermé déclaré pour tous les membres → fermeture
    closed = (meth == cal_mod.METHOD).all(axis=1).to_numpy()
    if closed.any():
        out.loc[closed, list(fb.COLUMNS)] = [cal_mod.METHOD, "calendrier d'activité", cal_mod.MOTIF]
    return out
