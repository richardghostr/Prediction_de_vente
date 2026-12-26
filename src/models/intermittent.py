"""Modèles de demande intermittente : Croston, SBA, TSB (M04-L05).

Prévision plate sur tout l'horizon (niveau moyen par jour), mise à jour sur les jours OBSERVÉS seulement : un jour
inconnu (vide, fermé, rupture masquée) n'est ni une vente nulle ni une vente ; il est sauté. L'intervalle entre deux
ventes est donc compté en jours observés.

Notations : y_t vente observée, α (lissage de la taille et de l'intervalle / de la probabilité), β (taille, TSB).

- Croston (1972) : à chaque vente (y_t > 0), taille z ← z + α (y_t − z), intervalle p ← p + α (q − p), q = nombre
  de jours observés depuis la vente précédente (elle comprise) ; rien ne change un jour sans vente.
  Prévision z / p.
- SBA, Syntetos & Boylan (2005) : correction du biais de Croston, (1 − α/2) · z / p.
- TSB, Teunter, Syntetos & Babai (2011) : probabilité de vente π mise à jour CHAQUE jour observé,
  π ← π + α (1{y_t > 0} − π) ; taille z ← z + β (y_t − z) les jours de vente. Prévision π · z. Contrairement à
  Croston, la prévision baisse pendant une longue période sans vente (obsolescence).

Initialisation (identique pour les trois) : z₀ = première vente observée, p₀ = q₀ = rang (en jours observés) de cette
première vente, π₀ = 1 / q₀ ; les mises à jour commencent à la vente suivante.

Historique court : moins de `min_observed` jours observés dans la fenêtre, ou une seule vente → repli explicable
(`src.forecasting.fallback`) ; aucune vente sur au moins `min_observed` jours observés → zéro justifié.
Paramètres fixes (α = β = 0,1, valeurs usuelles de la littérature), jamais réglés sur le test.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from src.forecasting import fallback as fb
from src.models.base import Forecaster


def croston_state(y: np.ndarray, alpha: float) -> Optional[Tuple[float, float]]:
    """(z, p) après passage sur les valeurs observées `y` (sans NaN) ; None si moins de 2 ventes."""
    nz = np.flatnonzero(y > 0)
    if len(nz) < 2:
        return None
    z, p = float(y[nz[0]]), float(nz[0] + 1)
    for prev, cur in zip(nz[:-1], nz[1:]):
        z += alpha * (float(y[cur]) - z)
        p += alpha * (float(cur - prev) - p)
    return z, p


def tsb_state(y: np.ndarray, alpha: float, beta: float) -> Optional[Tuple[float, float]]:
    """(π, z) après passage sur les valeurs observées `y` (sans NaN) ; None si moins de 2 ventes."""
    nz = np.flatnonzero(y > 0)
    if len(nz) < 2:
        return None
    z, pi = float(y[nz[0]]), 1.0 / float(nz[0] + 1)
    for v in y[nz[0] + 1:]:
        if v > 0:
            z += beta * (float(v) - z)
            pi += alpha * (1.0 - pi)
        else:
            pi -= alpha * pi
    return pi, z


class _Intermittent(Forecaster):
    method = "croston"

    def _level(self, y: np.ndarray) -> Optional[float]:
        a = float(self.params.get("alpha", 0.1))
        if self.method == "tsb":
            st = tsb_state(y, a, float(self.params.get("beta", 0.1)))
            return None if st is None else st[0] * st[1]
        st = croston_state(y, a)
        if st is None:
            return None
        f = st[0] / st[1]
        return f * (1 - a / 2) if self.method == "sba" else f

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        s = self.spec
        window = int(self.params.get("fit_window_days", 365))
        min_obs = int(self.params.get("min_observed", 28))
        o = fb.origin_of(future, s.date_col)
        past = history[(history[s.date_col] <= o) & (history[s.date_col] > o - pd.Timedelta(days=window))]
        past = past[past[s.target].notna()].sort_values(s.date_col)
        values = {k: g[s.target].to_numpy(float) for k, g in past.groupby(self._key(past), sort=False)}
        pred = pd.Series(np.nan, index=future.index)
        motifs = {}
        fkey = self._key(future)
        for key in fkey.unique():
            y = values.get(key)
            if y is None or len(y) < min_obs:
                motifs[key] = (f"{self.name} non ajusté : {0 if y is None else len(y)} jour(s) observé(s) sur "
                               f"{window} (minimum {min_obs})")
                continue
            if not (y > 0).any():
                pred[(fkey == key).to_numpy()] = 0.0          # zéro justifié : aucune vente sur des jours observés
                continue
            lv = self._level(y)
            if lv is None or not np.isfinite(lv):
                motifs[key] = f"{self.name} non ajusté : une seule vente observée dans la fenêtre"
                continue
            pred[(fkey == key).to_numpy()] = max(lv, 0.0)
        trace = fb.frame(future.index)
        miss = pred.isna().to_numpy()
        if miss.any():
            for key, motif in motifs.items():
                rows = (fkey == key).to_numpy()
                rp, rt = fb.resolve(history[history[s.date_col] <= o], future, rows, s.series_cols, s.date_col,
                                    s.target, motif, units=getattr(self, "series_units", None))
                pred[rows] = rp[rows]
                trace.loc[rows] = rt.loc[rows].to_numpy()
        self.last_fallback = trace
        return pred


class CrostonForecaster(_Intermittent):
    name = "croston"
    method = "croston"


class SBAForecaster(_Intermittent):
    name = "sba"
    method = "sba"


class TSBForecaster(_Intermittent):
    name = "tsb"
    method = "tsb"
