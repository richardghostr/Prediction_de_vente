"""Règle Z1 : série bien observée et nulle → prévision 0 (M04-L12, `PROTOCOLE_L12.md` §2, D-M04-83).

À une origine, une série dont les `DAYS` derniers jours (origine comprise) sont TOUS observés et nuls reçoit
une prévision nulle sur tout l'horizon, tracée `zero_observe`. La règle cesse dès qu'une vente est observée
(elle est réévaluée à chaque origine, sur l'historique ≤ origine seulement).

Jamais appliquée :
- à une série qui a un seul jour inconnu (NaN, jour absent, rupture masquée) dans la fenêtre ;
- à une série qui a moins de `DAYS` jours d'historique (produit nouveau, magasin récent) ;
- à un produit sans historique : la règle ne lit que la série elle-même, jamais un autre produit ou magasin.

Mesure qui a conduit à l'adoption (règle fixée avant mesure) : faux positifs sur les séries toujours nulles 67 %
→ 0 % (graines A), aucune ligne d'un autre profil touchée, MAE non dégradée ; confirmé sur B et sur le scénario
« alimentaire » (`benchmark/l12_robustesse.json`).

La règle est portée par le modèle (`model.zero_rule`, posé par `make_model`) : un modèle entraîné avant L12 ne
la porte pas et n'est jamais modifié rétroactivement. Elle s'applique au même endroit en validation, à
l'étalonnage, au test, au suivi (`backtest`) et en production (`predict.forecast`).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import pandas as pd

from src.data.keys import join_key

METHOD = "zero_observe"
DAYS = 56
VERSION = 1


def from_config(cfg) -> Optional[Dict[str, Any]]:
    """Règle active sauf `forecasting.zero_rule: false` dans la configuration."""
    raw = getattr(cfg, "raw", None) or {}
    enabled = (raw.get("forecasting") or {}).get("zero_rule", True)
    return {"method": METHOD, "days": DAYS, "version": VERSION} if enabled else None


def zero_series(history: pd.DataFrame, series_cols: Sequence[str], date_col: str, target: str,
                origin, days: int = DAYS) -> set:
    """Clés des séries dont les `days` derniers jours ≤ origine sont tous observés et nuls."""
    o = pd.Timestamp(origin)
    lo = o - pd.Timedelta(days=days - 1)
    # la fenêtre suffit : `days` dates distinctes observées dans une fenêtre de `days` jours impliquent que la
    # série existait au premier jour de la fenêtre (historique d'au moins `days` jours)
    w = history[(history[date_col] >= lo) & (history[date_col] <= o) & history[target].notna()]
    if w.empty:
        return set()
    g = w.assign(_k=join_key(w, series_cols), _nz=(w[target].to_numpy(float) != 0)).groupby("_k", sort=False)
    agg = g.agg(n_days=(date_col, "nunique"), nonzero=("_nz", "any"))
    return set(agg.index[(agg["n_days"] >= days) & ~agg["nonzero"]])


def apply(rule: Optional[Dict[str, Any]], history: pd.DataFrame, future: pd.DataFrame, pred: pd.Series,
          trace: Optional[pd.DataFrame], series_cols: Sequence[str], date_col: str, target: str,
          origin=None) -> Tuple[pd.Series, Optional[pd.DataFrame], int]:
    """Applique la règle (si `rule`) : (prévisions, traçabilité, nombre de lignes mises à 0 par la règle)."""
    if not rule or future.empty:
        return pred, trace, 0
    from src.forecasting import fallback as fb
    o = fb.origin_of(future, date_col) if origin is None else pd.Timestamp(origin)
    zs = zero_series(history, series_cols, date_col, target, o, int(rule.get("days", DAYS)))
    if not zs:
        return pred, trace, 0
    rows = join_key(future, series_cols).isin(zs).to_numpy()
    if not rows.any():
        return pred, trace, 0
    pred = pred.copy()
    pred.loc[future.index[rows]] = 0.0
    if trace is not None:
        trace = trace.copy()
        trace.loc[future.index[rows], list(fb.COLUMNS)] = [
            METHOD, f"{int(rule.get('days', DAYS))} derniers jours observés, tous sans vente",
            "règle Z1 : vente nulle observée et constante"]
    return pred, trace, int(rows.sum())
