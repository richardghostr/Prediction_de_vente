"""Valeurs extrêmes : statistiques robustes par série, sans suppression ni winsorisation automatiques.

- Par série (magasin × produit), sur les quantités journalières observées : médiane, MAD, écart
  interquartile. Une valeur au-delà de médiane + 10 × MAD (et de Q3 + 3 × IQR) est signalée, rien de plus.
- Les statistiques sont calculées sur toute la période du fichier : elles décrivent, elles n'entrent pas
  dans le modèle (pas de fuite vers la validation ou le test).
- Quantité ronde démesurée (100, 200… pour un article vendu par quelques unités) : faute de frappe
  probable, proposée comme « inconnue » mais gardée tant que l'utilisateur ne décide pas.
"""
from __future__ import annotations

from typing import List

import pandas as pd


def robust(daily: pd.DataFrame, keys: List[str]) -> pd.Series:
    q = daily["quantity"].where(daily["quantity"] > 0)
    g = q.groupby([daily[k] for k in keys])
    med = g.transform("median")
    mad = (q - med).abs().groupby([daily[k] for k in keys]).transform("median")
    q1, q3 = g.transform(lambda s: s.quantile(0.25)), g.transform(lambda s: s.quantile(0.75))
    n = g.transform("count")
    return (n >= 20) & (mad > 0) & (q > med + 10 * mad) & (q > q3 + 3 * (q3 - q1))


def round_typos(q: pd.Series, product: pd.Series) -> pd.Series:
    pos = q.where(q > 0)
    p99 = pos.groupby(product).transform(lambda s: s.quantile(0.99))
    return (q >= 100) & (q % 100 == 0) & (q > 20 * p99)
