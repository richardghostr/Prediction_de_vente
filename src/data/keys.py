"""Clé de série « magasin / produit » construite de façon vectorisée.

`df[cols].astype(str).agg(" / ".join, axis=1)` appelle Python ligne par ligne
(≈ 10 s pour 2,4 M de lignes). La concaténation de colonnes donne exactement
la même chaîne en une fraction du temps.
"""
from __future__ import annotations

from typing import Sequence

import pandas as pd


def join_key(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    cols = list(cols)
    out = df[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + " / " + df[c].astype(str)
    return out.astype(object)
