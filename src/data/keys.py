"""Clé de série « magasin / produit » construite de façon vectorisée.

`df[cols].astype(str).agg(" / ".join, axis=1)` appelle Python ligne par ligne
(≈ 10 s pour 2,4 M de lignes). La concaténation de colonnes donne exactement
la même chaîne en une fraction du temps.

M04-L04 (ML-23) : la clé n'est pas injective quand un code contient le séparateur « / » — (« A / B », « C ») et
(« A », « B / C ») donnent toutes deux « A / B / C ». `ambiguous_keys` détecte ce cas ; les chargements le refusent
au lieu de fusionner deux séries en silence. Le format de la clé (publié dans les runs et rapports) est inchangé.
"""
from __future__ import annotations

from typing import List, Sequence

import pandas as pd


def join_key(df: pd.DataFrame, cols: Sequence[str]) -> pd.Series:
    cols = list(cols)
    out = df[cols[0]].astype(str)
    for c in cols[1:]:
        out = out + " / " + df[c].astype(str)
    return out.astype(object)


def ambiguous_keys(df: pd.DataFrame, cols: Sequence[str]) -> List[str]:
    """Clés de série produites par plusieurs combinaisons distinctes d'identifiants (vide si aucune)."""
    cols = list(cols)
    if len(cols) < 2:
        return []
    u = df[cols].astype(str).drop_duplicates()
    key = join_key(u, cols)
    return sorted(set(key[key.duplicated(keep=False)]))


def ambiguity_message(keys: List[str], cols: Sequence[str]) -> str:
    return (f"Identifiants ambigus : {len(keys)} clé(s) de série correspondent à plusieurs combinaisons de "
            f"{list(cols)} (séparateur « / » dans un code), ex. {keys[:5]}. Renommez les codes concernés : "
            "les séries ne sont jamais fusionnées.")
