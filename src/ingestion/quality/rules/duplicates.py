"""Doublons : distinguer l'export répété (doublon technique) des ventes légitimes identiques.

- Doublon technique : la ligne entière se répète ET une colonne identifie chaque ligne (n° de ligne, de
  ticket) — le même identifiant de ligne deux fois, c'est la même vente exportée deux fois.
- Ventes identiques sans identifiant de ligne : deux clients ont acheté la même chose le même jour ; elles
  sont **toujours** conservées (entreprise AE).
- L'idempotence d'un réimport (même fichier importé deux fois) relève de L07.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd


def technical(raw: pd.DataFrame, other_cols: List[str], group: Optional[str] = None) -> Tuple[pd.Series, str]:
    """(lignes en double à retirer, colonne identifiant de ligne) ; masque vide si aucune colonne n'identifie
    chaque ligne. `group` (M03-L05) : colonne de provenance d'une table assemblée — un identifiant de ligne
    n'a de sens qu'au sein d'un même fichier (le n° 12 de deux fichiers désigne deux lignes différentes)."""
    dup = raw.duplicated()
    if not dup.any():
        return dup, ""
    distinct = int((~dup).sum())
    for c in other_cols:
        n = raw[c].nunique(dropna=False) if group is None else len(raw[[group, c]].drop_duplicates())
        if n == distinct >= 0.5 * len(raw):
            return dup, c
    return pd.Series(False, index=raw.index), ""


def identical(raw: pd.DataFrame) -> int:
    """Lignes identiques à une autre, sans identifiant de ligne : conservées."""
    return int(raw.duplicated().sum())
