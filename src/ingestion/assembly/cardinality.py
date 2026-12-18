"""Clés, doublons et cardinalités (M03-L05).

Règles :
- les contrôles portent sur des clés DISTINCTES (comptes par clé), jamais sur un produit cartésien ;
- un référentiel (catalogue, magasins) ou une donnée datée rattachée aux ventes doit avoir AU PLUS une ligne
  par clé au moment de la jointure : la jointure est alors n-1 et ne peut pas multiplier les ventes ;
- une jointure n-n est détectée avant matérialisation (taille estimée = somme des produits des comptes par
  clé) et refusée ;
- des doublons d'un référentiel sont classés : doublons stricts (lignes identiques sur les colonnes utiles :
  réunis, sans conséquence) ou valeurs contradictoires (conflit : jamais « le premier » ni « le dernier »).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Sequence

import pandas as pd

MAX_JOIN_ROWS = 5_000_000
NULL = "\x00∅"                        # marqueur interne de valeur absente pour comparer des lignes


class CardinalityError(ValueError):
    """Jointure interdite : elle multiplierait des lignes de faits (n-n ou référentiel non unique)."""


@dataclass
class KeyStats:
    rows: int
    keys: int               # clés distinctes renseignées
    duplicated_keys: int    # clés présentes plusieurs fois
    null_keys: int          # lignes à clé absente

    @property
    def unique(self) -> bool:
        return self.duplicated_keys == 0

    def to_dict(self) -> Dict[str, int]:
        return {"rows": self.rows, "keys": self.keys, "duplicated_keys": self.duplicated_keys,
                "null_keys": self.null_keys}


def key_stats(df: pd.DataFrame, keys: Sequence[str]) -> KeyStats:
    k = df[list(keys)]
    null = k.isna().any(axis=1)
    counts = k[~null].value_counts(dropna=False)
    return KeyStats(rows=len(df), keys=int(len(counts)), duplicated_keys=int((counts > 1).sum()),
                    null_keys=int(null.sum()))


def observed(left: KeyStats, right: KeyStats) -> str:
    """Cardinalité observée « gauche-droite » : 1-1, n-1, 1-n ou n-n."""
    a = "1" if left.unique else "n"
    b = "1" if right.unique else "n"
    return f"{a}-{b}"


def estimated_rows(left: pd.DataFrame, right: pd.DataFrame, keys: Sequence[str]) -> int:
    """Lignes produites par une jointure interne, calculées sur les comptes par clé (sans la faire)."""
    a = left[list(keys)].dropna().value_counts()
    b = right[list(keys)].dropna().value_counts()
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return 0
    return int((a.loc[common].astype("int64") * b.loc[common].astype("int64")).sum())


def guard(left: pd.DataFrame, right: pd.DataFrame, keys: Sequence[str], expected: str = "n-1",
          what: str = "le rattachement", max_rows: int = MAX_JOIN_ROWS) -> Dict[str, Any]:
    """Contrôle AVANT jointure. `expected` : « n-1 » (faits → référentiel) ou « 1-1 ».
    Renvoie les statistiques ; lève `CardinalityError` si la jointure multiplierait des lignes."""
    ls, rs = key_stats(left, keys), key_stats(right, keys)
    obs = observed(ls, rs)
    est = estimated_rows(left, right, keys)
    info = {"keys": list(keys), "expected": expected, "observed": obs, "left": ls.to_dict(),
            "right": rs.to_dict(), "estimated_matches": est}
    if not rs.unique:
        raise CardinalityError(f"{what} : {rs.duplicated_keys} clé(s) en plusieurs exemplaires côté référentiel "
                               f"(cardinalité observée {obs}, attendue {expected}) ; la jointure multiplierait "
                               "des ventes. Rien n'est rattaché.")
    if expected == "1-1" and not ls.unique:
        raise CardinalityError(f"{what} : cardinalité observée {obs}, attendue 1-1.")
    if est > max_rows:
        raise CardinalityError(f"{what} : {est} correspondances estimées, au-delà de la limite {max_rows}.")
    return info


def lookup(left: pd.DataFrame, right: pd.DataFrame, keys: Sequence[str], columns: Sequence[str],
           what: str = "le rattachement") -> pd.DataFrame:
    """Rattache `columns` de `right` à chaque ligne de `left` (jointure n-1 contrôlée). Le résultat a
    exactement les lignes de `left`, dans le même ordre et avec le même index."""
    guard(left, right, keys, "n-1", what)
    r = right[list(keys) + [c for c in columns if c not in keys]]
    merged = left[list(keys)].reset_index().merge(r, on=list(keys), how="left", validate="m:1", sort=False)
    if len(merged) != len(left):                                  # garde-fou : impossible si m:1 tenu
        raise CardinalityError(f"{what} : le nombre de lignes de ventes a changé ({len(left)} → {len(merged)}).")
    merged = merged.set_index("index").reindex(left.index)
    merged.index.name = left.index.name
    return merged[[c for c in columns if c not in keys]]


def classify_duplicates(df: pd.DataFrame, keys: Sequence[str], attrs: Sequence[str]) -> Dict[str, Any]:
    """Doublons d'une table par clé : stricts (mêmes valeurs utiles) ou contradictoires.
    Renvoie {"strict_rows": lignes redondantes, "conflicting": DataFrame clé → variantes distinctes}."""
    keys, attrs = list(keys), [a for a in attrs if a in df]
    if df.empty:
        return {"strict_rows": 0, "conflicting": df.iloc[0:0][keys + attrs], "conflicting_keys": 0}
    ok = df.dropna(subset=keys)
    if not attrs:
        dup = ok.duplicated(keys)
        return {"strict_rows": int(dup.sum()), "conflicting": ok.iloc[0:0][keys], "conflicting_keys": 0}
    norm = ok[keys + attrs].astype(object).where(ok[keys + attrs].notna(), NULL)
    variants = norm.drop_duplicates()
    strict_rows = int(len(norm) - len(variants))
    per_key = variants.groupby(keys, sort=False, dropna=False).size()
    bad = per_key[per_key > 1].index
    if len(bad) == 0:
        return {"strict_rows": strict_rows, "conflicting": variants.iloc[0:0], "conflicting_keys": 0}
    conflicting = variants.set_index(keys).loc[bad].reset_index().replace({NULL: None})
    return {"strict_rows": strict_rows, "conflicting": conflicting, "conflicting_keys": int(len(bad))}
