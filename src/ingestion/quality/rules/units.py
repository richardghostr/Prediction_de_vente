"""Unités et devises (M03-L04) : jamais de conversion, jamais de somme de grandeurs incompatibles.

- Une colonne d'unité (« unité », « unit », « UoM »…) qui varie au sein d'une même série (magasin, produit)
  rendrait la somme du jour absurde (3 kg + 2 pièces) : erreur bloquante, à corriger dans le fichier.
- Une colonne de devise qui varie au sein d'une même série rendrait le prix moyen absurde (EUR et CHF) :
  les prix de ces séries sont laissés inconnus ; aucune conversion sans taux de change daté et sourcé.
- Des unités ou devises différentes d'une série à l'autre sont permises (rien n'est additionné entre séries)
  et seulement signalées.
"""
from __future__ import annotations

import unicodedata
from typing import Iterable, List, Optional

import pandas as pd

CURRENCY_NAMES = ("devise", "currency", "monnaie", "curr")
UNIT_NAMES = ("unite", "unit", "uom", "conditionnement", "mesure")


def _plain(name: object) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def find(raw: pd.DataFrame, columns: Iterable[str], words) -> Optional[str]:
    """Première colonne dont le nom commence ou finit par un des mots (sans accents ni ponctuation) ET dont
    le contenu ressemble à des codes d'unité ou de devise : du texte (pas des nombres : « Unités vendues »
    est une quantité), peu de valeurs distinctes."""
    for c in columns:
        p = _plain(c)
        if not any(p.startswith(w) or p.endswith(w) for w in words):
            continue
        v = values(raw[c]).dropna()
        if v.empty or v.nunique() > 20:
            continue
        if pd.to_numeric(v, errors="coerce").notna().mean() >= 0.5:
            continue
        return c
    return None


def values(s: pd.Series) -> pd.Series:
    """Valeur normalisée pour comparer (« kg », « KG » et « kg  » sont la même unité ; vide = absente)."""
    out = s.astype("string").str.strip().str.casefold()
    return out.mask(out == "")


def mixed_series(df: pd.DataFrame, col: pd.Series, keys: List[str]) -> pd.Series:
    """Masque des lignes appartenant à une série où `col` prend plusieurs valeurs non vides."""
    v = values(col)
    n = v.groupby([df[k] for k in keys], dropna=False).transform("nunique")        # vides ignorés
    return (n > 1).reindex(df.index).fillna(False).astype(bool)


def distinct(col: pd.Series) -> List[str]:
    return sorted(values(col).dropna().unique().tolist())
