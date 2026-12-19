"""Identifiants (ING-01, ING-25) : brut conservé, rapprochements seulement proposés.

- L'identifiant **brut** (texte du fichier, espaces de bord retirés) est l'identifiant métier : « 00123 »,
  « 123 », « A-001 », « A001 », « ÉTÉ », « ETE », « 商品001 », « منتج001 » restent distincts.
- `match_key` regroupe des écritures *peut-être* identiques (casse, accents, espaces, tirets, zéros
  initiaux) ; il ne sert qu'à **proposer** des groupes, jamais à fusionner sans décision. Les lettres non
  latines sont gardées (deux écritures distinctes ne se confondent pas parce qu'elles sont non ASCII).
- Les marqueurs « NA », « NULL », « N/A », « None », « - » sont des identifiants valides dans une colonne
  d'identifiants : conservés tels quels (entreprise AM).
- La clé technique d'un identifiant (empreinte) n'est jamais interprétée comme un chemin.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Dict, List

import pandas as pd

IMPLICIT_STORE = "__single__"          # D01 : entité implicite, indiscernable d'aucun code réel (ING-25)
LEGACY_IMPLICIT_STORE = "MAGASIN"      # imports antérieurs à L04 (lecture seule, jamais réécrits)
NA_MARKERS = frozenset({"na", "n/a", "null", "none", "-", "nan", "#n/a", "nil"})


def raw_id(s: pd.Series) -> pd.Series:
    """Identifiant brut : texte, espaces de bord retirés ; vide → NaN. Aucune autre transformation."""
    out = s.astype(object).where(s.notna())
    out = out.map(lambda v: v if not isinstance(v, str) else v.strip())
    out = out.map(lambda v: str(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else None)
    return out.where(out.notna() & (out != ""))


def technical_key(v: str) -> str:
    """Clé technique opaque (empreinte) : jamais un chemin, jamais affichée comme identifiant."""
    return hashlib.sha256(str(v).encode("utf-8")).hexdigest()[:16]


def match_key(v: str) -> str:
    s = unicodedata.normalize("NFKD", str(v))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).casefold()
    s = re.sub(r"[\s\-_./]+", "", s)
    return re.sub(r"\d+", lambda m: str(int(m.group())), s)


def candidate_groups(values: pd.Series) -> List[List[str]]:
    """Groupes d'identifiants distincts qui ne diffèrent que par la casse, les accents, la ponctuation ou des
    zéros initiaux. Triés par fréquence décroissante dans chaque groupe (la plus fréquente d'abord)."""
    freq = values.dropna().value_counts()
    groups: Dict[str, List[str]] = {}
    for v in freq.index:
        groups.setdefault(match_key(v), []).append(v)
    return [g for g in groups.values() if len(g) > 1]


def na_markers(values: pd.Series) -> List[str]:
    u = pd.Series(values.dropna().unique())
    return sorted(v for v in u if str(v).strip().casefold() in NA_MARKERS)
