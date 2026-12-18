"""Temporalité : paquets de dates isolés (ING-10), jours de fermeture, lancements et arrêts de produits.

Rien n'est supprimé ici : on décrit. Une date isolée peut être une vraie vente (ouverture, test) ou une
faute de saisie (1970, 2062) ; l'utilisateur décide.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

WEEKDAYS_FR = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


def isolated_dates(dates: pd.Series, gap_days: int = 60, share: float = 0.02) -> pd.Series:
    """Lignes dont la date appartient à un paquet séparé du reste par plus de `gap_days` jours et pesant
    moins de `share` des lignes (même règle de détection qu'avant L04, mais sans suppression)."""
    d = dates.dropna()
    if d.empty:
        return pd.Series(False, index=dates.index)
    u = d.value_counts().sort_index()
    cluster = (u.index.to_series().diff().dt.days > gap_days).cumsum()
    size = u.groupby(cluster.values).sum()
    keep = set(size[size >= share * len(d)].index) | {size.idxmax()}
    bad_days = set(u.index[~cluster.isin(keep).values])
    return dates.isin(bad_days)


def closed_weekdays(dates: pd.Series, min_weeks: int = 8) -> List[int]:
    """Jours de la semaine (0 = lundi) jamais présents dans le fichier alors que les autres le sont, sur au
    moins `min_weeks` semaines : fermeture hebdomadaire probable (entreprise AB). Proposition seulement."""
    d = pd.to_datetime(dates.dropna().unique())
    if len(d) == 0:
        return []
    span = (d.max() - d.min()).days
    if span < 7 * min_weeks:
        return []
    present = pd.Series(d.weekday).value_counts()
    missing = [w for w in range(7) if present.get(w, 0) == 0]
    return missing if 0 < len(missing) <= 2 else []


def series_spans(df: pd.DataFrame, keys: List[str]) -> Dict[str, int]:
    """Lancements et arrêts : séries commencées après le début du fichier, ou sans vente sur les 28 derniers
    jours alors que le fichier continue (description seulement ; aucun jour n'est créé avant la première
    vente connue d'un produit)."""
    start, end = df["date"].min(), df["date"].max()
    sold = df[df["quantity"] > 0]
    first = sold.groupby(keys)["date"].min()
    last = sold.groupby(keys)["date"].max()
    return {"launched": int((first > start + pd.Timedelta(days=28)).sum()),
            "stopped": int((last < end - pd.Timedelta(days=28)).sum())}
