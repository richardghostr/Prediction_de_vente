"""Retours (ING-07) : brut, retours, net — sans seuil, sans troncature, sans reconstruction.

- Une ligne de quantité négative n'est pas automatiquement un retour : c'est une **ligne négative**
  (retour, avoir ou correction). Elle est conservée à part (`quantity_returned`, en valeur absolue).
- Les ventes brutes du jour = somme des lignes positives ; elles ne dépendent PAS de la part de lignes de
  retour dans le fichier (l'ancien seuil de 5 % est supprimé).
- Le net (brut − lignes négatives) n'est calculé que si l'utilisateur dit que ses lignes négatives sont des
  corrections de ventes du même jour ; un net négatif rend la cible du jour invalide (jamais tronquée à 0).
- Un fichier qui ne donne qu'un total net par jour (une seule ligne par produit et par jour, parfois
  négative) : le brut n'est pas reconstruit ; l'utilisateur choisit d'entraîner sur le net ou non.
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

GROSS, NET = "gross", "net"


def describe(df: pd.DataFrame, keys: List[str]) -> Dict[str, int]:
    q = df["quantity"]
    neg = q < 0
    if not neg.any():
        return {"negative_lines": 0}
    lines = df.groupby(keys)["quantity"].transform("size")
    return {"negative_lines": int(neg.sum()),
            "negative_alone": int((neg & (lines == 1)).sum()),       # seule ligne de son jour : net probable
            "negative_with_sales": int((neg & (lines > 1)).sum()),
            "units": int(-q[neg].sum())}


def net_only(df: pd.DataFrame, keys: List[str]) -> bool:
    """Une ligne par produit et par jour, et des totaux négatifs : le fichier donne des ventes nettes."""
    neg = df["quantity"] < 0
    return bool(neg.any()) and not df.duplicated(keys).any()
