"""Prix (ING-19) : provenance, valeurs nulles ou négatives, extrêmes — jamais de prix futur.

- Provenance par jour : `observed` (prix lu ce jour-là), `carried_forward` (dernier prix observé AVANT ce
  jour), `unknown`. Aucun remplissage arrière : un jour antérieur au premier prix connu reste inconnu
  (un prix futur serait une fuite temporelle).
- Prix ≤ 0 : ce n'est pas un prix unitaire exploitable → inconnu (la vente, elle, est conservée).
- Prix extrême (plus de 20 fois la médiane du produit, ou moins d'un vingtième) : signalé ; l'utilisateur
  choisit de le garder ou de le laisser inconnu. Aucune conversion de devise ni d'unité.
- Tolérance d'arrondi : le prix moyen d'un jour est pondéré par les quantités, arrondi au centime à l'export.
"""
from __future__ import annotations

import pandas as pd

OBSERVED, CARRIED, UNKNOWN = "observed", "carried_forward", "unknown"
EXTREME_RATIO = 20.0


def extreme(price: pd.Series, product: pd.Series) -> pd.Series:
    med = price.where(price > 0).groupby(product).transform("median")
    return price.notna() & med.notna() & ((price > EXTREME_RATIO * med) | (price < med / EXTREME_RATIO))
