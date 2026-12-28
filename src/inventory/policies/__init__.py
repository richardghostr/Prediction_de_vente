"""Moteur de politiques de réapprovisionnement (M05-L04), sans FastAPI, déterministe, sans écriture.

`evaluate(nom, entrées, paramètres)` → résultat explicable (contrat `docs/module_05/CONTRAT_POLITIQUES.md`).
Aucune politique n'est choisie par défaut : l'appelant nomme la politique (sélection en L08).
"""
from __future__ import annotations

from typing import Any, Dict, Mapping

from src.inventory.policies.base import Inputs  # noqa: F401  (réexport)
from src.inventory.policies.rules import COVERAGE, MIN_MAX, PERIODIC, REGISTRY, REORDER_POINT  # noqa: F401


def evaluate(policy: str, inputs: Inputs, params: Mapping[str, Any]) -> Dict[str, Any]:
    if policy not in REGISTRY:
        raise ValueError(f"Politique inconnue : {policy} (connues : {', '.join(sorted(REGISTRY))}).")
    return REGISTRY[policy](inputs, params)
