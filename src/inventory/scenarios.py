"""Scénario conditionnel sur stock minimal déclaré (M05-L06-E).

Une longue absence de vente ne prouve pas l'arrêt (Z1, D-M04-105). En M05, Z1 n'arrête **jamais** automatiquement le
réapprovisionnement : la série reste en C (revue humaine, aucune quantité tirée de la prévision). Si le responsable
**déclare** un stock minimal à maintenir, un scénario distinct est publié :

- niveau du scénario B (`simulation_conditionnelle`), jamais A, jamais « commandable » ;
- quantité = max(0, minimum déclaré − position de stock connue à t) : aucune prévision n'est lue ;
- sans déclaration : C, revue humaine, aucune quantité ; minimum 0 déclaré = arrêt décidé par l'humain ;
- position inconnue, unité différente, déclaration connue après t → C, aucune quantité ;
- le niveau de qualification de la série n'est jamais modifié.

Absence de vente, absence de demande, fermeture, rupture et arrêt commercial restent distincts : seul l'humain
qualifie l'arrêt commercial ; une fermeture déclarée et une rupture sont lues dans leurs propres statuts.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional

import pandas as pd

from src.inventory import eligibility as E
from src.inventory import protection as PR

VERSION = 1
SIMULATION, HUMAN_REVIEW = "simulation_conditionnelle", "revue_humaine"
MESSAGES = {
    "aucune_declaration": "Aucun stock minimal déclaré : revue humaine, aucune quantité.",
    "position_inconnue": "Position de stock inconnue à la décision : scénario impossible.",
    "unite_incompatible": "Unité du minimum déclaré différente de l'unité de la série (aucune conversion).",
    "declaration_posterieure": "Déclaration connue après la date de décision : ignorée.",
    "arret_declare": "Minimum 0 déclaré : arrêt du réapprovisionnement décidé par l'humain.",
}
Z1_NOTE = ("Une longue absence de vente ne prouve pas l'arrêt ; Z1 n'arrête jamais automatiquement le "
           "réapprovisionnement.")


def declared_minimum(decision: E.Decision, projection_row: Optional[Mapping[str, Any]], *, t,
                     series_unit: Optional[str], minimum: Optional[float] = None, unit: Optional[str] = None,
                     declared_by: Optional[str] = None, declared_at=None) -> Dict[str, Any]:
    """Scénario B sur stock minimal déclaré, à côté de la décision (jamais à sa place)."""
    t = pd.Timestamp(t).normalize()
    codes = [r["code"] for r in decision.reasons]
    res: Dict[str, Any] = {
        "version": VERSION, "series_key": decision.series_key, "decision_date": str(t.date()),
        "qualification_level": decision.level, "qualification_digest": decision.digest,
        "scenario_level": E.C, "usage": HUMAN_REVIEW, "orderable": False, "quantity": None, "minimum": minimum,
        "unit": unit, "declared_by": declared_by, "declared_at": None if declared_at is None else str(declared_at),
        "position": None, "reasons": [], "notes": [], "forecast_used": False}
    if "z1_revue_humaine" in codes or "reprise_apres_absence" in codes:
        res["notes"].append(Z1_NOTE)
    if minimum is None:
        res["reasons"].append("aucune_declaration")
    else:
        m = float(minimum)
        if not math.isfinite(m) or m < 0:
            raise ValueError("Le stock minimal déclaré doit être un nombre fini et positif ou nul.")
        pos = None if projection_row is None else projection_row.get("inventory_position")
        pos = None if pos is None or not math.isfinite(float(pos)) else float(pos)
        if declared_at is not None and pd.Timestamp(declared_at).normalize() > t:
            res["reasons"].append("declaration_posterieure")
        elif unit is None or series_unit is None or str(unit).strip().lower() != str(series_unit).strip().lower():
            res["reasons"].append("unite_incompatible")
        elif pos is None:
            res["reasons"].append("position_inconnue")
        else:
            res.update(scenario_level=E.B, usage=SIMULATION, position=pos, quantity=max(0.0, m - pos))
            if m == 0:
                res["notes"].append(MESSAGES["arret_declare"])
    res["messages"] = [MESSAGES[c] for c in res["reasons"]]
    res["note"] = ("scénario conditionnel à une déclaration humaine : ni candidat, ni validé ; la qualification de la "
                   "série est inchangée")
    res["digest"] = PR.digest({k: v for k, v in res.items() if k != "digest"})
    return res
