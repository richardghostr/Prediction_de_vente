"""Protocole temporel unique de validation (M04-L02, défaut ML-01, volet protocole).

Un seul découpage, chronologique et reproductible, utilisé par le moteur (`src.models.train`) :

    train  ──────────────┤ validation : bloc SÉLECTION │ bloc ÉTALONNAGE ├── test (scellé)
    apprentissage,         origines glissantes          origines suivantes    évaluation finale,
    réglages internes      → choix du modèle            → quantiles           jamais relue pour décider

- **Apprentissage** des candidats sur le train seul. Arrêt anticipé et choix internes du modèle
  global (cible relative, variables « an dernier ») sur les `inner_holdout_days` derniers jours du
  TRAIN : aucun accès à la validation ni au test.
- **Sélection** sur les origines du bloc de sélection seulement.
- **Étalonnage** des quantiles sur les prévisions du modèle retenu aux origines du bloc d'étalonnage,
  postérieures et disjointes : les prévisions qui ont servi à choisir ne servent pas à étalonner.
  Trop peu d'origines → étalonnage non évalué (abstention), jamais emprunté à la sélection.
- **Ré-entraînement final** des candidats sur train + validation (documenté dans le run), puis test
  scellé (`src.evaluation.report.evaluate_test`), évalué une fois, jamais relu pour décider.
- **Information** des jours prévus : scénario `sans_plan` (`src.forecasting.availability`) partout où
  l'on décide ; `oracle` n'est qu'une mesure.

Aucun tirage aléatoire de dates : origines = `rolling_origins` (pas fixe), découpage par position.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

PROTOCOL_VERSION = 1
MIN_SELECTION_ORIGINS = 2          # en dessous : sélection non évaluée (abstention)
MIN_CALIBRATION_ORIGINS = 1
CALIBRATION_SHARE = 3              # bloc d'étalonnage = dernier tiers des origines (au moins 1)
# M04-L11-BIS (ML-45) : origines d'étalonnage exigées par `uncertainty.MIN_ORIGINS` pour publier un niveau
# (recopié ici pour éviter une dépendance circulaire ; vérifié par un test). Stratégies :
#   bloc      : dernier tiers des origines de validation (défaut historique) ;
#   partage   : si le bloc a moins de CALIBRATION_MIN_ORIGINS origines et qu'il reste au moins
#               MIN_SELECTION_ORIGINS origines de sélection, les CALIBRATION_MIN_ORIGINS dernières vont à l'étalonnage ;
#   anterieur : bloc inchangé, complété par des origines ANTÉRIEURES à la validation (fin du train − k·horizon),
#               prévues par le modèle retenu réappris sur les seules données antérieures à chaque origine.
CALIBRATION_MIN_ORIGINS = 2
CALIBRATION_STRATEGIES = ("bloc", "partage", "anterieur")
PRIOR_ORIGINS = 2                  # origines antérieures ajoutées par la stratégie « anterieur »
PRIOR_MIN_HISTORY_DAYS = 56        # historique minimal avant une origine antérieure (seuil ETS du moteur)

# Réglages hérités dont la provenance n'est pas la validation de ce protocole (ML-01, volet réglages) :
# publiés dans chaque run, re-décidés aux lots indiqués. Aucun n'est ajusté en L02.
SETTINGS_PROVENANCE = {
    "selection.reference_margin": {"value_from": "configuration",
                                   "provenance": "re-décidée sur la validation de développement par simulation de la "
                                                 "décision sur des origines distinctes (M04-L07, D-M04-55)",
                                   "history": "marge de 25 % en faveur de LightGBM, décidée sur des mesures du test "
                                              "(audit L00)",
                                   "status": "supprimée : aucune référence privilégiée", "lot": "L07"},
    # Re-qualifiés en M04-L06 sur le bloc de sélection des données de DÉVELOPPEMENT (protocole pré-enregistré
    # docs/module_04/PROTOCOLE_L06.md) ; l'origine historique reste publiée dans `history`.
    "global_gbm.SCALING": {"provenance": "re-décidé sur la validation de développement (M04-L06, D-M04-48)",
                           "history": "choisi à l'origine sur « validation ET test » (audit L00)",
                           "status": "conservé : l'alternative (cible absolue, ou « auto ») est moins bonne",
                           "lot": "L06"},
    "calendar_events": {"provenance": "re-décidé sur la validation de développement (M04-L06, D-M04-49)",
                        "history": "ajoutés après consommation du test (audit L00)",
                        "status": "choix explicite de l'entreprise ; neutre en développement, bénéfice non démontré",
                        "lot": "L06"},
    "lightgbm.params": {"provenance": "re-décidés sur la validation de développement (M04-L06, D-M04-50)",
                        "history": "réglés sur un jeu public de grande distribution (Favorita)",
                        "status": "min_child_samples 100 → 300 ; autres valeurs non inférieures", "lot": "L06"},
}


class ProtocolError(RuntimeError):
    """Historique insuffisant pour une évaluation fiable : le modèle n'est pas évalué."""


def _d(o) -> str:
    return str(pd.Timestamp(o).date())


def prior_origins(train_start, train_end, horizon: int, n: int = PRIOR_ORIGINS) -> Dict[str, Any]:
    """Origines antérieures à la validation (stratégie « anterieur ») : fin du train − k·horizon, k = 1…n ; jours
    cibles ]o, o + horizon] tous dans le train, donc disjoints des jours cibles de la sélection. Une origine sans
    `PRIOR_MIN_HISTORY_DAYS` jours d'historique est écartée (publiée)."""
    t0, t1 = pd.Timestamp(train_start), pd.Timestamp(train_end)
    keep, short = [], []
    for k in range(1, n + 1):
        o = t1 - pd.Timedelta(days=int(horizon) * k)
        (keep if (o - t0).days + 1 >= PRIOR_MIN_HISTORY_DAYS else short).append(o)
    return {"origins": sorted(keep), "too_short": sorted(short)}


def split_origins(origins: Sequence[pd.Timestamp], horizon: Optional[int] = None,
                  strategy: str = "bloc") -> Dict[str, Any]:
    """Découpe chronologique des origines de validation en blocs SÉLECTION puis ÉTALONNAGE.

    Purge (ML-16) : une origine d'étalonnage dont la fenêtre ]o, o + horizon] recouvre celle de la dernière
    origine de sélection est écartée (`purged`), pour qu'aucun jour cible ne serve aux deux blocs (horizon
    supérieur au pas des origines). `horizon` absent : aucune purge (pas ≥ horizon supposé)."""
    if strategy not in CALIBRATION_STRATEGIES:
        raise ProtocolError(f"stratégie d'étalonnage inconnue : {strategy!r} (attendu : "
                            f"{', '.join(CALIBRATION_STRATEGIES)})")
    o = sorted(pd.Timestamp(x) for x in origins)
    if len(o) != len(set(o)):
        raise ProtocolError("origines de validation en double")
    n = len(o)
    if n < MIN_SELECTION_ORIGINS:
        raise ProtocolError(
            f"Historique insuffisant : {n} origine(s) de validation, au moins {MIN_SELECTION_ORIGINS} "
            "sont nécessaires pour comparer les modèles. Modèle non évalué : allongez l'historique ou la "
            "période de validation.")
    k = max(MIN_CALIBRATION_ORIGINS, n // CALIBRATION_SHARE)
    if strategy == "partage" and k < CALIBRATION_MIN_ORIGINS and n - CALIBRATION_MIN_ORIGINS >= MIN_SELECTION_ORIGINS:
        k = CALIBRATION_MIN_ORIGINS
    if n - k < MIN_SELECTION_ORIGINS:
        sel, cal = o, []
        status = (f"étalonnage non évalué : {n} origine(s) de validation, toutes réservées à la sélection "
                  "(fourchettes non publiées plutôt qu'étalonnées sur les prévisions de sélection)")
    else:
        sel, cal = o[:n - k], o[n - k:]
        status = "évalué"
    purged = []
    if horizon and cal:
        limit = max(sel) + pd.Timedelta(days=int(horizon))
        purged = [x for x in cal if x < limit]
        cal = [x for x in cal if x >= limit]
        if not cal:
            status = (f"étalonnage non évalué : les {len(purged)} origine(s) d'étalonnage recouvrent les jours "
                      f"cibles de la sélection (horizon {horizon} jours) et sont écartées")
    return {"selection": sel, "calibration": cal, "purged": purged, "calibration_status": status,
            "strategy": strategy, "calibration_prior": []}


def describe(blocks: Dict[str, Any], boundaries: Dict[str, Any], horizon: int, step_days: int,
             inner_holdout_days: int, scenario: str) -> Dict[str, Any]:
    """Document publié dans `run.json` (`protocol`), avec son empreinte."""
    doc = {
        "version": PROTOCOL_VERSION,
        "split": "chronologique (train → validation → test), aucun tirage de dates",
        "periods": {k: [_d(a), _d(b)] for k, (a, b) in boundaries.items()},
        "horizon": int(horizon), "step_days": int(step_days),
        "selection_origins": [_d(o) for o in blocks["selection"]],
        "calibration_origins": [_d(o) for o in blocks["calibration"]],
        "purged_origins": [_d(o) for o in blocks.get("purged", [])],
        "calibration_strategy": blocks.get("strategy", "bloc"),
        "calibration_prior_origins": [_d(o) for o in blocks.get("calibration_prior", [])],
        "calibration_status": blocks["calibration_status"],
        "inner_holdout_days": int(inner_holdout_days),
        "inner_holdout": "derniers jours du train (arrêt anticipé, choix internes du modèle global)",
        "information_scenario": scenario,
        "final_refit": "candidats ré-entraînés sur train + validation après la sélection ; quantiles du bloc "
                       "d'étalonnage appliqués au modèle ré-entraîné (couverture mesurée au test)",
        "test": "scellé pendant l'entraînement ; évalué une fois, jamais relu pour décider",
        "settings_provenance": SETTINGS_PROVENANCE,
    }
    raw = json.dumps(doc, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    doc["sha256"] = hashlib.sha256(raw.encode("ascii")).hexdigest()
    return doc


def check_disjoint(protocol: Dict[str, Any], test_origins: List[pd.Timestamp], horizon: int) -> None:
    """Garde-fou : aucune prévision de sélection ou d'étalonnage ne touche le test, et inversement."""
    sel = [pd.Timestamp(o) for o in protocol.get("selection_origins", [])]
    cal = [pd.Timestamp(o) for o in protocol.get("calibration_origins", [])]
    if set(sel) & set(cal):
        raise ProtocolError("origines communes aux blocs de sélection et d'étalonnage")
    if sel and cal and max(sel) >= min(cal):
        raise ProtocolError("bloc d'étalonnage antérieur à la sélection")
    if sel and cal and max(sel) + pd.Timedelta(days=int(horizon)) > min(cal):
        raise ProtocolError("jours cibles communs aux blocs de sélection et d'étalonnage")
    v_end = pd.Timestamp(protocol["periods"]["validation"][1])
    if test_origins and min(pd.Timestamp(o) for o in test_origins) < v_end:
        raise ProtocolError("origine de test antérieure à la fin de la validation")
