"""État publié de la fourchette d'une prévision (M06-L01, UX-01).

La fiche d'une série affichait « 8 fois sur 10 » et « Fourchette 80 % » même sans fourchette. Ce module décrit,
pour une prévision donnée, ce qui existe réellement :

- ``status`` : ``disponible`` (tous les jours ont une fourchette), ``partielle`` (une partie seulement, par exemple
  au-delà de l'horizon étalonné) ou ``indisponible`` ;
- ``nominal_level`` : niveau NOMINAL (0,8 = quantiles 10 % et 90 %), qui n'est pas une couverture garantie ;
- ``calibration`` : statut, effectif et horizon de l'étalonnage (bloc de validation) ;
- ``observed`` : couverture effectivement OBSERVÉE sur le test (jour, toutes séries) et son effectif, ou ``None`` ;
- ``motif`` : raison métier lorsque la fourchette manque, en tout ou partie.

Aucune borne ni probabilité n'est fabriquée : les bornes restent celles calculées par ``service.day_band``.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

NOMINAL = 0.8
NOMINAL_KEY = "80"


def _finite(a) -> np.ndarray:
    return np.isfinite(np.asarray(a, float))


def observed_coverage(test_qc: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Couverture de l'intervalle central 80 % mesurée au test (``quantile_coverage.day.intervals``)."""
    iv = (((test_qc or {}).get("day") or {}).get("intervals") or {}).get(NOMINAL_KEY)
    if not iv or iv.get("coverage") is None or not iv.get("n"):
        return None
    cov = float(iv["coverage"])
    if not np.isfinite(cov):
        return None
    return {"coverage": cov, "n": int(iv["n"]), "scope": "jour, toutes séries, période de test"}


def summarize(lo, hi, h, closed=None, *, tables: Optional[Dict[str, Any]] = None, calibrated: bool = True,
              horizon: Optional[int] = None, test_qc: Optional[Dict[str, Any]] = None,
              run_id: Optional[str] = None) -> Dict[str, Any]:
    """Résumé de la fourchette d'une série.

    ``lo``/``hi`` : bornes par jour (NaN = absente) ; ``h`` : horizon de chaque jour ; ``closed`` : jours fermés
    déclarés (bornes nulles certaines) ; ``tables`` : quantiles du run (``quantiles.json``) ; ``calibrated`` :
    méthode d'étalonnage actuelle (M04-L09) ; ``horizon`` : horizon étalonné ; ``test_qc`` : couverture du test.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    hh = np.asarray(h, float) if h is not None else np.arange(1, len(lo) + 1, dtype=float)
    ok = _finite(lo) & _finite(hi)
    n, k = int(len(lo)), int(ok.sum())
    day = (tables or {}).get("day") or {}
    cal = {"status": "absent" if not tables else ("étalonné" if day and calibrated else "non étalonné"),
           "n": int(day["n"]) if isinstance(day.get("n"), (int, float)) else None,
           "horizon": int(horizon) if horizon else None, "source": "validation (bloc d'étalonnage)"}
    out: Dict[str, Any] = {"nominal_level": NOMINAL, "quantiles": [0.1, 0.9], "days_total": n, "days_with_band": k,
                           "calibration": cal, "observed": observed_coverage(test_qc), "run_id": run_id}
    if n and k == n:
        return {**out, "status": "disponible", "motif": None}
    if k:
        last = int(np.nanmax(hh[ok])) if np.isfinite(hh[ok]).any() else k
        why = (f"au-delà de {cal['horizon']} jours (horizon étalonné), elle n'est pas calculée"
               if cal["horizon"] and np.nanmax(hh[~ok]) > cal["horizon"] else "certains jours n'en ont pas")
        return {**out, "status": "partielle", "motif": f"Fourchette disponible jusqu'au jour {last} seulement : {why}."}
    if not tables:
        motif = "Fourchette non disponible : ce modèle n'a pas de table d'étalonnage."
    elif not calibrated:
        motif = ("Fourchette non disponible : le modèle a été préparé avant l'étalonnage des fourchettes ; "
                 "relancer la préparation en produira une si l'historique le permet.")
    elif not day:
        motif = "Fourchette non disponible : l'étalonnage au jour n'a pas été possible pour ce modèle."
    elif cal["horizon"] and n and np.nanmin(hh) > cal["horizon"]:
        motif = f"Fourchette non disponible : au-delà de {cal['horizon']} jours (horizon étalonné)."
    else:
        motif = ("Fourchette non disponible : l'historique ne suffit pas à mesurer l'écart habituel "
                 "(étalonnage en abstention).")
    return {**out, "status": "indisponible", "motif": motif}
