"""Groupes homogènes explicables pour l'étalonnage de la protection (M05-L06-C, méthode M1).

Protocole : `docs/module_05/PROTOCOLE_L06.md` §4 (bornes fixées avant mesure). Un groupe est la combinaison de deux
caractéristiques mesurées **avant la fin de l'étalonnage** (jamais après, jamais une étiquette de générateur) :

- le type de demande de Syntetos-Boylan sur les jours observés (hors rupture, fermeture, absence) :
  ADI = jours observés / jours avec vente, CV² des ventes non nulles ; lisse (ADI ≤ 1,32 et CV² ≤ 0,49), erratique
  (ADI ≤ 1,32, CV² > 0,49), intermittent (ADI > 1,32, CV² ≤ 0,49), grumeleux (ADI > 1,32, CV² > 0,49) ;
  « sans_vente » si aucune vente ;
- la dispersion des rapports cumulés réel / prévu de la série sur ses fenêtres disjointes de l'étalonnage (même
  durée P) : coefficient de variation < 0,2 ; 0,2 à 0,4 ; 0,4 à 0,8 ; ≥ 0,8 ; « indeterminee » sous 10 fenêtres.

Le moteur L03 (`protection.calibrate`, `control`, `select_scope`) est inchangé : un groupe de moins de 5 séries ou
dominé par une série n'a pas de table, la dispersion par série reste bloquante. Fonction pure, sans écriture.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Mapping, Tuple

import numpy as np
import pandas as pd

VERSION = 1
ADI_CUT, CV2_CUT = 1.32, 0.49
DISPERSION_BINS = (0.2, 0.4, 0.8)
MIN_WINDOWS = 10
OBSERVED = ("observed", "explicit_zero")


def demand_type(y: Iterable, status: Iterable) -> Tuple[str, Dict[str, Any]]:
    """Type de Syntetos-Boylan sur les jours observés (statut observé ou zéro explicite, valeur connue)."""
    y = np.asarray(pd.to_numeric(pd.Series(list(y)), errors="coerce"), float)
    st = np.asarray([str(s) for s in status], dtype=object)
    v = y[np.isin(st, OBSERVED) & ~np.isnan(y)]
    pos = v[v > 0]
    if len(v) == 0 or len(pos) == 0:
        return "sans_vente", {"observed_days": int(len(v)), "adi": None, "cv2": None}
    adi = float(len(v) / len(pos))
    cv2 = float(pos.var() / pos.mean() ** 2) if len(pos) > 1 else 0.0
    kind = ("lisse" if cv2 <= CV2_CUT else "erratique") if adi <= ADI_CUT else \
        ("intermittent" if cv2 <= CV2_CUT else "grumeleux")
    return kind, {"observed_days": int(len(v)), "adi": adi, "cv2": cv2}


def dispersion_class(w: pd.DataFrame) -> Tuple[str, Dict[str, Any]]:
    """Classe de dispersion des rapports réel / prévu (fenêtres à prévision > 0)."""
    w = w[w["p_cum"] > 0]
    r = np.sort((w["y_cum"] / w["p_cum"]).to_numpy(float))       # trié : indépendant de l'ordre des lignes
    if len(r) < MIN_WINDOWS or r.mean() <= 0:
        return "indeterminee", {"n_windows": int(len(r)), "cv_ratio": None}
    cv = float(r.std() / r.mean())
    a, b, c = DISPERSION_BINS
    label = "<0,2" if cv < a else "0,2-0,4" if cv < b else "0,4-0,8" if cv < c else ">=0,8"
    return label, {"n_windows": int(len(r)), "cv_ratio": cv}


def homogeneous_groups(history: Mapping[str, Tuple[Iterable, Iterable, Iterable]], windows: pd.DataFrame,
                       calibration_end) -> Dict[str, Dict[str, Any]]:
    """Série → groupe et explication. `history` : série → (dates, ventes, statuts) ; `windows` : fenêtres disjointes
    de `protection.disjoint` (une durée). Seuls les jours < `calibration_end` et les fenêtres dont le dernier jour
    précède `calibration_end` sont lus."""
    end = pd.Timestamp(calibration_end).normalize()
    cal = windows[windows["last_day"] < end]
    by = {str(k): g for k, g in cal.groupby("series_key", sort=True)}
    empty = cal.iloc[:0]
    out: Dict[str, Dict[str, Any]] = {}
    for key in sorted(history):
        dates, y, st = history[key]
        d = pd.to_datetime(pd.Series(list(dates))).dt.normalize().to_numpy()
        m = d < end.to_datetime64()
        yy = np.asarray(list(y), dtype=float)[m]
        ss = np.asarray([str(s) for s in st], dtype=object)[m]
        kind, kinfo = demand_type(yy, ss)
        disp, dinfo = dispersion_class(by.get(str(key), empty))
        out[str(key)] = {"group": f"{kind}|{disp}", "demand_type": kind, "dispersion": disp, **kinfo, **dinfo,
                         "calibration_end": str(end.date()), "version": VERSION}
    return out


def mapping(groups: Mapping[str, Mapping[str, Any]]) -> Dict[str, str]:
    """Série → nom de groupe, pour `protection.calibrate` / `control` / `select_scope`."""
    return {k: v["group"] for k, v in groups.items()}
