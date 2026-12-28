"""Matrice de faisabilité analytique de l'étalonnage M05 (PROTOCOLE_L08_A_BIS §2) : aucune donnée, aucun
entraînement. Règles en vigueur lues dans le code (`protection.Thresholds`, `uncertainty.n_min`), jamais modifiées.

Hypothèses de calcul : origines hebdomadaires ; première origine après W = 14 jours d'historique (weekday_mean à 2
semaines) ; fenêtres disjointes par série, pas 7·⌈d/7⌉ ; étalonnage = fenêtres dont le dernier jour précède t − 365 ;
contrôle = origines ≥ t − 365 et dernier jour < t. Une portée est qualifiable si étalonnage ET contrôle atteignent
n_min(τ) et au moins 2 origines ; portée groupée = 8 séries (≥ 5, aucune > 50 %)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.inventory import protection as PR  # noqa: E402

MONTHS = (6, 12, 24, 36, 60)
DURATIONS = (5, 7, 12, 14, 28)
LEVELS = (0.90, 0.95)
WARMUP = 14
CONTROL = 365
GROUP = 8
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a_bis" / "faisabilite.json"


def counts(days: int, d: int):
    s = 7 * math.ceil(d / 7)
    span_cal = days - CONTROL - WARMUP - d
    n_cal = span_cal // s + 1 if span_cal >= 0 else 0
    n_ctl = (CONTROL - d - 1) // s + 1 if days >= CONTROL + WARMUP else 0
    return n_cal, n_ctl


def main():
    th = PR.Thresholds()
    rows = []
    for m in MONTHS:
        days = int(round(m * 30.4375))
        for d in DURATIONS:
            n_cal, n_ctl = counts(days, d)
            for lv in LEVELS:
                need = th.n_min(lv)
                ok_s = n_cal >= need and n_ctl >= need and n_cal >= th.min_origins
                ok_g = GROUP * n_cal >= need and GROUP * n_ctl >= need and n_cal >= th.min_origins
                motif = None
                if days < th.short_history_days:
                    motif = "historique_court (B au mieux)"
                elif n_cal == 0:
                    motif = "aucune fenêtre avant le bloc de contrôle d'un an"
                elif not ok_g:
                    motif = "effectif insuffisant même en portée groupée"
                elif not ok_s:
                    motif = "portée série impossible ; portée groupée seulement"
                rows.append({"mois": m, "jours": days, "duree": d, "niveau": lv, "n_min": need,
                             "fenetres_etalonnage_par_serie": n_cal, "fenetres_controle_par_serie": n_ctl,
                             "portee_serie": ok_s, "portee_groupe_8_series": ok_g, "motif": motif})
    out = {"protocole": "PROTOCOLE_L08_A_BIS.md §2", "hypotheses": __doc__, "seuils": th.as_dict(), "lignes": rows}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    for r in rows:
        print(r["mois"], r["duree"], r["niveau"], r["fenetres_etalonnage_par_serie"], r["fenetres_controle_par_serie"],
              "S" if r["portee_serie"] else "-", "G" if r["portee_groupe_8_series"] else "-", r["motif"] or "")


if __name__ == "__main__":
    main()
