"""Diagnostic ML-45 (mission du 26/12/2026) : classement des lignes autour de la bande 80 %.

Chaque ligne est classée une seule fois ; deux bornes confondues comptent une fois ; la couverture officielle
reste inclusive (intérieur strict + bornes) ; aucune ligne n'est écartée.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "performance"))

import experiment_m04_ml45_diag as diag  # noqa: E402


def test_each_row_is_classified_once_and_coinciding_bounds_count_once():
    y = np.array([0.0, 0.0, 5.0, 2.0, 9.0, 1.0, 3.0])
    lo = np.array([0.0, 0.0, 1.0, 2.0, 1.0, 2.0, 1.0])
    hi = np.array([4.0, 0.0, 9.0, 6.0, 9.0, 6.0, 2.5])
    got = list(diag.classify(y, lo, hi))
    assert got == ["borne_basse", "deux_bornes", "interieur_strict", "borne_basse", "borne_haute", "sous",
                   "au_dessus"]
    assert set(got) <= set(diag.CLASSES)


def test_inclusive_coverage_is_the_official_one_and_shares_sum_to_one():
    y = np.array([0.0, 0.0, 5.0, 2.0, 9.0, 1.0, 3.0, 0.0])
    lo = np.array([0.0, 0.0, 1.0, 2.0, 1.0, 2.0, 1.0, 0.0])
    hi = np.array([4.0, 0.0, 9.0, 6.0, 9.0, 6.0, 2.5, 3.0])
    p = pd.DataFrame({"y_true": y, "lo": lo, "hi": hi, "q50": (lo + hi) / 2})
    p["classe"] = diag.classify(y, lo, hi)
    s = diag.shares(p)
    assert s["n"] == len(y)
    assert abs(sum(s[c] for c in diag.CLASSES) - 1.0) < 1e-12
    assert s["cov_inclusive"] == float(np.mean((y >= lo) & (y <= hi)))      # = interval_metrics
    assert s["cov_stricte"] == 1 / 8 and s["bornes"] == 5 / 8
    assert s["borne_basse_nulle"] == 3 / 8 and s["zeros_reels"] == 3 / 8
    assert s["motif"].startswith("effectif insuffisant")                      # < 50 lignes : publié, non lu


def test_verdict_rules_are_the_pre_registered_ones():
    def run(sous, dessus):
        return {"global": {"sous": sous, "au_dessus": dessus}}
    discrete = {"cov_inclusive": 0.87, "cov_stricte": 0.55, "bornes": 0.32, "sous": 0.05, "au_dessus": 0.08}
    assert diag.verdict([run(0.05, 0.08)] * 12, discrete)["regles"] == ["D"]
    wide = {"cov_inclusive": 0.90, "cov_stricte": 0.90, "bornes": 0.0, "sous": 0.05, "au_dessus": 0.05}
    assert diag.verdict([run(0.05, 0.05)] * 12, wide)["regles"] == ["L"]
    asym = {"cov_inclusive": 0.88, "cov_stricte": 0.88, "bornes": 0.0, "sous": 0.01, "au_dessus": 0.11}
    assert diag.verdict([run(0.01, 0.11)] * 12, asym)["regles"] == ["S"]
    assert diag.verdict([run(0.01, 0.11)] * 9 + [run(0.11, 0.01)] * 3, asym)["regles"] == []   # 9 < 10 runs
