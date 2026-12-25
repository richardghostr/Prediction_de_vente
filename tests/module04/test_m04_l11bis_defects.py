"""M04-L11-BIS : défauts constatés à l'audit (ML-47, ML-48), reproduits sur le code de 68266a0 avant correction.

Xfail stricts au commit de reproduction, réussis après correction : non-régressions.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.module04.m04_defects import known_defect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "validation"))


def _chosen(origins, n_series=16, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for o in origins:
        for s in range(n_series):
            for h in range(1, 8):
                y = float(rng.poisson(8))
                rows.append({"origin": pd.Timestamp(o), "series_key": f"S{s} / P1", "store_id": f"S{s}",
                             "product_id": "P1", "h": h, "date": pd.Timestamp(o) + pd.Timedelta(days=h),
                             "y_true": y, "y_pred": max(0.5, y + rng.normal(0, 2)), "block": "etalonnage"})
    return pd.DataFrame(rows)


# --- ML-47 : statut « évalué » publié alors qu'aucun niveau n'est étalonné ---------------------------------------
@known_defect("ML-47", "un bloc d'une seule origine : niveaux tous null, statut « évalué »")
def test_ml47_calibration_status_reflects_available_levels():
    from src.models.train import calibration_tables
    chosen = _chosen(["2026-01-04"])
    t = calibration_tables(chosen, {"calibration_origins": ["2026-01-04"]}, 7, ["store_id", "product_id"], None)
    assert not any(t["day"]["levels"].values())                 # une origine : abstention (règle inchangée)
    assert t["status"] != "évalué"
    assert "origine" in t["status"]                             # motif lisible


def test_ml47_status_stays_evaluated_when_levels_exist():
    from src.models.train import calibration_tables
    chosen = _chosen(["2026-01-04", "2026-01-11", "2026-01-18"])
    t = calibration_tables(chosen, {"calibration_origins": ["2026-01-04", "2026-01-18"]}, 7,
                           ["store_id", "product_id"], None)
    assert t["day"]["levels"]["0.1"] is not None and t["status"].startswith("évalué")


# --- ML-48 : pinball du runner sur des populations différentes selon le niveau -----------------------------------
def _seed_rows(n=300, l00_gap=False):
    rng = np.random.default_rng(1)
    y = rng.poisson(5, n).astype(float)
    m = {"y": y.tolist(), **{k: (y + d).tolist() for k, d in
                             (("0.025", -2), ("0.1", -1), ("0.5", 0), ("0.9", 1), ("0.975", 2))}}
    l0 = {"0.1": (y - 1).tolist(), "0.5": y.tolist(), "0.9": (y + 1).tolist()}
    if l00_gap:
        l0["0.9"] = [float("nan")] * 50 + l0["0.9"][50:]      # L00 absent sur 50 lignes, au seul niveau 0,9
    return {"status": "mesuré", "interval_rows": {"levels": [], "rows": n, "m04": m, "l00": l0}}


@known_defect("ML-48", "pinball L00 0,9 calculée sur 250 lignes, M04 sur 300, publiée quand même")
def test_ml48_pinball_requires_the_same_rows_for_every_level_and_engine():
    import runner_m04_l11 as rn
    out = rn.interval_summary([_seed_rows(l00_gap=True)])
    assert out["pinball_10_50_90"] == {"m04": None, "l00": None}     # jamais une comparaison sur des lignes différentes
    assert out["pinball_rows"] == 250                                # lignes complètes pour tous les niveaux


def test_ml48_pinball_still_published_on_complete_rows():
    import runner_m04_l11 as rn
    out = rn.interval_summary([_seed_rows()])
    assert out["pinball_10_50_90"]["m04"] is not None and out["pinball_rows"] == 300
