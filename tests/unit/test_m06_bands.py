"""M06-L01 (UX-01) : état publié de la fourchette d'une série (``src/serve/bands.py``).

La fourchette n'est annoncée que si des bornes existent ; le niveau publié est nominal, distinct de la couverture
observée au test ; chaque absence a un motif. Aucune borne n'est fabriquée ici.
"""
from __future__ import annotations

import json

import numpy as np

from src.serve import bands

NAN = float("nan")
TABLES = {"method": "calibrated", "day": {"n": 640, "levels": [0.1, 0.9], "horizon": 7}}
QC = {"day": {"intervals": {"80": {"coverage": 0.74, "width": 3.2, "n": 1820}}}}


def _h(n):
    return np.arange(1, n + 1)


def test_complete_band():
    r = bands.summarize([1] * 7, [3] * 7, _h(7), tables=TABLES, calibrated=True, horizon=7, test_qc=QC, run_id="r1")
    assert r["status"] == "disponible" and r["motif"] is None
    assert r["nominal_level"] == 0.8 and r["quantiles"] == [0.1, 0.9]
    assert r["calibration"] == {"status": "étalonné", "n": 640, "horizon": 7,
                                "source": "validation (bloc d'étalonnage)"}
    assert r["observed"]["coverage"] == 0.74 and r["observed"]["n"] == 1820
    assert r["run_id"] == "r1"


def test_partial_beyond_calibrated_horizon():
    lo = [1] * 7 + [NAN] * 7
    r = bands.summarize(lo, lo, _h(14), tables=TABLES, calibrated=True, horizon=7)
    assert r["status"] == "partielle" and r["days_with_band"] == 7 and r["days_total"] == 14
    assert "jusqu'au jour 7" in r["motif"] and "au-delà de 7 jours" in r["motif"]


def test_partial_other_gaps():
    lo = [1, NAN, 1, 1]
    r = bands.summarize(lo, lo, _h(4), tables=TABLES, calibrated=True, horizon=7)
    assert r["status"] == "partielle" and "certains jours" in r["motif"]


def test_no_table():
    r = bands.summarize([NAN] * 7, [NAN] * 7, _h(7), tables={}, calibrated=False)
    assert r["status"] == "indisponible" and "pas de table" in r["motif"]
    assert r["calibration"]["status"] == "absent"


def test_old_model_before_calibration():
    r = bands.summarize([NAN] * 7, [NAN] * 7, _h(7), tables={"method": "legacy", "day": {"n": 10}}, calibrated=False)
    assert r["status"] == "indisponible" and "avant l'étalonnage" in r["motif"]
    assert r["calibration"]["status"] == "non étalonné"


def test_no_day_table():
    r = bands.summarize([NAN] * 7, [NAN] * 7, _h(7), tables={"method": "calibrated", "week": {}}, calibrated=True)
    assert r["status"] == "indisponible" and "au jour" in r["motif"]


def test_whole_forecast_beyond_horizon():
    r = bands.summarize([NAN] * 3, [NAN] * 3, np.arange(8, 11), tables=TABLES, calibrated=True, horizon=7)
    assert r["status"] == "indisponible" and "au-delà de 7 jours" in r["motif"]


def test_short_history_abstention():
    r = bands.summarize([NAN] * 7, [NAN] * 7, _h(7), tables=TABLES, calibrated=True, horizon=7)
    assert r["status"] == "indisponible" and "abstention" in r["motif"]


def test_zero_bounds_are_bounds_not_absence():
    lo = [1, 1, 0, 0]
    r = bands.summarize(lo, lo, _h(4), tables=TABLES, calibrated=True, horizon=7)
    assert r["status"] == "disponible"


def test_observed_coverage_absent_or_invalid():
    assert bands.observed_coverage(None) is None
    assert bands.observed_coverage({"day": {"intervals": {"80": {"coverage": None, "n": 5}}}}) is None
    assert bands.observed_coverage({"day": {"intervals": {"80": {"coverage": 0.8, "n": 0}}}}) is None
    assert bands.observed_coverage({"day": {"intervals": {"80": {"coverage": NAN, "n": 5}}}}) is None
    assert bands.observed_coverage({"day": {"intervals": {"50": {"coverage": 0.5, "n": 5}}}}) is None


def test_empty_forecast():
    r = bands.summarize([], [], [], tables=TABLES, calibrated=True, horizon=7)
    assert r["status"] == "indisponible" and r["days_total"] == 0


def test_strict_json():
    r = bands.summarize([1, NAN], [2, NAN], _h(2), tables=TABLES, calibrated=True, horizon=1, test_qc=QC)
    json.dumps(r, allow_nan=False)
