"""Clôture M04 (§8 du protocole de consolidation métier) : une absence d'alerte ne garantit pas la stabilité.

Le seuil de biais déjà appliqué par H-K2b est publié (`bias_threshold`) sans changer la règle ; l'interface le
montre sous le statut « stable ». Aucun nouveau seuil, aucun nouveau statut.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _ref(phi=1.0):
    return {"weekly_WAPE_mean": 0.3, "weekly_WAPE_min": 0.2, "weekly_WAPE_max": 0.45, "bias_pct": 0.0,
            "n_weeks": 8, "bias_dispersion": phi}


def _weeks(n, actual, forecast, wape=0.3):
    return [{"weekly_WAPE": wape, "actual": float(actual), "forecast": float(forecast), "bias_pct":
             (forecast - actual) / actual if actual else None} for _ in range(n)]


@pytest.mark.parametrize("volume", [5, 40, 2000])
def test_published_threshold_is_the_one_applied(volume):
    from src.evaluation import tracking
    weeks, ref = _weeks(6, volume, volume), _ref(phi=3.0)
    st = tracking.status(weeks, ref)
    assert st["status"] == "stable" and st["measured_weeks"] == 6
    assert st["bias_threshold"] == pytest.approx(tracking.bias_threshold(ref, 4 * volume))


def test_small_volumes_tolerate_a_larger_gap_than_large_ones():
    from src.evaluation import tracking
    small = tracking.status(_weeks(6, 5, 5), _ref(phi=3.0))["bias_threshold"]
    large = tracking.status(_weeks(6, 2000, 2000), _ref(phi=3.0))["bias_threshold"]
    assert large == pytest.approx(tracking.BIAS_GAP) and small > 0.5


def test_threshold_absent_before_four_measured_weeks():
    from src.evaluation import tracking
    st = tracking.status(_weeks(3, 50, 50), _ref())
    assert st["status"] == "stable" and st["bias_threshold"] is None and st["measured_weeks"] == 3


def test_rule_unchanged_alert_still_raised_beyond_threshold():
    from src.evaluation import tracking
    st = tracking.status(_weeks(6, 2000, 1500), _ref(phi=1.0))           # prévu 25 % trop bas, gros volume
    assert st["status"] == "watch" and st["bias_threshold"] == pytest.approx(tracking.BIAS_GAP)
    assert "trop basses" in " ".join(st["reasons"])


def test_ui_explains_that_no_alert_is_not_a_guarantee():
    js = (ROOT / "src" / "web" / "assets" / "js" / "views" / "models.js").read_text(encoding="utf-8")
    assert "function stableLimit(tr)" in js and 'data-testid="track-limit"' in js
    assert "Aucune alerte ne garantit pas la stabilité" in js and "tr.bias_threshold" in js


def test_z1_warning_says_a_long_silence_is_not_a_stop():
    """Arbitrage Z1 (§8) : Z1 conservée, avertissement explicite pour les commandes très espacées."""
    import pandas as pd
    from src.inference.predict import fallback_report
    from src.serve import explain
    counts, warns = fallback_report(pd.Series(["zero_observe"] * 7 + ["modele"] * 7), 0, [])
    text = " ".join(warns)
    assert counts["zero_observe"] == 7 and "ne prouve pas l'arrêt du produit" in text
    assert "commandes très espacées" in text and "forecasting.zero_rule: false" in text
    assert "longue absence de vente ne prouve pas l'arrêt du produit" in explain.FALLBACK_METHODS["zero_observe"]
