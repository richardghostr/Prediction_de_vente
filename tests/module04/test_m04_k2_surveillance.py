"""Consolidation complémentaire K2 : règle de biais de la surveillance sur faibles volumes (ML-54).

Constat (banc `experiment_m04_k2_monitoring.py`, lecture semaine par semaine, graines d'ajustement) : sur des
ventes intermittentes SANS changement, la règle de biais (écart fixe de 10 % sur 4 semaines) alerte dans 171 et
114 tirages sur 200 (4 et 30 séries). Un écart de 10 % sur 4 semaines de petits volumes est du bruit ordinaire.
Données synthétiques déterministes ; reproduction en xfail strict au 46ae8b0, non-régression depuis H-K2b.
"""


def _ref(scale=1.0):
    from src.evaluation import tracking
    actual = [20, 35, 25, 31, 18, 38, 27, 30]           # 8 semaines de test, prévision 28 par semaine
    rows = [{"weekly_WAPE": w, "actual": a * scale, "forecast": 28.0 * scale}
            for a, w in zip(actual, (0.35, 0.6, 0.4, 0.45, 0.5, 0.55, 0.3, 0.4))]
    return tracking.reference(rows, {"bias_pct": 0.0})


def _weeks(scale=1.0):
    return [{"weekly_WAPE": 0.3, "actual": a * scale, "forecast": 28.0 * scale} for a in (24, 22, 25, 23)]


def test_ml54_small_volume_bias_within_noise_does_not_alert():
    from src.evaluation import tracking
    st = tracking.status(_weeks(), _ref())          # 94 vendus pour 112 prévus : 1,4 écart-type du hasard
    assert st["status"] == "stable", st["reasons"]


def test_large_volume_bias_still_alerts():
    from src.evaluation import tracking
    # référence à fort volume dont l'erreur hebdomadaire n'est que le bruit de Poisson (≈ √2 800 ≈ 53 unités)
    rows = [{"weekly_WAPE": 0.05, "actual": a, "forecast": 2800.0}
            for a in (2750, 2850, 2800, 2780, 2830, 2760, 2840, 2790)]
    ref = tracking.reference(rows, {"bias_pct": 0.0})
    assert ref["bias_dispersion"] == 1.0                   # plancher : jamais plus sensible que Poisson
    weeks = [{**w, "weekly_WAPE": 0.04} for w in _weeks(100.0)]   # erreur hebdomadaire dans la norme du test
    st = tracking.status(weeks, ref)                       # même écart de 19 % sur 11 200 unités : réel
    assert st["status"] == "watch" and any("trop hautes" in r for r in st["reasons"])


def test_reference_with_large_proportional_errors_tolerates_the_same_bias():
    from src.evaluation import tracking
    # la référence a montré ±30 % d'erreur hebdomadaire : 19 % sur 4 semaines reste dans ce qu'elle promettait
    st = tracking.status(_weeks(100.0), _ref(100.0))
    assert not any("trop" in r for r in st["reasons"])


def test_reference_without_weekly_totals_keeps_the_previous_rule():
    from src.evaluation import tracking
    ref = tracking.reference([{"weekly_WAPE": w} for w in (0.35, 0.6, 0.4)], {"bias_pct": 0.0})
    assert ref["bias_dispersion"] is None and tracking.bias_threshold(ref, 112.0) == tracking.BIAS_GAP
