"""Suivi dans le temps : origines, mesures par semaine et règle de dégradation (cas construits à la main)."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import tracking as trk

REF = {"weekly_WAPE_mean": 0.20, "weekly_WAPE_min": 0.15, "weekly_WAPE_max": 0.25, "bias_pct": 0.0, "n_weeks": 8}


def _w(wape, actual=100.0, forecast=100.0, cov=None, n=None):
    d = {"weekly_WAPE": wape, "actual": actual, "forecast": forecast, "stock_coverage": cov}
    if n is not None:
        d["stock_coverage_n"] = n               # M04-L13 (ML-51) : effectif de la couverture
    return d


def test_origins_only_complete_weeks():
    o = trk.origins_after("2024-01-07", "2024-01-20", horizon=7)
    assert [str(x.date()) for x in o] == ["2024-01-07"]          # 01-14 + 7 = 01-21 > 01-20
    o = trk.origins_after("2024-01-07", "2024-01-21", horizon=7)
    assert [str(x.date()) for x in o] == ["2024-01-07", "2024-01-14"]
    assert trk.origins_after("2024-01-07", "2024-01-13", horizon=7) == []


def test_per_origin_measures():
    rows = []
    for o, f in (("2024-01-07", 1.0), ("2024-01-14", 2.0)):
        for d in range(1, 8):
            for k, y in (("A", 10.0), ("B", 0.0)):
                rows.append({"origin": pd.Timestamp(o), "date": pd.Timestamp(o) + pd.Timedelta(days=d),
                             "series_key": k, "y_true": y, "y_pred": y * f + (1.0 if k == "B" else 0.0)})
    weeks = trk.per_origin(pd.DataFrame(rows))
    assert [w["origin"] for w in weeks] == ["2024-01-07", "2024-01-14"]
    w1, w2 = weeks
    assert w1["start"] == "2024-01-08" and w1["end"] == "2024-01-14" and w1["n_series"] == 2
    assert w1["actual"] == 70 and w1["forecast"] == 77
    assert w1["WAPE"] == pytest.approx(7 / 70) and w1["weekly_WAPE"] == pytest.approx(7 / 70)
    assert w1["bias_pct"] == pytest.approx(0.1)
    assert w2["weekly_WAPE"] == pytest.approx((70 + 7) / 70)
    assert "stock_coverage" not in w1                              # pas de table => pas de couverture


def test_reference_from_test_weeks():
    ref = trk.reference([{"weekly_WAPE": 0.1}, {"weekly_WAPE": 0.3}, {"weekly_WAPE": float("nan")}],
                        {"bias_pct": -0.05})
    assert ref == {"weekly_WAPE_mean": pytest.approx(0.2), "weekly_WAPE_min": 0.1, "weekly_WAPE_max": 0.3,
                   "bias_pct": -0.05, "n_weeks": 2,
                   "bias_dispersion": None}        # K2 (H-K2b) : semaines sans totaux -> dispersion inconnue
    assert trk.reference([], {}) is None


def test_status_rule():
    assert trk.status([], REF)["status"] == "none"
    assert trk.status([_w(0.2)], None)["status"] == "unknown"
    # dans la plage du test
    assert trk.status([_w(0.18), _w(0.22), _w(0.2), _w(0.24)], REF)["status"] == "stable"
    # une seule mauvaise semaine : rien (bruit normal)
    assert trk.status([_w(0.18), _w(0.2), _w(0.2), _w(0.3)], REF)["status"] == "stable"
    # deux de suite au-dessus de la pire semaine du test : à surveiller
    s = trk.status([_w(0.2), _w(0.3), _w(0.3)], REF)
    assert s["status"] == "watch" and len(s["reasons"]) == 1
    # trois de suite : dégradée
    assert trk.status([_w(0.3), _w(0.3), _w(0.3)], REF)["status"] == "degraded"
    # moyenne des 4 dernières > pire semaine ET > 1,25 × moyenne : dégradée
    s = trk.status([_w(0.24), _w(0.30), _w(0.24), _w(0.30)], REF)
    assert s["status"] == "degraded" and s["recent_weekly_WAPE"] == pytest.approx(0.27)
    # moyenne > 1,25 × moyenne du test mais sous la pire semaine : pas de dégradation
    assert trk.status([_w(0.24), _w(0.27), _w(0.24), _w(0.24)], REF)["status"] == "stable"
    # biais et couverture : seulement à partir de 4 semaines
    assert trk.status([_w(0.2, 100, 85)] * 3, REF)["status"] == "stable"
    s = trk.status([_w(0.2, 100, 85)] * 4, REF)
    assert s["status"] == "watch" and "trop basses" in s["reasons"][0]
    s = trk.status([_w(0.2, 100, 115)] * 4, REF)
    assert s["status"] == "watch" and "trop hautes" in s["reasons"][0]
    s = trk.status([_w(0.2, cov=0.6, n=20)] * 4, REF)                 # 80 valeurs ≥ n_min(0,9) = 50
    # M05-L10-BIS : motif métier de couverture (contrat textuel migré, jamais « stock conseillé »)
    assert s["status"] == "watch" and "quantile nominal 90 %" in s["reasons"][0]
    assert "stock conseillé" not in s["reasons"][0]
    assert trk.status([_w(0.2, cov=0.9, n=20)] * 4, REF)["status"] == "stable"
    # M04-L13 (ML-51) : effectif absent ou insuffisant → aucune alerte, « non évalué » avec motif
    for n in (None, 5):
        s = trk.status([_w(0.2, cov=0.6, n=n)] * 4, REF)
        assert s["status"] == "stable" and any("effectif insuffisant" in m for m in s["not_evaluated"])


def test_status_is_monotonic_in_error():
    """Plus l'erreur récente est grande, plus le statut est grave (jamais l'inverse)."""
    order = {"stable": 0, "watch": 1, "degraded": 2}
    prev = 0
    for e in np.linspace(0.1, 0.6, 26):
        lvl = order[trk.status([_w(float(e))] * 4, REF)["status"]]
        assert lvl >= prev
        prev = lvl
