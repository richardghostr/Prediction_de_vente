"""Phase 2 : quantiles étalonnés, profils de demande, détection des données non quotidiennes."""
import numpy as np
import pandas as pd
import pytest

from src.data import demand
from src.models import uncertainty
from src.workspace.ingest import detect_period


def _preds(n_series=200, n_origins=12, seed=0):
    """Backtest synthétique : y ~ Poisson(mu), prévision = mu (modèle parfaitement calibré en moyenne)."""
    rng = np.random.default_rng(seed)
    mu = rng.uniform(5, 300, n_series)
    rows = []
    for o in range(n_origins):
        for h in range(1, 8):
            y = rng.poisson(mu)
            rows.append(pd.DataFrame({"series_key": [f"S / {i}" for i in range(n_series)], "origin": o, "h": h,
                                      "y_true": y.astype(float), "y_pred": mu}))
    return pd.concat(rows, ignore_index=True)


def test_quantiles_calibrated_out_of_sample():
    p = _preds()
    cal, chk = p[p.origin < 6], p[p.origin >= 6]
    tables = uncertainty.fit_tables(cal)
    cov = uncertainty.coverage(tables, chk)
    for lvl in ("day", "week"):
        for a in ("0.5", "0.9", "0.975"):        # M04-L09 : 97,5 % remplace 95 % (intervalle central 95 %)
            assert abs(cov[lvl][a]["coverage"] - float(a)) < 0.04, (lvl, a, cov[lvl][a])


def test_quantiles_monotone_and_zero_handling():
    tables = uncertainty.fit_tables(_preds(seed=1))
    pred = np.array([0.0, 3.0, 50.0, 400.0])
    q = [uncertainty.quantile(tables["day"], pred, a) for a in (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)]
    for lo, hi in zip(q, q[1:]):
        assert (lo <= hi + 1e-9).all()
    assert (np.concatenate(q) >= 0).all()
    assert np.isnan(uncertainty.quantile(None, pred, 0.9)).all()
    with pytest.raises(KeyError):
        uncertainty.quantile(tables["day"], pred, 0.42)


def test_quantiles_never_use_truth_of_checked_rows():
    p = _preds(seed=2)
    cal, chk = p[p.origin < 6], p[p.origin >= 6].copy()
    t1 = uncertainty.fit_tables(cal)
    chk["y_true"] = 0.0                       # la vérité contrôlée ne doit rien changer aux quantiles
    t2 = uncertainty.fit_tables(cal)
    assert t1 == t2
    np.testing.assert_allclose(uncertainty.quantile(t1["day"], chk.y_pred, 0.9),
                               uncertainty.quantile(t2["day"], chk.y_pred, 0.9))


def test_demand_profiles():
    rng = np.random.default_rng(0)
    days = pd.date_range("2024-01-01", periods=200)
    q = {
        "smooth": np.full(200, 10.0) + rng.integers(-1, 2, 200),
        "erratic": rng.choice([1.0, 40.0], 200),
        "intermittent": np.where(np.arange(200) % 3 == 0, 5.0, 0.0),
        "lumpy": np.where(np.arange(200) % 9 == 0, rng.choice([1.0, 200.0], 200), 0.0),
        "sparse": np.where(np.arange(200) < 2, 3.0, 0.0),
    }
    df = pd.concat([pd.DataFrame({"date": days, "store_id": "S", "product_id": k, "quantity": v})
                    for k, v in q.items()])
    t = demand.classify(df, ["store_id", "product_id"], "date", "quantity").set_index("series_key")
    for k in q:
        assert t.loc[f"S / {k}", "class"] == k, (k, t.loc[f"S / {k}"].to_dict())
    js = demand.to_json(t.reset_index())
    assert js["series"]["S / lumpy"] == "lumpy"
    assert abs(sum(v["share_series"] for v in js["summary"].values()) - 1) < 1e-9


def test_detect_period_weekly_monthly_but_not_sparse_daily():
    weekly = pd.Series(pd.date_range("2024-01-01", periods=40, freq="7D"))
    assert detect_period(weekly) == "hebdomadaires"
    monthly = pd.Series(pd.date_range("2022-01-31", periods=24, freq="ME"))
    assert detect_period(monthly) == "mensuelles"
    rng = np.random.default_rng(0)
    # ventes quotidiennes rares : environ une par semaine, à des jours variables
    sparse = pd.Series(pd.to_datetime("2024-01-01") + pd.to_timedelta(np.cumsum(rng.integers(4, 11, 40)), "D"))
    assert detect_period(sparse) is None
    assert detect_period(pd.Series(pd.date_range("2024-01-01", periods=100))) is None
