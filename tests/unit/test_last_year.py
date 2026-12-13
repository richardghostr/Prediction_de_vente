"""Variables « même période l'an dernier » du modèle global (src/models/global_gbm.py).

Scénario synthétique contrôlé : 3 ans de ventes, une montée de fin d'année (×2,5 en décembre)
qui revient chaque année. On vérifie : activation seulement avec ≥ 2 ans, aucune fuite, même
prévision pour une série seule que dans le panel, et que la montée est mieux anticipée."""
import numpy as np
import pandas as pd
import pytest

import src.models.global_gbm as gg
from src.features.build import FeatureSpec
from src.models.global_gbm import GlobalGBMForecaster

PARAMS = {"params": {"n_estimators": 400, "num_leaves": 31, "min_child_samples": 20}}


def _panel(start="2022-01-01", end="2024-12-31", seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    season = np.where(dates.month == 12, 2.5, np.where(dates.month == 11, 1.4, 1.0))
    rows = []
    for store, prod, base in [("S1", "P1", 6.0), ("S1", "P2", 3.0), ("S2", "P1", 4.0), ("S2", "P2", 2.0)]:
        lam = base * season * (1 + 0.2 * (dates.dayofweek >= 5))
        rows.append(pd.DataFrame({"date": dates, "store_id": store, "product_id": prod,
                                  "quantity": rng.poisson(lam).astype(float)}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def spec():
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", [], 7, [7, 14], [7])


@pytest.fixture(scope="module")
def panel():
    return _panel()


@pytest.fixture(scope="module")
def model(panel, spec):
    train = panel[panel["date"] <= "2024-10-31"]
    return GlobalGBMForecaster(spec, PARAMS, seed=42, inner_holdout_days=28).fit(train)


def test_only_with_two_years(spec):
    short = _panel("2023-06-01", "2024-10-31")
    m = GlobalGBMForecaster(spec, PARAMS, seed=42, inner_holdout_days=28).fit(short)
    assert not m.yearly and not any(c.startswith("ly") for c in m.columns)


def test_features_present_and_no_leak(model, panel):
    assert model.yearly and {"ly7", "ly28", "ly_o28", "ly_ratio_tot", "ly_ratio_store"} <= set(model.columns)
    o = pd.Timestamp("2024-11-30")
    hist = panel[panel["date"] <= o]
    fut = panel[(panel["date"] > o) & (panel["date"] <= o + pd.Timedelta(days=7))].assign(quantity=np.nan)
    a = model.predict(hist, fut)
    poisoned = pd.concat([hist, panel[panel["date"] > o].assign(quantity=1e6)])   # tout le futur falsifié
    b = model.predict(poisoned, fut)
    assert np.allclose(a, b)


def test_single_series_same_as_full_panel(model, panel):
    """Simulation d'une série seule : les rapports « an dernier » viennent des totaux appris."""
    train = panel[panel["date"] <= "2024-10-31"]
    end = train["date"].max()
    fut = panel[(panel["date"] > end) & (panel["date"] <= end + pd.Timedelta(days=7))].assign(quantity=np.nan)
    full = model.predict(train, fut)
    one = fut[(fut["store_id"] == "S1") & (fut["product_id"] == "P1")]
    alone = model.predict(train[(train["store_id"] == "S1") & (train["product_id"] == "P1")], one)
    assert np.allclose(alone, full.loc[one.index], rtol=1e-6)


def test_december_ramp_is_anticipated(model, panel, spec, monkeypatch):
    """Origine fin novembre : sans « an dernier », le modèle ne voit que le niveau de novembre."""
    train = panel[panel["date"] <= "2024-10-31"]
    monkeypatch.setattr(gg, "YEARLY_MIN_DAYS", 10 ** 9)
    without = GlobalGBMForecaster(spec, PARAMS, seed=42, inner_holdout_days=28).fit(train)
    errs = {"with": [], "without": []}
    for o in pd.date_range("2024-11-24", "2024-12-15", freq="7D"):
        hist = panel[panel["date"] <= o]
        fut = panel[(panel["date"] > o) & (panel["date"] <= o + pd.Timedelta(days=7))]
        y = fut["quantity"].sum()
        errs["with"].append(model.predict(hist, fut.assign(quantity=np.nan)).sum() - y)
        errs["without"].append(without.predict(hist, fut.assign(quantity=np.nan)).sum() - y)
    assert np.abs(errs["with"]).sum() < np.abs(errs["without"]).sum()
