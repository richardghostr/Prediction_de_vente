"""Phase 1 de l'audit : variable reportée (fuite du prix), modèle global « à l'origine »,
ensemble, jours fériés de tout pays, lignes qui ne sont pas des produits, prévision « nulle »."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.data.split import rolling_origins
from src.evaluation.backtest import backtest
from src.evaluation.metrics import wape
from src.models.base import Forecaster
from src.models.ensemble import EnsembleForecaster, combine
from src.models.global_gbm import GlobalGBMForecaster


# --- fuite du prix : la valeur future d'une variable reportée n'est jamais transmise ----------
class SpyPrice(Forecaster):
    name = "spy"

    def predict(self, history, future):
        self.seen = future.copy()
        self.last = history.sort_values("date").groupby(["store_id", "product_id"])["price"].last()
        return pd.Series(0.0, index=future.index)


def test_carried_forward_price_is_last_known_value(panel, spec):
    p = panel.copy()
    p["price"] = np.where(p["date"].dt.day % 2 == 0, 10.0, 99.0)     # le prix change chaque jour
    o = rolling_origins(pd.Timestamp("2023-09-01"), pd.Timestamp("2023-09-07"), 7)
    spy = SpyPrice(replace(spec, carried_forward=["price"]))
    backtest(spy, p, o, 7, pd.Timestamp("2023-09-07"), spy.spec)
    seen = spy.seen.set_index(["store_id", "product_id"])["price"]
    assert (seen == spy.last.reindex(seen.index).to_numpy()).all()     # jamais le vrai prix futur
    # M04-L02 (ML-02) : le prix est toujours reporté, même non déclaré ; le prix réel futur n'est transmis
    # que dans le scénario « oracle » (mesure seulement)
    default = SpyPrice(spec)
    backtest(default, p, o, 7, pd.Timestamp("2023-09-07"), spec)
    seen = default.seen.set_index(["store_id", "product_id"])["price"]
    assert (seen == default.last.reindex(seen.index).to_numpy()).all()
    oracle = SpyPrice(spec)
    backtest(oracle, p, o, 7, pd.Timestamp("2023-09-07"), spec, scenario="oracle")
    assert set(oracle.seen["price"]) == {default.last.iloc[0]}           # prix : reporté même en oracle


# --- modèle global : bat le naïf, n'utilise pas le futur, prévoit une série seule ---------------
@pytest.fixture(scope="module")
def gbm(panel, spec, cfg):
    train = panel[panel["date"] <= "2023-08-31"]
    return GlobalGBMForecaster(spec, cfg.models["lightgbm"], seed=42, inner_holdout_days=28).fit(train)


def test_global_gbm_beats_naive(gbm, panel, spec):
    from src.models.baselines import SeasonalNaiveForecaster
    o = rolling_origins(pd.Timestamp("2023-09-01"), pd.Timestamp("2023-10-31"), 7)
    a = backtest(gbm, panel, o, 7, pd.Timestamp("2023-10-31"), spec)
    b = backtest(SeasonalNaiveForecaster(spec), panel, o, 7, pd.Timestamp("2023-10-31"), spec)
    assert wape(a["y_true"], a["y_pred"]) < wape(b["y_true"], b["y_pred"])
    assert gbm.describe()["feature_importance"] and gbm.best_iteration >= 1


def test_global_gbm_ignores_future_sales(gbm, panel, spec):
    o = pd.Timestamp("2023-09-10")
    hist = panel[panel["date"] <= o]
    fut = panel[(panel["date"] > o) & (panel["date"] <= o + pd.Timedelta(days=7))].copy()
    a = gbm.predict(hist, fut.assign(quantity=np.nan))
    b = gbm.predict(hist, fut.assign(quantity=1e6))                       # cible future falsifiée
    poisoned = pd.concat([hist, panel[panel["date"] > o].assign(quantity=1e6)])
    c = gbm.predict(poisoned, fut.assign(quantity=np.nan))                # historique au-delà de l'origine
    assert np.allclose(a, b) and np.allclose(a, c) and a.index.equals(fut.index)


def test_global_gbm_single_series_uses_known_context(gbm, panel, spec):
    """Simulation d'une seule série depuis la fin des données : même prévision que dans le panel complet."""
    train = panel[panel["date"] <= "2023-08-31"]
    end = train["date"].max()
    fut = panel[(panel["date"] > end) & (panel["date"] <= end + pd.Timedelta(days=7))].assign(quantity=np.nan)
    full = gbm.predict(train, fut)
    one = fut[(fut["store_id"] == "S1") & (fut["product_id"] == "P1")]
    alone = gbm.predict(train[(train["store_id"] == "S1") & (train["product_id"] == "P1")], one)
    assert np.allclose(alone, full.loc[one.index], rtol=1e-6)


# --- ensemble ---------------------------------------------------------------------------------
def test_combine_is_row_aligned_mean():
    base = pd.DataFrame({"origin": ["o"] * 3, "series_key": ["a", "b", "c"], "h": [1, 1, 1],
                         "y_true": [1.0, 2.0, 3.0]})
    p1 = base.assign(y_pred=[1.0, 2.0, 3.0], model="x")
    p2 = base.iloc[::-1].assign(y_pred=[30.0, 20.0, 10.0], model="y")    # autre ordre de lignes
    out = combine([p1, p2])
    assert out["y_pred"].tolist() == [5.5, 11.0, 16.5]


def test_ensemble_predict_is_member_mean(spec):
    class Const(Forecaster):
        def __init__(self, v):
            super().__init__(spec)
            self.v = v

        def predict(self, history, future):
            return pd.Series(self.v, index=future.index)

    fut = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=3)}, index=[5, 6, 7])
    e = EnsembleForecaster(spec, {"members": ["a", "b"]}, members={"a": Const(2.0), "b": Const(4.0)})
    assert e.predict(fut, fut).tolist() == [3.0, 3.0, 3.0]


# --- jours fériés de tout pays ------------------------------------------------------------------
def test_holidays_any_country():
    from src.features.calendar import calendar_flags, event_flags, supported_countries
    assert {"FR", "EC", "GB", "DE", "SN"} <= set(supported_countries())
    f = calendar_flags(pd.Series(pd.to_datetime(["2010-12-25", "2010-12-28", "2010-06-02"])), "GB")
    assert list(f["is_holiday"]) == [1, 1, 0] and set(f) == set(event_flags("GB"))
    with pytest.raises(ValueError):
        event_flags("ZZ")


# --- lignes qui ne sont pas des produits --------------------------------------------------------
def test_non_product_codes():
    from src.data.quality import non_product_codes
    codes = [f"{i:05d}" for i in range(40)] + ["POST", "M", "BANK CHARGES", "Frais de port", "Remise", "DOT"]
    assert set(non_product_codes(codes)) == {"POST", "M", "BANK CHARGES", "Frais de port", "Remise", "DOT"}
    # familles en toutes lettres (Favorita) : aucune n'est visée
    assert non_product_codes(["BEVERAGES", "DAIRY", "EGGS", "HOME CARE", "PET SUPPLIES"]) == []


# --- prévision « nulle » ------------------------------------------------------------------------
def test_reliability_flags_worse_than_zero():
    from src.serve.service import reliability
    assert reliability(0.1) == "bonne" and reliability(0.5) == "faible" and reliability(1.2) == "insuffisante"


def test_selection_warns_when_no_model_beats_zero(cfg):
    from src.models.train import select_model
    res = {m: {"overall": {"WAPE": w}} for m, w in {"naive": 1.4, "weekday_mean": 1.2, "lightgbm": 1.1}.items()}
    assert "prévision nulle" in select_model(res, cfg)["reason"]
