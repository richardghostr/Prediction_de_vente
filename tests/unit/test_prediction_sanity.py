"""Inference sanity checks.

These would have caught the original bugs: predictions in log space
(~6.7 instead of ~966), config never loaded, forecast dated one day off,
and the API silently using the naive fallback.
"""
import math

import pandas as pd

from src.models import predict, predictor
from src.serve import api
from src.serve.schemas import SeriesRequest

COLS = ["date", "value", "store_id", "product_id", "price", "on_promo"]


def _series(df, store="S1", product="P1", n=120):
    part = df[(df.store_id == store) & (df.product_id == product)].sort_values("date").tail(n)
    return part[COLS].to_dict("records")


def test_forecast_is_in_the_order_of_magnitude_of_history(trained_model, sales_df):
    series = _series(sales_df)
    hist = pd.Series([p["value"] for p in series])
    res = predict.predict_series(series, horizon=7)

    assert res["method"] in ("LightGBM", "XGBoost")
    yhat = [p["yhat"] for p in res["forecast"]]
    assert len(yhat) == 7
    assert all(math.isfinite(v) and v >= 0 for v in yhat)
    ratio = sum(yhat) / len(yhat) / hist.tail(28).mean()
    assert 0.5 < ratio < 2.0, f"forecast mean is {ratio:.2f}x the recent history"
    # weekly pattern is reproduced, not a flat line
    assert max(yhat) > 1.2 * min(yhat)


def test_forecast_starts_the_day_after_the_last_observation(trained_model, sales_df):
    series = _series(sales_df)
    res = predict.predict_series(series, horizon=5)
    last = pd.Timestamp(series[-1]["date"])
    expected = [(last + pd.Timedelta(days=i)).strftime("%Y-%m-%d") for i in range(1, 6)]
    assert [p["ds"] for p in res["forecast"]] == expected


def test_horizon_beyond_training_horizon(trained_model, sales_df):
    res = predict.predict_series(_series(sales_df), horizon=20)
    assert len(res["forecast"]) == 20
    assert res["warning"] and "7 jours" in res["warning"]


def test_discontinued_series_forecasts_zero(trained_model, sales_df):
    res = predict.predict_series(_series(sales_df, "S2", "P2"), horizon=7)
    assert all(p["yhat"] == 0 for p in res["forecast"])


def test_multi_series_payload_is_forecast_per_series_and_summed(trained_model, sales_df):
    recent = sales_df[sales_df.date >= "2024-05-01"][COLS].to_dict("records")
    res = predict.predict_series(recent, horizon=3)
    assert len(res["per_series"]) == 4
    for i in range(3):
        total = sum(fc[i]["yhat"] for fc in res["per_series"].values())
        assert abs(res["forecast"][i]["yhat"] - total) < 0.05


def test_model_selection(trained_model, sales_df):
    series = _series(sales_df)
    assert predict.predict_series(series, horizon=2, model_name="XGBoost")["method"] == "XGBoost"
    assert predict.predict_series(series, horizon=2, model_name="LightGBM")["method"] == "LightGBM"
    assert set(predict.list_models()) == {"LightGBM", "XGBoost", "Auto"}


def test_ui_shim_uses_the_same_code_path(trained_model, sales_df):
    series = _series(sales_df)
    assert predictor.predict(series, horizon=4) == predict.predict_series(series, horizon=4)


def test_api_uses_the_trained_model(trained_model, sales_df):
    payload = SeriesRequest(id="s1p1", series=_series(sales_df))
    resp = api.predict(payload, horizon=7, model="Auto")
    assert resp.model_info["method"] in ("LightGBM", "XGBoost")
    assert len(resp.forecast) == 7


def test_naive_fallback_without_model(sales_df):
    # autouse fixture: empty artifacts dir
    series = _series(sales_df)
    res = predict.predict_series(series, horizon=3)
    assert res["method"] == "naive"
    assert all(p["yhat"] == series[-1]["value"] for p in res["forecast"])
