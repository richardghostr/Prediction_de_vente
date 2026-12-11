import pandas as pd

from src.data import clean


def _df():
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    a = pd.DataFrame({"date": dates, "store_id": "S1", "value": [10.0] * 10})
    b = pd.DataFrame({"date": dates, "store_id": "S2", "value": [500.0] * 10})
    return pd.concat([a, b], ignore_index=True)


def test_missing_dates_are_restored_and_filled_within_the_series():
    df = _df()
    df = df.drop(index=[3, 4])  # two missing days in S1
    out = clean.clean_dataframe(df, outlier_threshold=None)
    s1 = out[out["store_id"] == "S1"]
    assert len(s1) == 10, "the daily calendar must be complete"
    assert (s1["value"] == 10.0).all(), "gaps must be filled from the same series, not from S2"


def test_outliers_are_capped_per_series_without_dropping_rows():
    df = _df()
    df.loc[5, "value"] = 10_000.0  # spike in the small series S1
    out = clean.clean_dataframe(df, outlier_threshold=2.0)
    assert len(out) == len(df)
    assert out[out["store_id"] == "S1"]["value"].max() < 10_000
    # the big series is not treated as an outlier of the small one
    assert (out[out["store_id"] == "S2"]["value"] == 500.0).all()


def test_corrupted_quantities_are_repaired():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    qty = [20] * 25 + [5_000, 9_000, 50_000, 1e12, 1e15]
    df = pd.DataFrame({"date": dates, "product_id": "P1", "quantity": qty, "price": 2.0})
    df["value"] = df["quantity"] * df["price"]
    out = clean.clean_dataframe(df, outlier_threshold=None)
    assert out["quantity"].max() <= 20 * 20
    assert (out["value"] == out["quantity"] * out["price"]).all()
