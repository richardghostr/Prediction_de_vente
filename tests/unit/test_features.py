import os
import sys
from pathlib import Path

import pandas as pd

# Ensure the repository `src/` directory is importable as a top-level package named `src`.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import clean, features


def _make_train_df():
    return pd.DataFrame(
        {
            "date": pd.date_range("2023-01-01", periods=10, freq="D"),
            "value": [1, 2, None, 4, 100, 6, 7, None, 9, 10],
            "category": ["a", "b", "a", "b", "a", "b", "a", "b", "a", "b"],
        }
    )


def test_clean_and_time_features():
    df = _make_train_df()
    # use a slightly lower threshold to reliably remove the clear outlier in the sample
    cleaned = clean.clean_dataframe(df, date_col="date", value_col="value", fill_strategy="mean", outlier_threshold=2.0)
    assert "date" in cleaned.columns
    assert cleaned["value"].isna().sum() == 0
    # After removing the outlier (100) it should no longer appear in the values
    assert not (cleaned["value"] == 100).any()


def test_lags_and_rolling():
    df = _make_train_df()
    cleaned = clean.clean_dataframe(df, date_col="date", value_col="value", fill_strategy="ffill", outlier_threshold=None)
    feat = features.build_feature_pipeline(cleaned, date_col="date", value_col="value", lags=[1, 2], windows=[3])
    # lags created
    assert "lag_1" in feat.columns and "lag_2" in feat.columns
    # rolling mean created
    assert "roll_mean_3" in feat.columns
    # time features
    assert "dayofweek" in feat.columns and "is_weekend" in feat.columns


def test_encode_categorical():
    df = _make_train_df()
    enc = features.encode_categorical(df, cols=["category"])
    assert enc["category"].dtype.kind in "iu"



def _two_series():
    dates = pd.date_range("2024-01-01", periods=60, freq="D")
    a = pd.DataFrame({"date": dates, "store_id": "S1", "product_id": "P1", "value": range(60)})
    b = pd.DataFrame({"date": dates, "store_id": "S2", "product_id": "P1", "value": [1000 + i for i in range(60)]})
    return pd.concat([a, b], ignore_index=True)


def test_horizon_shifts_every_history_feature():
    df = _two_series()
    feat, _ = features.build_feature_pipeline(df, lags=[1, 3, 7, 14], windows=[7], horizon=7)
    # lags shorter than the horizon are dropped (they would not be known at forecast time)
    assert "lag_1" not in feat.columns and "lag_3" not in feat.columns
    assert "lag_7" in feat.columns and "lag_14" in feat.columns
    s1 = feat[feat["value"] < 1000].sort_values("date").reset_index(drop=True)
    # day 30 (value 30): rolling mean over the 7 values ending 7 days earlier = 17..23
    row = s1[s1["value"] == 30].iloc[0]
    assert row["roll_mean_7"] == sum(range(17, 24)) / 7
    assert row["lag_7"] == 23


def test_features_never_mix_series():
    feat, _ = features.build_feature_pipeline(_two_series(), lags=[1], windows=[7], horizon=1)
    s2 = feat[feat["value"] >= 1000]
    assert s2["lag_1"].dropna().min() >= 1000


def test_target_encoding_only_uses_training_period():
    df = _two_series()
    cutoff = pd.Timestamp("2024-02-01")
    _, enc_a = features.build_feature_pipeline(df, lags=[7], windows=[7], horizon=7, fit_end_date=cutoff)
    df2 = df.copy()
    df2.loc[df2["date"] >= cutoff, "value"] = 1e9  # future values must not matter
    _, enc_b = features.build_feature_pipeline(df2, lags=[7], windows=[7], horizon=7, fit_end_date=cutoff)
    assert enc_a["store_id_target"] == enc_b["store_id_target"]


def test_encoders_survive_json_round_trip():
    import json

    df = _two_series()
    feat_train, enc = features.build_feature_pipeline(df, lags=[7], windows=[7], horizon=7)
    enc_json = json.loads(json.dumps(enc))
    feat_inf, _ = features.build_feature_pipeline(df, lags=[7], windows=[7], horizon=7,
                                                  encoders=enc_json, is_train=False)
    for col in ("store_id", "product_id", "store_id_target_enc", "store_dayofweek"):
        assert (feat_train[col].values == feat_inf[col].values).all(), col
