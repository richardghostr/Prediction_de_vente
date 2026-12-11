"""Variables explicatives : absence de fuite, encodeurs appris sur le train, calendrier."""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.features.build import build_features, feature_names, fit_encoders
from src.features.calendar import black_friday, calendar_flags, easter, french_holidays


def test_no_target_or_identifier_leaks_into_features(spec):
    names = feature_names(spec)
    assert spec.target not in names and "split" not in names and spec.date_col not in names


def test_features_do_not_depend_on_last_h_days(panel, spec):
    """Prévision directe : les variables du jour t n'utilisent que les ventes <= t-H.
    Modifier les ventes de t-H+1..t ne doit RIEN changer aux variables du jour t."""
    df = panel[panel["split"] == "train"].drop(columns=["split", "split_order"]).reset_index(drop=True)
    enc = fit_encoders(df, spec)
    target_day = pd.Timestamp("2023-06-15")
    base = build_features(df, spec, enc)
    leaked = df.copy()
    recent = (leaked.date > target_day - pd.Timedelta(days=spec.horizon)) & (leaked.date <= target_day)
    leaked.loc[recent, spec.target] = 1e6
    later = leaked.date > target_day
    leaked.loc[later, spec.target] = 1e6
    alt = build_features(leaked, spec, enc)
    rows = df.date == target_day
    pd.testing.assert_frame_equal(base.loc[rows, feature_names(spec)], alt.loc[rows, feature_names(spec)])


def test_lag_values_are_exact(panel, spec):
    df = panel[(panel.store_id == "S1") & (panel.product_id == "P1")].reset_index(drop=True)
    X = build_features(df, spec, fit_encoders(df, spec))
    assert np.allclose(X["lag_7"].iloc[7:].to_numpy(), df[spec.target].iloc[:-7].to_numpy())
    assert X["lag_7"].iloc[:7].isna().all()


def test_encoders_are_fitted_on_training_data_only(panel, spec):
    train = panel[panel.split == "train"]
    enc = fit_encoders(train, spec)
    changed = panel.copy()
    changed.loc[changed.split != "train", "price"] = 999.0
    assert fit_encoders(changed[changed.split == "train"], spec) == enc
    assert enc["ref_price"]["S1 / P1"] == pytest.approx(train[(train.store_id == "S1") & (train.product_id == "P1")]
                                                        .price.median())


def test_unknown_series_gets_neutral_code(panel, spec):
    df = panel[panel.split == "train"].head(60).copy()
    enc = fit_encoders(df, spec)
    other = df.assign(store_id="S99")
    assert (build_features(other, spec, enc)["store_id_code"] == -1).all()


def test_calendar_dates():
    assert easter(2024) == dt.date(2024, 3, 31) and easter(2025) == dt.date(2025, 4, 20)
    assert black_friday(2024) == dt.date(2024, 11, 29) and black_friday(2025) == dt.date(2025, 11, 28)
    h = french_holidays(2025)
    assert len(h) == 11 and dt.date(2025, 6, 9) in h        # lundi de Pentecôte
    assert dt.date(2025, 5, 29) in h                         # Ascension
    f = calendar_flags(pd.Series(pd.to_datetime(["2025-12-25", "2025-12-26", "2025-11-28", "2025-12-31"])))
    assert f["is_holiday"].tolist() == [1, 0, 0, 0]
    assert f["is_black_friday"].tolist() == [0, 0, 1, 0]
    assert f["is_new_years_eve"].tolist() == [0, 0, 0, 1]
