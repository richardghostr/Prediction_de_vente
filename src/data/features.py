"""Advanced feature engineering pipeline for time series sales forecasting.

Group-aware version: computes lags, rolling stats, and other features per group
(store_id, product_id) to avoid leakage between different time series.

Horizon-aware: with ``horizon=H`` every history-based feature (lags, rolling
statistics, EWMA) only uses values that are at least H rows old. A model trained
on such features can forecast J+1..J+H in one shot from the last observed day J,
and the features of the forecast rows are computed exactly like at training time.

Lags/rolling windows are computed per row, so each series must be on a
continuous daily calendar (``src.data.clean.clean_dataframe`` completes
missing dates).

Features:
- Calendar features + cyclical sin/cos encodings + yearly Fourier terms
- Lags, rolling mean/std/min/max, EWMA (all shifted by the horizon)
- Lag interaction features
- Bayesian target encoding of group columns (fitted on the training period only)
- Label encoding of categorical columns (mappings are JSON-serialisable)

Usage:
    python src/data/features.py --in data/interim --out data/processed --lags 1,2,3,7,14,21,28 --windows 7,14,28
"""

from typing import List, Optional
import numpy as np
import pandas as pd


class FeatureResult:
    """DataFrame wrapper returned by the pipeline helpers.

    Behaves like the DataFrame for read access (``res["col"]``, ``res.columns``)
    and can be unpacked: ``df, encoders = build_feature_pipeline(...)``.
    """

    def __init__(self, df: pd.DataFrame, encoders: dict):
        self._df = df
        self._enc = encoders

    def __getitem__(self, key):
        return self._df.__getitem__(key)

    def __getattr__(self, name):
        return getattr(self._df, name)

    def __iter__(self):
        yield self._df
        yield self._enc

    def __len__(self):
        return len(self._df)

    def to_tuple(self):
        return (self._df, self._enc)

    def __repr__(self):
        return repr(self._df)


def _group_keys(df: pd.DataFrame, group_cols: Optional[List[str]]):
    """Return a list of Series usable in groupby, or None when ungrouped."""
    if group_cols and all(c in df.columns for c in group_cols):
        return [df[c] for c in group_cols]
    return None


def _shifted(df: pd.DataFrame, value_col: str, shift: int, keys) -> pd.Series:
    if keys is not None:
        return df.groupby(keys, sort=False)[value_col].shift(shift)
    return df[value_col].shift(shift)


# ---------------------------------------------------------------------------
# Time features with cyclical encoding
# ---------------------------------------------------------------------------

def add_time_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add calendar-based time features with cyclical sin/cos encoding."""
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    dt = df[date_col].dt

    # Raw features useful for tree models
    df["year"] = dt.year
    df["month"] = dt.month
    df["day"] = dt.day
    df["dayofweek"] = dt.dayofweek
    df["is_weekend"] = df["dayofweek"].isin([5, 6]).astype(int)
    df["quarter"] = dt.quarter
    df["week_of_year"] = dt.isocalendar().week.astype(int)
    df["dayofyear"] = dt.dayofyear
    df["day_of_month"] = dt.day
    df["is_month_start"] = dt.is_month_start.astype(int)
    df["is_month_end"] = dt.is_month_end.astype(int)

    # Cyclical encoding: sin/cos transforms capture the circular nature
    # of periodic features (e.g., December is close to January)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["day_of_year_sin"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["day_of_year_cos"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)
    df["week_sin"] = np.sin(2 * np.pi * df["week_of_year"] / 52)
    df["week_cos"] = np.cos(2 * np.pi * df["week_of_year"] / 52)

    # Fourier terms for complex seasonality (2 harmonics for yearly pattern)
    for k in range(1, 3):
        df[f"fourier_yearly_sin_{k}"] = np.sin(2 * np.pi * k * df["dayofyear"] / 365.25)
        df[f"fourier_yearly_cos_{k}"] = np.cos(2 * np.pi * k * df["dayofyear"] / 365.25)

    return df


# ---------------------------------------------------------------------------
# Lag features (per-group if group_cols provided)
# ---------------------------------------------------------------------------

def add_lags(
    df: pd.DataFrame,
    value_col: str = "value",
    lags: Optional[List[int]] = None,
    date_col: str = "date",
    group_cols: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Create lag features. When group_cols is given, lags are computed
    within each group to avoid leakage between different time series."""
    df = df.copy()
    if lags is None:
        lags = [1, 2, 3, 7, 14, 21, 28]
    sort_cols = [c for c in [*(group_cols or []), date_col] if c in df.columns]
    df = df.sort_values(by=sort_cols)
    keys = _group_keys(df, group_cols)

    for lag in lags:
        df[f"lag_{lag}"] = _shifted(df, value_col, lag, keys)
    return df


# ---------------------------------------------------------------------------
# Rolling features (per-group if group_cols provided)
# ---------------------------------------------------------------------------

def add_rolling_features(
    df: pd.DataFrame,
    value_col: str = "value",
    windows: Optional[List[int]] = None,
    date_col: str = "date",
    group_cols: Optional[List[str]] = None,
    shift: int = 1,
) -> pd.DataFrame:
    """Rolling mean, std, min and max over values that are at least `shift`
    rows old (shift=1: one-step-ahead features; shift=H: direct H-step model)."""
    df = df.copy()
    if windows is None:
        windows = [7, 14, 28]
    sort_cols = [c for c in [*(group_cols or []), date_col] if c in df.columns]
    df = df.sort_values(by=sort_cols)
    keys = _group_keys(df, group_cols)
    shift = max(1, int(shift))
    base = _shifted(df, value_col, shift, keys)

    for w in windows:
        mp = min(w, max(w // 2, 3))  # at least half the window (or 3) for reliable stats

        def _roll(stat):
            if keys is not None:
                grouped = base.groupby([k.values for k in keys], sort=False)
                return grouped.transform(lambda x: getattr(x.rolling(window=w, min_periods=mp), stat)())
            return getattr(base.rolling(window=w, min_periods=mp), stat)()

        df[f"roll_mean_{w}"] = _roll("mean")
        df[f"roll_std_{w}"] = _roll("std").fillna(0)
        df[f"roll_min_{w}"] = _roll("min")
        df[f"roll_max_{w}"] = _roll("max")

    return df


# ---------------------------------------------------------------------------
# Exponentially weighted moving average (EWMA) features
# ---------------------------------------------------------------------------

def add_ewma_features(
    df: pd.DataFrame,
    value_col: str = "value",
    spans: Optional[List[int]] = None,
    group_cols: Optional[List[str]] = None,
    shift: int = 1,
) -> pd.DataFrame:
    """Add EWMA features (over values at least `shift` rows old)."""
    df = df.copy()
    if spans is None:
        spans = [7, 14, 28]
    keys = _group_keys(df, group_cols)
    base = _shifted(df, value_col, max(1, int(shift)), keys)

    for span in spans:
        mp = max(span // 2, 3)
        if keys is not None:
            df[f"ewma_{span}"] = base.groupby([k.values for k in keys], sort=False).transform(
                lambda x: x.ewm(span=span, min_periods=mp).mean()
            )
        else:
            df[f"ewma_{span}"] = base.ewm(span=span, min_periods=mp).mean()
    return df


# ---------------------------------------------------------------------------
# Lag-derived interaction features
# ---------------------------------------------------------------------------

def add_lag_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Add features derived from relationships between lags."""
    df = df.copy()

    # Lag differences (momentum)
    if "lag_1" in df.columns and "lag_7" in df.columns:
        df["lag_diff_1_7"] = df["lag_1"] - df["lag_7"]
    if "lag_7" in df.columns and "lag_14" in df.columns:
        df["lag_diff_7_14"] = df["lag_7"] - df["lag_14"]
    if "lag_1" in df.columns and "lag_14" in df.columns:
        df["lag_diff_1_14"] = df["lag_1"] - df["lag_14"]

    # Lag ratios (relative change)
    if "lag_1" in df.columns and "lag_7" in df.columns:
        df["lag_ratio_1_7"] = df["lag_1"] / df["lag_7"].replace(0, np.nan)

    # Rolling coefficient of variation
    for w in [7, 14, 28]:
        mean_col = f"roll_mean_{w}"
        std_col = f"roll_std_{w}"
        if mean_col in df.columns and std_col in df.columns:
            df[f"roll_cv_{w}"] = df[std_col] / df[mean_col].replace(0, np.nan)
            df[f"roll_cv_{w}"] = df[f"roll_cv_{w}"].fillna(0).clip(-10, 10)

    # Range feature
    for w in [7, 14, 28]:
        min_col = f"roll_min_{w}"
        max_col = f"roll_max_{w}"
        if min_col in df.columns and max_col in df.columns:
            df[f"roll_range_{w}"] = df[max_col] - df[min_col]

    return df


def add_more_features(df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Add extra engineered features: lag ratios/diffs and crossed categories.

    Only lags that already exist are used, so the features respect the horizon
    used to build them (`horizon` is kept for backward compatibility).
    """
    df = df.copy()

    # Ratios and differences between typical lags
    if "lag_7" in df.columns and "lag_14" in df.columns:
        df["ratio_lag7_lag14"] = df["lag_7"] / (df["lag_14"].replace(0, np.nan) + 1e-9)
        df["diff_lag7_lag14"] = df["lag_7"] - df["lag_14"]

    # Crossed categorical features (string concat then label-encode later)
    if "store_id" in df.columns and "dayofweek" in df.columns:
        df["store_dayofweek"] = df["store_id"].astype(str) + "_" + df["dayofweek"].astype(str)
    if "month" in df.columns and "store_id" in df.columns:
        df["month_store"] = df["month"].astype(str) + "_" + df["store_id"].astype(str)

    return df


# ---------------------------------------------------------------------------
# Categorical encoding (label encoding for tree-based models)
# ---------------------------------------------------------------------------

def encode_categorical(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    encoders: Optional[dict] = None,
) -> FeatureResult:
    """Label-encode categorical columns. Returns (df, encoders_dict).

    Mappings use string keys so they survive a JSON round-trip. When `encoders`
    already holds a mapping for a column (inference), it is reused and unknown
    categories are encoded as -1.
    """
    df = df.copy()
    if cols is None:
        cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if encoders is None:
        encoders = {}

    for c in cols:
        if c not in df.columns:
            continue
        as_str = df[c].astype(str).where(df[c].notna())
        if c not in encoders:
            values = sorted(as_str.dropna().unique())
            encoders[c] = {v: i for i, v in enumerate(values)}
        df[c] = as_str.map(encoders[c]).fillna(-1).astype(int)

    return FeatureResult(df, encoders)


# ---------------------------------------------------------------------------
# Target encoding with smoothing (Bayesian target encoding)
# ---------------------------------------------------------------------------

def add_target_encoding(
    df: pd.DataFrame,
    cols: List[str],
    target_col: str = "value",
    smoothing: float = 10.0,
    encoders: Optional[dict] = None,
    is_train: bool = True,
    fit_mask: Optional[pd.Series] = None,
) -> FeatureResult:
    """Bayesian target encoding: encodes categorical as smoothed target mean.

    For each category c: enc(c) = (n_c * mean_c + m * global_mean) / (n_c + m)
    where m = smoothing parameter.

    When training, statistics are computed only on rows where `fit_mask` is
    True (typically the training period) so that validation/test targets never
    leak into the features. At inference the stored encoders are applied.
    """
    df = df.copy()
    if encoders is None:
        encoders = {}

    fit_df = df if fit_mask is None else df[fit_mask]
    fit_df = fit_df[fit_df[target_col].notna()]
    global_mean = float(fit_df[target_col].mean()) if len(fit_df) else 0.0

    for c in cols:
        if c not in df.columns:
            continue
        enc_col = f"{c}_target_enc"
        key = f"{c}_target"

        if is_train:
            stats = fit_df.groupby(fit_df[c].astype(str))[target_col].agg(["mean", "count"])
            smoothed = (stats["count"] * stats["mean"] + smoothing * global_mean) / (stats["count"] + smoothing)
            enc_map = {str(k): float(v) for k, v in smoothed.items()}
            encoders[key] = {"map": enc_map, "global_mean": global_mean}
        if key in encoders:
            info = encoders[key]
            df[enc_col] = df[c].astype(str).map(info["map"]).fillna(info["global_mean"]).astype(float)
        else:
            df[enc_col] = global_mean

    return FeatureResult(df, encoders)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_feature_pipeline(
    df: pd.DataFrame,
    date_col: str = "date",
    value_col: str = "value",
    lags: Optional[List[int]] = None,
    windows: Optional[List[int]] = None,
    group_cols: Optional[List[str]] = None,
    categorical_cols: Optional[List[str]] = None,
    encoders: Optional[dict] = None,
    is_train: bool = True,
    horizon: int = 1,
    fit_end_date=None,
) -> FeatureResult:
    """Full feature engineering pipeline.

    Args:
        horizon: forecast horizon H. Lags < H are dropped and rolling/EWMA
            features are computed on values shifted by H, so every feature of
            day t only depends on values up to t-H.
        fit_end_date: when training, target-encoding statistics are fitted on
            rows strictly before this date (the training period) only.

    Returns (df_with_features, encoders_dict) so that the same encoding
    can be reused at inference time.
    """
    df = df.copy()
    horizon = max(1, int(horizon))

    if lags is None:
        lags = [1, 2, 3, 7, 14, 21, 28]
    if windows is None:
        windows = [7, 14, 28]
    lags = sorted({int(lag) for lag in lags if int(lag) >= horizon}) or [horizon]

    # Normalize common column aliases
    alias_map = {}
    if "id" in df.columns:
        if "store_id" not in df.columns:
            alias_map["id"] = "store_id"
        elif "product_id" not in df.columns:
            alias_map["id"] = "product_id"
    if "product_id" not in df.columns and "product" in df.columns:
        alias_map["product"] = "product_id"
    if "price" not in df.columns and "unit_price" in df.columns:
        alias_map["unit_price"] = "price"
    if alias_map:
        df = df.rename(columns=alias_map)

    # Detect group columns if present in data
    if group_cols is None:
        try:
            from src.config import GROUP_COLS
            group_cols = [c for c in GROUP_COLS if c in df.columns]
        except ImportError:
            group_cols = [c for c in ("store_id", "product_id") if c in df.columns]
    group_cols = [c for c in (group_cols or []) if c in df.columns]

    # Copy so that cached inference encoders are never mutated
    encoders = dict(encoders) if encoders else {}

    # Sort by group + date for correct temporal ordering
    sort_cols = [c for c in group_cols + [date_col] if c in df.columns]
    df = df.sort_values(sort_cols).reset_index(drop=True)

    # 1. Time features (cyclical + calendar)
    df = add_time_features(df, date_col=date_col)

    # 2. Lags (group-aware, all >= horizon)
    df = add_lags(df, value_col=value_col, lags=lags, date_col=date_col, group_cols=group_cols)

    # 3. Rolling features (group-aware, shifted by the horizon)
    df = add_rolling_features(
        df, value_col=value_col, windows=windows, date_col=date_col, group_cols=group_cols, shift=horizon
    )

    # 4. EWMA features (group-aware, shifted by the horizon)
    df = add_ewma_features(df, value_col=value_col, spans=windows, group_cols=group_cols, shift=horizon)

    # 5. Lag interaction features
    df = add_lag_interactions(df)

    # 5.5 Additional engineered features
    df = add_more_features(df, horizon=horizon)

    # 6. Target encoding for categorical group columns (Bayesian smoothed)
    target_enc_cols = [
        c for c in group_cols
        if pd.api.types.is_object_dtype(df[c]) or isinstance(df[c].dtype, pd.CategoricalDtype)
        or f"{c}_target" in encoders
    ]
    if target_enc_cols:
        fit_mask = None
        if is_train and fit_end_date is not None:
            fit_mask = df[date_col] < pd.Timestamp(fit_end_date)
        df, encoders = add_target_encoding(
            df, cols=target_enc_cols, target_col=value_col,
            encoders=encoders, is_train=is_train, fit_mask=fit_mask,
        )

    # 7. Label-encode categorical columns (for tree models)
    if categorical_cols is None:
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    df, encoders = encode_categorical(df, cols=categorical_cols, encoders=encoders)

    return FeatureResult(df, encoders)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv=None):
    import argparse

    parser = argparse.ArgumentParser(
        description="Calcul des features a partir des CSV nettoyes"
    )
    parser.add_argument("--in", dest="input", default="data/interim")
    parser.add_argument("--out", dest="output", default="data/processed")
    parser.add_argument("--lags", default="1,2,3,7,14,21,28")
    parser.add_argument("--windows", default="7,14,28")
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--pattern", default="*_clean.csv")
    parser.add_argument("--no-verbose", dest="verbose", action="store_false")
    return parser.parse_args(argv)


def _parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main(argv=None) -> int:
    args = parse_args(argv)
    lags = _parse_int_list(args.lags)
    windows = _parse_int_list(args.windows)

    from pathlib import Path

    inp = Path(args.input)
    outd = Path(args.output)

    try:
        files = [inp] if inp.is_file() else list(inp.glob(args.pattern))
        if not files:
            print(f"[features] aucun fichier correspondant dans {inp}")
            return 2

        outd.mkdir(parents=True, exist_ok=True)
        for f in files:
            try:
                df = pd.read_csv(f)
            except Exception as e:
                print(f"[features] ignore {f} : {e}")
                continue

            feat, _ = build_feature_pipeline(df, lags=lags, windows=windows, horizon=args.horizon)
            out_name = f"{f.stem.replace('_clean', '')}_features{f.suffix}"
            outp = outd / out_name
            feat.to_csv(outp, index=False)
            print(f"[features] ecrit {outp}  ({len(feat)} lignes, {len(feat.columns)} colonnes)")

    except Exception as e:
        print(f"[features] erreur : {e}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
