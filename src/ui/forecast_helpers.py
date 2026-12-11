"""Helpers shared by the Streamlit apps to run forecasts series by series.

Models are trained per (store_id, product_id) series. Summing every row of a
multi-series file per date (as the UI used to do) produces a series the model
has never seen (summed prices, promo flags and identifiers). Instead, each
series is forecast separately and the forecasts are summed afterwards.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

TOTAL_LABEL = "Toutes les séries (somme des prévisions)"
_ID_CANDIDATES = ("store_id", "product_id")


def detect_series_cols(df: pd.DataFrame) -> List[str]:
    """Columns identifying a series: store_id/product_id, or a generic `id`."""
    cols = [c for c in _ID_CANDIDATES if c in df.columns]
    if "id" in df.columns and "store_id" not in df.columns:
        cols = ["id"] + cols
    return cols


def series_labels(df: pd.DataFrame, series_cols: List[str]) -> List[str]:
    if not series_cols:
        return []
    keys = df[series_cols].dropna().astype(str).drop_duplicates().sort_values(series_cols)
    return [" / ".join(row) for row in keys.itertuples(index=False)]


def filter_series(df: pd.DataFrame, series_cols: List[str], label: str) -> pd.DataFrame:
    """Rows of the series called `label` (or all rows for TOTAL_LABEL)."""
    if not series_cols or label == TOTAL_LABEL:
        return df
    parts = label.split(" / ")
    mask = pd.Series(True, index=df.index)
    for c, v in zip(series_cols, parts):
        mask &= df[c].astype(str) == v
    return df[mask]


def _one_series_records(part: pd.DataFrame, date_col: str, value_col: str, series_cols: List[str]) -> List[Dict[str, Any]]:
    """Daily records for one series: value summed per day, other numeric
    columns averaged, text columns take the first value."""
    part = part.copy()
    part[date_col] = pd.to_datetime(part[date_col], errors="coerce").dt.floor("D")
    part = part.dropna(subset=[date_col])
    agg = {}
    for c in part.columns:
        if c == date_col:
            continue
        if c == value_col:
            agg[c] = "sum"
        elif pd.api.types.is_numeric_dtype(part[c]) and c not in series_cols:
            agg[c] = "mean"
        else:
            agg[c] = "first"
    daily = part.groupby(date_col, as_index=False).agg(agg).sort_values(date_col)
    if value_col in daily.columns:
        # a day whose values were all missing must stay missing, not 0
        has_value = part.groupby(date_col)[value_col].apply(lambda s: s.notna().any())
        daily.loc[~daily[date_col].map(has_value).fillna(False).astype(bool), value_col] = None

    records = []
    for row in daily.to_dict("records"):
        item = {"date": pd.Timestamp(row.pop(date_col)).date().isoformat()}
        val = row.pop(value_col, None)
        item["value"] = None if val is None or pd.isna(val) else float(val)
        for c, v in row.items():
            if c in ("date", "value") or v is None or (not isinstance(v, str) and pd.isna(v)):
                continue
            key = "store_id" if c == "id" else c
            item[key] = str(v) if c in series_cols or isinstance(v, str) else float(v)
        records.append(item)
    return records


def build_series_payloads(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    series_cols: Optional[List[str]] = None,
) -> List[Tuple[str, List[Dict[str, Any]]]]:
    """Split `df` into one payload per series: [(label, records), ...]."""
    if date_col not in df.columns:
        raise ValueError(f"Colonne de date manquante : {date_col}")
    if value_col not in df.columns:
        raise ValueError(f"Colonne de valeur manquante : {value_col}")
    df = df.copy()
    df[value_col] = pd.to_numeric(df[value_col], errors="coerce")
    series_cols = detect_series_cols(df) if series_cols is None else series_cols
    if not series_cols:
        return [("série", _one_series_records(df, date_col, value_col, []))]
    payloads = []
    for key, part in df.groupby(series_cols, sort=True, dropna=True):
        key = key if isinstance(key, tuple) else (key,)
        payloads.append((" / ".join(str(k) for k in key), _one_series_records(part, date_col, value_col, series_cols)))
    return payloads


def naive_forecast(records: List[Dict[str, Any]], horizon: int) -> Dict[str, Any]:
    last = next((r for r in reversed(records) if r.get("value") is not None), None)
    if last is None:
        raise ValueError("Aucune valeur observée dans les données.")
    base = pd.Timestamp(last["date"])
    return {
        "forecast": [
            {"ds": (base + timedelta(days=i)).date().isoformat(), "yhat": float(last["value"])}
            for i in range(1, horizon + 1)
        ],
        "method": "naive",
    }


def forecast_local(
    payloads: List[Tuple[str, List[Dict[str, Any]]]],
    horizon: int,
    model_name: str = "Auto",
    use_model: bool = True,
    predict_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Forecast each series with the local model (or the naive fallback)."""
    if predict_fn is None and use_model:
        from src.models.predict import predict_series as predict_fn
    results = []
    for label, records in payloads:
        if not any(r.get("value") is not None for r in records):
            continue
        if use_model:
            res = predict_fn(records, horizon=horizon, model_name=model_name)
        else:
            res = naive_forecast(records, horizon)
        results.append((label, res))
    return results


def forecast_api(
    payloads: List[Tuple[str, List[Dict[str, Any]]]],
    horizon: int,
    api_base: str,
    model_name: str = "Auto",
    timeout: int = 120,
) -> List[Tuple[str, Dict[str, Any]]]:
    """Forecast each series through the API batch endpoint."""
    import requests

    usable = [(label, recs) for label, recs in payloads if any(r.get("value") is not None for r in recs)]
    body = {"requests": [{"id": label, "series": recs} for label, recs in usable]}
    url = f"{api_base.rstrip('/')}/predict/batch"
    resp = requests.post(url, params={"horizon": horizon, "model": model_name}, json=body, timeout=timeout)
    if resp.status_code != 200:
        raise RuntimeError(f"Erreur API {resp.status_code}: {resp.text}")
    data = resp.json()
    if data.get("errors"):
        raise RuntimeError(f"Erreurs API : {data['errors']}")
    out = []
    for r in data.get("responses", []):
        info = r.get("model_info") or {}
        r["method"] = info.get("method")
        r["warning"] = info.get("warning")
        for p in r.get("forecast", []):
            p["ds"] = str(p["ds"])[:10]
        out.append((r.get("id"), r))
    return out


def combine_forecasts(results: List[Tuple[str, Dict[str, Any]]]) -> Dict[str, Any]:
    """Sum per-series forecasts by date; keep per-series detail."""
    if not results:
        raise ValueError("Aucune série avec des valeurs observées.")
    if len(results) == 1:
        res = dict(results[0][1])
        res.setdefault("per_series", {results[0][0]: res.get("forecast", [])})
        return res
    rows = [{"ds": str(p["ds"])[:10], "yhat": float(p["yhat"])} for _, r in results for p in r.get("forecast", [])]
    total = pd.DataFrame(rows).groupby("ds", as_index=False)["yhat"].sum().sort_values("ds")
    methods = sorted({str(r.get("method")) for _, r in results if r.get("method")})
    warnings = sorted({r.get("warning") for _, r in results if r.get("warning")})
    first_info = results[0][1].get("model_info") or {}
    return {
        "id": None,
        "forecast": [{"ds": d, "yhat": round(v, 2)} for d, v in zip(total["ds"], total["yhat"])],
        "per_series": {label: r.get("forecast", []) for label, r in results},
        "method": methods[0] if len(methods) == 1 else ", ".join(methods),
        "warning": " ".join(warnings) or None,
        "model_info": {**first_info, "n_series": len(results)},
    }


def history_total(df: pd.DataFrame, date_col: str, value_col: str) -> pd.DataFrame:
    """Observed history summed per day, as columns ds / y (for charts)."""
    hist = df[[date_col, value_col]].copy()
    hist[date_col] = pd.to_datetime(hist[date_col], errors="coerce").dt.floor("D")
    hist[value_col] = pd.to_numeric(hist[value_col], errors="coerce")
    hist = hist.dropna()
    hist = hist.groupby(date_col, as_index=False)[value_col].sum()
    return hist.rename(columns={date_col: "ds", value_col: "y"}).sort_values("ds").reset_index(drop=True)
