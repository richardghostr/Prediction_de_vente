"""Module d'inférence unique (utilisé par l'API et par les interfaces Streamlit).

Chaque modèle entraîné par ``src.models.train`` est accompagné d'un fichier de
configuration au nom fixe ``<stem>_config.json`` placé à côté de ``<stem>.pkl``.
Il contient tout ce qu'il faut pour reproduire les features d'entraînement :
horizon, lags, fenêtres, encodeurs, liste ordonnée des features, transformation
de la cible et correction de biais. Les artefacts sans ce fichier (anciens
notebooks) sont ignorés.

Stratégie directe : un modèle entraîné avec un horizon H prédit J+1..J+H d'un
coup. On ajoute H lignes futures (valeur inconnue) à l'historique, on calcule
leurs features avec le même pipeline qu'à l'entraînement et on prédit ces
lignes. Au-delà de H jours, l'opération est répétée en réutilisant les valeurs
prédites.

Usage :
    from src.models.predict import predict_series
    predict_series([{"date": "2025-01-01", "value": 10, "store_id": "S001", "product_id": "P001"}, ...], horizon=14)
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.clean import clean_dataframe  # noqa: E402
from src.data.features import build_feature_pipeline  # noqa: E402

_artifacts_dir = os.environ.get("MODELS_ARTIFACTS_DIR")
ARTIFACTS_PATH = Path(_artifacts_dir) if _artifacts_dir else (ROOT_DIR / "models" / "artifacts")

SUPPORTED_MODELS = ("LightGBM", "XGBoost")
_MODEL_ALIASES = {
    "lightgbm": "LightGBM", "lgbm": "LightGBM", "lgb": "LightGBM",
    "xgboost": "XGBoost", "xgb": "XGBoost",
}
SERIES_ID_COLS = ("store_id", "product_id")
# Exogenous columns whose future value is assumed known/constant
_FUTURE_DEFAULTS = {"on_promo": 0}

_MODEL_CACHE: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Model discovery & loading
# ---------------------------------------------------------------------------

def list_model_configs(artifacts_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Return the configs of all usable models, oldest first.

    A model is usable when ``<stem>_config.json`` declares a ``model_type`` and
    ``feature_names`` and the matching ``.pkl`` exists.
    """
    d = Path(artifacts_dir) if artifacts_dir else ARTIFACTS_PATH
    if not d.exists():
        return []
    out = []
    for cfg_path in sorted(d.glob("*_config.json")):
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(cfg, dict) or "model_type" not in cfg or "feature_names" not in cfg:
            continue
        model_file = cfg.get("model_file") or (cfg_path.name[: -len("_config.json")] + ".pkl")
        model_path = cfg_path.parent / model_file
        if not model_path.exists():
            continue
        cfg = dict(cfg)
        cfg["_model_path"] = str(model_path)
        cfg["_config_path"] = str(cfg_path)
        out.append(cfg)
    out.sort(key=lambda c: (str(c.get("trained_at", "")), c["_config_path"]))
    return out


def normalize_model_name(model_name: Optional[str]) -> str:
    if not model_name:
        return "Auto"
    return _MODEL_ALIASES.get(str(model_name).strip().lower(), "Auto")


def _test_score(cfg: Dict[str, Any]) -> float:
    metrics = cfg.get("metrics") or {}
    for key in ("MAE_test_corrected", "MAE_test"):
        v = metrics.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v):
            return float(v)
    return float("inf")


def find_model_config(model_name: str = "Auto") -> Optional[Dict[str, Any]]:
    """Latest model of the requested type; for 'Auto', the best latest model
    (lowest test MAE) among the supported types."""
    cfgs = list_model_configs()
    if not cfgs:
        return None
    name = normalize_model_name(model_name)
    if name != "Auto":
        matches = [c for c in cfgs if c["model_type"] == name]
        return matches[-1] if matches else None
    latest_by_type: Dict[str, Dict[str, Any]] = {}
    for c in cfgs:
        latest_by_type[c["model_type"]] = c
    return min(latest_by_type.values(), key=_test_score)


def load_model(model_name: str = "Auto") -> Tuple[Any, Optional[Dict[str, Any]]]:
    """Return (model, config) or (None, None) when no usable model exists."""
    cfg = find_model_config(model_name)
    if cfg is None:
        return None, None
    path = cfg["_model_path"]
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path], cfg


def get_model(model_name: str = "Auto"):
    model, _ = load_model(model_name)
    if model is None:
        raise FileNotFoundError(f"Aucun modèle entraîné dans {ARTIFACTS_PATH}. Lancez : python -m src.models.train")
    return model


def get_model_path(model_name: str = "Auto") -> Optional[str]:
    cfg = find_model_config(model_name)
    return cfg["_model_path"] if cfg else None


def get_model_config(model_name: str = "Auto") -> Dict[str, Any]:
    return find_model_config(model_name) or {}


def list_models() -> Dict[str, Optional[str]]:
    """Latest model path per supported type (plus 'Auto')."""
    out = {name: get_model_path(name) for name in SUPPORTED_MODELS}
    out["Auto"] = get_model_path("Auto")
    return out


# ---------------------------------------------------------------------------
# History preparation
# ---------------------------------------------------------------------------

def _series_to_frame(series: List[Dict[str, Any]]) -> pd.DataFrame:
    if not series:
        raise ValueError("Série vide")
    df = pd.DataFrame(series)
    if "date" not in df.columns:
        raise ValueError("Chaque point doit contenir une clé `date`")
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.floor("D")
    df = df.dropna(subset=["date"])
    if "value" not in df.columns:
        df["value"] = np.nan
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    if "store_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "store_id"})
    for c in SERIES_ID_COLS:
        if c in df.columns:
            df[c] = df[c].astype(str).where(df[c].notna())
    return df


def _prepare_history(df: pd.DataFrame, group_cols: List[str], extra_cols: List[str],
                     outlier_threshold: Optional[float] = 3.0) -> pd.DataFrame:
    """Daily, gap-free history cleaned exactly like the training data
    (corrupted quantities repaired, outliers capped per series), restricted to
    the columns the model can use."""
    helper = [c for c in ("quantity", "price") if c in df.columns and c not in extra_cols]
    keep = ["date", "value"] + group_cols + [c for c in extra_cols if c in df.columns and c not in group_cols]
    hist = df[keep + helper].copy().sort_values("date")
    for c in extra_cols + helper:
        if c in hist.columns:
            hist[c] = pd.to_numeric(hist[c], errors="coerce")
    hist = clean_dataframe(hist, date_col="date", value_col="value", fill_strategy="ffill",
                           outlier_threshold=outlier_threshold, group_cols=group_cols)
    hist["value"] = hist["value"].clip(lower=0)
    return hist[keep].reset_index(drop=True)


def _last_value(df: pd.DataFrame) -> Optional[float]:
    vals = df["value"].dropna()
    return float(vals.iloc[-1]) if len(vals) else None


def _future_rows(history: pd.DataFrame, n: int, group_cols: List[str], extra_cols: List[str]) -> pd.DataFrame:
    last = history.iloc[-1]
    dates = pd.date_range(history["date"].max() + pd.Timedelta(days=1), periods=n, freq="D")
    fut = pd.DataFrame({"date": dates, "value": np.nan})
    for c in group_cols:
        fut[c] = last[c]
    for c in extra_cols:
        if c in history.columns:
            known = history[c].dropna()
            fut[c] = _FUTURE_DEFAULTS.get(c, known.iloc[-1] if len(known) else np.nan)
    return fut


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------

def _naive_forecast(history: pd.DataFrame, last_val: float, horizon: int) -> List[Dict[str, Any]]:
    last_date = history["date"].max()
    return [
        {"ds": (last_date + pd.Timedelta(days=i)).strftime("%Y-%m-%d"), "yhat": round(float(last_val), 2)}
        for i in range(1, horizon + 1)
    ]


def _apply_postprocess(pred: np.ndarray, X: pd.DataFrame, bias: float, zero_window: Optional[int]) -> np.ndarray:
    """Bias correction, clipping at 0, and forced 0 for inactive series.
    Must stay identical to `src.models.train.postprocess`."""
    out = np.clip(np.asarray(pred, dtype=float) + bias, 0, None)
    out = np.where(np.isfinite(out), out, 0.0)
    col = f"roll_max_{zero_window}"
    if zero_window and col in X.columns:
        out[(X[col] == 0).to_numpy()] = 0.0
    return out


def _model_forecast(model, cfg: Dict[str, Any], history: pd.DataFrame, horizon: int,
                    group_cols: List[str], extra_cols: List[str]) -> List[Dict[str, Any]]:
    H = int(cfg["horizon"])
    feature_names = list(cfg["feature_names"])
    bias = float(cfg.get("bias_correction") or 0.0)
    log_target = cfg.get("target_transform") == "log1p"
    forecast: List[Dict[str, Any]] = []
    remaining = horizon

    while remaining > 0:
        k = min(H, remaining)
        last_date = history["date"].max()
        frame = pd.concat([history, _future_rows(history, k, group_cols, extra_cols)], ignore_index=True)
        feats, _ = build_feature_pipeline(
            frame, date_col="date", value_col="value",
            lags=cfg["lags"], windows=cfg["windows"], group_cols=group_cols or None,
            categorical_cols=None, encoders=cfg.get("encoders") or {}, is_train=False, horizon=H,
        )
        fut = feats[feats["date"] > last_date].sort_values("date")
        X = fut.reindex(columns=feature_names)
        raw = np.asarray(model.predict(X), dtype=float)
        if log_target:
            raw = np.expm1(np.clip(raw, None, 30))
        yhat = _apply_postprocess(raw, X, bias, cfg.get("zero_if_inactive_window"))

        new_rows = frame[frame["date"] > last_date].sort_values("date").copy()
        new_rows["value"] = yhat
        history = pd.concat([history, new_rows], ignore_index=True)
        forecast.extend(
            {"ds": d.strftime("%Y-%m-%d"), "yhat": round(float(v), 2)} for d, v in zip(fut["date"], yhat)
        )
        remaining -= k
    return forecast


def _predict_one_series(df: pd.DataFrame, horizon: int, model_name: str) -> Dict[str, Any]:
    group_cols = [c for c in SERIES_ID_COLS if c in df.columns]
    model, cfg = load_model(model_name)
    extra_cols = [c for c in (cfg or {}).get("feature_names", []) if c in df.columns and c not in group_cols]
    history = _prepare_history(df, group_cols, extra_cols, (cfg or {}).get("outlier_threshold", 3.0))
    last_val = _last_value(history)
    if last_val is None:
        raise ValueError("Aucune valeur observée sur laquelle baser la prévision")

    if model is None:
        return {
            "id": None,
            "forecast": _naive_forecast(history, last_val, horizon),
            "method": "naive",
            "warning": "Aucun modèle entraîné trouvé. Lancez : python -m src.models.train",
            "model_info": {"method": "naive"},
        }

    warnings = []
    lags, windows = cfg["lags"], cfg["windows"]
    min_history = int(max(lags) + max(windows))
    if len(history) < min_history:
        warnings.append(
            f"Le modèle a besoin d'au moins {min_history} jours d'historique ({len(history)} fournis) : "
            "les prévisions seront moins fiables."
        )
    missing_ids = [c for c in cfg.get("group_cols", []) if c not in group_cols]
    if missing_ids:
        warnings.append(f"Identifiants de série absents ({', '.join(missing_ids)}) : précision réduite.")
    if horizon > int(cfg["horizon"]):
        warnings.append(
            f"Le modèle est entraîné pour {cfg['horizon']} jours : au-delà, les prévisions s'appuient sur "
            "des valeurs elles-mêmes prédites (moins fiables)."
        )

    forecast = _model_forecast(model, cfg, history, horizon, group_cols, extra_cols)
    return {
        "id": None,
        "forecast": forecast,
        "method": cfg["model_type"],
        "warning": " ".join(warnings) or None,
        "min_history_required": min_history,
        "actual_history": int(len(history)),
        "model_info": {
            "method": cfg["model_type"],
            "model_path": cfg["_model_path"],
            "trained_at": cfg.get("trained_at"),
            "horizon_trained": cfg["horizon"],
            "bias_correction": cfg.get("bias_correction"),
        },
    }


def predict_series(series: List[Dict[str, Any]], horizon: int = 7, model_name: str = "Auto") -> Dict[str, Any]:
    """Prévoit `horizon` jours après la dernière date de `series`.

    series: liste de dicts avec au moins `date` et `value`, idéalement
        `store_id`, `product_id`, `price`, `on_promo`.
        Si plusieurs séries (store_id, product_id) sont présentes, chacune est
        prévue séparément ; `forecast` contient alors leur somme et
        `per_series` le détail.
    model_name: 'Auto' (meilleur modèle disponible), 'LightGBM' ou 'XGBoost'.
    """
    horizon = int(horizon)
    if horizon < 1:
        raise ValueError("horizon doit être >= 1")
    df = _series_to_frame(series)
    if df.empty:
        raise ValueError("Aucune date valide dans la série")
    group_cols = [c for c in SERIES_ID_COLS if c in df.columns]

    if not group_cols or df.groupby(group_cols, dropna=False).ngroups == 1:
        return _predict_one_series(df, horizon, model_name)

    per_series: Dict[str, List[Dict[str, Any]]] = {}
    results = []
    for key, part in df.groupby(group_cols, sort=True, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        label = " / ".join(str(k) for k in key)
        try:
            res = _predict_one_series(part, horizon, model_name)
        except ValueError:
            continue  # series without any observed value
        results.append(res)
        per_series[label] = res["forecast"]
    if not results:
        raise ValueError("Aucune valeur observée sur laquelle baser la prévision")

    total = (
        pd.DataFrame([p for r in results for p in r["forecast"]])
        .groupby("ds", as_index=False)["yhat"].sum()
        .sort_values("ds")
    )
    warnings = sorted({r["warning"] for r in results if r.get("warning")})
    first = results[0]
    return {
        "id": None,
        "forecast": [{"ds": d, "yhat": round(float(v), 2)} for d, v in zip(total["ds"], total["yhat"])],
        "per_series": per_series,
        "method": first["method"],
        "warning": " ".join(warnings) or None,
        "model_info": {**first.get("model_info", {}), "n_series": len(results)},
    }


if __name__ == "__main__":
    print("Module provides `predict_series(series, horizon, model_name)`.")
    print(f"Modèles disponibles : {list_models()}")
