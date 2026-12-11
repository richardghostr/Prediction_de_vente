"""Entraînement des modèles de prévision des ventes (LightGBM, XGBoost).

Stratégie directe multi-horizon : avec un horizon H, chaque feature d'un jour t
ne dépend que des valeurs jusqu'à t-H. Le modèle prédit donc J+1..J+H en une
seule fois à partir du dernier jour observé J, avec exactement les mêmes
features qu'à l'entraînement (voir ``src.models.predict``).

Découpage temporel (par date, toutes séries confondues) :

    |---------- train ----------|-- validation --|-- test --|
                                 valid_start      test_start

1. Sélection : entraînement sur *train*, early stopping (et Optuna en option)
   sur *validation*. Le biais moyen mesuré sur *validation* donne la correction
   de biais appliquée en production. L'encodage de la cible est ajusté sur
   *train* uniquement.
2. Évaluation : ré-entraînement sur train+validation, mesure sur *test*
   (jamais vu auparavant) et comparaison avec une baseline naïve saisonnière.
3. Production : ré-entraînement sur toutes les données (désactivable avec
   ``--no-refit``).

Les artefacts sont versionnés et ne sont jamais supprimés :

    models/artifacts/<prefix>_<timestamp>[_<tag>].pkl
    models/artifacts/<prefix>_<timestamp>[_<tag>]_config.json   (lu à l'inférence)
    models/metrics/<prefix>_metrics_<timestamp>[_<tag>].json
    models/metrics/<prefix>_feature_importance_<timestamp>[_<tag>].csv

Usage :
    python -m src.models.train
    python -m src.models.train --models lightgbm --optuna-trials 30
    python -m src.models.train --data data/interim/train.csv data/interim/validation.csv
    python -m src.models.train --if-missing      # ne fait rien si un modèle existe déjà
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data.clean import clean_dataframe  # noqa: E402
from src.data.features import build_feature_pipeline  # noqa: E402

MODEL_PREFIX = {"lightgbm": "lgbm", "xgboost": "xgb"}
MODEL_TYPE = {"lightgbm": "LightGBM", "xgboost": "XGBoost"}
TARGET_TRANSFORM = "log1p"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def effective_lags(lags: List[int], horizon: int) -> List[int]:
    """Lags actually used by the feature pipeline for this horizon."""
    return sorted({int(lag) for lag in lags if int(lag) >= horizon}) or [horizon]


def load_training_data(paths: List[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        if not Path(p).exists():
            raise FileNotFoundError(f"Fichier d'entraînement introuvable : {p}")
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    if "store_id" not in df.columns and "id" in df.columns:
        df = df.rename(columns={"id": "store_id"})
    return df


def prepare_data(df: pd.DataFrame, outlier_threshold: Optional[float]) -> pd.DataFrame:
    df = df.copy()
    if "on_promo" in df.columns:
        df["on_promo"] = (
            df["on_promo"].map({True: 1, False: 0, "True": 1, "False": 0, 1: 1, 0: 0}).fillna(0).astype(int)
        )
    df = clean_dataframe(df, date_col="date", value_col="value", fill_strategy="ffill",
                         outlier_threshold=outlier_threshold)
    df = df.dropna(subset=["value"])
    df["value"] = df["value"].clip(lower=0)
    return df.reset_index(drop=True)


def split_dates(dates: pd.Series, valid_days: int, test_days: int) -> Tuple[pd.Timestamp, pd.Timestamp]:
    unique = np.sort(pd.to_datetime(dates).unique())
    if len(unique) < valid_days + test_days + 30:
        raise ValueError(
            f"Historique trop court ({len(unique)} jours) pour valid_days={valid_days} + test_days={test_days}."
        )
    test_start = pd.Timestamp(unique[-test_days])
    valid_start = pd.Timestamp(unique[-(test_days + valid_days)])
    return valid_start, test_start


def build_features(df: pd.DataFrame, horizon: int, lags: List[int], windows: List[int],
                   fit_end_date: Optional[pd.Timestamp]) -> Tuple[pd.DataFrame, dict]:
    feats, encoders = build_feature_pipeline(
        df, date_col="date", value_col="value", lags=lags, windows=windows,
        categorical_cols=None, is_train=True, horizon=horizon, fit_end_date=fit_end_date,
    )
    return feats, encoders


def select_feature_columns(feats: pd.DataFrame) -> List[str]:
    exclude = set(config.FEATURE_EXCLUDE) | {"value", "date"}
    return [c for c in feats.columns if c not in exclude and pd.api.types.is_numeric_dtype(feats[c])]


def usable_mask(feats: pd.DataFrame, min_lag: int) -> pd.Series:
    """Rows with a target and a complete warm-up (first lag available)."""
    return feats["value"].notna() & feats[f"lag_{min_lag}"].notna()


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def default_params(kind: str) -> Dict[str, Any]:
    if kind == "lightgbm":
        return {
            "n_estimators": 2000, "learning_rate": 0.03, "num_leaves": 31, "max_depth": -1,
            "min_child_samples": 20, "subsample": 0.8, "subsample_freq": 1,
            "colsample_bytree": 0.8, "reg_lambda": 1.0,
        }
    return {
        "n_estimators": 2000, "learning_rate": 0.03, "max_depth": 6, "min_child_weight": 3,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "tree_method": "hist",
    }


def make_model(kind: str, params: Dict[str, Any], early_stopping: bool):
    seed = config.RANDOM_SEED
    if kind == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(**params, random_state=seed, verbosity=-1, n_jobs=-1)
    from xgboost import XGBRegressor
    extra = {"early_stopping_rounds": 100} if early_stopping else {}
    return XGBRegressor(**params, **extra, random_state=seed, n_jobs=-1)


def fit_with_early_stopping(kind, params, X_tr, y_tr, X_val, y_val):
    model = make_model(kind, params, early_stopping=True)
    if kind == "lightgbm":
        import lightgbm as lgb
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        best = int(model.best_iteration_ or params["n_estimators"])
    else:
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
        best = int(model.best_iteration) + 1
    return model, max(best, 1)


def fit_fixed(kind, params, n_estimators, X, y):
    model = make_model(kind, {**params, "n_estimators": n_estimators}, early_stopping=False)
    model.fit(X, y)
    return model


def to_original(pred_transformed: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(np.clip(pred_transformed, None, 30)), 0, None)


def inactive_mask(X: pd.DataFrame, window: Optional[int]) -> np.ndarray:
    """Rows whose series sold nothing over the last known `window` days
    (discontinued product, closed store): the forecast is forced to 0.
    Same rule as `src.models.predict._apply_postprocess`."""
    col = f"roll_max_{window}"
    if not window or col not in X.columns:
        return np.zeros(len(X), dtype=bool)
    return (X[col] == 0).to_numpy()


def postprocess(pred: np.ndarray, X: pd.DataFrame, bias: float, window: Optional[int]) -> np.ndarray:
    out = np.clip(np.asarray(pred, dtype=float) + bias, 0, None)
    out[inactive_mask(X, window)] = 0.0
    return out


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > 1.0
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else None
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = float(np.mean(np.where(denom > 0, np.abs(y_true - y_pred) / np.where(denom > 0, denom, 1), 0)) * 100)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else None,
        "MAPE": mape,
        "sMAPE": smape,
        "Bias": float(np.mean(y_pred - y_true)),
    }


def tune_with_optuna(kind, n_trials, X_tr, y_tr, X_val, y_val_orig, base_params):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_val_t = np.log1p(y_val_orig)

    def objective(trial):
        params = dict(base_params)
        params["learning_rate"] = trial.suggest_float("learning_rate", 0.01, 0.1, log=True)
        params["subsample"] = trial.suggest_float("subsample", 0.6, 1.0)
        params["colsample_bytree"] = trial.suggest_float("colsample_bytree", 0.5, 1.0)
        params["reg_lambda"] = trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True)
        if kind == "lightgbm":
            params["num_leaves"] = trial.suggest_int("num_leaves", 8, 64)
            params["min_child_samples"] = trial.suggest_int("min_child_samples", 5, 100)
        else:
            params["max_depth"] = trial.suggest_int("max_depth", 3, 10)
            params["min_child_weight"] = trial.suggest_float("min_child_weight", 1, 20, log=True)
        model, _ = fit_with_early_stopping(kind, params, X_tr, y_tr, X_val, y_val_t)
        pred = to_original(model.predict(X_val))
        return float(np.sqrt(np.mean((pred - y_val_orig) ** 2)))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=config.RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials)
    return {**base_params, **study.best_params}


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------

def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, (pd.Timestamp, datetime.date)):
        return obj.isoformat()
    return obj


def save_artifacts(kind, model, model_config, metrics_record, importance, out_dir, metrics_dir, stamp):
    prefix = MODEL_PREFIX[kind]
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{prefix}_{stamp}"
    model_path = out_dir / f"{stem}.pkl"
    config_path = out_dir / f"{stem}_config.json"
    joblib.dump(model, model_path)
    model_config["model_file"] = model_path.name
    config_path.write_text(json.dumps(_jsonable(model_config), indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_path = metrics_dir / f"{prefix}_metrics_{stamp}.json"
    metrics_path.write_text(json.dumps(_jsonable(metrics_record), indent=2, ensure_ascii=False), encoding="utf-8")
    importance.to_csv(metrics_dir / f"{prefix}_feature_importance_{stamp}.csv", index=False)
    return model_path, config_path, metrics_path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def train_one(kind: str, args, data: Dict[str, Any]) -> Dict[str, Any]:
    feature_cols = data["feature_cols"]
    A, B, C = data["stage_a"], data["stage_b"], data["stage_c"]

    params = default_params(kind)
    if args.n_estimators:
        params["n_estimators"] = args.n_estimators
    if args.max_depth is not None:
        params["max_depth"] = args.max_depth
    if args.learning_rate:
        params["learning_rate"] = args.learning_rate

    # --- Stage A: selection on train -> validation
    X_tr, y_tr = A["X_train"], A["y_train"]
    X_val, y_val = A["X_valid"], A["y_valid"]
    if args.optuna_trials > 0:
        print(f"[train] {MODEL_TYPE[kind]} : Optuna ({args.optuna_trials} essais)...")
        params = tune_with_optuna(kind, args.optuna_trials, X_tr, np.log1p(y_tr), X_val, y_val, params)
    model_a, best_n = fit_with_early_stopping(kind, params, X_tr, np.log1p(y_tr), X_val, np.log1p(y_val))
    zero_window = data["zero_window"]
    pred_val = to_original(model_a.predict(X_val))
    valid_metrics = compute_metrics(y_val, postprocess(pred_val, X_val, 0.0, zero_window))
    # Bias correction is estimated on validation only, and kept only if it
    # improves the validation MAE (a global shift can hurt sparse series).
    candidate_bias = -valid_metrics["Bias"]
    corrected_val = compute_metrics(y_val, postprocess(pred_val, X_val, candidate_bias, zero_window))
    bias_correction = candidate_bias if corrected_val["MAE"] < valid_metrics["MAE"] else 0.0

    # --- Stage B: refit on train+valid, evaluate on the untouched test period
    model_b = fit_fixed(kind, params, best_n, B["X_fit"], np.log1p(B["y_fit"]))
    pred_test = to_original(model_b.predict(B["X_test"]))
    y_test = B["y_test"]
    test_raw = compute_metrics(y_test, postprocess(pred_test, B["X_test"], 0.0, zero_window))
    test_corr = compute_metrics(y_test, postprocess(pred_test, B["X_test"], bias_correction, zero_window))
    baseline = compute_metrics(y_test, B["baseline_test"])

    # --- Stage C: production model
    if args.refit:
        final_model = fit_fixed(kind, params, best_n, C["X_fit"], np.log1p(C["y_fit"]))
        encoders = C["encoders"]
    else:
        final_model = model_b
        encoders = B["encoders"]

    importance = pd.DataFrame({"feature": feature_cols, "importance": final_model.feature_importances_})
    importance = importance.sort_values("importance", ascending=False).reset_index(drop=True)

    trained_at = datetime.datetime.now().isoformat(timespec="seconds")
    metrics_flat = {f"{k}_test": v for k, v in test_raw.items()}
    metrics_flat.update({f"{k}_test_corrected": v for k, v in test_corr.items()})
    metrics_flat.update({f"{k}_valid": v for k, v in valid_metrics.items()})
    metrics_flat.update({f"{k}_baseline": v for k, v in baseline.items()})

    model_config = {
        "model_type": MODEL_TYPE[kind],
        "trained_at": trained_at,
        "horizon": data["horizon"],
        "lags": data["lags"],
        "windows": data["windows"],
        "target_transform": TARGET_TRANSFORM,
        "bias_correction": bias_correction,
        "bias_space": "original",
        "zero_if_inactive_window": zero_window,
        "outlier_threshold": None if args.outlier == 0 else args.outlier,
        "feature_names": feature_cols,
        "encoders": encoders,
        "group_cols": data["group_cols"],
        "params": params,
        "best_iteration": best_n,
        "refit_on_all_data": bool(args.refit),
        "data_paths": [str(p) for p in args.data],
        "periods": data["periods"],
        "metrics": metrics_flat,
    }
    metrics_record = {
        "model_type": MODEL_TYPE[kind],
        "timestamp": trained_at,
        **metrics_flat,
        "baseline": data["baseline_name"],
        "num_train_samples": int(len(B["y_fit"])),
        "num_test_samples": int(len(y_test)),
        "num_features": len(feature_cols),
        "best_iteration": best_n,
        "best_params": params,
        "horizon": data["horizon"],
        "periods": data["periods"],
    }
    paths = save_artifacts(kind, final_model, model_config, metrics_record, importance,
                           Path(args.out), Path(args.metrics_dir), data["stamp"])
    return {"model_path": str(paths[0]), "config_path": str(paths[1]), "metrics_path": str(paths[2]),
            "test": test_raw, "test_corrected": test_corr, "baseline": baseline, "best_iteration": best_n}


def prepare_stages(args) -> Dict[str, Any]:
    horizon = int(args.horizon)
    lags = effective_lags(args.lags, horizon)
    windows = list(args.windows)
    df = prepare_data(load_training_data(args.data),
                      None if args.outlier == 0 else args.outlier)
    group_cols = [c for c in config.GROUP_COLS if c in df.columns]
    valid_start, test_start = split_dates(df["date"], args.valid_days, args.test_days)
    min_lag = min(lags)

    def stage(fit_end):
        feats, enc = build_features(df, horizon, lags, windows, fit_end)
        return feats[usable_mask(feats, min_lag)].reset_index(drop=True), enc

    feats_a, _ = stage(valid_start)
    feature_cols = select_feature_columns(feats_a)
    feats_b, enc_b = stage(test_start)
    feats_c, enc_c = stage(None)

    def xy(frame, mask):
        part = frame[mask]
        return part.reindex(columns=feature_cols), part["value"].to_numpy(dtype=float)

    X_train, y_train = xy(feats_a, feats_a["date"] < valid_start)
    X_valid, y_valid = xy(feats_a, (feats_a["date"] >= valid_start) & (feats_a["date"] < test_start))
    X_fit_b, y_fit_b = xy(feats_b, feats_b["date"] < test_start)
    test_mask = feats_b["date"] >= test_start
    X_test, y_test = xy(feats_b, test_mask)
    baseline_col = f"lag_{min_lag}"
    baseline_test = feats_b.loc[test_mask, baseline_col].to_numpy(dtype=float)
    X_fit_c, y_fit_c = xy(feats_c, np.ones(len(feats_c), dtype=bool))

    if len(y_train) == 0 or len(y_valid) == 0 or len(y_test) == 0:
        raise ValueError("Découpage vide : vérifiez --valid-days/--test-days et la longueur de l'historique.")

    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + (f"_{args.tag}" if args.tag else "")
    periods = {
        "train": [str(df["date"].min().date()), str((valid_start - pd.Timedelta(days=1)).date())],
        "valid": [str(valid_start.date()), str((test_start - pd.Timedelta(days=1)).date())],
        "test": [str(test_start.date()), str(df["date"].max().date())],
    }
    print(f"[train] {len(df)} lignes, {df.groupby(group_cols).ngroups if group_cols else 1} série(s), "
          f"horizon={horizon}, lags={lags}, windows={windows}, {len(feature_cols)} features")
    print(f"[train] périodes : {periods}")
    return {
        "horizon": horizon, "lags": lags, "windows": windows, "group_cols": group_cols,
        "zero_window": max(windows) if windows else None,
        "feature_cols": feature_cols, "periods": periods, "stamp": stamp,
        "baseline_name": f"naive_{baseline_col} (valeur observée {min_lag} jours avant)",
        "stage_a": {"X_train": X_train, "y_train": y_train, "X_valid": X_valid, "y_valid": y_valid},
        "stage_b": {"X_fit": X_fit_b, "y_fit": y_fit_b, "X_test": X_test, "y_test": y_test,
                    "baseline_test": baseline_test, "encoders": enc_b},
        "stage_c": {"X_fit": X_fit_c, "y_fit": y_fit_c, "encoders": enc_c},
    }


def _int_list(s: str) -> List[int]:
    return [int(x) for x in str(s).split(",") if x.strip()]


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Entraîne les modèles de prévision (stratégie directe multi-horizon).")
    p.add_argument("--data", nargs="+", type=Path, default=[config.TRAIN_CSV],
                   help="CSV d'entraînement (concaténés). Défaut : data/interim/train.csv")
    p.add_argument("--models", default="lightgbm,xgboost", help="Liste parmi lightgbm,xgboost")
    p.add_argument("--horizon", type=int, default=config.TRAIN_HORIZON)
    p.add_argument("--lags", type=_int_list, default=list(config.TRAIN_LAGS))
    p.add_argument("--windows", type=_int_list, default=list(config.TRAIN_WINDOWS))
    p.add_argument("--valid-days", type=int, default=28)
    p.add_argument("--test-days", type=int, default=28)
    p.add_argument("--outlier", type=float, default=3.0, help="Seuil z-score par série (0 = désactivé)")
    p.add_argument("--optuna-trials", type=int, default=0)
    p.add_argument("--n-estimators", type=int, default=None, help="Nombre max d'arbres (early stopping)")
    p.add_argument("--max-depth", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--no-refit", dest="refit", action="store_false",
                   help="Ne pas ré-entraîner le modèle final sur toutes les données")
    p.add_argument("--tag", default="", help="Suffixe ajouté au nom des artefacts")
    p.add_argument("--out", type=Path, default=config.MODELS_ARTIFACTS_DIR)
    p.add_argument("--metrics-dir", type=Path, default=config.MODELS_METRICS_DIR)
    p.add_argument("--if-missing", action="store_true",
                   help="Ne rien faire si un modèle utilisable existe déjà dans --out")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    kinds = [k.strip().lower() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in kinds if k not in MODEL_PREFIX]
    if unknown:
        print(f"[train] modèle(s) inconnu(s) : {unknown}. Choix : {list(MODEL_PREFIX)}")
        return 2

    if args.if_missing:
        from src.models.predict import list_model_configs
        existing = list_model_configs(Path(args.out))
        if existing:
            print(f"[train] {len(existing)} modèle(s) déjà présent(s) dans {args.out} : entraînement ignoré.")
            return 0

    try:
        data = prepare_stages(args)
    except Exception as e:
        print(f"[train] préparation des données impossible : {e}")
        return 1

    results = {}
    for kind in kinds:
        print(f"[train] Entraînement {MODEL_TYPE[kind]}...")
        try:
            results[MODEL_TYPE[kind]] = train_one(kind, args, data)
        except Exception as e:
            print(f"[train] {MODEL_TYPE[kind]} a échoué : {e}")

    if not results:
        return 1

    def _fmt(v):
        return "n/a" if v is None else f"{v:,.2f}"

    print("\nRésultats sur la période de test (jamais vue pendant l'entraînement) :")
    first = next(iter(results.values()))
    b = first["baseline"]
    print(f"  {'Baseline naïve':<16} MAE={_fmt(b['MAE'])}  RMSE={_fmt(b['RMSE'])}  sMAPE={_fmt(b['sMAPE'])}%")
    for name, r in results.items():
        t, tc = r["test"], r["test_corrected"]
        print(f"  {name:<16} MAE={_fmt(t['MAE'])}  RMSE={_fmt(t['RMSE'])}  R2={_fmt(t['R2'])}  "
              f"sMAPE={_fmt(t['sMAPE'])}%  | avec correction de biais retenue : MAE={_fmt(tc['MAE'])}")
        print(f"  {'':<16} -> {r['model_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
