"""Création des modèles et gestion des exécutions (« runs ») versionnées.

Chaque exécution d'entraînement crée `models/runs/<run_id>/` (jamais écrasé) :

    run.json                 métadonnées : étape, modèle retenu, empreintes des données, versions
    config.yaml              copie exacte de la configuration utilisée
    data_quality.json        audit qualité (période d'entraînement)
    validation_metrics.json  métriques de validation de chaque candidat
    validation_predictions.csv
    selection.json           règle de sélection et justification
    candidates/<nom>.pkl     chaque candidat ré-entraîné sur train + validation
    model_production.pkl     modèle retenu ré-entraîné sur toutes les données (après l'évaluation test)
"""
from __future__ import annotations

import datetime
import json
import os
import platform
from pathlib import Path
from typing import Any, Dict, Optional

import joblib

from src.config import Config
from src.features.build import FeatureSpec
from src.models.base import Forecaster
from src.models.baselines import (ETSForecaster, NaiveForecaster, SeasonalNaiveForecaster,
                                  WeekdayMeanForecaster)
from src.models.ensemble import EnsembleForecaster
from src.models.gbm import XGBoostForecaster
from src.models.global_gbm import GlobalGBMForecaster
from src.models.published import is_published, published_run
from src.workspace.publish import _retry
from src.workspace.store import atomic_write_text

# `lightgbm` : modèle global « à l'origine » (src/models/global_gbm.py). L'ancien modèle
# (src/models/gbm.py, ventes <= t - 7) reste importable pour relire les anciens runs ; `xgboost`
# l'utilise encore mais ne fait plus partie des candidats par défaut (plus lent, pas meilleur).
MODEL_CLASSES = {
    "naive": NaiveForecaster,
    "seasonal_naive": SeasonalNaiveForecaster,
    "weekday_mean": WeekdayMeanForecaster,
    "ets": ETSForecaster,
    "lightgbm": GlobalGBMForecaster,
    "xgboost": XGBoostForecaster,
    "ensemble": EnsembleForecaster,
}


# modèles qui utilisent prix et promotions (variables connues à l'avance) ; un ensemble les utilise
# si l'un de ses membres les utilise
COVARIATE_MODELS = ("lightgbm", "xgboost")


def uses_known_future(model) -> bool:
    if getattr(model, "member_names", None):
        return any(m in COVARIATE_MODELS for m in model.member_names)
    return getattr(model, "name", None) in COVARIATE_MODELS


def make_model(name: str, cfg: Config) -> Forecaster:
    from src.forecasting import zero_rule
    cls = MODEL_CLASSES[name]
    spec = FeatureSpec.from_config(cfg)
    if name in ("lightgbm", "xgboost"):
        m = cls(spec, cfg.models[name], seed=cfg.seed, inner_holdout_days=cfg.inner_holdout_days)
    else:
        m = cls(spec, cfg.models.get(name), seed=cfg.seed)
    # M04-L12 (D-M04-83) : règle Z1 portée par le modèle ; un modèle antérieur ne la porte pas
    m.zero_rule = zero_rule.from_config(cfg)
    # Consolidation métier (ML-55) : calendrier d'activité déclaré, appliqué en validation à chaque origine selon
    # sa date de disponibilité ; la production applique le calendrier COURANT de l'espace
    from src.forecasting import calendar as cal_mod
    m.calendar = cal_mod.from_config(cfg)
    # ML-53 : unités de la version d'entraînement (labels.json), portées par le modèle et transmises au repli
    # « même produit » en validation comme en production ; un modèle antérieur ne les porte pas (règle inchangée)
    from src.forecasting import units as units_mod
    m.series_units = units_mod.key_map(units_mod.for_training(cfg), cfg.data.series_cols)
    return m


def library_versions() -> Dict[str, str]:
    out = {"python": platform.python_version()}
    for mod in ("pandas", "numpy", "sklearn", "lightgbm", "xgboost", "statsmodels"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:
            out[mod] = "absent"
    return out


def new_run_dir(cfg: Config) -> Path:
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = cfg.runs_dir / run_id
    i = 1
    while path.exists():
        path = cfg.runs_dir / f"{run_id}-{i}"
        i += 1
    (path / "candidates").mkdir(parents=True)
    return path


def save_json(path: Path, obj: Any) -> None:
    from src.utils.jsonsafe import dumps_strict     # M04-L01 : null, jamais NaN ni Infinity
    atomic_write_text(path, dumps_strict(obj, indent=2))


def load_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def list_runs(cfg: Config) -> list:
    if not cfg.runs_dir.exists():
        return []
    return sorted(p for p in cfg.runs_dir.iterdir() if (p / "run.json").exists())


def get_run(cfg: Config, run_id: Optional[str] = None, require_production: bool = False) -> Path:
    runs = list_runs(cfg)
    if run_id:
        runs = [p for p in runs if p.name == run_id and (not require_production or is_published(p, load_json(p / "run.json")))]
    elif require_production:
        found = published_run(cfg.runs_dir)
        runs = [found[0]] if found else []
    if not runs:
        what = "avec modèle de production " if require_production else ""
        raise FileNotFoundError(
            f"Aucune exécution {what}dans {cfg.runs_dir}. Lancez : python -m src.pipeline"
        )
    return runs[-1]


def save_model(model: Forecaster, path: Path) -> None:
    """Écrit à côté puis renommé : un arrêt ne laisse jamais un modèle tronqué sous son nom définitif."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        joblib.dump(model, temporary)
        _retry(os.replace, temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_model(path: Path) -> Forecaster:
    return joblib.load(path)
