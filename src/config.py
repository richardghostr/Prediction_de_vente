"""Chargement de la configuration unique du pipeline (`configs/pipeline.yaml`).

Le fichier utilisé peut être remplacé par la variable d'environnement
`PIPELINE_CONFIG` (utilisé par les tests). Les chemins relatifs sont résolus
par rapport à la racine du projet.
"""
from __future__ import annotations

import copy
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from src.workspace.paths import resolve_configured_path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "pipeline.yaml"
SPLITS = ("train", "validation", "test")


def _resolve(p: str, *, field: str, config_path: Path, path_base: str) -> Path:
    return resolve_configured_path(
        p, field=field, config_path=config_path, project_root=ROOT, path_base=path_base
    )


@dataclass(frozen=True)
class DataConfig:
    original_dir: Path
    sources_dir: Path
    files: Dict[str, str]
    date_col: str
    series_cols: List[str]
    target: str
    known_future: List[str]
    excluded_series: List[Dict[str, str]]
    stock_col: Optional[str] = None   # stock de fin de journée (facultatif) : jours en rupture censurés
    # périodes où les ventes n'ont pas été enregistrées correctement : cible rendue inconnue
    unreliable_periods: List[Dict[str, str]] = field(default_factory=list)
    # variables de `known_future` dont la valeur future n'est PAS connue (ex. prix calculé à partir
    # des tickets : il ne change que les jours de vente). Au backtest comme en production, leur
    # valeur future est la dernière connue à l'origine ; les modèles ne les lisent qu'au jour connu.
    carried_forward: List[str] = field(default_factory=list)

    def source_path(self, split: str) -> Path:
        return self.sources_dir / self.files[split]

    def excluded_keys(self) -> List[Tuple[str, ...]]:
        return [tuple(str(e[c]) for c in self.series_cols) for e in self.excluded_series]


@dataclass(frozen=True)
class Config:
    seed: int
    data: DataConfig
    quality: Dict[str, Any]
    horizon: int
    lags: List[int]
    windows: List[int]
    step_days: int
    inner_holdout_days: int
    selection_metric: str
    selection_tolerance: float
    complexity_order: List[str]
    models: Dict[str, Dict[str, Any]]
    runs_dir: Path
    reports_dir: Path
    source_file: Path
    selection_relative: bool = False      # tolérance relative (part du meilleur score) ; absolue sinon
    selection_reference: Optional[str] = None   # modèle gardé sauf s'il est nettement battu
    selection_reference_margin: float = 0.0     # « nettement » : au moins cette part de mieux
    raw: Dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def candidates(self) -> List[str]:
        return [m for m in self.complexity_order if m in self.models]


_YAML_CACHE: Dict[Any, Any] = {}
_YAML_LOCK = threading.Lock()


def _read_yaml(path: Path) -> Dict[str, Any]:
    """YAML lu une fois par version du fichier (chemin, date de modification, taille).
    Une configuration d'entreprise peut compter des milliers de lignes : la relire à
    chaque requête coûtait plus d'une seconde. Chaque appel reçoit sa propre copie."""
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _YAML_LOCK:
        raw = _YAML_CACHE.get(key)
    if raw is None:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        with _YAML_LOCK:
            for k in [k for k in _YAML_CACHE if k[0] == key[0]]:
                del _YAML_CACHE[k]
            _YAML_CACHE[key] = raw
    return copy.deepcopy(raw)


def load_config(path: Optional[os.PathLike] = None) -> Config:
    cfg_path = Path(path or os.environ.get("PIPELINE_CONFIG") or DEFAULT_CONFIG)
    raw = _read_yaml(cfg_path)
    schema_version = raw.get("schema_version")
    if schema_version is not None and int(schema_version) != 1:
        raise ValueError(f"Unsupported configuration schema version: {schema_version}")
    path_base = str(raw.get("path_base") or ("config" if schema_version is not None else "project"))
    d = raw["data"]
    data = DataConfig(
        original_dir=_resolve(d["original_dir"], field="data.original_dir", config_path=cfg_path,
                              path_base=path_base),
        sources_dir=_resolve(d["sources_dir"], field="data.sources_dir", config_path=cfg_path,
                             path_base=path_base),
        files=dict(d["files"]),
        date_col=d["date_col"],
        series_cols=list(d["series_cols"]),
        target=d["target"],
        known_future=list(d.get("known_future") or []),
        excluded_series=list(d.get("excluded_series") or []),
        stock_col=d.get("stock_col") or None,
        unreliable_periods=list(d.get("unreliable_periods") or []),
        carried_forward=[c for c in (d.get("carried_forward") or []) if c in (d.get("known_future") or [])],
    )
    from src.forecasting.availability import forbidden_known_future
    bad = forbidden_known_future(data.known_future, data.target, data.date_col, data.series_cols, data.stock_col)
    if bad:
        raise ValueError(f"data.known_future : variables observées déclarées connues d'avance {bad} ; leurs valeurs "
                         "futures ne sont pas connues au moment de prévoir (M04-L03, ML-19).")
    horizon = int(raw["forecast"]["horizon"])
    lags = sorted(int(x) for x in raw["features"]["lags"])
    if min(lags) < horizon:
        raise ValueError(
            f"Lags {lags} invalides : un lag < horizon ({horizon}) utiliserait des ventes "
            "inconnues au moment de la prévision."
        )
    unknown = set(raw["selection"]["complexity_order"]) - set(raw["models"])
    if unknown:
        raise ValueError(f"Modèles sans configuration : {sorted(unknown)}")
    return Config(
        seed=int(raw.get("seed", 42)),
        data=data,
        quality=dict(raw.get("quality") or {}),
        horizon=horizon,
        lags=lags,
        windows=sorted(int(x) for x in raw["features"]["windows"]),
        step_days=int(raw["validation"]["step_days"]),
        inner_holdout_days=int(raw["validation"]["inner_holdout_days"]),
        selection_metric=str(raw["selection"]["metric"]),
        selection_tolerance=float(raw["selection"].get("relative_tolerance", raw["selection"].get("tolerance", 0.0))),
        selection_relative="relative_tolerance" in raw["selection"],
        selection_reference=raw["selection"].get("reference") or None,
        selection_reference_margin=float(raw["selection"].get("reference_margin", 0.0)),
        complexity_order=list(raw["selection"]["complexity_order"]),
        models={k: dict(v or {}) for k, v in raw["models"].items()},
        runs_dir=_resolve(raw["paths"]["runs_dir"], field="paths.runs_dir", config_path=cfg_path,
                          path_base=path_base),
        reports_dir=_resolve(raw["paths"]["reports_dir"], field="paths.reports_dir", config_path=cfg_path,
                             path_base=path_base),
        source_file=cfg_path.resolve(),
        raw=raw,
    )
