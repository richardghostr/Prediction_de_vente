"""Migrations de la configuration générée d'un espace (`pipeline.yaml`), versionnées et idempotentes
(M03-L07-E, ING-06).

Avant L07, `upgrade_config()` remplaçait à chaque entraînement les sections `models` et `selection` par les
valeurs par défaut : un réglage de l'utilisateur disparaissait sans un mot (constat 1 de l'audit L07).

Désormais :

- `config_revision` (clé de `pipeline.yaml`) dit quelles migrations ont été appliquées ; une migration ne
  s'applique qu'une fois, et seulement si la révision est plus ancienne (idempotence) ;
- une valeur de `models` / `selection` qui est égale à une valeur PAR DÉFAUT connue (actuelle ou ancienne,
  `HISTORICAL_DEFAULTS`, relevées dans l'historique de `configs/pipeline.yaml`) n'a jamais été choisie par
  l'utilisateur : elle suit les valeurs par défaut actuelles ;
- toute autre valeur est un CHOIX de l'utilisateur : elle est capturée (`capture_overrides`), rangée dans
  `settings.yaml` (`model_settings`) et réappliquée à chaque configuration générée ;
- une configuration illisible, d'une révision inconnue ou de structure invalide bloque l'opération
  (`ConfigUnreadable`) : elle n'est jamais remplacée par les valeurs par défaut.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import yaml

from src.data.load import DataValidationError

CONFIG_REVISION = 3
SECTIONS = ("selection", "models")
# Valeurs par défaut successives de configs/pipeline.yaml (commits 3c7ce55 et 1e0d6c0) ; la valeur actuelle est
# lue dans configs/pipeline.yaml. Données figées : ne pas modifier (servent à reconnaître un réglage non touché).
HISTORICAL_DEFAULTS: List[Dict[str, Any]] = [  # noqa: E128
    {'selection': {'metric': 'WAPE',
                'tolerance': 0.01,
                'complexity_order': ['naive',
                                     'seasonal_naive',
                                     'weekday_mean',
                                     'ets',
                                     'lightgbm',
                                     'xgboost']},
  'models': {'naive': {},
             'seasonal_naive': {},
             'weekday_mean': {'weeks': 4},
             'ets': {'fit_window_days': 365},
             'lightgbm': {'params': {'objective': 'poisson',
                                     'n_estimators': 3000,
                                     'learning_rate': 0.03,
                                     'num_leaves': 31,
                                     'min_child_samples': 20,
                                     'subsample': 0.8,
                                     'subsample_freq': 1,
                                     'colsample_bytree': 0.8,
                                     'reg_lambda': 1.0},
                          'grid': {'num_leaves': [15, 31, 63], 'min_child_samples': [10, 40]}},
             'xgboost': {'params': {'objective': 'count:poisson',
                                    'n_estimators': 3000,
                                    'learning_rate': 0.03,
                                    'max_depth': 6,
                                    'min_child_weight': 1,
                                    'subsample': 0.8,
                                    'colsample_bytree': 0.8,
                                    'reg_lambda': 1.0,
                                    'tree_method': 'hist'},
                         'grid': {'max_depth': [4, 6, 8], 'min_child_weight': [1, 5]}}}},
 {'selection': {'metric': 'WAPE',
                'tolerance': 0.01,
                'complexity_order': ['naive',
                                     'seasonal_naive',
                                     'weekday_mean',
                                     'ets',
                                     'lightgbm',
                                     'ensemble']},
  'models': {'naive': {},
             'seasonal_naive': {},
             'weekday_mean': {'weeks': 4},
             'ets': {'fit_window_days': 365},
             'lightgbm': {'params': {'objective': 'tweedie',
                                     'tweedie_variance_power': 1.2,
                                     'n_estimators': 3000,
                                     'learning_rate': 0.05,
                                     'num_leaves': 127,
                                     'min_child_samples': 100,
                                     'subsample': 0.8,
                                     'subsample_freq': 1,
                                     'colsample_bytree': 0.8,
                                     'reg_lambda': 1.0}},
             'ensemble': {'members': ['weekday_mean', 'ets', 'lightgbm']}}},
    # Règle de sélection par défaut de M02 à M04-L06 (commit 31e1631), remplacée en M04-L07 (D-M04-55) : un espace
    # resté sur ces valeurs n'a rien choisi et suit la nouvelle règle (aucune référence privilégiée).
    {'selection': {'metric': 'weekly_WAPE',
                   'relative_tolerance': 0.01,
                   'reference': 'lightgbm',
                   'reference_margin': 0.25,
                   'complexity_order': ['naive', 'seasonal_naive', 'weekday_mean', 'ets', 'lightgbm', 'ensemble']}}]


class ConfigUnreadable(DataValidationError):
    """Configuration de l'espace illisible ou inconnue : l'opération est refusée, rien n'est réécrit."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def current_defaults() -> Dict[str, Any]:
    from src.config import DEFAULT_CONFIG
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    return {s: raw[s] for s in SECTIONS}


def read_strict(path: Path) -> Dict[str, Any]:
    """`pipeline.yaml` lu sans aucune tolérance : erreur explicite plutôt que valeurs par défaut."""
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ConfigUnreadable("config_missing", "La configuration de l'espace est introuvable.") from exc
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ConfigUnreadable("config_unreadable", "La configuration de l'espace est illisible : rien n'a été "
                                                    "modifié. Restaurez une version de vos données ou contactez "
                                                    "l'assistance.") from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("data"), dict) \
            or not all(isinstance(raw.get(s), dict) for s in SECTIONS):
        raise ConfigUnreadable("config_invalid", "La configuration de l'espace est incomplète : rien n'a été "
                                                 "modifié.")
    rev = raw.get("config_revision", 0)
    if not isinstance(rev, int) or isinstance(rev, bool) or rev < 0 or rev > CONFIG_REVISION:
        raise ConfigUnreadable("config_unknown", "La configuration de l'espace provient d'une version plus "
                                                 "récente ou inconnue d'Horizon : rien n'a été modifié.")
    return raw


def _leaves(node: Any, path: Tuple[str, ...] = ()) -> Iterator[Tuple[Tuple[str, ...], Any]]:
    if isinstance(node, dict) and node:
        for k, v in node.items():
            yield from _leaves(v, path + (str(k),))
    else:
        yield path, node


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _known() -> Dict[Tuple[str, ...], set]:
    known: Dict[Tuple[str, ...], set] = {}
    for doc in [current_defaults(), *HISTORICAL_DEFAULTS]:
        for s in SECTIONS:
            for path, v in _leaves(doc.get(s) or {}, (s,)):
                known.setdefault(path, set()).add(_key(v))
    return known


def capture_overrides(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Choix de l'utilisateur dans `models` / `selection` : toute valeur qui n'est pas une valeur par défaut
    connue à cet emplacement."""
    known = _known()
    out: Dict[str, Any] = {}
    for s in SECTIONS:
        for path, v in _leaves(raw.get(s) or {}, (s,)):
            if _key(v) not in known.get(path, set()):
                _set(out, path, copy.deepcopy(v))
    return out


def _set(target: Dict[str, Any], path: Tuple[str, ...], value: Any) -> None:
    node = target
    for k in path[:-1]:
        if not isinstance(node.get(k), dict):
            node[k] = {}
        node = node[k]
    node[path[-1]] = value


def apply_overrides(raw: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    for s in SECTIONS:
        for path, v in _leaves((overrides or {}).get(s) or {}, (s,)):
            if path[1:]:
                _set(raw, path, copy.deepcopy(v))
    return raw


def merge_overrides(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    """`base` (réglages déjà enregistrés, source de vérité) complété par `extra` (choix nouvellement capturés)
    sur les emplacements que `base` ne fixe pas."""
    out = copy.deepcopy(base or {})
    present = {p for s in SECTIONS for p, _ in _leaves(out.get(s) or {}, (s,))}
    for s in SECTIONS:
        for path, v in _leaves((extra or {}).get(s) or {}, (s,)):
            if path[1:] and path not in present:
                _set(out, path, copy.deepcopy(v))
    return {s: out[s] for s in SECTIONS if out.get(s)}


def migrate(raw: Dict[str, Any], overrides: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    """Migrations dues (révision < CONFIG_REVISION), puis réglages de l'utilisateur réappliqués. Renvoie la
    configuration et la liste des migrations appliquées (vide si rien n'était dû)."""
    raw = copy.deepcopy(raw)
    rev = int(raw.get("config_revision", 0))
    applied: List[str] = []
    if rev < 2:
        d = raw["data"]
        if "carried_forward" not in d:
            d["carried_forward"] = ["price"] if "price" in (d.get("known_future") or []) else []
        applied.append("r2:prix-reporte")
    if rev < 3:
        defaults = current_defaults()
        for s in SECTIONS:
            raw[s] = copy.deepcopy(defaults[s])
        applied.append("r3:modeles-et-selection-par-defaut-hors-choix-utilisateur")
    raw["config_revision"] = CONFIG_REVISION
    apply_overrides(raw, overrides)
    return raw, applied
