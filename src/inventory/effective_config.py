"""Empreinte des réglages de prévision réellement lus par le calcul des recommandations (C00, TRV-01).

Le calcul lit la configuration EFFECTIVE de l'espace (`pipeline.yaml`, où `settings.yaml` est appliqué) : calendrier
d'activité, exclusions, périodes non fiables, règle Z1, réglages des modèles. L'empreinte porte sur les valeurs
interprétées, par composante : un commentaire, l'ordre des clés ou une valeur par défaut écrite en toutes lettres ne la
changent pas.

Non couverts, car sans effet sur le résultat : chemins, version de schéma, motif d'une exclusion ou d'une période,
provenance (`source`) d'une entrée du calendrier. Une clé inconnue est toujours couverte (prudence). Seules des
empreintes sont publiées, jamais une valeur. Champs et valeurs par défaut : `docs/consolidation_c00/DECISIONS_C00.md`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

from src.config import Config, load_config

VERSION = 1
LABELS = {"calendrier": "calendrier d'activité", "exclusions": "produits exclus",
          "periodes": "périodes de ventes non fiables", "regle_z1": "règle des produits sans vente (Z1)",
          "modele": "réglages du modèle", "donnees": "colonnes et cible des ventes"}
_PRESENTATION = ("reason", "source", "note")
_TECHNICAL = ("paths", "path_base", "schema_version", "config_revision")
_HANDLED = ("data", "calendar", "target")
_DATA_HANDLED = ("original_dir", "sources_dir", "files", "excluded_series", "unreliable_periods")


class ConfigurationUnreadable(ValueError):
    """Configuration ou réglages de l'espace illisibles : aucune cohérence ne peut être affirmée."""


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)


def _rows(rows) -> list:
    """Liste sans ordre ni texte de présentation."""
    return sorted(({k: v for k, v in r.items() if k not in _PRESENTATION} for r in rows or []), key=_canonical)


def effective(cfg: Config) -> Dict[str, Any]:
    """Valeurs lues par le calcul, par composante (clés de `LABELS`)."""
    from src.forecasting import calendar, zero_rule
    from src.forecasting.target import TargetPolicy
    raw, d = cfg.raw or {}, cfg.data
    forecasting = {k: v for k, v in (raw.get("forecasting") or {}).items() if k != "zero_rule"}
    return {
        "calendrier": _rows((calendar.from_config(cfg) or {}).get("entries")),
        "exclusions": sorted(d.excluded_keys()),
        "periodes": _rows(d.unreliable_periods),
        "regle_z1": zero_rule.from_config(cfg),
        "modele": {"seed": cfg.seed, "forecasting": forecasting,
                   **{k: v for k, v in raw.items()
                      if k not in (*_TECHNICAL, *_HANDLED, "seed", "forecasting")}},
        "donnees": {"target_policy": dataclasses.asdict(TargetPolicy.from_config(cfg)), "stock_col": d.stock_col,
                    "known_future": d.known_future, "carried_forward": d.carried_forward,
                    **{k: v for k, v in (raw.get("data") or {}).items()
                       if k not in (*_DATA_HANDLED, "stock_col", "known_future", "carried_forward")}}}


def fingerprint(cfg: Config) -> Dict[str, Any]:
    parts = {k: hashlib.sha256(_canonical(v).encode("utf-8")).hexdigest()[:16] for k, v in effective(cfg).items()}
    return {"version": VERSION, "components": parts,
            "digest": hashlib.sha256(_canonical([VERSION, parts]).encode("utf-8")).hexdigest()}


def _stat(p: Path) -> Tuple[int, int]:
    try:
        st = p.stat()
        return st.st_mtime_ns, st.st_size
    except FileNotFoundError:
        return 0, -1


@lru_cache(maxsize=64)
def _read(root: str, _stamps) -> Tuple[Dict[str, Any], bool]:
    from src.workspace import settings
    from src.workspace.store import Workspace
    path = Path(root)
    return fingerprint(load_config(path / "pipeline.yaml")), settings.pending(Workspace(path.name, path)) is not None


def current(ws_path: Path) -> Tuple[Dict[str, Any], bool]:
    """(empreinte de la configuration effective, réglages enregistrés mais pas encore appliqués ?). Relue seulement
    si l'un des deux fichiers a changé. Lève `ConfigurationUnreadable`, jamais « aucun réglage »."""
    root = Path(ws_path)
    try:
        return _read(str(root), (_stat(root / "pipeline.yaml"), _stat(root / "settings.yaml")))
    except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
        raise ConfigurationUnreadable("Configuration ou réglages de l'espace illisibles.") from exc


def differences(old: Dict[str, Any], new: Dict[str, Any]) -> list:
    """Libellés des composantes qui diffèrent entre deux empreintes de même version."""
    a, b = old.get("components") or {}, new["components"]
    return [label for k, label in LABELS.items() if a.get(k) != b[k]]
