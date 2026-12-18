"""Réglages de l'utilisateur, séparés de la configuration générée (M03-L06).

`settings.yaml` est la SOURCE des décisions de l'utilisateur sur ses données :

- séries exclues (`excluded_series`) et périodes déclarées non fiables (`unreliable_periods`).

`pipeline.yaml` reste la configuration EFFECTIVE lue par l'entraînement : elle est générée à chaque import
(ou retour arrière) à partir de la version de données, puis les réglages y sont appliqués. Elle n'est donc
qu'une vue : en cas d'écart (arrêt entre les deux écritures), `reconcile` réapplique les réglages, sous le
verrou d'opération, avant tout entraînement.

Ce qui n'est PAS déplacé ici (et pourquoi) :

- les choix d'import (jours absents, pays des jours fériés) font partie de la version de données : ils
  changent les données elles-mêmes ;
- les paramètres de modèles et la règle de sélection restent dans `pipeline.yaml` : leur réécriture par
  `upgrade_config()` relève du module 04 ; un retour arrière les conserve tels quels.

Espaces antérieurs : sans `settings.yaml`, les réglages sont lus dans `pipeline.yaml` (origine
« pipeline ») ; le fichier est créé à la première écriture ou au premier import, sans rien modifier d'autre.
"""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Any, Dict, List

import yaml

SETTINGS = "settings.yaml"
SCHEMA = "horizon.settings/1.0"
FIELDS = ("excluded_series", "unreliable_periods")


def _from_pipeline(config_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    try:
        raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {k: [] for k in FIELDS}
    d = raw.get("data") or {}
    return {k: [dict(x) for x in (d.get(k) or [])] for k in FIELDS}


def read(ws_path: Path) -> Dict[str, Any]:
    """Réglages de l'espace : `settings.yaml` s'il existe, sinon ceux de l'ancienne configuration."""
    path = Path(ws_path) / SETTINGS
    if path.is_file():
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if doc.get("schema") != SCHEMA:
            raise ValueError("settings.yaml : schéma inconnu")
        return {"origin": "settings", **{k: [dict(x) for x in (doc.get(k) or [])] for k in FIELDS}}
    return {"origin": "pipeline", **_from_pipeline(Path(ws_path) / "pipeline.yaml")}


def document(values: Dict[str, Any], actor: str = "") -> str:
    doc = {"schema": SCHEMA, **{k: [dict(x) for x in (values.get(k) or [])] for k in FIELDS},
           "updated_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
           "updated_by": actor or ""}
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)


def apply(raw_cfg: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    d = raw_cfg.setdefault("data", {})
    d["excluded_series"] = [dict(x) for x in (values.get("excluded_series") or [])]
    periods = [dict(x) for x in (values.get("unreliable_periods") or [])]
    if periods:
        d["unreliable_periods"] = periods
    else:
        d.pop("unreliable_periods", None)
    return raw_cfg


def write(ws, values: Dict[str, Any], actor: str = "") -> None:
    """Écrit les réglages (source) PUIS les applique à la configuration effective. L'appelant tient le verrou
    d'opération de l'espace. Un arrêt entre les deux écritures est réparé par `reconcile`."""
    from src.workspace.store import atomic_write_text
    current = read(ws.path)
    merged = {k: values.get(k, current.get(k)) for k in FIELDS}
    atomic_write_text(ws.path / SETTINGS, document(merged, actor))
    if ws.config_path.exists():
        raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
        atomic_write_text(ws.config_path, yaml.safe_dump(apply(raw, merged), allow_unicode=True, sort_keys=False))


def reconcile(ws) -> bool:
    """Configuration effective réalignée sur `settings.yaml` (sous le verrou d'opération). Vrai si corrigée."""
    from src.workspace.store import atomic_write_text
    path = ws.path / SETTINGS
    if not path.is_file() or not ws.config_path.exists():
        return False
    values = read(ws.path)
    effective = _from_pipeline(ws.config_path)
    wanted = {k: values.get(k) or [] for k in FIELDS}
    if effective == wanted:
        return False
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    atomic_write_text(ws.config_path, yaml.safe_dump(apply(raw, wanted), allow_unicode=True, sort_keys=False))
    return True
