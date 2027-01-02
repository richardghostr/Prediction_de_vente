"""Réglages de l'utilisateur, séparés de la configuration générée (M03-L06, complété en M03-L07).

`settings.yaml` est la SOURCE des décisions de l'utilisateur :

- séries exclues (`excluded_series`) et périodes déclarées non fiables (`unreliable_periods`) ;
- réglages des modèles et de la sélection (`model_settings` : seulement les valeurs qui diffèrent des
  valeurs par défaut, M03-L07 ; voir `config_migrations`) ;
- calendrier d'activité déclaré (`calendar`, schéma 1.2, consolidation métier M04, ML-55 : jours habituels de
  fermeture, fermetures et ouvertures exceptionnelles, provenance, date de disponibilité ; voir
  `src.forecasting.calendar`). Il est copié tel quel dans la clé `calendar` de la configuration effective.

`pipeline.yaml` reste la configuration EFFECTIVE lue par l'entraînement : elle est générée à chaque import
(ou retour arrière) à partir de la version de données, puis les réglages y sont appliqués. Elle n'est donc
qu'une vue : en cas d'écart (arrêt entre les deux écritures), `reconcile` réapplique les réglages, sous le
verrou d'opération, avant tout entraînement.

Les choix d'import (jours absents, pays des jours fériés) font partie de la version de données (ils changent
les données) ; un réimport les reprend par défaut depuis l'espace (M03-L07).

Lecture STRICTE (M03-L07, constat 3) : un `settings.yaml` illisible, d'un schéma inconnu ou mal formé, ou une
ancienne configuration illisible, lève `SettingsUnreadable` — jamais « aucun réglage ».

Espaces antérieurs : sans `settings.yaml`, les réglages sont lus dans `pipeline.yaml` (origine
« pipeline ») ; le fichier est créé à la première écriture ou au premier import, sans rien modifier d'autre.
"""
from __future__ import annotations

import copy
import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.data.load import DataValidationError

SETTINGS = "settings.yaml"
SCHEMA = "horizon.settings/1.2"
READABLE_SCHEMAS = ("horizon.settings/1.0", "horizon.settings/1.1", "horizon.settings/1.2")
FIELDS = ("excluded_series", "unreliable_periods")
MODEL = "model_settings"
CALENDAR = "calendar"


class SettingsUnreadable(DataValidationError):
    """Réglages de l'utilisateur illisibles : l'opération est refusée (rien n'est publié ni réécrit)."""

    code = "settings_unreadable"

    def __init__(self, message: str = "Vos réglages enregistrés (séries exclues, périodes peu fiables, réglages "
                                      "des modèles) sont illisibles : rien n'a été modifié. Restaurez une version "
                                      "de vos données ou contactez l'assistance."):
        super().__init__(message)


def _load_yaml(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise SettingsUnreadable() from exc


def _list_of_dicts(value: Any) -> List[Dict[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, dict) for x in value):
        raise SettingsUnreadable()
    return [dict(x) for x in value]


def _calendar(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise SettingsUnreadable()
    return copy.deepcopy(value)


def _from_pipeline(config_path: Path) -> Dict[str, Any]:
    if not Path(config_path).exists():
        return {**{k: [] for k in FIELDS}, CALENDAR: None}
    raw = _load_yaml(Path(config_path)) or {}
    if not isinstance(raw, dict):
        raise SettingsUnreadable()
    d = raw.get("data") or {}
    if not isinstance(d, dict):
        raise SettingsUnreadable()
    return {**{k: _list_of_dicts(d.get(k)) for k in FIELDS}, CALENDAR: _calendar(raw.get(CALENDAR))}


def read(ws_path: Path) -> Dict[str, Any]:
    """Réglages de l'espace : `settings.yaml` s'il existe, sinon ceux de l'ancienne configuration.
    Lève `SettingsUnreadable` si la source existe mais ne peut pas être lue avec certitude."""
    path = Path(ws_path) / SETTINGS
    if path.is_file():
        doc = _load_yaml(path) or {}
        if not isinstance(doc, dict) or doc.get("schema") not in READABLE_SCHEMAS:
            raise SettingsUnreadable()
        model = doc.get(MODEL) or {}
        if not isinstance(model, dict) or any(not isinstance(v, dict) for v in model.values()):
            raise SettingsUnreadable()
        return {"origin": "settings", **{k: _list_of_dicts(doc.get(k)) for k in FIELDS},
                MODEL: copy.deepcopy(model), CALENDAR: _calendar(doc.get(CALENDAR))}
    return {"origin": "pipeline", **_from_pipeline(Path(ws_path) / "pipeline.yaml"), MODEL: {}}


def document(values: Dict[str, Any], actor: str = "") -> str:
    doc = {"schema": SCHEMA, **{k: [dict(x) for x in (values.get(k) or [])] for k in FIELDS},
           MODEL: copy.deepcopy(values.get(MODEL) or {}),
           **({CALENDAR: copy.deepcopy(values[CALENDAR])} if values.get(CALENDAR) else {}),
           "updated_at": datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat(),
           "updated_by": actor or ""}
    return yaml.safe_dump(doc, allow_unicode=True, sort_keys=False)


def apply(raw_cfg: Dict[str, Any], values: Dict[str, Any]) -> Dict[str, Any]:
    from src.workspace import config_migrations
    d = raw_cfg.setdefault("data", {})
    d["excluded_series"] = [dict(x) for x in (values.get("excluded_series") or [])]
    periods = [dict(x) for x in (values.get("unreliable_periods") or [])]
    if periods:
        d["unreliable_periods"] = periods
    else:
        d.pop("unreliable_periods", None)
    config_migrations.apply_overrides(raw_cfg, values.get(MODEL) or {})
    if values.get(CALENDAR):
        raw_cfg[CALENDAR] = copy.deepcopy(values[CALENDAR])
    else:
        raw_cfg.pop(CALENDAR, None)
    return raw_cfg


def write(ws, values: Dict[str, Any], actor: str = "") -> None:
    """Écrit les réglages (source) PUIS les applique à la configuration effective. L'appelant tient le verrou
    d'opération de l'espace. Un arrêt entre les deux écritures est réparé par `reconcile`."""
    from src.workspace.store import atomic_write_text
    current = read(ws.path)
    merged = {k: values.get(k, current.get(k)) for k in (*FIELDS, MODEL, CALENDAR)}
    atomic_write_text(ws.path / SETTINGS, document(merged, actor))
    if ws.config_path.exists():
        raw = _load_yaml(ws.config_path)
        atomic_write_text(ws.config_path, yaml.safe_dump(apply(raw, merged), allow_unicode=True, sort_keys=False))


def pending(ws) -> Optional[Dict[str, Any]]:
    """Configuration attendue si `settings.yaml` n'est pas encore appliqué à `pipeline.yaml`, sinon None."""
    if not (ws.path / SETTINGS).is_file() or not ws.config_path.exists():
        return None
    values = read(ws.path)
    raw = _load_yaml(ws.config_path)
    if not isinstance(raw, dict):
        raise SettingsUnreadable()
    wanted = apply(copy.deepcopy(raw), {**{k: values.get(k) or [] for k in FIELDS}, MODEL: values.get(MODEL),
                                        CALENDAR: values.get(CALENDAR)})
    return None if wanted == raw else wanted


def reconcile(ws) -> bool:
    """Configuration effective réalignée sur `settings.yaml` (sous le verrou d'opération). Vrai si corrigée."""
    from src.workspace.store import atomic_write_text
    wanted = pending(ws)
    if wanted is None:
        return False
    atomic_write_text(ws.config_path, yaml.safe_dump(wanted, allow_unicode=True, sort_keys=False))
    return True
