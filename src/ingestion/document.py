"""Document JSON du contrat `horizon.sales` et son JSON Schema (lot M03-L01).

Un document regroupe : l'en-tête du contrat, les métadonnées du jeu, éventuellement celles de l'import,
et des lignes. Il sert aux échanges, aux exemples et aux tests ; ce n'est **pas** le format de stockage des
gros volumes (D04 : décidé en L06/L08 par benchmark).

Sérialisation stricte (`contract.dumps`) : aucun NaN ni Infinity, clés triées, mêmes octets pour la même
entrée. La lecture vérifie la compatibilité de version avant tout le reste, refuse les champs inconnus et
ne convertit pas en silence : un identifiant numérique ou une mesure en texte restent tels quels pour que
`validate_frame` les signale par champ.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.contract import (
    CONTRACT_NAME, CONTRACT_VERSION, EXTENSION_PREFIX, FIELD_BY_NAME, MONEY_MEASURES, PRIMARY_KEY,
    QUANTITY_MEASURES, REQUIRED_COLUMNS, UNITS, ContractError, DatasetMetadata, EntityLevel, ImportMetadata,
    ObservationStatus, ProductLevel, TimeGranularity, check_compatibility, dataset_metadata_from_document, dumps,
    import_metadata_from_document, loads, to_document,
)


# ---------------------------------------------------------------------------
# Lignes ↔ JSON
# ---------------------------------------------------------------------------
def _cell(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if math.isnan(value):
            return None
        if not math.isfinite(value):
            raise ContractError("Valeur infinie : non sérialisable dans le contrat.")
        return float(value)
    if hasattr(value, "value") and isinstance(getattr(value, "value"), str):
        return value.value
    return value


def frame_to_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    cols = list(df.columns)
    return [{c: _cell(v) for c, v in zip(cols, row)} for row in df.itertuples(index=False, name=None)]


def rows_to_frame(rows: List[Mapping[str, Any]]) -> pd.DataFrame:
    """Lignes JSON → DataFrame typé selon le contrat, **sans coercition silencieuse** : une valeur du
    mauvais type JSON garde son type pour être signalée par la validation."""
    unknown = sorted({k for r in rows for k in r if k not in FIELD_BY_NAME and not k.startswith(EXTENSION_PREFIX)})
    if unknown:
        raise ContractError(f"rows : champ(s) hors contrat {unknown}.")
    cols = [f.name for f in FIELD_BY_NAME.values() if any(f.name in r for r in rows)]
    cols += sorted({k for r in rows for k in r if k.startswith(EXTENSION_PREFIX)})
    data: Dict[str, Any] = {}
    for c in cols:
        values = [r.get(c) for r in rows]
        f = FIELD_BY_NAME.get(c)
        kind = f.dtype if f else "extension"
        if kind == "date" and all(v is None or isinstance(v, str) for v in values):
            parsed = pd.to_datetime(pd.Series(values, dtype=object), format="%Y-%m-%d", errors="coerce")
            data[c] = parsed if parsed.notna().sum() == sum(v is not None for v in values) \
                else pd.Series(values, dtype=object)
        elif kind == "decimal" and all(v is None or (isinstance(v, (int, float)) and not isinstance(v, bool))
                                       for v in values):
            data[c] = pd.Series([np.nan if v is None else float(v) for v in values], dtype="float64")
        elif kind == "boolean" and all(v is None or isinstance(v, bool) for v in values):
            data[c] = pd.array(values, dtype="boolean")
        else:
            data[c] = pd.Series(values, dtype=object)
    return pd.DataFrame(data, index=range(len(rows)))


# ---------------------------------------------------------------------------
# Document complet
# ---------------------------------------------------------------------------
def to_json(df: pd.DataFrame, dataset: DatasetMetadata, import_meta: Optional[ImportMetadata] = None) -> str:
    doc: Dict[str, Any] = {
        "contract": {"name": CONTRACT_NAME, "version": CONTRACT_VERSION},
        "dataset": to_document(dataset),
        "rows": frame_to_rows(df),
    }
    if import_meta is not None:
        doc["import"] = to_document(import_meta)
    return dumps(doc)


def from_json(text: str) -> Tuple[pd.DataFrame, DatasetMetadata, Optional[ImportMetadata]]:
    doc = loads(text)
    if not isinstance(doc, dict) or "contract" not in doc:
        raise ContractError("Document sans en-tête « contract ».")
    head = doc["contract"]
    check_compatibility(head.get("name", ""), head.get("version", ""))
    unknown = sorted(set(doc) - {"contract", "dataset", "import", "rows"})
    if unknown:
        raise ContractError(f"Sections inconnues : {unknown}.")
    dataset = dataset_metadata_from_document(doc.get("dataset") or {})
    imp = import_metadata_from_document(doc["import"]) if doc.get("import") is not None else None
    rows = doc.get("rows") or []
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ContractError("« rows » doit être une liste d'objets.")
    return rows_to_frame(rows), dataset, imp


# ---------------------------------------------------------------------------
# JSON Schema (draft 2020-12), figé par un test d'instantané
# ---------------------------------------------------------------------------
def _field_schema(f) -> Dict[str, Any]:
    base: Dict[str, Any]
    if f.dtype == "date":
        base = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$", "format": "date"}
    elif f.dtype == "decimal":
        base = {"type": "number"}
        if f.minimum is not None:
            base["minimum"] = f.minimum
        if f.exclusive_minimum is not None:
            base["exclusiveMinimum"] = f.exclusive_minimum
    elif f.dtype == "boolean":
        base = {"type": "boolean"}
    elif f.dtype == "enum":
        base = {"enum": list(f.enum)}
    else:
        base = {"type": "string", "minLength": 1}
        if f.kind == "currency":
            base["pattern"] = "^[A-Z]{3}$"
    if f.nullable:
        base = {"anyOf": [base, {"type": "null"}]}
    base["description"] = f.description
    base["x-origin"] = f.origin.value
    if f.derived_from:
        base["x-derived-from"] = list(f.derived_from)
    return base


def json_schema() -> Dict[str, Any]:
    transformation = {"type": "object", "additionalProperties": False,
                      "required": ["rule_id", "rule_version", "description"],
                      "properties": {"rule_id": {"type": "string"}, "rule_version": {"type": "string"},
                                     "description": {"type": "string"},
                                     "rows_affected": {"type": ["integer", "null"], "minimum": 0}}}
    contract_ref = {"contract_name": {"const": CONTRACT_NAME},
                    "contract_version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"}}
    nullable_str = {"type": ["string", "null"]}
    dataset = {
        "type": "object", "additionalProperties": False,
        "required": ["organization_id", "workspace_id", "contract_name", "contract_version"],
        "properties": {
            "organization_id": {"type": "string", "minLength": 1},
            "workspace_id": {"type": "string", "minLength": 1},
            "time_granularity": {"enum": [g.value for g in TimeGranularity]},
            "entity_level": {"enum": [e.value for e in EntityLevel]},
            "product_level": {"enum": [p.value for p in ProductLevel]},
            "target_measure": {"enum": [None, "quantity_sold", "quantity_net"]},
            "unit_of_measure": {"enum": [None, *UNITS]},
            "currency": {"anyOf": [{"type": "string", "pattern": "^[A-Z]{3}$"}, {"type": "null"}]},
            "imputation_policy": nullable_str,
            "calendar_convention": {"const": "local_calendar_day"},
            "dataset_version_id": nullable_str,
            "import_ids": {"type": "array", "items": {"type": "string"}},
            "quality_level": nullable_str,
            "transformations": {"type": "array", "items": transformation},
            **contract_ref,
        },
    }
    source = {"type": "object", "additionalProperties": False,
              "required": ["file_id", "name", "sha256", "size_bytes"],
              "properties": {"file_id": {"type": "string"}, "name": {"type": "string"},
                             "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                             "size_bytes": {"type": "integer", "minimum": 0},
                             "encoding": nullable_str, "separator": nullable_str, "sheet": nullable_str}}
    imp = {"type": "object", "additionalProperties": False,
           "required": ["import_id", "organization_id", "workspace_id", "received_at", "contract_name",
                        "contract_version"],
           "properties": {"import_id": {"type": "string", "minLength": 1},
                          "organization_id": {"type": "string", "minLength": 1},
                          "workspace_id": {"type": "string", "minLength": 1},
                          "received_at": {"type": "string", "format": "date-time"},
                          "sources": {"type": "array", "items": source},
                          "column_mapping": {"type": "object", "additionalProperties": {"type": "string"}},
                          "rules_applied": {"type": "array", "items": transformation}, **contract_ref}}
    row = {"type": "object", "additionalProperties": False,
           "patternProperties": {f"^{EXTENSION_PREFIX}": {}},
           "required": list(REQUIRED_COLUMNS),
           "properties": {f.name: _field_schema(f) for f in FIELD_BY_NAME.values()},
           "x-primary-key": list(PRIMARY_KEY),
           "x-quantity-measures": list(QUANTITY_MEASURES),
           "x-money-measures": list(MONEY_MEASURES),
           "x-observation-status": [s.value for s in ObservationStatus]}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": f"https://horizon.local/schemas/{CONTRACT_NAME}/{CONTRACT_VERSION}",
        "title": f"{CONTRACT_NAME} {CONTRACT_VERSION}",
        "description": "Contrat canonique des ventes Horizon (module 03). Les règles inter-champs "
                       "(statut ↔ quantités, quantité nette, devise unique, clé primaire) sont vérifiées par "
                       "src.ingestion.validation, pas par ce schéma.",
        "type": "object", "additionalProperties": False, "required": ["contract", "dataset", "rows"],
        "properties": {
            "contract": {"type": "object", "additionalProperties": False, "required": ["name", "version"],
                         "properties": {"name": {"const": CONTRACT_NAME},
                                        "version": {"type": "string", "pattern": r"^1\.\d+\.\d+$"}}},
            "dataset": dataset, "import": imp, "rows": {"type": "array", "items": row},
        },
    }


def schema_json() -> str:
    """Instantané versionné : `src/ingestion/schemas/horizon.sales-<version>.schema.json`."""
    return dumps(json_schema())
