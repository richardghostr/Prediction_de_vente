"""Contrat canonique `horizon.sales` — définition déclarative (lot M03-L01).

Ce module décrit **ce qu'est** un jeu de ventes canonique ; il ne lit ni n'écrit aucun fichier et ne
dépend ni de FastAPI ni du format de stockage. La vérification d'un tableau de lignes est faite par
`src.ingestion.validation` (vectorisée, par lots) ; la conversion depuis l'existant par
`src.ingestion.legacy`.

Trois niveaux d'information, pour ne pas répéter les métadonnées sur chaque ligne :

- **ligne** (`ROW_FIELDS`) : une observation (date, entité, produit) et ses mesures ;
- **jeu de données** (`DatasetMetadata`) : granularité, unité, devise, cible, politique d'imputation… ;
- **import** (`ImportMetadata`) : fichiers sources, empreintes, correspondance, règles appliquées.

Décisions appliquées : D01 (magasin implicite `__single__`), D02 (mesures séparées, cible déclarée),
D03 (statut d'observation, absence = inconnue), D10 (niveau agrégé `__all__`), D15-D17
(docs/module_03/DECISIONS_ARCHITECTURE.md).
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple

CONTRACT_NAME = "horizon.sales"
CONTRACT_VERSION = "1.0.0"

RESERVED_PREFIX = "__"
SINGLE_ENTITY = "__single__"        # D01 : magasin implicite d'une entreprise mono-magasin
ALL_PRODUCTS = "__all__"            # D10 : historique agrégé sans granularité produit
QUANTITY_TOLERANCE = 1e-9           # écart admis pour quantity_net = sold − returned (arrondis binaires)
MAX_DECIMALS = 6                    # précision maximale admise des mesures décimales


class ContractError(ValueError):
    """Document ou métadonnées non conformes au contrat (structure, version, valeur interdite)."""


class ContractVersionError(ContractError):
    """Version de contrat inconnue ou incompatible avec ce lecteur."""


# ---------------------------------------------------------------------------
# Énumérations
# ---------------------------------------------------------------------------
class StrEnum(str, Enum):
    def __str__(self) -> str:          # sérialisation JSON = valeur
        return self.value


class ObservationStatus(StrEnum):
    """D03 — statut d'une ligne (entité, produit, jour). L'absence d'observation est `missing`."""
    OBSERVED = "observed"              # au moins une quantité non nulle observée
    EXPLICIT_ZERO = "explicit_zero"    # quantités fournies par l'entreprise, toutes nulles
    MISSING = "missing"                # aucune observation : quantité inconnue
    INVALID = "invalid"                # valeur source rejetée : quantité inconnue
    CLOSED = "closed"                  # entité fermée : pas de demande observable
    STOCKOUT = "stockout"              # rupture : ventes observées possibles, demande inconnue
    CENSORED = "censored"              # demande potentiellement supérieure aux ventes observées
    IMPUTED = "imputed"                # valeur imputée selon `DatasetMetadata.imputation_policy`


class TimeGranularity(StrEnum):
    DAY = "day"                        # seule granularité de la v1 (pas de désagrégation)


class ProductLevel(StrEnum):
    ITEM = "item"                      # identifiant produit réel par ligne
    AGGREGATE = "aggregate"            # D10 : `product_id == "__all__"`, aucune prévision par produit


class EntityLevel(StrEnum):
    ENTITY = "entity"                  # identifiant d'entité réel par ligne
    SINGLE_IMPLICIT = "single_implicit"  # D01 : `entity_id == "__single__"` après confirmation


class Severity(StrEnum):
    ERROR = "error"                    # bloquant : le jeu ne peut pas être publié
    WARNING = "warning"                # non bloquant, affiché et tracé


class Origin(StrEnum):
    COMPANY = "company"                # fourni par l'entreprise (après correspondance de colonnes)
    DERIVED = "derived"                # calculé par une règle déclarée (ex. quantity_net)
    SYSTEM = "system"                  # écrit par Horizon (statut, provenance)


class PriceSource(StrEnum):
    OBSERVED = "observed"
    CARRIED_FORWARD = "carried_forward"
    CATALOG = "catalog"
    DERIVED = "derived"
    UNKNOWN = "unknown"                # provenance perdue (adaptateur de l'existant)


UNITS = ("unit", "kg", "g", "l", "ml", "m", "pack")
QUANTITY_MEASURES = ("quantity_sold", "quantity_returned", "quantity_net", "quantity_cancelled")
MONEY_MEASURES = ("unit_price", "revenue_gross", "revenue_net")
TARGET_MEASURES = ("quantity_sold", "quantity_net")       # D02 : brut par défaut, net sur choix explicite
UNKNOWN_QUANTITY_STATUSES = (ObservationStatus.MISSING, ObservationStatus.INVALID)


# ---------------------------------------------------------------------------
# Champs de ligne
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FieldDef:
    name: str
    dtype: str                          # string | date | decimal | boolean | enum
    origin: Origin
    required: bool                      # colonne obligatoire dans tout jeu `sales`
    nullable: bool
    description: str
    minimum: Optional[float] = None     # borne inférieure incluse
    exclusive_minimum: Optional[float] = None
    enum: Tuple[str, ...] = ()
    kind: str = ""                      # quantity | money | stock | identifier | flag | provenance
    derived_from: Tuple[str, ...] = ()


ROW_FIELDS: Tuple[FieldDef, ...] = (
    FieldDef("date", "date", Origin.COMPANY, True, False,
             "Jour civil local de l'entité (AAAA-MM-JJ), sans heure ni fuseau.", kind="dimension"),
    FieldDef("entity_id", "string", Origin.COMPANY, True, False,
             "Magasin, entrepôt ou canal ; chaîne exacte. `__single__` seulement si entity_level = "
             "single_implicit (D01).", kind="identifier"),
    FieldDef("product_id", "string", Origin.COMPANY, True, False,
             "Produit ; chaîne exacte (zéros initiaux, casse, espaces internes conservés). `__all__` "
             "seulement si product_level = aggregate (D10).", kind="identifier"),
    FieldDef("observation_status", "enum", Origin.SYSTEM, True, False,
             "Statut de l'observation (D03).", enum=tuple(s.value for s in ObservationStatus), kind="status"),
    FieldDef("quantity_sold", "decimal", Origin.COMPANY, False, True,
             "Quantité vendue brute, avant retours.", minimum=0.0, kind="quantity"),
    FieldDef("quantity_returned", "decimal", Origin.COMPANY, False, True,
             "Quantité retournée (valeur positive).", minimum=0.0, kind="quantity"),
    FieldDef("quantity_net", "decimal", Origin.COMPANY, False, True,
             "Quantité nette (peut être négative) ; si dérivée : quantity_sold − quantity_returned.",
             kind="quantity", derived_from=("quantity_sold", "quantity_returned")),
    FieldDef("quantity_cancelled", "decimal", Origin.COMPANY, False, True,
             "Quantité annulée (commandes annulées), hors ventes.", minimum=0.0, kind="quantity"),
    FieldDef("unit_price", "decimal", Origin.COMPANY, False, True,
             "Prix unitaire dans la devise du jeu.", exclusive_minimum=0.0, kind="money"),
    FieldDef("price_source", "enum", Origin.SYSTEM, False, True,
             "Provenance du prix unitaire.", enum=tuple(s.value for s in PriceSource), kind="provenance"),
    FieldDef("revenue_gross", "decimal", Origin.COMPANY, False, True,
             "Chiffre d'affaires brut dans la devise du jeu. Jamais une quantité.", minimum=0.0, kind="money"),
    FieldDef("revenue_net", "decimal", Origin.COMPANY, False, True,
             "Chiffre d'affaires net (après retours et remises) ; peut être négatif.", kind="money"),
    FieldDef("stock_on_hand", "decimal", Origin.COMPANY, False, True,
             "Stock relevé en fin de jour, même unité que les quantités. Négatif : avertissement.", kind="stock"),
    FieldDef("on_promo", "boolean", Origin.COMPANY, False, True,
             "Produit en promotion ce jour-là.", kind="flag"),
    FieldDef("unit_of_measure", "enum", Origin.COMPANY, False, True,
             "Unité de la ligne si elle diffère du défaut du jeu ; une seule unité par produit.",
             enum=UNITS, kind="unit"),
    FieldDef("currency", "string", Origin.COMPANY, False, True,
             "Devise ISO 4217 de la ligne ; doit égaler celle du jeu (une seule devise par version).",
             kind="currency"),
    FieldDef("source_row_id", "string", Origin.COMPANY, False, True,
             "Identifiant de ligne fourni par l'entreprise (n° de ticket, de ligne), si disponible.",
             kind="provenance"),
    FieldDef("source_file_id", "string", Origin.SYSTEM, False, True,
             "Identifiant du fichier source (cf. ImportMetadata.sources[].file_id).", kind="provenance"),
    FieldDef("source_line", "decimal", Origin.SYSTEM, False, True,
             "Numéro de ligne dans le fichier source (1 = première ligne de données).", minimum=1.0,
             kind="provenance"),
)
FIELD_BY_NAME: Dict[str, FieldDef] = {f.name: f for f in ROW_FIELDS}
REQUIRED_COLUMNS: Tuple[str, ...] = tuple(f.name for f in ROW_FIELDS if f.required)
PRIMARY_KEY: Tuple[str, ...] = ("entity_id", "product_id", "date")
EXTENSION_PREFIX = "x_"             # colonnes d'extension admises (non interprétées)


# ---------------------------------------------------------------------------
# Métadonnées du jeu de données et de l'import
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TransformationRecord:
    rule_id: str                        # ex. « legacy.missing_days_zero »
    rule_version: str
    description: str
    rows_affected: Optional[int] = None


@dataclass(frozen=True)
class DatasetMetadata:
    organization_id: str
    workspace_id: str
    time_granularity: TimeGranularity = TimeGranularity.DAY
    entity_level: EntityLevel = EntityLevel.ENTITY
    product_level: ProductLevel = ProductLevel.ITEM
    target_measure: Optional[str] = "quantity_sold"   # D02 ; None = pas encore choisie
    unit_of_measure: Optional[str] = None             # None = unité non déclarée (jamais inventée)
    currency: Optional[str] = None                    # obligatoire dès qu'une mesure monétaire existe
    imputation_policy: Optional[str] = None           # obligatoire si une ligne est `imputed`
    calendar_convention: str = "local_calendar_day"
    dataset_version_id: Optional[str] = None          # calculé (ids.dataset_version_id), jamais saisi
    import_ids: Tuple[str, ...] = ()
    quality_level: Optional[str] = None               # « bloquant » / « avec avertissements » / « conforme »
    transformations: Tuple[TransformationRecord, ...] = ()
    contract_name: str = CONTRACT_NAME
    contract_version: str = CONTRACT_VERSION

    @property
    def entity_implicit(self) -> bool:
        return self.entity_level == EntityLevel.SINGLE_IMPLICIT

    @property
    def product_aggregate(self) -> bool:
        return self.product_level == ProductLevel.AGGREGATE


@dataclass(frozen=True)
class SourceFile:
    file_id: str
    name: str
    sha256: str
    size_bytes: int
    encoding: Optional[str] = None
    separator: Optional[str] = None
    sheet: Optional[str] = None


@dataclass(frozen=True)
class ImportMetadata:
    import_id: str
    organization_id: str
    workspace_id: str
    received_at: str                                  # ISO 8601 UTC, ex. 2026-12-17T10:00:00Z
    sources: Tuple[SourceFile, ...] = ()
    column_mapping: Mapping[str, str] = field(default_factory=dict)   # champ canonique → colonne source
    rules_applied: Tuple[TransformationRecord, ...] = ()
    contract_name: str = CONTRACT_NAME
    contract_version: str = CONTRACT_VERSION


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------
_SEMVER = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


def parse_version(version: str) -> Tuple[int, int, int]:
    m = _SEMVER.match(str(version))
    if not m:
        raise ContractVersionError(f"Version de contrat illisible : {version!r} (attendu MAJEUR.MINEUR.CORRECTIF).")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def check_compatibility(name: str, version: str) -> None:
    """Lève ContractVersionError si ce lecteur ne peut pas lire `name`/`version` sans perte.

    - autre contrat, autre majeure : incompatibles ;
    - mineure supérieure : refusée (des champs facultatifs inconnus seraient perdus en silence) ;
    - mineure ou correctif inférieurs ou égaux : lisibles.
    """
    if name != CONTRACT_NAME:
        raise ContractVersionError(f"Contrat {name!r} inconnu (attendu {CONTRACT_NAME!r}).")
    major, minor, _ = parse_version(version)
    own_major, own_minor, _ = parse_version(CONTRACT_VERSION)
    if major != own_major:
        raise ContractVersionError(
            f"Version {version} incompatible avec ce lecteur ({CONTRACT_VERSION}) : migration nécessaire.")
    if minor > own_minor:
        raise ContractVersionError(
            f"Version {version} plus récente que ce lecteur ({CONTRACT_VERSION}) : des champs seraient ignorés.")


# ---------------------------------------------------------------------------
# Validation des métadonnées (règles indépendantes des lignes)
# ---------------------------------------------------------------------------
_CURRENCY = re.compile(r"^[A-Z]{3}$")


def metadata_problems(meta: DatasetMetadata) -> List[Tuple[str, str, str]]:
    """Problèmes bloquants des métadonnées : (code, champ, message)."""
    out: List[Tuple[str, str, str]] = []
    try:
        check_compatibility(meta.contract_name, meta.contract_version)
    except ContractVersionError as exc:
        out.append(("contract_version", "contract_version", str(exc)))
    for name in ("organization_id", "workspace_id"):
        if not str(getattr(meta, name) or "").strip():
            out.append(("metadata_missing", name, f"{name} est obligatoire."))
    if meta.time_granularity != TimeGranularity.DAY:
        out.append(("granularity_unsupported", "time_granularity", "Seule la granularité quotidienne existe en v1."))
    if meta.target_measure is not None and meta.target_measure not in TARGET_MEASURES:
        out.append(("target_invalid", "target_measure",
                    f"Cible {meta.target_measure!r} invalide (attendu : {', '.join(TARGET_MEASURES)})."))
    if meta.unit_of_measure is not None and meta.unit_of_measure not in UNITS:
        out.append(("unit_unknown", "unit_of_measure", f"Unité {meta.unit_of_measure!r} inconnue."))
    if meta.currency is not None and not _CURRENCY.match(meta.currency):
        out.append(("currency_invalid", "currency", f"Devise {meta.currency!r} : code ISO 4217 attendu (ex. EUR)."))
    return out


# ---------------------------------------------------------------------------
# Sérialisation JSON stricte
# ---------------------------------------------------------------------------
def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, float) and not math.isfinite(value):
        raise ContractError("Valeur non finie interdite dans un document JSON du contrat.")
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def to_document(obj: Any) -> Dict[str, Any]:
    """Dataclass de métadonnées → dictionnaire JSON (énumérations en valeurs, tuples en listes)."""
    return _plain(asdict(obj))


def dumps(document: Mapping[str, Any]) -> str:
    """JSON strict : pas de NaN/Infinity, clés triées, UTF-8 lisible. Même entrée → mêmes octets."""
    return json.dumps(_plain(document), allow_nan=False, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"))


def _reject_constants(token: str) -> Any:
    raise ContractError(f"Constante JSON non standard interdite : {token}")


def loads(text: str) -> Dict[str, Any]:
    return json.loads(text, parse_constant=_reject_constants)


def _build(cls, data: Mapping[str, Any], path: str):
    known = {f.name: f for f in fields(cls)}
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ContractError(f"{path} : champ(s) inconnu(s) {unknown}.")
    kwargs: Dict[str, Any] = {}
    for name, value in data.items():
        if name == "transformations" or name == "rules_applied":
            value = tuple(_build(TransformationRecord, v, f"{path}.{name}[]") for v in value or [])
        elif name == "sources":
            value = tuple(_build(SourceFile, v, f"{path}.sources[]") for v in value or [])
        elif name == "import_ids":
            value = tuple(value or [])
        elif name == "time_granularity":
            value = TimeGranularity(value)
        elif name == "entity_level":
            value = EntityLevel(value)
        elif name == "product_level":
            value = ProductLevel(value)
        kwargs[name] = value
    try:
        return cls(**kwargs)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{path} : {exc}") from exc


def dataset_metadata_from_document(doc: Mapping[str, Any]) -> DatasetMetadata:
    check_compatibility(doc.get("contract_name", ""), doc.get("contract_version", ""))
    return _build(DatasetMetadata, doc, "dataset")


def import_metadata_from_document(doc: Mapping[str, Any]) -> ImportMetadata:
    check_compatibility(doc.get("contract_name", ""), doc.get("contract_version", ""))
    return _build(ImportMetadata, doc, "import")
