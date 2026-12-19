"""Rapport de qualité versionné (M03-L04) : anomalies, conséquences, décisions, comptes avant/après.

Principes :
- aucun score global de qualité : des comptes, des anomalies et leurs conséquences ;
- chaque anomalie porte sa règle, sa gravité (BLOCKER, ERROR, WARNING, INFO), sa nature (technique ou
  métier), sa localisation (fichier, feuille, colonne), un nombre de lignes, quelques exemples bornés, la
  conséquence, l'action proposée, le besoin de confirmation, la réversibilité et son état ;
- JSON strict (aucune valeur non finie), mêmes entrées → mêmes octets ;
- invariant de comptage : lignes reçues = acceptées + en quarantaine + exclues, sans double compte.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.ingestion import contract

SCHEMA_VERSION = "1.0"
ENGINE_VERSION = "1.0.0"

BLOCKER, ERROR, WARNING, INFO = "BLOCKER", "ERROR", "WARNING", "INFO"
SEVERITIES = (BLOCKER, ERROR, WARNING, INFO)
TECHNICAL, BUSINESS = "technical", "business"
STATES = ("open", "proposed", "accepted", "rejected", "applied", "blocked")
MAX_EXAMPLES = 5
MAX_EXAMPLE_CHARS = 80

# catégories du rapport
CATEGORIES = ("structure", "identifiers", "missing", "temporal", "returns", "prices", "duplicates",
              "outliers", "units")


class QualityError(contract.ContractError):
    """Rapport ou décision incohérente (invariant violé, décision inconnue…)."""


def _example(v: Any) -> str:
    s = "" if v is None else str(v)
    return s if len(s) <= MAX_EXAMPLE_CHARS else s[:MAX_EXAMPLE_CHARS - 1] + "…"


@dataclass(frozen=True)
class Anomaly:
    rule_id: str                         # « returns.negative_quantity »
    severity: str                        # BLOCKER, ERROR, WARNING, INFO
    nature: str                          # technical | business
    category: str
    description: str                     # ce qui a été observé, en français
    consequence: str                     # ce qui se passe si rien n'est décidé
    action: str                          # action proposée
    rows: int = 0                        # lignes concernées (fichier source)
    file: Optional[str] = None
    sheet: Optional[str] = None
    column: Optional[str] = None
    examples: Tuple[str, ...] = ()
    needs_confirmation: bool = False     # une décision explicite est requise pour l'appliquer
    reversible: bool = True
    state: str = "open"
    options: Tuple[str, ...] = ()        # décisions admises (validées côté serveur)
    default: Optional[str] = None        # option appliquée sans décision (jamais une suppression)
    id: str = ""                         # identifiant stable dans le rapport (règle + localisation)

    def __post_init__(self) -> None:
        if self.severity not in SEVERITIES:
            raise QualityError(f"gravité inconnue : {self.severity}")
        if self.nature not in (TECHNICAL, BUSINESS):
            raise QualityError(f"nature inconnue : {self.nature}")
        if self.category not in CATEGORIES:
            raise QualityError(f"catégorie inconnue : {self.category}")
        if self.state not in STATES:
            raise QualityError(f"état inconnu : {self.state}")
        if self.default is not None and self.default not in self.options:
            raise QualityError(f"{self.rule_id} : option par défaut hors des options")
        object.__setattr__(self, "examples", tuple(_example(e) for e in self.examples[:MAX_EXAMPLES]))
        if not self.id:
            key = "|".join(str(x or "") for x in (self.rule_id, self.file, self.sheet, self.column))
            object.__setattr__(self, "id", f"{self.rule_id}:{hashlib.sha256(key.encode()).hexdigest()[:10]}")

    @property
    def blocking(self) -> bool:
        return self.severity == BLOCKER


@dataclass(frozen=True)
class Transformation:
    rule_id: str
    rule_version: str
    justification: str
    rows_before: int
    rows_after: int
    impact: Dict[str, Any] = field(default_factory=dict)   # ex. {"quantity_sum_before": …, "after": …}
    origin: str = "rule"                 # rule | user_decision | policy_default
    decision_id: Optional[str] = None


@dataclass
class Counts:
    received: int = 0                    # lignes de données reçues (fichier source)
    accepted: int = 0                    # lignes publiées (avant agrégation au jour)
    quarantined: int = 0                 # lignes invalides localisées, mises de côté, consultables
    excluded: int = 0                    # lignes écartées par une règle ou une décision (traçées)

    def check(self) -> None:
        if min(self.received, self.accepted, self.quarantined, self.excluded) < 0:
            raise QualityError("compte négatif")
        if self.accepted + self.quarantined + self.excluded != self.received:
            raise QualityError(f"invariant de comptage violé : {self.accepted} acceptées + {self.quarantined} en "
                               f"quarantaine + {self.excluded} exclues ≠ {self.received} reçues")


@dataclass
class QualityReport:
    import_id: str
    organization_id: Optional[str]
    workspace_id: Optional[str]
    source_fingerprint: Optional[str]
    mapping_fingerprint: Optional[str]
    profile_version: Optional[str] = None
    policy_version: Optional[str] = None
    schema_version: str = SCHEMA_VERSION
    engine_version: str = ENGINE_VERSION
    counts: Counts = field(default_factory=Counts)
    products: int = 0
    stores: int = 0
    period: Optional[Tuple[str, str]] = None
    granularity: Optional[str] = None
    anomalies: List[Anomaly] = field(default_factory=list)
    transformations: List[Transformation] = field(default_factory=list)
    decisions: Dict[str, str] = field(default_factory=dict)
    before_after: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    day_status: Dict[str, int] = field(default_factory=dict)

    # -- lecture ---------------------------------------------------------------------------------
    @property
    def blockers(self) -> List[Anomaly]:
        return [a for a in self.anomalies if a.blocking]

    @property
    def pending(self) -> List[Anomaly]:
        """Anomalies qui attendent une décision (sans option par défaut) : la publication attend."""
        return [a for a in self.anomalies if a.needs_confirmation and a.default is None
                and a.id not in self.decisions]

    @property
    def publishable(self) -> bool:
        return not self.blockers and not self.pending

    def by_category(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for a in self.anomalies:
            c = out.setdefault(a.category, {s: 0 for s in SEVERITIES})
            c[a.severity] += 1
        return out

    def anomaly(self, ident: str) -> Optional[Anomaly]:
        return next((a for a in self.anomalies if a.id == ident), None)

    # -- sérialisation -----------------------------------------------------------------------------
    def to_document(self) -> Dict[str, Any]:
        self.counts.check()
        doc = asdict(self)
        c = self.counts
        doc["counts"]["shares"] = {k: (round(getattr(c, k) / c.received, 4) if c.received else 0.0)
                                   for k in ("accepted", "quarantined", "excluded")}
        doc["by_category"] = self.by_category()
        doc["publishable"] = self.publishable
        doc["blocking"] = [a.id for a in self.blockers]
        doc["pending"] = [a.id for a in self.pending]
        for a, d in zip(self.anomalies, doc["anomalies"]):
            d["id"] = a.id
        return contract._plain(doc)

    def dumps(self) -> str:
        return contract.dumps(self.to_document())


def from_document(doc: Mapping[str, Any]) -> QualityReport:
    """Relit un rapport (contrôle de version, invariant de comptage)."""
    if str(doc.get("schema_version", "")).split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise QualityError(f"version de rapport incompatible : {doc.get('schema_version')}")
    d = dict(doc)
    for k in ("by_category", "publishable", "blocking", "pending"):
        d.pop(k, None)
    counts = dict(d.pop("counts"))
    counts.pop("shares", None)
    anomalies = [Anomaly(**{**a, "examples": tuple(a.get("examples", ())), "options": tuple(a.get("options", ()))})
                 for a in d.pop("anomalies", [])]
    transformations = [Transformation(**t) for t in d.pop("transformations", [])]
    period = d.pop("period", None)
    rep = QualityReport(**d, counts=Counts(**counts), anomalies=anomalies, transformations=transformations,
                        period=tuple(period) if period else None)
    rep.counts.check()
    return rep
