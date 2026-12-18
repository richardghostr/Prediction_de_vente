"""Politique de qualité (M03-L04) : décisions de l'utilisateur, versionnées et liées au contenu exact.

- Une décision vise une anomalie du rapport **courant** (identifiant stable : règle + localisation) et prend
  l'une des options que la règle déclare. Toute autre clé ou valeur est refusée : le serveur ne fait pas
  confiance aux décisions arbitraires renvoyées par le navigateur.
- Une erreur BLOCKER ne peut pas être levée par une décision.
- La politique est liée à l'empreinte de la source, à celle du `MappingSpec` et aux conventions de lecture :
  si l'un change, elle est invalide (les décisions doivent être reprises sur le nouveau rapport).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Mapping, Optional

from src.ingestion.quality.report import QualityError, QualityReport

POLICY_VERSION = "1.0"
MISSING_DAYS = ("unknown", "zero")      # « zero » : configuration historique, conservée sans rétroactivité


@dataclass(frozen=True)
class QualityPolicy:
    decisions: Dict[str, str] = field(default_factory=dict)
    missing_days: str = "unknown"
    source_fingerprint: Optional[str] = None
    mapping_fingerprint: Optional[str] = None
    conventions_fingerprint: Optional[str] = None
    version: str = POLICY_VERSION

    def __post_init__(self) -> None:
        if self.missing_days not in MISSING_DAYS:
            raise QualityError(f"politique des jours absents inconnue : {self.missing_days}")

    @property
    def fingerprint(self) -> str:
        doc = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(doc.encode("utf-8")).hexdigest()

    def bound_to(self, source: Optional[str], mapping: Optional[str], conventions: Optional[str]) -> bool:
        """Vrai si la politique vaut pour exactement ce fichier, cette correspondance et ces conventions."""
        return (self.source_fingerprint, self.mapping_fingerprint, self.conventions_fingerprint) == (
            source, mapping, conventions)

    def to_document(self) -> Dict[str, Any]:
        return {**asdict(self), "fingerprint": self.fingerprint}


def conventions_fingerprint(numbers: Optional[Mapping[str, str]], dates: Optional[Mapping[str, str]]) -> str:
    doc = json.dumps({"numbers": dict(numbers or {}), "dates": dict(dates or {})}, sort_keys=True)
    return hashlib.sha256(doc.encode("utf-8")).hexdigest()[:16]


def check_decisions(report: QualityReport, decisions: Mapping[str, Any]) -> Dict[str, str]:
    """Décisions admises pour CE rapport. Lève QualityError sur une clé inconnue, une valeur hors des
    options, ou une tentative de lever une erreur bloquante."""
    out: Dict[str, str] = {}
    for key, value in (decisions or {}).items():
        a = report.anomaly(str(key))
        if a is None:
            raise QualityError(f"décision inconnue : {key} (le rapport a changé : relisez-le)")
        if a.blocking:
            raise QualityError(f"« {a.description} » est bloquant : aucune décision ne le lève")
        if not isinstance(value, str) or value not in a.options:
            raise QualityError(f"décision « {value} » non admise pour {key} (options : {', '.join(a.options)})")
        out[a.id] = value
    return out
