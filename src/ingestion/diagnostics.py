"""Diagnostics structurés de lecture (lot M03-L02).

Un diagnostic décrit un constat de lecture : code stable, gravité, message en français, position
(ligne physique, octet, colonne), cause technique et action proposée à l'utilisateur. Il ne contient
jamais de valeur de cellule : seules des formes (« 9.999 ») ou des comptes sont conservés, afin de ne pas
recopier de données personnelles dans les métadonnées (profil, journaux, réponses HTTP).

`ReadError` est une `DataValidationError` (donc une `ValueError`) : tous les appelants historiques qui
attrapent `ValueError` pour renvoyer un 422 continuent de fonctionner, avec un message français.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src.data.load import DataValidationError

ERROR = "error"          # lecture impossible : rien n'est publié
WARNING = "warning"      # lecture faite, constat à montrer à l'utilisateur
INFO = "info"            # constat neutre (BOM, lignes de titre, fin de ligne…)

MAX_LINE_EXAMPLES = 5


@dataclass
class Diagnostic:
    code: str
    severity: str
    message: str
    line: Optional[int] = None           # ligne physique (1 = première ligne du fichier)
    byte_offset: Optional[int] = None
    column: Optional[str] = None
    count: int = 1
    lines: List[int] = field(default_factory=list)   # premières lignes concernées (≤ 5)
    cause: Optional[str] = None
    action: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"code": self.code, "severity": self.severity, "message": self.message,
                               "count": self.count}
        for key in ("line", "byte_offset", "column", "cause", "action"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.lines:
            out["lines"] = list(self.lines)
        if self.details:
            out["details"] = dict(self.details)
        return out

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Diagnostic":
        known = {k: data[k] for k in ("code", "severity", "message", "line", "byte_offset", "column", "count",
                                      "lines", "cause", "action", "details") if k in data}
        return cls(**known)


class ReadError(DataValidationError):
    """Lecture refusée : le message est en français, `diagnostic` porte le détail structuré."""

    def __init__(self, diagnostic: Diagnostic):
        text = diagnostic.message
        if diagnostic.action:
            text = f"{text} {diagnostic.action}"
        super().__init__(text)
        self.diagnostic = diagnostic


class Collector:
    """Accumule les constats répétés (même code, même colonne) en un seul diagnostic compté."""

    def __init__(self) -> None:
        self._items: Dict[tuple, Diagnostic] = {}

    def add(self, code: str, severity: str, message: str, *, line: Optional[int] = None,
            column: Optional[str] = None, **extra: Any) -> Diagnostic:
        key = (code, column)
        found = self._items.get(key)
        if found is None:
            found = Diagnostic(code, severity, message, line=line, column=column, count=0, **extra)
            self._items[key] = found
        found.count += 1
        if line is not None and len(found.lines) < MAX_LINE_EXAMPLES:
            found.lines.append(line)
        return found

    def items(self) -> List[Diagnostic]:
        return list(self._items.values())
