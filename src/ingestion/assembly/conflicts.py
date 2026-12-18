"""Registre des conflits d'assemblage et décisions explicites (M03-L05).

Un conflit décrit une situation où l'assemblage ne peut pas trancher seul sans conséquence métier non
démontrée : ventes qui se recouvrent entre fichiers, magasin inconnu, référentiel contradictoire, prix ou
promotions superposés, identifiants qui ne diffèrent que par l'écriture.

- Chaque conflit a un identifiant stable `<nature>:<empreinte>` calculé sur des NOMS de fichiers et des
  valeurs, jamais sur l'ordre de dépôt : déposer les mêmes fichiers dans un autre ordre pose les mêmes
  questions et applique les mêmes décisions.
- `blocking=True` : aucune option neutre n'existe (les ventes seraient supprimées, additionnées ou
  attribuées à tort) ; rien n'est publié sans décision.
- `blocking=False` : une option NEUTRE existe et s'applique sans décision (valeur laissée inconnue, code
  affiché à la place d'un libellé, identifiants gardés distincts). Elle n'est jamais « le premier » ou
  « le dernier » : elle ne choisit rien.
- Les décisions viennent du navigateur : elles ne sont qu'une liste de réponses à des questions que le
  serveur a lui-même posées. Une réponse à une question inconnue est ignorée et signalée ; une option non
  proposée est refusée.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

KINDS = ("sales_overlap", "store_attribution", "reference_duplicate", "id_link", "stock_duplicate",
         "price_conflict", "promo_conflict")
DECISION_KEY = re.compile(r"^[a-z_]{2,30}:[0-9a-f]{10}$")
DECISION_VALUE = re.compile(r"^[a-z0-9_]{1,40}$")
MAX_DECISIONS = 500
REFUSALS = frozenset({"refuse"})      # réponse « je corrige mes fichiers » : la question reste bloquante


class AssemblyDecisionError(ValueError):
    """Décision d'assemblage inadmissible (option non proposée, forme invalide)."""


def conflict_id(kind: str, *parts: Any) -> str:
    h = hashlib.sha256("\x1f".join([kind, *map(str, parts)]).encode("utf-8")).hexdigest()[:10]
    return f"{kind}:{h}"


def option_key(name: str) -> str:
    """Valeur d'option stable désignant un fichier (par son nom, pas par son rang)."""
    return hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]


@dataclass
class Conflict:
    kind: str
    id: str
    title: str
    text: str
    options: List[Dict[str, Any]]
    blocking: bool
    default: Optional[str] = None            # option neutre appliquée sans décision (blocking=False)
    sources: List[str] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)
    value: Optional[str] = None              # décision retenue
    decided: bool = False                    # True : choisie par l'utilisateur ; False : défaut neutre

    @property
    def values(self) -> List[str]:
        return [str(o["value"]) for o in self.options]

    @property
    def effective(self) -> Optional[str]:
        return self.value if self.value is not None else (None if self.blocking else self.default)

    @property
    def pending(self) -> bool:
        return self.blocking and (self.value is None or self.value in REFUSALS)

    def to_question(self) -> Dict[str, Any]:
        """Forme « question » de l'assistant (même rendu que les autres questions de l'assemblage)."""
        return {"id": self.id, "kind": self.kind, "title": self.title, "text": self.text,
                "options": self.options, "blocking": self.blocking, "value": self.value,
                "default": self.default, "sources": list(self.sources), "details": self.details,
                "decision": True}

    def to_dict(self) -> Dict[str, Any]:
        return {"id": self.id, "kind": self.kind, "title": self.title, "blocking": self.blocking,
                "value": self.value, "effective": self.effective, "decided": self.decided,
                "default": self.default, "sources": list(self.sources), "details": self.details}


class Registry:
    """Conflits d'un assemblage et décisions reçues."""

    def __init__(self, decisions: Optional[Dict[str, str]] = None):
        decisions = dict(decisions or {})
        if len(decisions) > MAX_DECISIONS:
            raise AssemblyDecisionError("Trop de décisions d'assemblage.")
        for k, v in decisions.items():
            if not isinstance(k, str) or not isinstance(v, str) or not DECISION_KEY.fullmatch(k) \
                    or not DECISION_VALUE.fullmatch(v):
                raise AssemblyDecisionError("Décision d'assemblage illisible : relisez les questions et "
                                            "recommencez.")
        self.decisions = decisions
        self.conflicts: Dict[str, Conflict] = {}

    def add(self, c: Conflict) -> Conflict:
        """Enregistre le conflit et lui applique la décision reçue, si elle existe et est admise."""
        if c.id in self.conflicts:                 # même conflit rencontré deux fois : une seule question
            return self.conflicts[c.id]
        if c.id in self.decisions:
            v = self.decisions[c.id]
            if v not in c.values:
                raise AssemblyDecisionError(
                    f"Réponse « {v} » non proposée pour la question « {c.title} » "
                    f"(réponses possibles : {', '.join(c.values)}).")
            c.value, c.decided = v, True
        self.conflicts[c.id] = c
        return c

    def get(self, cid: str) -> Optional[Conflict]:
        return self.conflicts.get(cid)

    @property
    def pending(self) -> List[Conflict]:
        return [c for c in self.conflicts.values() if c.pending]

    @property
    def stale(self) -> List[str]:
        """Décisions reçues sans question correspondante (fichiers ou colonnes changés depuis) : ignorées."""
        return sorted(k for k in self.decisions if k not in self.conflicts)

    def applied(self) -> Dict[str, str]:
        """Décisions effectivement retenues (explicites seulement)."""
        return {cid: c.value for cid, c in sorted(self.conflicts.items()) if c.decided and c.value is not None}

    def to_list(self) -> List[Dict[str, Any]]:
        return [c.to_dict() for _, c in sorted(self.conflicts.items())]

    def questions(self) -> List[Dict[str, Any]]:
        return [c.to_question() for _, c in sorted(self.conflicts.items())]


def describe(names: Sequence[str], limit: int = 4) -> str:
    shown = ", ".join(f"« {n} »" for n in list(names)[:limit])
    return shown + ("…" if len(names) > limit else "")
