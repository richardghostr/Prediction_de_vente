"""Mapping adaptatif, explicable et vérifié côté serveur (M03-L03).

Étapes séparées, testables une à une :

1. **Lecture des en-têtes** (`concepts.read_headers`) : nom original, position, identifiant stable `c<n>`,
   clé normalisée, unité ou devise, collisions signalées (jamais de fusion).
2. **Faits de contenu** (`ColumnFacts.from_profile`) : tirés du `SourceProfile` du lecteur L02 (nature,
   entiers, deux décimales, devises, pourcentages, négatifs, distincts, codes…). Le fichier n'est pas relu.
3. **Candidats** (`candidates`) : pour chaque colonne, les concepts que son nom désigne (`concepts.name_evidence`)
   et, pour les colonnes muettes, ceux que son contenu seul permet (date, produit, quantité, avec un niveau
   faible). Chaque candidat porte ses indices favorables et contraires.
4. **Score** (`content_fit`, `score`) : 0,6 × nom + 0,4 × contenu, + mémoire, + relations. C'est un *indice*
   heuristique, jamais une probabilité ; il n'est montré que sous forme de niveau (fort, moyen, faible,
   ambigu, incompatible). Une incompatibilité de contenu (dates prises pour une quantité, montants en devise
   pris pour des unités) écarte le candidat, quel que soit son nom ou la mémoire (ING-13).
5. **Relations** (`relations`) : quantité × prix ≈ montant sur l'échantillon d'aperçu ; brut − retours = net.
   Ce sont des indices de cohérence ; aucune valeur n'est déduite ni créée.
6. **Affectation globale** (`propose`) : chaque colonne sert au plus un champ (sauf nom du produit servant
   aussi d'identifiant faute de code), les plus sûres d'abord ; abstention sous le seuil faible ; ambiguïtés
   critiques → question.
7. **Contrôle d'une affectation** (`check_pair`) et **validation serveur** (`validate`) : chaque couple
   (champ, colonne) choisi par l'utilisateur est « ok », « à confirmer » (question) ou « refusé » (règle
   d'intégrité : aucune confirmation ne la contourne).
8. **`MappingSpec`** : la correspondance validée, figée, sérialisée en JSON strict, avec une empreinte
   fonctionnelle stable (sans date ni auteur) et un bloc d'audit séparé.

Seuils (calibrés sur le jeu d'ajustement `tests/module03/m03_mapping_cases.TUNING`, distinct du jeu
d'évaluation) : fort ≥ 0,80, moyen ≥ 0,60, faible ≥ 0,40 ; deux candidats d'un champ requis à moins de 0,15
l'un de l'autre = ambigu.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.ingestion import concepts as K

ENGINE_VERSION = "1.0.0"
SPEC_VERSION = "1.0"
CONTRACT_REF = "horizon.sales@1.0.0"

W_NAME, W_CONTENT = 0.6, 0.4
STRONG, MEDIUM, WEAK = 0.80, 0.60, 0.40
MARGIN = 0.15
MEMORY_BONUS = {"workspace": 0.35, "organization": 0.30, "legacy": 0.20}
RELATION_BONUS = 0.10
FALLBACK_FACTOR = 0.85
CONTENT_ONLY = 0.45            # plafond d'un candidat sans nom parlant (« à vérifier »)
LEVELS = ("fort", "moyen", "faible", "ambigu", "incompatible")
LEVEL_CONFIDENCE = {"fort": 0.9, "moyen": 0.65, "faible": 0.45, "ambigu": 0.5}
CRITICAL_FIELDS = K.REQUIRED_FIELDS
AMBIGUOUS_WORDS = {
    "sales": "« Sales » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "sale": "« Sale » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "ventes": "« Ventes » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "vente": "« Vente » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "ventas": "« Ventas » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "venta": "« Venta » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "vendas": "« Vendas » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "venda": "« Venda » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "verkauf": "« Verkauf » désigne aussi bien des unités vendues qu'un chiffre d'affaires",
    "volume": "« Volume » peut être un nombre d'unités, un poids ou un volume physique",
    "volumen": "« Volumen » peut être un nombre d'unités, un poids ou un volume physique",
    "ca": "« CA » est un acronyme : chiffre d'affaires le plus souvent, mais pas toujours",
    "amount": "« Amount » peut désigner un chiffre d'affaires, un prix ou une remise",
    "montant": "« Montant » peut désigner un chiffre d'affaires, un prix ou une remise",
    "total": "« Total » peut désigner un montant ou une quantité",
    "importe": "« Importe » peut désigner un chiffre d'affaires ou un prix",
    "valor": "« Valor » peut désigner un chiffre d'affaires ou un prix",
    "betrag": "« Betrag » peut désigner un chiffre d'affaires ou un prix",
}


# ---------------------------------------------------------------------------
# Faits de contenu (tirés du profil, sans relire le fichier)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ColumnFacts:
    column_id: str
    name: str
    kind: str                   # date | number | text | empty
    meaningful: int             # valeurs non vides hors marqueurs d'absence
    numbers: float = 0.0        # parts (0-1) des valeurs significatives
    dates: float = 0.0
    integral: float = 0.0
    two_decimals: float = 0.0
    negative: float = 0.0
    currency: float = 0.0
    percent: float = 0.0
    letters: float = 0.0
    with_space: float = 0.0
    code_like: float = 0.0
    ean_like: float = 0.0
    flags: float = 0.0
    leading_zeros: float = 0.0
    distinct: int = 0
    distinct_ratio: float = 0.0
    max_digits: int = 0
    max_length: int = 0
    convention: Optional[str] = None
    granularity: Optional[str] = None

    @classmethod
    def from_profile(cls, col: Dict[str, Any], column_id: str) -> "ColumnFacts":
        filled = int(col.get("filled") or 0)
        nulls = sum((col.get("null_tokens") or {}).values())
        n = max(filled - nulls, 0)
        t = col.get("traits") or {}
        num = col.get("number") or {}
        date = col.get("date") or {}

        def share(x: Any) -> float:
            return min(float(x or 0) / n, 1.0) if n else 0.0
        numbers = int(num.get("numbers", 0)) if num else 0
        if not num and col.get("kind") == "number":
            numbers = n
        pct_text = int(t.get("percent") or 0)          # « 10% » : colonne texte pour L02, nombres pour le mapping
        numbers = min(numbers + pct_text, n) if pct_text else numbers
        readable = int(date.get("readable", 0)) if date else 0
        if not date and col.get("kind") == "date":
            readable = n
        distinct = int(t.get("distinct") or 0)
        return cls(column_id=column_id, name=str(col.get("name")), kind=str(col.get("kind") or "empty"),
                   meaningful=n, numbers=share(numbers), dates=share(readable),
                   integral=share(t.get("integral")) if numbers else 0.0,
                   two_decimals=share(t.get("two_decimals")), negative=share(t.get("negative")),
                   currency=share(num.get("currency")), percent=share(int(num.get("percent") or 0) + pct_text),
                   letters=share(t.get("letters")), with_space=share(t.get("with_space")),
                   code_like=share(t.get("code_like")), ean_like=share(t.get("ean_like")),
                   flags=share(t.get("flags")), leading_zeros=share(col.get("leading_zeros")),
                   distinct=distinct, distinct_ratio=min(distinct / n, 1.0) if n else 0.0,
                   max_digits=int(t.get("max_digits") or 0), max_length=int(col.get("max_length") or 0),
                   convention=num.get("convention"), granularity=date.get("granularity"))

    def signature(self) -> Dict[str, Any]:
        """Ce qui doit rester vrai pour qu'une correspondance mémorisée reste applicable."""
        return {"kind": self.kind, "currency": self.currency >= 0.2, "percent": self.percent >= 0.2,
                "decimals": self.kind == "number" and self.integral < 0.95,
                "convention": self.convention if self.convention in ("point", "comma") else None}


# ---------------------------------------------------------------------------
# Compatibilité du contenu avec un concept
# ---------------------------------------------------------------------------
@dataclass
class Fit:
    score: float                       # 0-1 ; 0 = incompatible
    favorable: List[str] = field(default_factory=list)
    against: List[str] = field(default_factory=list)
    hard: Optional[str] = None         # raison d'incompatibilité (règle d'intégrité)
    soft: Optional[str] = None         # doute qui demande une confirmation pour un champ sensible

    @property
    def compatible(self) -> bool:
        return self.hard is None


def _pct(x: float) -> str:
    return f"{x * 100:.0f} %"


def content_fit(concept: str, f: ColumnFacts, head: Optional[K.HeaderName] = None) -> Fit:
    """Compatibilité du contenu d'une colonne avec un concept (indices, jamais une décision seule)."""
    c = K.CONCEPTS[concept]
    if f.meaningful == 0:
        return Fit(0.0, hard="la colonne est vide")
    if c.content == K.DATE:
        if f.kind != "date":
            return Fit(0.0, hard="la colonne ne contient pas de dates lisibles")
        fit = Fit(1.0, favorable=["toutes les valeurs sont des dates" if f.dates >= 0.99 else
                                  f"{_pct(f.dates)} des valeurs sont des dates"])
        if concept == "period" and f.granularity in ("semaine", "mois"):
            fit.favorable.append(f"dates espacées d'une {f.granularity}" if f.granularity == "semaine"
                                 else "une date par mois")
        return fit
    if f.kind == "date":
        return Fit(0.0, hard="la colonne contient des dates")
    weight = head is not None and ("WEIGHT" in head.classes or head.unit in ("kg", "g", "l", "ml", "lb"))
    if c.content == K.NUMBER:
        if f.numbers < 0.5:
            return Fit(0.0, hard="la colonne ne contient pas de nombres")
        fit = Fit(0.6)
        if f.numbers < 0.9:
            fit.against.append(f"seulement {_pct(f.numbers)} de nombres")
            fit.score -= 0.2
        if f.percent >= 0.2:
            if concept == "discount_rate":
                fit.score += 0.4
                fit.favorable.append("valeurs en pourcentage")
                return fit
            return Fit(0.0, hard="la colonne contient des pourcentages")
        if c.family in (K.QTY, K.STOCK_F):
            if f.currency >= 0.2:
                return Fit(0.0, hard="les valeurs portent un symbole monétaire : ce sont des montants")
            if f.integral >= 0.95:
                fit.score += 0.3
                fit.favorable.append("nombres entiers")
            elif f.two_decimals >= 0.6 and not weight:
                fit.score -= 0.25
                fit.against.append("nombres à deux décimales, comme des montants")
                fit.soft = "les valeurs ont deux décimales, comme des montants en devise"
            elif weight:
                fit.score += 0.2
                fit.favorable.append("quantités décimales d'une vente au poids")
            else:
                fit.against.append("nombres décimaux (vente au poids ?)")
            if f.negative > 0.2 and concept != "quantity_returned":
                fit.score -= 0.15
                fit.against.append(f"{_pct(f.negative)} de valeurs négatives")
            elif f.negative > 0:
                fit.against.append("quelques valeurs négatives (retours ?)")
            if f.max_digits >= 7 and f.distinct_ratio >= 0.9:
                fit.score -= 0.3
                fit.against.append("grands nombres presque tous différents, comme des identifiants")
            if head is not None and head.currency:
                fit.score -= 0.3
                fit.against.append(f"l'en-tête porte une devise ({head.currency})")
                fit.soft = f"l'en-tête porte une devise ({head.currency})"
        elif c.family in (K.PRICE, K.MONEY):
            if f.currency > 0:
                fit.score += 0.25
                fit.favorable.append("symbole monétaire")
            if f.two_decimals >= 0.5:
                fit.score += 0.2
                fit.favorable.append("nombres à deux décimales")
            elif f.integral >= 0.95 and c.family == K.PRICE:
                fit.against.append("nombres entiers")
            if f.negative > 0.1 and c.family == K.PRICE:
                fit.score -= 0.2
                fit.against.append("prix négatifs")
        elif concept == "discount_rate":
            if f.integral < 0.95 and f.max_digits <= 1:
                fit.score += 0.3
                fit.favorable.append("fractions entre 0 et 1, comme un taux")
            elif f.integral >= 0.95 and f.max_digits <= 2:
                fit.score += 0.1
        return Fit(max(min(fit.score, 1.0), 0.1), fit.favorable, fit.against, None, fit.soft)
    if c.content == K.FLAG:
        if f.flags >= 0.9:
            return Fit(1.0, favorable=["valeurs oui/non"])
        if f.numbers >= 0.9:
            return Fit(0.6, favorable=["nombres (0 = sans promotion)"])
        return Fit(0.4, against=["textes libres plutôt que oui/non"])
    if c.content == K.IDENT:
        if f.kind == "number" and f.integral < 0.5:
            return Fit(0.0, hard="nombres décimaux : ce ne sont pas des codes")
        fit = Fit(0.6)
        if f.code_like >= 0.8:
            fit.score += 0.2
            fit.favorable.append("valeurs en forme de code")
        if f.leading_zeros > 0:
            fit.score += 0.1
            fit.favorable.append("zéros initiaux (codes conservés en texte)")
        if concept == "barcode":
            if f.ean_like >= 0.9:
                fit.score += 0.3
                fit.favorable.append("8, 12, 13 ou 14 chiffres, comme des codes-barres")
            else:
                fit.score -= 0.2
                fit.against.append("pas la longueur d'un code-barres")
        if f.with_space >= 0.5:
            fit.score -= 0.1
            fit.against.append("textes avec espaces, plutôt des libellés")
        if concept == "store_id" and f.distinct > 2000:
            fit.score -= 0.3
            fit.against.append(f"{f.distinct} valeurs distinctes : beaucoup pour des magasins")
        if concept in ("product_id", "sku") and f.distinct_ratio >= 0.99 and f.meaningful >= 50 \
                and f.kind == "number" and f.max_digits <= 6:
            fit.score -= 0.3
            fit.against.append("une valeur différente par ligne, comme un numéro de ligne")
        return Fit(max(min(fit.score, 1.0), 0.1), fit.favorable, fit.against)
    if c.content == K.TEXT:
        if f.kind == "number" and concept not in ("category", "subcategory"):
            return Fit(0.0, hard="la colonne contient des nombres")
        fit = Fit(0.6)
        if f.letters >= 0.8:
            fit.score += 0.2
            fit.favorable.append("textes")
        if f.with_space >= 0.3:
            fit.score += 0.1
            fit.favorable.append("libellés avec espaces")
        if concept in ("category", "subcategory") and f.distinct_ratio < 0.2:
            fit.score += 0.1
            fit.favorable.append("peu de valeurs distinctes")
        return Fit(min(fit.score, 1.0), fit.favorable, fit.against)
    return Fit(0.8 if f.kind != "date" else 0.5)


# Règle d'intégrité d'un champ, quel que soit le concept (choix manuel compris)
def field_integrity(fld: str, f: ColumnFacts, head: Optional[K.HeaderName] = None) -> Optional[str]:
    if f.meaningful == 0:
        return "la colonne est vide"
    if fld in ("date", "start", "end"):
        return None if f.kind == "date" else "la colonne ne contient pas de dates lisibles"
    if f.kind == "date":
        return "la colonne contient des dates"
    if fld in ("quantity", "stock"):
        if f.numbers < 0.5:
            return "la colonne ne contient pas de nombres"
        if f.currency >= 0.2:
            return "les valeurs portent un symbole monétaire : ce sont des montants"
        if f.percent >= 0.2:
            return "la colonne contient des pourcentages"
        return None
    if fld == "price":
        return None if f.numbers >= 0.5 else "la colonne ne contient pas de nombres"
    if fld in ("product_id", "store_id"):
        if f.kind == "number" and f.integral < 0.5:
            return "nombres décimaux : ce ne sont pas des codes"
        return None
    return None


# ---------------------------------------------------------------------------
# Mémoire (interface : le stockage est dans `memory.py`)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MemoryHint:
    key: str                    # concepts.memory_key de l'en-tête (ou clé legacy)
    field: str                  # champ (vocabulaire de l'assemblage)
    scope: str                  # workspace | organization | legacy
    signature: Optional[Dict[str, Any]] = None
    confirmed_at: Optional[str] = None
    legacy_key: bool = False    # clé de l'ancienne mémoire (colmatch.norm : sans caractères non latins)


def legacy_hints(memory: Optional[Dict[str, str]]) -> List[MemoryHint]:
    """Ancienne mémoire `mapping_memory.json` (nom normalisé → information), en lecture seule."""
    out = []
    for k, v in (memory or {}).items():
        if isinstance(k, str) and isinstance(v, str) and v in K.FIELDS:
            out.append(MemoryHint(k, v, "legacy", legacy_key=True))
    return out


def _legacy_norm(name: str) -> str:
    import re
    import unicodedata
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


# ---------------------------------------------------------------------------
# Candidats et score
# ---------------------------------------------------------------------------
@dataclass
class Candidate:
    column_id: str
    concept: str
    field: str
    name: float
    fit: Fit
    direct: bool
    confirm: bool                       # repli à confirmer (date de livraison, quantité commandée…)
    reasons: List[str] = field(default_factory=list)
    against: List[str] = field(default_factory=list)
    origin: str = "name"                # name | content | memory
    memory: Optional[MemoryHint] = None
    relation: float = 0.0

    @property
    def score(self) -> float:
        if not self.fit.compatible:
            return 0.0
        if self.origin == "content":
            base = min(self.fit.score * CONTENT_ONLY, CONTENT_ONLY)
        else:
            base = W_NAME * self.name + W_CONTENT * self.fit.score
        if not self.direct:
            base *= FALLBACK_FACTOR
        if self.memory is not None:
            base = max(base + MEMORY_BONUS[self.memory.scope], 0.95 if self.memory.scope != "legacy" else 0.9)
        return round(min(base + self.relation, 1.0), 4)


def level_of(score: float) -> str:
    return "fort" if score >= STRONG else "moyen" if score >= MEDIUM else "faible" if score >= WEAK else "faible"


@dataclass
class Proposal:
    """Suggestions pour un tableau : sérialisable, sans aucune valeur de cellule."""
    columns: List[Dict[str, Any]]
    fields: Dict[str, Dict[str, Any]]
    pending: Dict[str, str]
    questions: List[Dict[str, Any]]
    checks: Dict[str, Dict[str, Dict[str, Any]]]
    relations: List[Dict[str, Any]]
    collisions: List[List[str]]
    notes: List[str]
    memory: Dict[str, Any]
    languages: List[str]
    implicit: Dict[str, Any]
    engine: str = ENGINE_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return {"engine": self.engine, "columns": self.columns, "fields": self.fields, "pending": self.pending,
                "questions": self.questions, "checks": self.checks, "relations": self.relations,
                "collisions": self.collisions, "notes": self.notes, "memory": self.memory,
                "languages": self.languages, "implicit": self.implicit}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Proposal":
        if not isinstance(d, dict) or d.get("engine", "").split(".")[0] != ENGINE_VERSION.split(".")[0]:
            raise ValueError("Version du moteur de mapping non prise en charge.")
        return cls(**{k: d[k] for k in ("columns", "fields", "pending", "questions", "checks", "relations",
                                        "collisions", "notes", "memory", "languages", "implicit")},
                   engine=d["engine"])

    def mapping(self) -> Dict[str, Optional[str]]:
        """Champ → nom de colonne (vocabulaire de l'assemblage)."""
        return {f: (self.fields.get(f) or {}).get("column") for f in K.FIELDS}

    def confidence(self) -> Dict[str, float]:
        out = {}
        for f, s in self.fields.items():
            if s.get("column"):
                out[f] = 1.0 if s.get("origin") == "memory" else LEVEL_CONFIDENCE.get(s["level"], 0.5) \
                    if s.get("origin") != "content" else min(s.get("score", 0.4), CONTENT_ONLY)
        return out

    def column_id(self, name: Optional[str]) -> Optional[str]:
        for c in self.columns:
            if c["name"] == name:
                return c["id"]
        return None


class Engine:
    """Moteur pour un tableau : en-têtes + profil (+ échantillon aligné pour les relations, + mémoire)."""

    def __init__(self, profile_columns: List[Dict[str, Any]], sample: Optional[pd.DataFrame] = None,
                 memory: Sequence[MemoryHint] = ()):
        names = [str(c["name"]) for c in profile_columns]
        self.heads, self.collisions = K.read_headers(names)
        self.facts = [ColumnFacts.from_profile(c, h.column_id) for c, h in zip(profile_columns, self.heads)]
        self.by_id = {h.column_id: i for i, h in enumerate(self.heads)}
        self.sample = sample
        self.memory = list(memory)
        self.notes: List[str] = []
        self.memory_report: Dict[str, Any] = {"used": [], "ignored": []}
        colliding = {cid for group in self.collisions for cid in group}
        self._memory_of: Dict[str, List[MemoryHint]] = {}
        for h in self.heads:
            hits: List[MemoryHint] = []
            for m in self.memory:
                same = (m.key == _legacy_norm(h.original)) if m.legacy_key else (m.key == h.key)
                if same and (m.key or "") != "":
                    hits.append(m)
            if hits and h.column_id in colliding:
                self.memory_report["ignored"].append({"column": h.original, "reason": "en-tête en double"})
                hits = []
            self._memory_of[h.column_id] = hits
        for group in self.collisions:
            labels = ", ".join(f"« {self.heads[self.by_id[c]].original} »" for c in group)
            self.notes.append(f"Colonnes de même nom une fois normalisé ({labels}) : gardées séparées.")

    # -- candidats ---------------------------------------------------------------
    def candidates(self) -> List[Candidate]:
        out: List[Candidate] = []
        for h, f in zip(self.heads, self.facts):
            ev = K.name_evidence(h)
            if f.kind == "empty":
                continue
            for concept, (strength, why) in ev.items():
                fit = content_fit(concept, f, h)
                reasons = [why] + fit.favorable
                against = list(fit.against)
                for w in h.raw_words:
                    if w in AMBIGUOUS_WORDS and len(h.raw_words) <= 2:
                        against.append(AMBIGUOUS_WORDS[w])
                for written, near in h.fuzzy:
                    reasons.append(f"« {written} » lu comme « {near} »")
                for fld, direct, confirm in K.feeds(concept) or [("", True, False)]:
                    # champ "" : concept reconnu sans champ (chiffre d'affaires, retours…) : sert aux relations
                    # et à l'explication, jamais à l'affectation
                    out.append(Candidate(h.column_id, concept, fld, strength, fit, direct, confirm,
                                         reasons, against))
            if not ev and not h.classes:
                # contenu seul : seulement pour un nom muet (« A », « Col3 »). Un nom qui évoque autre chose
                # (« Returns », « Commandes ») n'est jamais pris pour des ventes sur la foi de son contenu.
                out += self._content_only(h, f)
        out += self._memory_candidates(out)
        self._relations(out)
        return out

    def _content_only(self, h: K.HeaderName, f: ColumnFacts) -> List[Candidate]:
        """Sans nom parlant (« A », « Col3 ») : le contenu seul, pour l'essentiel, au niveau faible."""
        out = []
        why = f"le nom « {h.original} » ne dit rien : proposé d'après le contenu seul"
        if f.kind == "date" and f.dates >= 0.98:
            out.append(Candidate(h.column_id, "sale_date", "date", 0.0, Fit(1.0), True, False,
                                 [why, "toutes les valeurs sont des dates"], [], origin="content"))
        if f.kind == "number" and f.integral >= 0.95 and f.negative == 0 and f.distinct_ratio < 0.5 \
                and f.currency == 0 and f.percent == 0:
            out.append(Candidate(h.column_id, "quantity_sold", "quantity", 0.0, Fit(1.0), True, False,
                                 [why, "petits nombres entiers positifs"], [], origin="content"))
        if f.kind == "text" and f.code_like >= 0.9 and f.distinct_ratio < 0.95:
            out.append(Candidate(h.column_id, "product_id", "product_id", 0.0, Fit(1.0), True, False,
                                 [why, "codes courts répétés"], [], origin="content"))
        return out

    def _memory_candidates(self, existing: List[Candidate]) -> List[Candidate]:
        """Une correspondance confirmée dans un import publié aide la suggestion, sans contourner le contenu."""
        out: List[Candidate] = []
        for h, f in zip(self.heads, self.facts):
            hits = self._memory_of.get(h.column_id) or []
            if not hits:
                continue
            rank = {"workspace": 0, "organization": 1, "legacy": 2}
            by_scope: Dict[str, List[MemoryHint]] = {}
            for m in hits:
                by_scope.setdefault(m.scope, []).append(m)
            chosen: Optional[MemoryHint] = None
            for scope in sorted(by_scope, key=rank.get):
                fields = {m.field for m in by_scope[scope]}
                if len(fields) == 1:
                    chosen = by_scope[scope][0]
                    break
                self.memory_report["ignored"].append(
                    {"column": h.original, "reason": "souvenirs contradictoires dans la même portée"})
            if chosen is None:
                continue
            hard = field_integrity(chosen.field, f, h)
            if hard:
                self.memory_report["ignored"].append(
                    {"column": h.original, "field": chosen.field,
                     "reason": f"mémoire écartée : {hard} (le contenu prime)"})
                continue
            if chosen.signature and chosen.signature != f.signature():
                changed = [k for k, v in chosen.signature.items() if f.signature().get(k) != v]
                self.memory_report["ignored"].append(
                    {"column": h.original, "field": chosen.field,
                     "reason": "mémoire écartée : le contenu a changé (" + ", ".join(changed) + ")"})
                continue
            concept = _field_concept(chosen.field, existing, h.column_id)
            fit = content_fit(concept, f, h) if concept else Fit(0.8)
            if not fit.compatible:
                self.memory_report["ignored"].append(
                    {"column": h.original, "field": chosen.field, "reason": f"mémoire écartée : {fit.hard}"})
                continue
            when = f" le {chosen.confirmed_at[:10]}" if chosen.confirmed_at else ""
            where = {"workspace": "dans cet espace", "organization": "dans votre organisation",
                     "legacy": "dans cet espace (ancienne mémoire)"}[chosen.scope]
            out.append(Candidate(h.column_id, concept or chosen.field, chosen.field, 1.0, fit, True, False,
                                 [f"vous avez confirmé « {h.original} » = {K.FIELD_LABELS[chosen.field].lower()} "
                                  f"{where}{when}"] + fit.favorable, list(fit.against), origin="memory",
                                 memory=chosen))
            self.memory_report["used"].append({"column": h.original, "field": chosen.field, "scope": chosen.scope})
        return out

    # -- relations -----------------------------------------------------------------
    def _relations(self, cands: List[Candidate]) -> None:
        self.relations: List[Dict[str, Any]] = []
        if self.sample is None or len(self.sample) < 10:
            return
        from src.ingestion import numbers as N

        def top(field_name: str, families: Tuple[str, ...]) -> List[str]:
            ids = []
            for c in sorted(cands, key=lambda x: -x.score):
                if c.fit.compatible and K.CONCEPTS.get(c.concept) is not None and \
                        K.CONCEPTS[c.concept].family in families and c.column_id not in ids:
                    ids.append(c.column_id)
            return ids[:3]
        qty = top("quantity", (K.QTY,))
        price = top("price", (K.PRICE,))
        money = top("revenue", (K.MONEY,))
        # « Sales » ambigu : aussi candidat montant
        if not (qty and price and money):
            return
        cache: Dict[str, np.ndarray] = {}

        def values(cid: str) -> np.ndarray:
            if cid not in cache:
                name = self.heads[self.by_id[cid]].original
                col = self.sample.iloc[:, self.by_id[cid]] if name not in self.sample.columns \
                    else self.sample[name]
                if isinstance(col, pd.DataFrame):
                    col = col.iloc[:, 0]
                conv = self.facts[self.by_id[cid]].convention
                cache[cid] = N.to_float_series(col, conv if conv in ("point", "comma") else None).to_numpy(float)
            return cache[cid]
        for q in qty:
            for p in price:
                for a in money:
                    if len({q, p, a}) < 3:
                        continue
                    qv, pv, av = values(q), values(p), values(a)
                    ok = np.isfinite(qv) & np.isfinite(pv) & np.isfinite(av) & (np.abs(av) > 0)
                    if ok.sum() < 10:
                        continue
                    prod = qv[ok] * pv[ok]
                    exact = np.abs(prod - av[ok]) <= np.maximum(0.01 * np.abs(av[ok]), 0.02)
                    ratio = np.where(prod != 0, av[ok] / np.where(prod == 0, 1, prod), np.nan)
                    r_ok = ratio[np.isfinite(ratio)]
                    steady = len(r_ok) >= 10 and float(np.nanstd(r_ok)) <= 0.01 and 0.5 <= float(np.nanmedian(r_ok)) <= 1.5
                    share = float(exact.mean())
                    if share >= 0.8 or steady:
                        names = [self.heads[self.by_id[x]].original for x in (q, p, a)]
                        how = (f"sur {share * 100:.0f} % des lignes" if share >= 0.8 else
                               f"à un facteur constant près ({float(np.nanmedian(r_ok)):.2f} : taxe ou remise ?)")
                        text = f"« {names[0]} » × « {names[1]} » ≈ « {names[2]} » {how}"
                        self.relations.append({"kind": "quantity_x_price", "columns": [q, p, a], "text": text,
                                               "rows": int(ok.sum()), "share": round(share, 3)})
                        for c in cands:
                            fam = K.CONCEPTS[c.concept].family if c.concept in K.CONCEPTS else None
                            if (c.column_id, fam) in ((q, K.QTY), (p, K.PRICE), (a, K.MONEY)):
                                c.relation = RELATION_BONUS
                                c.reasons.append(text)
                            elif c.column_id == a and fam == K.QTY:
                                c.relation = -0.2
                                c.against.append(f"« {names[2]} » = quantité × prix : c'est un montant")
                        return

    # -- affectation globale ----------------------------------------------------------------
    def propose(self) -> Proposal:
        cands = self.candidates()
        by_field: Dict[str, List[Candidate]] = {}
        for c in cands:
            if c.score > 0 and c.field:
                by_field.setdefault(c.field, []).append(c)
        for lst in by_field.values():
            lst.sort(key=lambda c: (-c.score, not c.direct, self.by_id[c.column_id]))
        order = sorted((c for c in cands if c.field and (c.score >= WEAK or (c.origin == "content" and c.score > 0))),
                       key=lambda c: (-c.score, not c.direct, K.FIELDS.index(c.field), self.by_id[c.column_id]))
        fields: Dict[str, Dict[str, Any]] = {}
        used: Dict[str, str] = {}
        recognized: Dict[str, str] = {}
        # concept reconnu de chaque colonne (meilleur concept, utilisé ou non) : écarte les colonnes occupées
        best_concept: Dict[str, Tuple[float, str]] = {}
        for c in cands:
            if c.fit.compatible and c.direct:
                key = c.column_id
                if c.score > best_concept.get(key, (0.0, ""))[0]:
                    best_concept[key] = (c.score, c.concept)
        for h, f in zip(self.heads, self.facts):
            for concept, (strength, _w) in K.name_evidence(h).items():
                if not K.CONCEPTS[concept].usable and not K.feeds(concept):
                    fit = content_fit(concept, f, h)
                    s = W_NAME * strength + W_CONTENT * fit.score if fit.compatible else 0.0
                    if s > best_concept.get(h.column_id, (0.0, ""))[0]:
                        best_concept[h.column_id] = (s, concept)
        for c in order:
            if c.field in fields or c.column_id in used:
                continue
            # une colonne mieux reconnue comme autre chose (chiffre d'affaires, retours…) n'est pas prise
            bs, bc = best_concept.get(c.column_id, (0.0, c.concept))
            if bc != c.concept and not K.feeds(bc) and bs >= c.score + 0.05 and c.origin != "memory":
                continue
            if bc != c.concept and K.feeds(bc) and bs > c.score + 0.05 and c.origin != "memory" and \
                    K.feeds(bc)[0][0] != c.field and c.field in CRITICAL_FIELDS + ("price", "stock"):
                if any(x.field == K.feeds(bc)[0][0] and x.column_id == c.column_id for x in order):
                    continue
            fields[c.field] = self._describe(c, by_field.get(c.field, []))
            used[c.column_id] = c.field
        # « Produit » (des noms) pris comme identifiant alors qu'une autre colonne contient des codes : le code
        # identifie l'article, le nom devient son libellé
        pid = fields.get("product_id")
        if pid and "product_label" not in fields and pid["origin"] != "memory":
            fx = self.facts[self.by_id[pid["column_id"]]]
            if fx.code_like < 0.5 and fx.letters >= 0.8:
                alt = next((c for c in by_field.get("product_id", []) if c.direct and c.column_id not in used
                            and c.score >= MEDIUM and self.facts[self.by_id[c.column_id]].code_like >= 0.8), None)
                lab = next((c for c in cands if c.field == "product_label" and c.column_id == pid["column_id"]
                            and c.fit.compatible), None)
                if alt is not None and lab is not None:
                    code_name = self.heads[self.by_id[alt.column_id]].original
                    del used[pid["column_id"]]
                    fields["product_label"] = self._describe(lab, [])
                    fields["product_id"] = self._describe(alt, [])
                    fields["product_id"]["reasons"].append(
                        f"« {code_name} » contient des codes et « {pid['column']} » des noms : le code identifie "
                        "l'article, le nom sert de libellé")
                    used[alt.column_id] = "product_id"
                    used[lab.column_id] = "product_label"
        # nom du produit comme identifiant faute de code
        if "product_id" not in fields and "product_label" in fields:
            lab = fields["product_label"]
            fields["product_id"] = {**lab, "level": "moyen" if lab["level"] == "fort" else lab["level"],
                                    "reasons": lab["reasons"] + ["aucun code article : le nom du produit sert "
                                                                  "d'identifiant"],
                                    "score": round(lab["score"] * 0.8, 4)}
        for cid, fld in used.items():
            recognized[cid] = fld
        pending: Dict[str, str] = {}
        questions: List[Dict[str, Any]] = []
        self._critical_ambiguities(fields, by_field, used, pending, questions)
        checks = {fld: {h.column_id: self.check_pair(fld, h.column_id, fields, by_field)
                        for h in self.heads} for fld in K.FIELDS}
        checks = {fld: {cid: v for cid, v in per.items() if v["status"] != "ok"} for fld, per in checks.items()}
        columns = []
        for h, f in zip(self.heads, self.facts):
            mine = sorted((c for c in cands if c.column_id == h.column_id and c.fit.compatible),
                          key=lambda c: -c.score)
            seen, tops = set(), []
            for c in mine:
                if c.concept in seen:
                    continue
                seen.add(c.concept)
                tops.append({"concept": c.concept, "label": K.CONCEPTS[c.concept].label
                             if c.concept in K.CONCEPTS else c.concept, "level": level_of(c.score)})
                if len(tops) == 3:
                    break
            rec = best_concept.get(h.column_id)
            columns.append({"id": h.column_id, "name": h.original, "position": h.position, "key": h.key,
                            "kind": f.kind, "languages": sorted(h.languages), "currency": h.currency,
                            "unit": h.unit, "used_for": used.get(h.column_id),
                            "recognized": rec[1] if rec and rec[0] >= WEAK else None,
                            "recognized_label": K.CONCEPTS[rec[1]].label if rec and rec[0] >= WEAK
                            and rec[1] in K.CONCEPTS else None,
                            "candidates": tops, "signature": f.signature()})
        implicit = {"store": None if "store_id" in fields else "single_store",
                    "product_level": None}
        pid = fields.get("product_id")
        if pid and pid.get("concept") in ("category", "subcategory"):
            implicit["product_level"] = "category"
            self.notes.append(f"Pas d'article : la prévision se fera par « {pid['column']} » (niveau agrégé).")
        if implicit["store"]:
            self.notes.append("Aucune colonne magasin : vos ventes seront traitées comme un seul magasin.")
        langs = sorted({lg for h in self.heads for lg in h.languages})
        return Proposal(columns=columns, fields=fields, pending=pending, questions=questions, checks=checks,
                        relations=getattr(self, "relations", []),
                        collisions=[list(g) for g in self.collisions], notes=list(self.notes),
                        memory=self.memory_report, languages=langs, implicit=implicit)

    def _describe(self, c: Candidate, rivals: List[Candidate]) -> Dict[str, Any]:
        h = self.heads[self.by_id[c.column_id]]
        alts = []
        if c.direct:            # un repli (nom du produit comme identifiant…) n'est pas rival d'un candidat direct
            rivals = [r for r in rivals if r.direct]
        for r in rivals:
            if r.column_id != c.column_id and r.column_id not in [a["column_id"] for a in alts] and r.score >= WEAK:
                alts.append({"column": self.heads[self.by_id[r.column_id]].original, "column_id": r.column_id,
                             "level": level_of(r.score), "concept": r.concept})
            if len(alts) == 3:
                break
        level = level_of(c.score)
        close = {r.column_id for r in rivals
                 if r.column_id != c.column_id and r.score >= c.score - MARGIN and r.score >= MEDIUM}
        if close and c.field in CRITICAL_FIELDS + ("price",) and c.origin != "memory":
            level = "ambigu"
        return {"column": h.original, "column_id": c.column_id, "concept": c.concept,
                "concept_label": K.CONCEPTS[c.concept].label if c.concept in K.CONCEPTS else c.concept,
                "level": level, "score": c.score, "origin": c.origin,
                "reasons": list(dict.fromkeys(c.reasons)), "against": list(dict.fromkeys(c.against)),
                "alternatives": alts}

    def _critical_ambiguities(self, fields, by_field, used, pending, questions) -> None:
        """Questions bloquantes : quantité ou montant, plusieurs dates, brut ou net, champ requis douteux."""
        for fld in CRITICAL_FIELDS:
            chosen = fields.get(fld)
            if chosen is None:
                # candidat écarté parce que douteux (montant en devise, « Sales » à deux décimales…)
                doubtful = [c for c in by_field.get(fld, []) if c.fit.compatible and c.column_id not in used]
                if not doubtful:
                    doubtful = [c for c in by_field.get(fld, []) if c.fit.compatible]
                if doubtful:
                    c = doubtful[0]
                    h = self.heads[self.by_id[c.column_id]]
                    pending[fld] = h.original
                    questions.append(self._role_question(fld, c, abstained=True))
                elif fld == "quantity":
                    # aucune quantité, mais un chiffre d'affaires ou un montant : Horizon ne déduit rien, il demande
                    money = self._money_columns(used)
                    if money:
                        h, against = money[0]
                        pending[fld] = h.original
                        questions.append(self._role_question(
                            fld, Candidate(h.column_id, "revenue", fld, 0.0, Fit(0.0), False, True,
                                           against=against), abstained=True))
                continue
            check = self.check_pair(fld, chosen["column_id"], fields, by_field)
            if check["status"] == "confirm":
                questions.append({"id": check["id"], "kind": "role", "field": fld, "column": chosen["column"],
                                  "column_id": chosen["column_id"], "blocking": True,
                                  "question": check["question"],
                                  "options": [{"value": "yes", "label": "Oui, c'est bien cela"}],
                                  "alternatives": chosen["alternatives"]})

    def _money_columns(self, used: Dict[str, str]) -> List[Tuple[K.HeaderName, List[str]]]:
        """Colonnes reconnues comme montant (chiffre d'affaires…), numériques, libres, sans refus d'intégrité."""
        out = []
        for h, f in zip(self.heads, self.facts):
            if h.column_id in used or field_integrity("quantity", f, h):
                continue
            ev = K.name_evidence(h)
            money = [c for c, (s, _) in ev.items() if s >= 0.6 and K.CONCEPTS[c].family == K.MONEY]
            if money:
                out.append((h, [f"son nom désigne un {K.CONCEPTS[money[0]].label.lower()}"]))
        return out

    def _role_question(self, fld: str, c: Candidate, abstained: bool) -> Dict[str, Any]:
        h = self.heads[self.by_id[c.column_id]]
        label = K.FIELD_LABELS[fld].lower()
        other = [x for x in c.against]
        why = f" ({other[0]})" if other else ""
        if fld == "quantity":
            text = (f"La colonne « {h.original} » semble contenir des montants{why}. Est-ce le chiffre d'affaires "
                    f"ou la quantité vendue (en unités) ? Horizon prévoit des quantités : sans quantité, choisissez "
                    f"la colonne qui compte les unités vendues.")
        else:
            text = f"La colonne « {h.original} » est-elle bien la {label}{why} ?"
        return {"id": f"role:{fld}", "kind": "role", "field": fld, "column": h.original, "column_id": c.column_id,
                "blocking": True, "abstained": abstained, "question": text,
                "options": [{"value": c.column_id, "label": f"« {h.original} » est la {label}"},
                            {"value": "", "label": f"Aucune colonne ne contient la {label}"}]}

    # -- contrôle d'un couple (champ, colonne) ------------------------------------------------
    def check_pair(self, fld: str, column_id: str, fields: Optional[Dict[str, Dict[str, Any]]] = None,
                   by_field: Optional[Dict[str, List[Candidate]]] = None) -> Dict[str, Any]:
        i = self.by_id.get(column_id)
        if i is None:
            return {"status": "refused", "reason": "colonne inconnue"}
        h, f = self.heads[i], self.facts[i]
        hard = field_integrity(fld, f, h)
        qid = f"role:{fld}:{column_id}"
        label = K.FIELD_LABELS[fld].lower()
        if hard:
            return {"status": "refused", "id": qid,
                    "reason": f"« {h.original} » ne peut pas être la {label} : {hard}."}
        if any(m.field == fld for m in self._memory_of.get(column_id, [])) and \
                any(x["column"] == h.original and x["field"] == fld for x in self.memory_report["used"]):
            return {"status": "ok"}
        ev = K.name_evidence(h)
        doubts: List[str] = []
        if fld in ("quantity", "stock"):
            fams = {K.CONCEPTS[c].family for c, (s, _) in ev.items() if s >= 0.6}
            own = {c for c, (s, _) in ev.items() if s >= 0.6 and any(x[0] == fld for x in K.feeds(c))}
            if fld == "quantity" and fams & {K.MONEY, K.PRICE} and not own:
                doubts.append(f"son nom désigne un montant ou un prix")
            if fld == "quantity" and K.STOCK_F in fams and not own:
                doubts.append("son nom désigne un stock, pas des ventes")
            if fld == "stock" and K.QTY in fams and not own:
                doubts.append("son nom désigne des ventes, pas un stock")
            if fld == "quantity" and {"quantity_returned", "quantity_delivered"} & set(ev) and not own:
                doubts.append("son nom désigne des retours ou des livraisons")
            if fld == "quantity" and ("quantity_sold" in ev and "revenue" in ev):
                rev = content_fit("revenue", f, h)
                if not (f.integral >= 0.95 and rev.score < 0.7):
                    doubts.append(AMBIGUOUS_WORDS.get(h.phrase, "son nom désigne aussi bien des unités qu'un montant"))
                elif f.integral >= 0.95:
                    doubts.append(AMBIGUOUS_WORDS.get(h.phrase, "son nom désigne aussi bien des unités qu'un montant"))
            fit = content_fit("quantity_sold", f, h)
            if fit.soft:
                doubts.append(fit.soft)
            if fld == "quantity" and any(r["kind"] == "quantity_x_price" and r["columns"][2] == column_id
                                         for r in getattr(self, "relations", [])):
                doubts.append("ses valeurs valent quantité × prix : c'est un montant")
        named = {c: s for c, (s, _) in ev.items() if s >= 0.6}
        if named and not any(t == fld for c in named for t, _d, _c in K.feeds(c)) and \
                not any(d.startswith("son nom") for d in doubts):
            top = max(sorted(named), key=named.get)
            doubts.append(f"son nom évoque plutôt « {K.CONCEPTS[top].label.lower()} »")
        if fld == "date":
            own = [c for c in named if K.CONCEPTS[c].family == K.DATE_F]
            sale = [h2.original for h2 in self.heads if h2.column_id != column_id
                    and K.name_evidence(h2).get("sale_date", (0.0, ""))[0] >= 0.6]
            if sale and "sale_date" not in own:
                doubts.append(f"le fichier contient aussi une date de vente (« {sale[0]} »)")
        for concept, (s, _) in ev.items():
            for target, direct, confirm in K.feeds(concept):
                if target == fld and confirm and s >= 0.6 and not any(
                        t == fld and d for c2, (s2, _) in ev.items() for t, d, _c in K.feeds(c2) if s2 >= s):
                    doubts.append(f"c'est une {K.CONCEPTS[concept].label.lower()}")
        if fld == "date":
            dated = {c for h2 in self.heads for c in K.name_evidence(h2)
                     if K.CONCEPTS[c].family == K.DATE_F and c not in ("period_start", "period_end")}
            if "sale_date" not in dated and len(dated) >= 2:
                doubts.append("le fichier contient plusieurs dates (" + ", ".join(
                    sorted(K.CONCEPTS[c].label.lower() for c in dated)) + ") et aucune n'est la date de vente")
        if fields is not None and fld in CRITICAL_FIELDS:
            chosen = fields.get(fld)
            if chosen and chosen["column_id"] == column_id and chosen["level"] == "ambigu":
                alts = ", ".join(f"« {a['column']} »" for a in chosen["alternatives"][:2])
                doubts.append(f"d'autres colonnes conviennent presque autant ({alts})")
            if fld == "quantity":
                gross = [c for c in (by_field or {}).get("quantity", []) if c.concept == "quantity_gross" and c.score >= MEDIUM]
                net = [c for c in (by_field or {}).get("quantity", []) if c.concept == "quantity_net" and c.score >= MEDIUM]
                if gross and net:
                    doubts.append("le fichier contient une quantité brute et une quantité nette")
        if not doubts:
            return {"status": "ok"}
        doubts = list(dict.fromkeys(doubts))
        return {"status": "confirm", "id": qid, "reason": "; ".join(doubts),
                "question": f"Confirmez-vous que « {h.original} » est la {label} ? ({'; '.join(doubts)})"}


def _field_concept(fld: str, existing: List[Candidate], column_id: str) -> Optional[str]:
    for c in existing:
        if c.column_id == column_id and c.field == fld:
            return c.concept
    return {"date": "sale_date", "start": "period_start", "end": "period_end", "quantity": "quantity_sold",
            "stock": "stock_available", "price": "unit_price", "promo": "promotion", "store_id": "store_id",
            "product_id": "product_id", "product_label": "product_name", "store_label": "store_name"}.get(fld)


# ---------------------------------------------------------------------------
# Entrées pratiques
# ---------------------------------------------------------------------------
def propose_frame(df: pd.DataFrame, memory: Sequence[MemoryHint] = ()) -> Tuple[Proposal, Engine]:
    """Suggestions pour un tableau en mémoire (feuille, table assemblée, tests) : profil puis moteur."""
    from src.ingestion import profiler
    prof = profiler.profile_frame(df)
    engine = Engine(prof["columns"], sample=df.head(2000), memory=memory)
    return engine.propose(), engine


def propose_profile(profile_columns: List[Dict[str, Any]], sample: Optional[pd.DataFrame] = None,
                    memory: Sequence[MemoryHint] = ()) -> Tuple[Proposal, Engine]:
    engine = Engine(profile_columns, sample=sample, memory=memory)
    return engine.propose(), engine


# ---------------------------------------------------------------------------
# Validation serveur et MappingSpec
# ---------------------------------------------------------------------------
IMPORT_FIELDS = {"date": "date", "product_id": "product_id", "quantity": "quantity", "store_id": "store_id",
                 "price": "price", "on_promo": "promo", "stock": "stock"}


@dataclass
class Validation:
    refused: List[Dict[str, Any]]
    pending: List[Dict[str, Any]]
    confirmed: Dict[str, str]

    @property
    def ok(self) -> bool:
        return not self.refused and not self.pending


def validate(engine: Engine, mapping: Dict[str, Optional[str]], answers: Dict[str, str],
             import_fields: bool = True) -> Validation:
    """Contrôle serveur d'une correspondance choisie par l'utilisateur. `mapping` : champ → nom de colonne
    (champs d'import si `import_fields`). Aucune confiance accordée aux scores ou profils du navigateur :
    tout est recalculé ici à partir du profil serveur."""
    names = {h.original: h.column_id for h in engine.heads}
    refused: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    confirmed: Dict[str, str] = {}
    seen: Dict[str, str] = {}
    proposal_fields = None
    for fld_in, col in (mapping or {}).items():
        if col in (None, ""):
            continue
        fld = IMPORT_FIELDS.get(fld_in) if import_fields else fld_in
        if fld is None or fld not in K.FIELDS:
            refused.append({"field": fld_in, "reason": f"champ inconnu « {fld_in} »"})
            continue
        if not isinstance(col, str) or col not in names:
            refused.append({"field": fld_in, "reason": f"la colonne « {col} » n'existe pas dans ce fichier"})
            continue
        cid = names[col]
        if cid in seen and {seen[cid], fld} != {"product_id", "product_label"}:
            refused.append({"field": fld_in, "column": col,
                            "reason": f"« {col} » est déjà utilisée pour « {seen[cid]} » : une colonne ne peut pas "
                                      "servir deux informations différentes"})
            continue
        seen[cid] = fld
        if proposal_fields is None:
            proposal = engine.propose()
            proposal_fields = proposal.fields
            by_field: Dict[str, List[Candidate]] = {}
            for c in engine.candidates():
                if c.score > 0 and c.field:
                    by_field.setdefault(c.field, []).append(c)
            for lst in by_field.values():
                lst.sort(key=lambda c: -c.score)
        check = engine.check_pair(fld, cid, proposal_fields, by_field)
        if check["status"] == "refused":
            refused.append({"field": fld_in, "column": col, "reason": check["reason"]})
        elif check["status"] == "confirm":
            if (answers or {}).get(check["id"]) == "yes":
                confirmed[check["id"]] = "yes"
            else:
                pending.append({"id": check["id"], "kind": "role", "field": fld_in, "column": col,
                                "column_id": cid, "question": check["question"], "blocking": True,
                                "options": [{"value": "yes", "label": "Oui, c'est bien cela"}]})
    for req in ("date", "product_id", "quantity"):
        if not (mapping or {}).get(req):
            refused.append({"field": req, "reason": f"information obligatoire manquante : "
                                                    f"{K.FIELD_LABELS[req].lower()}"})
    return Validation(refused, pending, confirmed)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class MappingSpec:
    """Correspondance validée : figée, reproductible, liée au profil de lecture et au contrat."""
    columns: Tuple[Tuple[str, str, str], ...]          # (id, nom original, nature)
    assignments: Tuple[Tuple[str, str, str, str, str], ...]   # (champ, id, nom, origine, niveau)
    ignored: Tuple[str, ...]
    number_conventions: Tuple[Tuple[str, str], ...]
    date_orders: Tuple[Tuple[str, str], ...]
    confirmations: Tuple[Tuple[str, str], ...]
    implicit: Tuple[Tuple[str, str], ...]
    source: Tuple[Tuple[str, str], ...]                # empreinte du fichier, versions du profil et du lecteur
    audit: Tuple[Tuple[str, str], ...] = ()
    spec_version: str = SPEC_VERSION
    engine_version: str = ENGINE_VERSION
    contract: str = CONTRACT_REF

    def functional(self) -> Dict[str, Any]:
        """Partie qui définit la correspondance : sans date, auteur, empreinte de fichier ni origine."""
        return {"spec_version": self.spec_version, "contract": self.contract,
                "columns": [list(c) for c in self.columns],
                "assignments": sorted([a[0], a[1], a[2]] for a in self.assignments),
                "ignored": sorted(self.ignored),
                "number_conventions": sorted(list(x) for x in self.number_conventions),
                "date_orders": sorted(list(x) for x in self.date_orders),
                "implicit": sorted(list(x) for x in self.implicit)}

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical(self.functional()).encode("utf-8")).hexdigest()

    @property
    def schema_fingerprint(self) -> str:
        return hashlib.sha256(_canonical([list(c) for c in self.columns]).encode("utf-8")).hexdigest()

    def to_dict(self) -> Dict[str, Any]:
        d = self.functional()
        d.update({"engine_version": self.engine_version, "fingerprint": self.fingerprint,
                  "schema_fingerprint": self.schema_fingerprint,
                  "assignments": [{"field": a[0], "column_id": a[1], "column": a[2], "origin": a[3], "level": a[4]}
                                  for a in self.assignments],
                  "confirmations": dict(self.confirmations), "source": dict(self.source), "audit": dict(self.audit)})
        _canonical(d)            # JSON strict : refuse toute valeur non finie
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MappingSpec":
        if d.get("spec_version") != SPEC_VERSION:
            raise ValueError("Version de MappingSpec non prise en charge.")
        spec = cls(columns=tuple(tuple(c) for c in d["columns"]),
                   assignments=tuple((a["field"], a["column_id"], a["column"], a["origin"], a["level"])
                                     for a in d["assignments"]),
                   ignored=tuple(d["ignored"]), number_conventions=tuple(tuple(x) for x in d["number_conventions"]),
                   date_orders=tuple(tuple(x) for x in d["date_orders"]),
                   confirmations=tuple(sorted(d.get("confirmations", {}).items())),
                   implicit=tuple(tuple(x) for x in d["implicit"]), source=tuple(sorted(d["source"].items())),
                   audit=tuple(sorted(d.get("audit", {}).items())), engine_version=d["engine_version"],
                   contract=d["contract"])
        if spec.fingerprint != d.get("fingerprint"):
            raise ValueError("Empreinte de MappingSpec incohérente : spécification modifiée.")
        return spec


def build_spec(engine: Engine, proposal: Proposal, mapping: Dict[str, Optional[str]],
               validation: Validation, *, numbers: Dict[str, str], orders: Dict[str, str],
               source: Dict[str, str], audit: Dict[str, str], import_fields: bool = True) -> MappingSpec:
    names = {h.original: h.column_id for h in engine.heads}
    assignments = []
    for fld_in, col in sorted((mapping or {}).items()):
        if not col or col not in names:
            continue
        fld = IMPORT_FIELDS.get(fld_in, fld_in) if import_fields else fld_in
        suggested = proposal.fields.get(fld) or {}
        origin = suggested.get("origin", "name") if suggested.get("column") == col else "manual"
        origin = {"name": "suggested", "content": "suggested", "memory": "memory"}.get(origin, origin)
        level = suggested.get("level", "") if suggested.get("column") == col else "manuel"
        assignments.append((fld_in, names[col], col, origin, level))
    used_ids = {a[1] for a in assignments}
    columns = tuple((h.column_id, h.original, f.kind) for h, f in zip(engine.heads, engine.facts))
    implicit = []
    if not (mapping or {}).get("store_id"):
        implicit.append(("store", "single_store"))
    pid = (mapping or {}).get("product_id")
    if pid and pid in names:
        ev = K.name_evidence(engine.heads[engine.by_id[names[pid]]])
        if ev and max(ev, key=lambda c: ev[c][0]) in ("category", "subcategory"):
            implicit.append(("product_level", "category"))
    return MappingSpec(columns=columns, assignments=tuple(assignments),
                       ignored=tuple(h.column_id for h in engine.heads if h.column_id not in used_ids),
                       number_conventions=tuple(sorted((names.get(k, k), v) for k, v in numbers.items())),
                       date_orders=tuple(sorted((names.get(k, k), v) for k, v in orders.items())),
                       confirmations=tuple(sorted(validation.confirmed.items())),
                       implicit=tuple(sorted(implicit)), source=tuple(sorted(source.items())),
                       audit=tuple(sorted(audit.items())))


def learnable(spec: MappingSpec, engine: Engine) -> List[Tuple[str, str, Dict[str, Any], str]]:
    """(clé d'en-tête, champ, signature, nom original) à retenir après une publication réussie."""
    out = []
    keys = {h.column_id: h for h in engine.heads}
    facts = {f.column_id: f for f in engine.facts}
    colliding = {cid for g in engine.collisions for cid in g}
    for fld_in, cid, col, _origin, _level in spec.assignments:
        h = keys.get(cid)
        if h is None or not h.key or cid in colliding:
            continue
        fld = IMPORT_FIELDS.get(fld_in, fld_in)
        out.append((h.key, fld, facts[cid].signature(), h.original))
    return out


def finite_or_none(x: Any) -> Any:
    return x if not (isinstance(x, float) and not math.isfinite(x)) else None


def iter_questions(proposal: Proposal) -> Iterable[Dict[str, Any]]:
    yield from proposal.questions
