"""Profilage d'un tableau lu, lot par lot, en une passe (M03-L02).

Le profileur reçoit les lots du lecteur (texte brut, rien de converti) et cumule par colonne : valeurs
vides, marqueurs d'absence possibles (« NA », « NULL », « N/A », « None »… comptés, jamais interprétés :
leur sens relève d'une règle explicite au mapping), zéros initiaux, longueur maximale, profil numérique
(`numbers.ColumnNumbers`) et profil de dates (`dates.ColumnDates`). Les accumulateurs travaillent sur les
valeurs distinctes de chaque lot et ne dépendent ni de l'ordre ni de la taille des lots.

Aucune valeur de cellule n'est conservée dans le profil : seulement des comptes, des formes (« 9.999 ») et
les bornes de dates.

Indices de contenu pour le mapping (M03-L03, `traits`) : nombre de valeurs distinctes (exact jusqu'à
`MAX_DISTINCT`, borné au-delà), entiers, nombres à deux décimales, négatifs, zéros, nombre de chiffres de la
plus grande partie entière, textes avec lettres, avec espaces, codes courts, codes-barres (8, 12, 13 ou 14
chiffres), oui/non. Ce sont des comptes : le mapping en tire des indices, jamais une décision seule. Pour
une colonne de dates JJ/MM, la succession des lignes est suivie lot après lot (`dates.Sequence`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import re
from decimal import Decimal

import numpy as np
import pandas as pd

from src.ingestion.exact import factorize as exact_factorize
from src.ingestion import dates as dates_mod
from src.ingestion import numbers as numbers_mod
from src.ingestion.diagnostics import INFO, WARNING, Diagnostic

NULL_TOKENS = ("na", "n/a", "null", "none", "nan", "#n/a", "nil", "-")
KIND_SHARE = 0.9
MAX_DISTINCT = 200_000
FLAG_WORDS = frozenset({"oui", "non", "yes", "no", "true", "false", "vrai", "faux", "o", "n", "y", "x", "si",
                        "sim", "nao", "não", "ja", "nein", "wahr", "falsch", "verdadero", "falso"})
_TWO_DECIMALS = re.compile(r"\d[.,]\d{2}(?!\d)")
_THREE_DECIMALS = re.compile(r"\d[.,]\d{3}(?!\d)")
_LETTERS = re.compile(r"[^\W\d_]{2,}")
_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-/]{0,24}")
_EAN_LENGTHS = (8, 12, 13, 14)


@dataclass
class Traits:
    """Comptes d'indices de contenu (pondérés par le nombre d'occurrences)."""
    integral: int = 0          # nombres entiers (« 12 », « 12,00 »)
    two_decimals: int = 0      # nombres écrits avec exactement deux décimales (« 12,50 »)
    negative: int = 0
    zeros: int = 0
    max_digits: int = 0        # chiffres de la plus grande partie entière (ordre de grandeur, pas la valeur)
    letters: int = 0           # textes avec au moins deux lettres
    with_space: int = 0        # textes avec lettres et espace (« Thé vert »)
    code_like: int = 0         # codes courts avec au moins un chiffre (« A-042 », « 00123 »)
    ean_like: int = 0          # 8, 12, 13 ou 14 chiffres
    flags: int = 0             # oui/non, vrai/faux, 0/1…
    percent: int = 0           # pourcentages lisibles (« 10% », « 12,5 % ») ; la nature de colonne n'en dépend pas
    distinct: int = 0
    distinct_capped: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in ("integral", "two_decimals", "negative", "zeros", "max_digits",
                                              "letters", "with_space", "code_like", "ean_like", "flags",
                                              "percent", "distinct", "distinct_capped")}


@dataclass
class ColumnProfile:
    index: int
    name: str
    original_name: str
    filled: int = 0
    empty: int = 0
    null_tokens: Dict[str, int] = field(default_factory=dict)
    leading_zeros: int = 0
    max_length: int = 0
    numbers: numbers_mod.ColumnNumbers = field(default_factory=numbers_mod.ColumnNumbers)
    dates: dates_mod.ColumnDates = field(default_factory=dates_mod.ColumnDates)
    traits: Traits = field(default_factory=Traits)
    _seen: set = field(default_factory=set, repr=False)

    def observe_traits(self, value: Any, reading: "numbers_mod.Reading", n: int) -> None:
        t = self.traits
        if len(self._seen) < MAX_DISTINCT:
            self._seen.add(value)
            t.distinct = len(self._seen)
        else:
            t.distinct_capped = True
        if reading.kind == numbers_mod.TEXT and isinstance(value, str) and value.rstrip().endswith("%"):
            if numbers_mod.read(value, strip_percent=True).kind == numbers_mod.NUMBER:
                t.percent += n
        if reading.kind == numbers_mod.NUMBER and reading.values:
            v = reading.values[0][1]
            if not reading.ambiguous and v == v.to_integral_value():
                t.integral += n
            if v < 0:
                t.negative += n
            if v == 0:
                t.zeros += n
            whole = abs(v).to_integral_value()
            digits = len(str(whole)) if whole < Decimal(10) ** 30 else 31
            t.max_digits = max(t.max_digits, digits)
            if isinstance(value, str):
                if _TWO_DECIMALS.search(value) and not _THREE_DECIMALS.search(value):
                    t.two_decimals += n
            elif isinstance(value, float) and value != round(value) and round(value, 2) == value:
                t.two_decimals += n
        if isinstance(value, str):
            text = value.strip()
            if text.lower() in FLAG_WORDS or text in ("0", "1"):
                t.flags += n
            if _LETTERS.search(text):
                t.letters += n
                if " " in text:
                    t.with_space += n
            if _CODE.fullmatch(text) and any(ch.isdigit() for ch in text):
                t.code_like += n
            if text.isdigit() and len(text) in _EAN_LENGTHS:
                t.ean_like += n
        elif isinstance(value, (bool, np.bool_)) or (isinstance(value, (int, np.integer)) and value in (0, 1)):
            t.flags += n

    @property
    def kind(self) -> str:
        meaningful = self.filled - sum(self.null_tokens.values())
        if meaningful <= 0:
            return "empty"
        if self.dates.readable >= KIND_SHARE * meaningful:
            return "date"
        if self.numbers.numbers >= KIND_SHARE * meaningful:
            return "number"
        return "text"

    def to_dict(self) -> Dict[str, Any]:
        kind = self.kind
        out: Dict[str, Any] = {"index": self.index, "name": self.name, "original_name": self.original_name,
                               "kind": kind, "filled": self.filled, "empty": self.empty,
                               "null_tokens": dict(sorted(self.null_tokens.items())),
                               "leading_zeros": self.leading_zeros, "max_length": self.max_length}
        if kind == "number" or self.numbers.non_finite:
            out["number"] = self.numbers.to_dict()
        if kind == "date":
            out["date"] = self.dates.to_dict()
        out["traits"] = self.traits.to_dict()
        return out


class TableProfiler:
    def __init__(self, names: List[str], original: Optional[List[str]] = None):
        original = original or names
        self.columns = [ColumnProfile(i, n, o) for i, (n, o) in enumerate(zip(names, original))]
        self.rows = 0

    def update(self, batch: pd.DataFrame) -> None:
        self.rows += len(batch)
        for col, prof in zip(batch.columns, self.columns):
            s = batch[col] if not isinstance(batch[col], pd.DataFrame) else batch[col].iloc[:, 0]
            codes, uniques = exact_factorize(s, use_na_sentinel=True)
            prof.empty += int((codes < 0).sum())
            prof.filled += int((codes >= 0).sum())
            if not len(uniques):
                continue
            counts = np.bincount(codes[codes >= 0], minlength=len(uniques))
            for value, n in zip(uniques, counts):
                n = int(n)
                if isinstance(value, str):
                    text = value.strip()
                    low = text.lower()
                    if low in NULL_TOKENS:
                        prof.null_tokens[text] = prof.null_tokens.get(text, 0) + n
                    if len(text) > 1 and text[0] == "0" and text.isdigit():
                        prof.leading_zeros += n
                    prof.max_length = max(prof.max_length, len(value))
                reading = numbers_mod.read(value)
                prof.numbers.add(reading, n)
                if reading.ambiguous:
                    prof.numbers.add_shape(value, n)
                prof.dates.add(value, n)
                prof.observe_traits(value, reading, n)
            if prof.dates.signatures and s.dtype == object and any(
                    prof.dates.order_evidence(k) is None for k in prof.dates.signatures):
                prof.dates.observe_sequence(s)          # ordre des lignes : JJ/MM ou MM/JJ (ING-21)
            prof.numbers.absent = prof.empty

    def finish(self) -> Dict[str, Any]:
        columns = [c.to_dict() for c in self.columns]
        ambiguities: List[Dict[str, Any]] = []
        diags: List[Diagnostic] = []
        for c in self.columns:
            kind = c.kind
            if kind == "number" and c.numbers.needs_confirmation:
                shapes = ", ".join(f"« {s} »" for s in c.numbers.ambiguous_shapes) or "« 9.999 »"
                ambiguities.append({
                    "id": f"number:{c.name}", "kind": "number", "column": c.name,
                    "question": f"Dans la colonne « {c.name} », des valeurs comme {shapes} peuvent se lire de deux "
                                "façons. Quel est le séparateur décimal ?",
                    "count": c.numbers.ambiguous, "options": numbers_mod.describe_options(c.numbers)})
            if kind == "number" and c.numbers.convention == numbers_mod.MIXED:
                diags.append(Diagnostic("number.mixed_conventions", WARNING,
                                        f"La colonne « {c.name} » mélange le point et la virgule décimale.",
                                        column=c.name, count=c.numbers.point_only + c.numbers.comma_only))
            if c.numbers.non_finite:
                diags.append(Diagnostic("number.non_finite", WARNING,
                                        f"{c.numbers.non_finite} valeur(s) non finie(s) (inf, NaN…) dans « {c.name} » : "
                                        "elles ne seront jamais lues comme des nombres.",
                                        column=c.name, count=c.numbers.non_finite))
            if c.numbers.precision_loss and kind == "number":
                diags.append(Diagnostic("number.precision", WARNING,
                                        f"« {c.name} » contient des entiers au-delà de 2^53 : ils ne sont exacts "
                                        "qu'en texte (identifiants).", column=c.name, count=c.numbers.precision_loss))
            if kind == "date" and c.dates.needs_confirmation:
                hint = next((c.dates.order_hint(k) for k in c.dates.signatures if c.dates.order_hint(k)), None)
                ambiguities.append({
                    "id": f"date:{c.name}", "kind": "date", "column": c.name,
                    "question": f"Dans la colonne « {c.name} », aucun jour ne dépasse 12 : les dates peuvent se lire "
                                "jour/mois ou mois/jour. Dans quel ordre sont-elles écrites ?"
                                + (f" Les lignes se suivent dans l'ordre chronologique en lecture "
                                   f"{dates_mod.ORDER_LABELS[hint]} : c'est un indice, pas une preuve." if hint else ""),
                    "count": sum(s.values for k, s in c.dates.signatures.items() if c.dates.order(k) is None),
                    "options": dates_mod.describe_options(hint)})
                if hint:
                    diags.append(Diagnostic("date.order_hint_from_sequence", INFO,
                                            f"Dans « {c.name} », l'ordre des lignes suggère la lecture "
                                            f"{dates_mod.ORDER_LABELS[hint]} ; la question reste posée.",
                                            column=c.name, details={"hint": hint, **c.dates.sequence.to_dict()}))
            if kind == "date" and c.dates.offsets:
                diags.append(Diagnostic("date.offsets", INFO,
                                        f"{c.dates.offsets} date(s) de « {c.name} » portent un décalage horaire : "
                                        "le jour écrit est retenu, sans conversion de fuseau.",
                                        column=c.name, count=c.dates.offsets))
            if c.leading_zeros and kind in ("number", "text"):
                diags.append(Diagnostic("text.leading_zeros", INFO,
                                        f"« {c.name} » contient des valeurs à zéros initiaux (« 00123 ») : "
                                        "elles sont gardées telles quelles.", column=c.name, count=c.leading_zeros))
            if c.null_tokens:
                diags.append(Diagnostic("text.null_tokens", INFO,
                                        f"« {c.name} » contient des marqueurs comme "
                                        f"{', '.join('« ' + t + ' »' for t in sorted(c.null_tokens))} : ils sont "
                                        "gardés comme du texte, jamais interprétés sans règle explicite.",
                                        column=c.name, count=sum(c.null_tokens.values())))
        return {"columns": columns, "ambiguities": ambiguities, "diagnostics": diags, "rows": self.rows}


def profile_frame(df: pd.DataFrame) -> Dict[str, Any]:
    """Profil d'un tableau déjà en mémoire (feuille Excel, table assemblée)."""
    names = [str(c) for c in df.columns]
    prof = TableProfiler(names)
    prof.update(df)
    return prof.finish()
