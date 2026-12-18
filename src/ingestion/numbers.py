"""Étape « nombres » : conventions décimales profilées par colonne, valeurs exactes (M03-L02, ING-09/24/30).

Deux conventions seulement : `point` (décimale « . », milliers « , » espace ou apostrophe) et `comma`
(décimale « , », milliers « . » espace ou apostrophe). Chaque valeur est d'abord lue sous les deux :

- « 2.5 », « 1,234.56 », « 1 234.56 », « 1'234.56 » → seulement `point` ;
- « 2,5 », « 1.234,56 », « 1 234,56 », « 1.234.567 » → seulement `comma` ;
- « 1234 », « 1 200 » → même valeur sous les deux : aucune information ;
- « 1.234 », « 1,234 » → deux valeurs différentes : **ambiguë**.

La convention de la colonne se décide sur TOUTES ses valeurs (jamais sur un échantillon, jamais par lot) :
une seule convention prouvée → retenue ; les deux prouvées → `mixed` (constat, chaque valeur lue selon sa
propre forme, les ambiguës restent inconnues) ; aucune preuve mais des valeurs ambiguës → **question** :
la valeur brute est conservée dans le tableau lu, la valeur numérique reste inconnue tant que l'utilisateur
n'a pas confirmé la convention. Aucune probabilité n'est inventée.

Valeurs exactes : `Decimal` (aucune perte au-delà de 2⁵³ avant la conversion finale) ; la conversion en
float64 du pipeline est signalée quand elle perd un entier. Non finis (« inf », « Infinity », « NaN »…) :
jamais un nombre ; comptés à part (absent ≠ non numérique ≠ non fini ≠ zéro).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.exact import factorize as exact_factorize

POINT, COMMA, INTEGER, MIXED = "point", "comma", "integer", "mixed"
CONVENTIONS = (POINT, COMMA)
CONVENTION_LABELS = {POINT: "point décimal (1,234.56)", COMMA: "virgule décimale (1 234,56)"}
SPACES = " \u00a0\u202f\u2009"
APOSTROPHES = "'’"
GROUPS = {POINT: "," + SPACES + APOSTROPHES, COMMA: "." + SPACES + APOSTROPHES}
DECIMAL = {POINT: ".", COMMA: ","}
NON_FINITE = frozenset({"inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan", "+nan", "-nan",
                        "∞", "-∞", "+∞"})
_CURRENCY = r"(?:€|\$|£|¥|CHF|EUR|USD|GBP|XAF|XOF|FCFA|CFA)"
_CURRENCY_RE = re.compile(rf"^{_CURRENCY}\s*|\s*{_CURRENCY}$", re.IGNORECASE)
_BODY_RE = re.compile(r"^[0-9.,'’ \u00a0\u202f\u2009]*[0-9][0-9.,'’ \u00a0\u202f\u2009]*$")
_EXP_RE = re.compile(r"^(?P<m>[0-9.,]+)[eE](?P<e>[+-]?[0-9]{1,4})$")
_TWO_POW_53 = 2 ** 53

ABSENT, NUMBER, NONFINITE, TEXT = "absent", "number", "non_finite", "text"


@dataclass(frozen=True)
class Reading:
    """Lecture d'une valeur : nature, valeurs possibles par convention, marques (devise, parenthèses)."""
    kind: str
    values: Tuple[Tuple[str, Decimal], ...] = ()   # ((convention, valeur), …) pour les conventions compatibles
    currency: bool = False
    percent: bool = False

    @property
    def compatible(self) -> FrozenSet[str]:
        return frozenset(c for c, _ in self.values)

    @property
    def ambiguous(self) -> bool:
        return len({v for _, v in self.values}) > 1

    def value(self, convention: Optional[str]) -> Optional[Decimal]:
        found = dict(self.values)
        if convention in found:
            return found[convention]
        if not self.ambiguous and found:
            return next(iter(found.values()))
        return None


def _mantissa(text: str, convention: str) -> Optional[Decimal]:
    decimal, groups = DECIMAL[convention], GROUPS[convention]
    if text.count(decimal) > 1:
        return None
    whole, _, frac = text.partition(decimal)
    if decimal in text and (not frac.isdigit()):
        return None
    used = {ch for ch in whole if not ch.isdigit()}
    if used:
        if len(used) > 1 or not used <= set(groups):
            return None
        sep = used.pop()
        if not re.fullmatch(rf"[1-9][0-9]{{0,2}}(?:{re.escape(sep)}[0-9]{{3}})+", whole):
            return None
        whole = whole.replace(sep, "")
    elif whole and not whole.isdigit():
        return None
    if not whole and not frac:
        return None
    try:
        return Decimal(f"{whole or '0'}.{frac}" if frac else whole)
    except InvalidOperation:
        return None


_FAST = re.compile(r"(-?)([0-9]+|[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+)(?:([.,])([0-9]+))?")


def _fast(text: str) -> Optional[Reading]:
    """Formes courantes (entier, décimal simple, milliers à l'espace) lues sans le cas général : même résultat
    que `read`, vérifié par `test_m03_reader.py::test_number_fast_path_matches_general_reading`."""
    m = _FAST.fullmatch(text)
    if not m:
        return None
    sign, whole, sep, frac = m.groups()
    grouped = not whole.isdigit()
    digits = whole if not grouped else re.sub(r"[ \u00a0\u202f]", "", whole)
    if sep is None:
        v = Decimal(sign + digits)
        return Reading(NUMBER, ((POINT, v), (COMMA, v)))
    decimal_value = Decimal(f"{sign}{digits}.{frac}")
    own = POINT if sep == "." else COMMA
    other = COMMA if own == POINT else POINT
    if not grouped and len(frac) == 3 and len(whole) <= 3 and whole[0] != "0":
        return Reading(NUMBER, tuple(sorted(((own, decimal_value), (other, Decimal(sign + whole + frac))),
                                            key=lambda x: CONVENTIONS.index(x[0]))))
    return Reading(NUMBER, ((own, decimal_value),))


def read(token: Any, *, strip_percent: bool = False) -> Reading:
    """Lecture d'une valeur brute sous les deux conventions (sans rien décider pour la colonne)."""
    if token is None or (isinstance(token, float) and np.isnan(token)):
        return Reading(ABSENT)
    if isinstance(token, (int, float, np.integer, np.floating)) and not isinstance(token, (bool, np.bool_)):
        # cellule déjà numérique (Excel, pandas) : aucune convention d'écriture à déduire
        if not np.isfinite(token):
            return Reading(NONFINITE)
        exact = Decimal(int(token)) if isinstance(token, (int, np.integer)) else Decimal(repr(float(token)))
        return Reading(NUMBER, ((POINT, exact), (COMMA, exact)))
    text = str(token).strip()
    if not text:
        return Reading(ABSENT)
    if text[0].isdigit() or text[0] == "-":
        fast = _fast(text)
        if fast is not None:
            return fast
    if text.lower() in NON_FINITE:
        return Reading(NONFINITE)
    percent = False
    if strip_percent and text.endswith("%"):
        text, percent = text[:-1].strip(), True
    stripped = _CURRENCY_RE.sub("", text)
    currency = stripped != text
    text = stripped.strip()
    negative = False
    if text.startswith("(") and text.endswith(")"):
        text, negative = text[1:-1].strip(), True
    text = text.replace("\u2212", "-")
    if text and text[0] in "+-":
        negative, text = negative != (text[0] == "-"), text[1:].strip()
    if text.lower() in NON_FINITE:
        return Reading(NONFINITE)
    exponent = 0
    m = _EXP_RE.match(text)
    if m:
        text, exponent = m.group("m"), int(m.group("e"))
    if not text or not _BODY_RE.match(text):
        return Reading(TEXT)
    values = []
    for convention in CONVENTIONS:
        v = _mantissa(text, convention)
        if v is not None:
            if exponent:
                v = v.scaleb(exponent)
            values.append((convention, -v if negative else v))
    if not values:
        return Reading(TEXT)
    return Reading(NUMBER, tuple(values), currency, percent)


@dataclass
class ColumnNumbers:
    """Accumulateur de profil numérique d'une colonne : indépendant de l'ordre et du découpage en lots."""
    absent: int = 0
    numbers: int = 0
    non_finite: int = 0
    text: int = 0
    integers: int = 0
    ambiguous: int = 0
    point_only: int = 0
    comma_only: int = 0
    currency: int = 0
    percent: int = 0
    precision_loss: int = 0
    ambiguous_shapes: Dict[str, int] = field(default_factory=dict)

    def add(self, reading: Reading, count: int = 1) -> None:
        if reading.kind == ABSENT:
            self.absent += count
            return
        if reading.kind == NONFINITE:
            self.non_finite += count
            return
        if reading.kind == TEXT:
            self.text += count
            return
        self.numbers += count
        self.currency += count if reading.currency else 0
        self.percent += count if reading.percent else 0
        compatible = reading.compatible
        if reading.ambiguous:
            self.ambiguous += count
        elif compatible == {POINT}:
            self.point_only += count
        elif compatible == {COMMA}:
            self.comma_only += count
        else:
            self.integers += count
        for _, value in reading.values:
            if value == value.to_integral_value() and abs(value) > _TWO_POW_53 and Decimal(float(value)) != value:
                self.precision_loss += count
                break

    def add_shape(self, token: str, count: int = 1) -> None:
        shape = re.sub(r"[0-9]", "9", str(token).strip())
        if len(self.ambiguous_shapes) < 5 or shape in self.ambiguous_shapes:
            self.ambiguous_shapes[shape] = self.ambiguous_shapes.get(shape, 0) + count

    def merge(self, other: "ColumnNumbers") -> None:
        for name in ("absent", "numbers", "non_finite", "text", "integers", "ambiguous", "point_only",
                     "comma_only", "currency", "percent", "precision_loss"):
            setattr(self, name, getattr(self, name) + getattr(other, name))
        for shape, n in other.ambiguous_shapes.items():
            if len(self.ambiguous_shapes) < 5 or shape in self.ambiguous_shapes:
                self.ambiguous_shapes[shape] = self.ambiguous_shapes.get(shape, 0) + n

    @property
    def convention(self) -> Optional[str]:
        if self.point_only and self.comma_only:
            return MIXED
        if self.point_only:
            return POINT
        if self.comma_only:
            return COMMA
        if self.ambiguous:
            return None                       # question : rien ne permet de trancher
        return INTEGER if self.numbers else None

    @property
    def needs_confirmation(self) -> bool:
        return self.ambiguous > 0 and self.convention in (None, MIXED)

    def to_dict(self) -> Dict[str, Any]:
        return {"convention": self.convention, "needs_confirmation": self.needs_confirmation,
                "numbers": self.numbers, "absent": self.absent, "non_numeric": self.text,
                "non_finite": self.non_finite, "integers": self.integers, "ambiguous": self.ambiguous,
                "evidence": {POINT: self.point_only, COMMA: self.comma_only}, "currency": self.currency,
                "percent": self.percent, "precision_loss": self.precision_loss,
                "ambiguous_shapes": dict(self.ambiguous_shapes)}


def _uniques(s: pd.Series) -> Tuple[np.ndarray, pd.Index]:
    codes, uniques = exact_factorize(s, use_na_sentinel=True)
    return codes, uniques


def profile_series(s: pd.Series, *, strip_percent: bool = False) -> ColumnNumbers:
    acc = ColumnNumbers()
    if s.dtype != object:
        values = pd.to_numeric(s, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        acc.absent += int(np.isnan(values).sum())
        acc.non_finite += int(np.isinf(values).sum())
        acc.numbers += int(np.isfinite(values).sum())
        acc.integers += int(np.isfinite(values).sum())
        return acc
    codes, uniques = _uniques(s)
    counts = np.bincount(codes[codes >= 0], minlength=len(uniques)) if len(uniques) else np.array([], int)
    acc.absent += int((codes < 0).sum())
    for token, n in zip(uniques, counts):
        reading = read(token, strip_percent=strip_percent)
        acc.add(reading, int(n))
        if reading.ambiguous:
            acc.add_shape(token, int(n))
    return acc


@dataclass
class Parsed:
    values: pd.Series                    # float64 ; NaN = inconnu (absent, texte, non fini, ambigu non tranché)
    profile: ColumnNumbers
    convention: Optional[str]
    unresolved: int = 0                  # valeurs ambiguës laissées inconnues faute de confirmation
    incompatible: int = 0                # valeurs incompatibles avec la convention confirmée


def parse_series(s: pd.Series, convention: Optional[str] = None, *, strip_percent: bool = False) -> Parsed:
    """Valeurs float64 d'une colonne. `convention` : confirmée par l'utilisateur (`point`/`comma`) ou None
    pour la convention prouvée par la colonne elle-même."""
    if convention not in (None, POINT, COMMA):
        raise ValueError(f"Convention numérique inconnue : {convention!r}")
    profile = profile_series(s, strip_percent=strip_percent)
    if s.dtype != object:
        values = pd.to_numeric(s, errors="coerce").astype("float64")
        values = values.where(np.isfinite(values))
        return Parsed(values, profile, INTEGER)
    chosen = convention or (profile.convention if profile.convention in CONVENTIONS else None)
    codes, uniques = _uniques(s)
    table = np.full(len(uniques), np.nan)
    unresolved = incompatible = 0
    counts = np.bincount(codes[codes >= 0], minlength=len(uniques)) if len(uniques) else np.array([], int)
    for i, token in enumerate(uniques):
        reading = read(token, strip_percent=strip_percent)
        if reading.kind != NUMBER:
            continue
        if convention and convention not in reading.compatible:
            incompatible += int(counts[i])
            continue
        value = reading.value(chosen)
        if value is None:
            unresolved += int(counts[i])
            continue
        table[i] = float(value)
    out = np.where(codes >= 0, table[np.where(codes >= 0, codes, 0)], np.nan) if len(uniques) else \
        np.full(len(s), np.nan)
    return Parsed(pd.Series(out, index=s.index, dtype="float64"), profile, chosen, unresolved, incompatible)


def to_float_series(s: pd.Series, convention: Optional[str] = None, *, strip_percent: bool = False) -> pd.Series:
    """Remplace les trois anciennes lectures (`ingest._to_number`, `clean.to_number`, `assemble._num`)."""
    return parse_series(s, convention, strip_percent=strip_percent).values


def exact(token: Any, convention: Optional[str] = None) -> Optional[Decimal]:
    """Valeur exacte (Decimal) d'une valeur isolée ; None si absente, non numérique, non finie ou ambiguë."""
    reading = read(token)
    return reading.value(convention) if reading.kind == NUMBER else None


def describe_options(profile: ColumnNumbers) -> List[Dict[str, Any]]:
    """Interprétations proposées pour une colonne ambiguë (forme d'exemple, jamais la valeur brute)."""
    shape = next(iter(profile.ambiguous_shapes), "9.999")
    sample = shape.replace("9", "1", 1).replace("9", "2", 1).replace("9", "3", 1).replace("9", "4", 1)
    out = []
    for convention in CONVENTIONS:
        reading = read(sample)
        value = reading.value(convention)
        shown = (f"{value:f}".rstrip("0").rstrip(".") if value is not None else "?").replace(".", ",")
        out.append({"value": convention, "label": CONVENTION_LABELS[convention],
                    "example": f"« {sample} » = {shown}"})
    return out
