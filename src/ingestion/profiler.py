"""Profilage d'un tableau lu, lot par lot, en une passe (M03-L02).

Le profileur reçoit les lots du lecteur (texte brut, rien de converti) et cumule par colonne : valeurs
vides, marqueurs d'absence possibles (« NA », « NULL », « N/A », « None »… comptés, jamais interprétés :
leur sens relève d'une règle explicite au mapping), zéros initiaux, longueur maximale, profil numérique
(`numbers.ColumnNumbers`) et profil de dates (`dates.ColumnDates`). Les accumulateurs travaillent sur les
valeurs distinctes de chaque lot et ne dépendent ni de l'ordre ni de la taille des lots.

Aucune valeur de cellule n'est conservée dans le profil : seulement des comptes, des formes (« 9.999 ») et
les bornes de dates.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.ingestion import dates as dates_mod
from src.ingestion import numbers as numbers_mod
from src.ingestion.diagnostics import INFO, WARNING, Diagnostic

NULL_TOKENS = ("na", "n/a", "null", "none", "nan", "#n/a", "nil", "-")
KIND_SHARE = 0.9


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
            codes, uniques = pd.factorize(s, use_na_sentinel=True)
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
                ambiguities.append({
                    "id": f"date:{c.name}", "kind": "date", "column": c.name,
                    "question": f"Dans la colonne « {c.name} », aucun jour ne dépasse 12 : les dates peuvent se lire "
                                "jour/mois ou mois/jour. Dans quel ordre sont-elles écrites ?",
                    "count": sum(s.values for k, s in c.dates.signatures.items() if c.dates.order(k) is None),
                    "options": dates_mod.describe_options()})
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
