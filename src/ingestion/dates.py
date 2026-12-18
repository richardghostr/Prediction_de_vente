"""Étape « dates » : diagnostic des dates d'une colonne entière (M03-L02).

Le profil décrit, sans rien convertir : formats rencontrés, ordre jour/mois (prouvé ou ambigu), heures,
décalages horaires, valeurs illisibles, bornes et granularité. L'ordre jour/mois se décide par format
(séparateur + longueur d'année) sur TOUTES les valeurs : il est prouvé quand une seule lecture rend des
dates valides pour toute la colonne (« 25/12 » ⇒ jour d'abord ; « 12/25 » ⇒ mois d'abord), ambigu quand
les deux lectures sont valides partout (aucun jour > 12) : la question est alors posée, rien n'est choisi
d'office. La conversion reste faite par `clean.parse_text_dates`, avec l'ordre confirmé quand il y en a un.

Décalages horaires (« 2024-03-10T23:30:00-05:00 ») : le jour civil écrit est retenu, sans conversion de
fuseau (contrat `horizon.sales`, jour local de l'entité) ; le profil compte ces valeurs pour le dire.

Succession des lignes (M03-L03, révisé en L04-A, D29) : quand les valeurs ne prouvent rien (aucun nombre
> 12), l'ordre des lignes du fichier n'est qu'un **indice**. Un export trié par date avance pas à pas selon
la bonne lecture et recule souvent selon l'autre, mais un fichier trié par produit, magasin, client, facture
ou par groupes de dates peut produire la même allure. L'indice ne décide donc jamais : la question est
toujours posée, et l'indice sert seulement à recommander une réponse (`order_hint`). Sans réponse, les dates
ambiguës restent inconnues (aucune lecture par défaut).
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.ingestion.exact import factorize as exact_factorize

DAY_FIRST, MONTH_FIRST = "day_first", "month_first"
ORDERS = (DAY_FIRST, MONTH_FIRST)
ORDER_LABELS = {DAY_FIRST: "jour puis mois (JJ/MM/AAAA)", MONTH_FIRST: "mois puis jour (MM/JJ/AAAA)"}
_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:([T ])(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,]\d+)?)?"
                  r"\s*(Z|[+-]\d{2}:?\d{2})?)?$")
_DMY = re.compile(r"^(\d{1,2})([/.\-])(\d{1,2})\2(\d{2,4})(?:[ T](\d{1,2}):(\d{2})(?::\d{2})?)?$")
MAX_DISTINCT = 100_000
SEQ_MIN_STEPS = 20          # changements de date consécutifs nécessaires pour conclure
SEQ_KEPT_BACKWARD = 0.01    # part maximale de retours en arrière de la lecture retenue
SEQ_OTHER_BACKWARD = 0.05   # part minimale de retours en arrière de l'autre lecture (1/12 ≈ 8 % pour un fichier trié)


def _valid(y: int, m: int, d: int) -> bool:
    try:
        dt.date(y, m, d)
        return True
    except ValueError:
        return False


def _year(text: str) -> int:
    y = int(text)
    if len(text) <= 2:
        pivot = dt.date.today().year % 100 + 1
        y += 2000 if y <= pivot else 1900
    return y


def _short_years(y: np.ndarray, short: np.ndarray) -> np.ndarray:
    pivot = dt.date.today().year % 100 + 1
    return np.where(short, np.where(y <= pivot, 2000 + y, 1900 + y), y)


_DAYS_IN_MONTH = np.array([0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def _both_valid(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Lignes lisibles dans les deux ordres (jour ≤ longueur du mois, février compté à 29 : prudent)."""
    ok = (a >= 1) & (a <= 12) & (b >= 1) & (b <= 12)
    return ok & (a <= _DAYS_IN_MONTH[np.clip(b, 0, 12)]) & (b <= _DAYS_IN_MONTH[np.clip(a, 0, 12)])


@dataclass
class Sequence:
    """Pas d'une date à la suivante, dans l'ordre du fichier, selon chaque lecture (comptes seulement)."""
    steps_day_first: int = 0
    back_day_first: int = 0
    steps_month_first: int = 0
    back_month_first: int = 0
    _last: Optional[Tuple[int, int]] = None        # (clé jour/mois, clé mois/jour) de la dernière ligne

    def observe(self, a: np.ndarray, b: np.ndarray, y: np.ndarray) -> None:
        """`a`, `b`, `y` : premier nombre, second nombre, année, dans l'ordre des lignes (lignes lisibles
        dans les deux ordres seulement : les autres prouvent déjà l'ordre par leurs valeurs)."""
        keep = _both_valid(a, b)
        if not keep.any():
            return
        a, b, y = a[keep].astype(np.int64), b[keep].astype(np.int64), y[keep].astype(np.int64)
        k_df = y * 512 + b * 32 + a
        k_mf = y * 512 + a * 32 + b
        if self._last is not None:
            k_df = np.concatenate(([self._last[0]], k_df))
            k_mf = np.concatenate(([self._last[1]], k_mf))
        d_df, d_mf = np.diff(k_df), np.diff(k_mf)
        self.steps_day_first += int((d_df != 0).sum())
        self.back_day_first += int((d_df < 0).sum())
        self.steps_month_first += int((d_mf != 0).sum())
        self.back_month_first += int((d_mf < 0).sum())
        self._last = (int(k_df[-1]), int(k_mf[-1]))

    def decide(self) -> Optional[str]:
        sd, sm = self.steps_day_first, self.steps_month_first
        if min(sd, sm) < SEQ_MIN_STEPS:
            return None
        rd, rm = self.back_day_first / sd, self.back_month_first / sm
        if rm <= SEQ_KEPT_BACKWARD and rd >= SEQ_OTHER_BACKWARD:
            return MONTH_FIRST
        if rd <= SEQ_KEPT_BACKWARD and rm >= SEQ_OTHER_BACKWARD:
            return DAY_FIRST
        return None

    def to_dict(self) -> Dict[str, Any]:
        return {"steps": max(self.steps_day_first, self.steps_month_first),
                "backward_day_first": self.back_day_first, "backward_month_first": self.back_month_first}


def sequence_order(a: Any, b: Any, y: Any) -> Optional[str]:
    """Ordre jour/mois prouvé par la succession des lignes, ou None (voir l'en-tête du module)."""
    seq = Sequence()
    seq.observe(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64), np.asarray(y, dtype=np.int64))
    return seq.decide()


_DMY_PARTS = r"^\s*(\d{1,2})([/.\-])(\d{1,2})\2(\d{2,4})(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?\s*$"


def split_dmy(s: pd.Series) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(premier nombre, second nombre, année) des valeurs JJ/MM ou MM/JJ d'une série, dans son ordre."""
    parts = s.astype(str).str.extract(_DMY_PARTS)
    parts = parts[parts[0].notna()]
    if parts.empty:
        empty = np.array([], dtype=np.int64)
        return empty, empty, empty
    y = parts[3].astype(np.int64).to_numpy()
    y = _short_years(y, (parts[3].str.len() <= 2).to_numpy())
    return parts[0].astype(np.int64).to_numpy(), parts[2].astype(np.int64).to_numpy(), y


@dataclass
class _Signature:
    values: int = 0
    day_first_invalid: int = 0
    month_first_invalid: int = 0
    distinct_pairs: int = 0


@dataclass
class ColumnDates:
    absent: int = 0
    iso: int = 0
    with_time: int = 0
    offsets: int = 0
    native: int = 0                    # valeurs déjà datées (cellules Excel au format date)
    unreadable: int = 0
    signatures: Dict[str, _Signature] = field(default_factory=dict)
    sequence: Sequence = field(default_factory=Sequence)
    _days: set = field(default_factory=set)            # jours distincts lisibles sans ambiguïté
    _pending: Dict[str, List[Tuple[int, int, int, int]]] = field(default_factory=dict)  # (a, b, y, n)

    def add(self, value: Any, count: int = 1) -> None:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            self.absent += count
            return
        if isinstance(value, (dt.datetime, dt.date, pd.Timestamp)):
            self.native += count
            day = value.date() if isinstance(value, (dt.datetime, pd.Timestamp)) else value
            self._remember(day)
            return
        text = str(value).strip()
        if not text:
            self.absent += count
            return
        m = _ISO.match(text)
        if m:
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if not _valid(y, mo, d):
                self.unreadable += count
                return
            self.iso += count
            if m.group(5) is not None and (int(m.group(5)), int(m.group(6))) != (0, 0):
                self.with_time += count
            if m.group(8):
                self.offsets += count
            self._remember(dt.date(y, mo, d))
            return
        m = _DMY.match(text)
        if not m:
            self.unreadable += count
            return
        a, b, y = int(m.group(1)), int(m.group(3)), _year(m.group(4))
        key = m.group(2) + ("2" if len(m.group(4)) <= 2 else "4")
        sig = self.signatures.setdefault(key, _Signature())
        sig.values += count
        if m.group(5) is not None and (int(m.group(5)), int(m.group(6))) != (0, 0):
            self.with_time += count
        df_ok, mf_ok = _valid(y, b, a), _valid(y, a, b)
        sig.day_first_invalid += 0 if df_ok else count
        sig.month_first_invalid += 0 if mf_ok else count
        if not df_ok and not mf_ok:
            self.unreadable += count
            sig.values -= count
            return
        if a != b:
            sig.distinct_pairs += count
        if len(self._pending.setdefault(key, [])) < MAX_DISTINCT:
            self._pending[key].append((a, b, y, count))

    def _remember(self, day: dt.date) -> None:
        if len(self._days) < MAX_DISTINCT:
            self._days.add(day)

    def observe_sequence(self, s: pd.Series) -> None:
        """Succession des dates d'un lot, dans l'ordre du fichier (appelé lot après lot)."""
        a, b, y = split_dmy(s)
        if len(a):
            self.sequence.observe(a, b, y)

    def order_evidence(self, key: str) -> Optional[str]:
        """« values » (un nombre > 12 tranche, ou jour = mois partout), None (question)."""
        sig = self.signatures[key]
        if sig.day_first_invalid == 0 and sig.month_first_invalid == 0 and sig.distinct_pairs:
            return None
        return "values"

    def order_hint(self, key: str) -> Optional[str]:
        """Lecture suggérée par la succession des lignes, pour une colonne ambiguë : un indice, jamais une
        décision (D29 révisée)."""
        return self.sequence.decide() if self.order_evidence(key) is None else None

    def order(self, key: str) -> Optional[str]:
        sig = self.signatures[key]
        if sig.day_first_invalid == 0 and sig.month_first_invalid == 0:
            if sig.distinct_pairs == 0:
                return DAY_FIRST                                       # jj == mm partout : sans importance
            return None                                                # question (indice : order_hint)
        if sig.day_first_invalid == 0:
            return DAY_FIRST
        if sig.month_first_invalid == 0:
            return MONTH_FIRST
        return "contradictory"

    @property
    def needs_confirmation(self) -> bool:
        return any(self.order(k) is None for k in self.signatures)

    @property
    def readable(self) -> int:
        return self.iso + self.native + sum(s.values for s in self.signatures.values())

    def _all_days(self, confirmed: Optional[str] = None) -> List[dt.date]:
        days = set(self._days)
        for key, rows in self._pending.items():
            order = self.order(key)
            if order is None:
                order = confirmed
            if order not in ORDERS:
                continue
            for a, b, y, _n in rows:
                d, m = (a, b) if order == DAY_FIRST else (b, a)
                if _valid(y, m, d):
                    days.add(dt.date(y, m, d))
        return sorted(days)

    def granularity(self, confirmed: Optional[str] = None) -> Optional[str]:
        days = self._all_days(confirmed)
        if len(days) < 4:
            return None
        gaps = np.diff(np.array([d.toordinal() for d in days]))
        median = float(np.median(gaps))
        if median < 6:
            return "jour"
        weekdays = pd.Series([d.weekday() for d in days]).value_counts(normalize=True)
        if 6 <= median <= 8 and weekdays.iloc[0] >= 0.8:
            return "semaine"
        if 27 <= median <= 32:
            return "mois"
        return "irrégulière"

    def to_dict(self, confirmed: Optional[str] = None) -> Dict[str, Any]:
        days = self._all_days(confirmed)
        formats = {}
        if self.iso:
            formats["AAAA-MM-JJ"] = self.iso
        if self.native:
            formats["date Excel"] = self.native
        for key, sig in self.signatures.items():
            sep, ylen = key[0], key[1]
            order = self.order(key)
            year = "AAAA" if ylen == "4" else "AA"
            if order == MONTH_FIRST:
                label = f"MM{sep}JJ{sep}{year}"
            elif order == DAY_FIRST:
                label = f"JJ{sep}MM{sep}{year}"
            else:
                label = f"??{sep}??{sep}{year}"
            formats[label] = formats.get(label, 0) + sig.values
        orders = {k: self.order(k) for k in self.signatures}
        evidence = {k: self.order_evidence(k) for k in self.signatures}
        hints = {k: self.order_hint(k) for k in self.signatures if self.order_hint(k)}
        return {"formats": formats, "orders": orders, "order_evidence": evidence, "order_hints": hints,
                "sequence": self.sequence.to_dict() if self.signatures else None,
                "needs_confirmation": self.needs_confirmation,
                "readable": self.readable, "unreadable": self.unreadable, "absent": self.absent,
                "with_time": self.with_time, "offsets": self.offsets,
                "first": str(days[0]) if days else None, "last": str(days[-1]) if days else None,
                "granularity": self.granularity(confirmed)}


def profile_series(s: pd.Series) -> ColumnDates:
    acc = ColumnDates()
    if s.dtype == object:
        acc.observe_sequence(s)
    codes, uniques = exact_factorize(s, use_na_sentinel=True)
    acc.absent += int((codes < 0).sum())
    if len(uniques):
        counts = np.bincount(codes[codes >= 0], minlength=len(uniques))
        for value, n in zip(uniques, counts):
            acc.add(value, int(n))
    return acc


def describe_options(hint: Optional[str] = None) -> List[Dict[str, Any]]:
    """Options de la question jour/mois ; `hint` (succession des lignes) marque l'option suggérée."""
    out = [{"value": DAY_FIRST, "label": ORDER_LABELS[DAY_FIRST], "example": "« 01/02/2024 » = 1er février 2024"},
           {"value": MONTH_FIRST, "label": ORDER_LABELS[MONTH_FIRST], "example": "« 01/02/2024 » = 2 janvier 2024"}]
    for o in out:
        if o["value"] == hint:
            o["recommended"] = True
    return out
