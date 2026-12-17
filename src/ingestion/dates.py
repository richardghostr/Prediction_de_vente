"""Étape « dates » : diagnostic des dates d'une colonne entière (M03-L02).

Le profil décrit, sans rien convertir : formats rencontrés, ordre jour/mois (prouvé ou ambigu), heures,
décalages horaires, valeurs illisibles, bornes et granularité. L'ordre jour/mois se décide par format
(séparateur + longueur d'année) sur TOUTES les valeurs : il est prouvé quand une seule lecture rend des
dates valides pour toute la colonne (« 25/12 » ⇒ jour d'abord ; « 12/25 » ⇒ mois d'abord), ambigu quand
les deux lectures sont valides partout (aucun jour > 12) : la question est alors posée, rien n'est choisi
d'office. La conversion reste faite par `clean.parse_text_dates`, avec l'ordre confirmé quand il y en a un.

Décalages horaires (« 2024-03-10T23:30:00-05:00 ») : le jour civil écrit est retenu, sans conversion de
fuseau (contrat `horizon.sales`, jour local de l'entité) ; le profil compte ces valeurs pour le dire.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DAY_FIRST, MONTH_FIRST = "day_first", "month_first"
ORDERS = (DAY_FIRST, MONTH_FIRST)
ORDER_LABELS = {DAY_FIRST: "jour puis mois (JJ/MM/AAAA)", MONTH_FIRST: "mois puis jour (MM/JJ/AAAA)"}
_ISO = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:([T ])(\d{1,2}):(\d{2})(?::(\d{2})(?:[.,]\d+)?)?"
                  r"\s*(Z|[+-]\d{2}:?\d{2})?)?$")
_DMY = re.compile(r"^(\d{1,2})([/.\-])(\d{1,2})\2(\d{2,4})(?:[ T](\d{1,2}):(\d{2})(?::\d{2})?)?$")
MAX_DISTINCT = 100_000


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

    def order(self, key: str) -> Optional[str]:
        sig = self.signatures[key]
        if sig.day_first_invalid == 0 and sig.month_first_invalid == 0:
            return DAY_FIRST if sig.distinct_pairs == 0 else None      # jj == mm partout : sans importance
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
        return {"formats": formats, "orders": orders, "needs_confirmation": self.needs_confirmation,
                "readable": self.readable, "unreadable": self.unreadable, "absent": self.absent,
                "with_time": self.with_time, "offsets": self.offsets,
                "first": str(days[0]) if days else None, "last": str(days[-1]) if days else None,
                "granularity": self.granularity(confirmed)}


def profile_series(s: pd.Series) -> ColumnDates:
    acc = ColumnDates()
    codes, uniques = pd.factorize(s, use_na_sentinel=True)
    acc.absent += int((codes < 0).sum())
    if len(uniques):
        counts = np.bincount(codes[codes >= 0], minlength=len(uniques))
        for value, n in zip(uniques, counts):
            acc.add(value, int(n))
    return acc


def describe_options() -> List[Dict[str, Any]]:
    return [{"value": DAY_FIRST, "label": ORDER_LABELS[DAY_FIRST], "example": "« 01/02/2024 » = 1er février 2024"},
            {"value": MONTH_FIRST, "label": ORDER_LABELS[MONTH_FIRST], "example": "« 01/02/2024 » = 2 janvier 2024"}]
