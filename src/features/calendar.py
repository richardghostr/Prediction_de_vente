"""Calendrier des jours fériés français et des événements commerciaux.

Ces dates sont connues à l'avance : elles peuvent être utilisées comme
features pour n'importe quel jour prévu, sans fuite.

Motivation (EDA sur train + validation uniquement, voir notebooks/01_eda) :
effondrement des ventes les 1er mai, 14 juillet, 25 décembre et 1er janvier ;
pics le jour du Black Friday et de la Fête de la musique.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Dict, Set

import pandas as pd


def easter(year: int) -> dt.date:
    """Dimanche de Pâques (algorithme de Meeus/Jones/Butcher)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    month = (h + l_ - 7 * m + 114) // 31
    day = ((h + l_ - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


@lru_cache(maxsize=None)
def french_holidays(year: int) -> Set[dt.date]:
    e = easter(year)
    return {
        dt.date(year, 1, 1), dt.date(year, 5, 1), dt.date(year, 5, 8), dt.date(year, 7, 14),
        dt.date(year, 8, 15), dt.date(year, 11, 1), dt.date(year, 11, 11), dt.date(year, 12, 25),
        e + dt.timedelta(days=1),   # lundi de Pâques
        e + dt.timedelta(days=39),  # Ascension
        e + dt.timedelta(days=50),  # lundi de Pentecôte
    }


def black_friday(year: int) -> dt.date:
    """Lendemain du 4e jeudi de novembre."""
    first = dt.date(year, 11, 1)
    first_thu = first + dt.timedelta(days=(3 - first.weekday()) % 7)
    return first_thu + dt.timedelta(days=22)


def calendar_flags(dates: pd.Series) -> Dict[str, pd.Series]:
    d = pd.to_datetime(dates).dt.date
    years = {x.year for x in d.dropna()}
    holidays = set().union(*(french_holidays(y) for y in years)) if years else set()
    bf = {black_friday(y) for y in years}
    return {
        "is_holiday": d.map(lambda x: int(x in holidays)),
        "is_black_friday": d.map(lambda x: int(x in bf)),
        "is_fete_musique": d.map(lambda x: int(x.month == 6 and x.day == 21)),
        "is_new_years_eve": d.map(lambda x: int(x.month == 12 and x.day == 31)),
    }


EVENT_FLAGS = ["is_holiday", "is_black_friday", "is_fete_musique", "is_new_years_eve"]
