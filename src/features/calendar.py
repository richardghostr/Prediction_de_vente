"""Calendrier des jours fériés et des événements commerciaux, par pays.

France et Équateur : calendriers détaillés (ci-dessous). Tout autre pays connu de la
bibliothèque `holidays` (plus de 150) : jours fériés nationaux officiels, plus les événements
communs (Black Friday, jours précédant Noël, 31 décembre).

Ces dates sont connues à l'avance : elles peuvent être utilisées comme
features pour n'importe quel jour prévu, sans fuite.

Motivation (EDA sur train + validation uniquement, voir notebooks/01_eda) :
effondrement des ventes les 1er mai, 14 juillet, 25 décembre et 1er janvier ;
pics le jour du Black Friday et de la Fête de la musique.

Équateur : jours fériés nationaux officiels (bibliothèque `holidays`, qui applique la loi de 2016
sur le report des fériés au lundi / vendredi). Contrôlé contre le fichier holidays_events.csv de
Favorita 2013-2017 : identique, à 4 reports décidés par décret près (imprévisibles par règle).
Un férié reporté redevient un jour ouvré : seule la date effectivement chômée est marquée.
Événements commerciaux ajoutés, tous connus à l'avance : fête des mères (2e dimanche de mai et
la veille), Black Friday et Cyber Monday, jours précédant Noël, 31 décembre.
Non couverts : fériés locaux et régionaux (par ville), événements imprévisibles (séisme de 2016).
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Dict, List, Set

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


@lru_cache(maxsize=None)
def ecuador_holidays(year: int) -> Set[dt.date]:
    import holidays as hol
    cal = hol.country_holidays("EC", years=year)
    observed = {d: n for d, n in cal.items() if "observ" in n.lower()}
    moved = {n.lower().split(" (")[0] for n in observed.values()}
    out = set()
    for d, name in cal.items():
        base = name.lower().split(" (")[0]
        # date d'origine d'un férié reporté, tombant en semaine : jour ouvré
        if d not in observed and base in moved and d.weekday() < 5:
            continue
        out.add(d)
    return out


def mothers_day_ec(year: int) -> dt.date:
    """Día de la Madre : 2e dimanche de mai."""
    first = dt.date(year, 5, 1)
    return first + dt.timedelta(days=(6 - first.weekday()) % 7 + 7)


COUNTRIES = {"FR": "France", "EC": "Équateur"}
_FLAGS = {
    "FR": ["is_holiday", "is_black_friday", "is_fete_musique", "is_new_years_eve"],
    "EC": ["is_holiday", "is_black_friday", "is_cyber_monday", "is_mothers_day", "is_pre_christmas",
           "is_new_years_eve"],
}
GENERIC_FLAGS = ["is_holiday", "is_black_friday", "is_pre_christmas", "is_new_years_eve"]
EVENT_FLAGS = _FLAGS["FR"]   # compatibilité : runs antérieurs à l'option pays


@lru_cache(maxsize=1)
def supported_countries() -> List[str]:
    """Codes pays ISO pris en charge (FR et EC détaillés, les autres via `holidays`)."""
    import holidays as hol
    return sorted({c for c in hol.list_supported_countries() if len(c) == 2} | set(COUNTRIES))


def event_flags(country: str = "FR") -> List[str]:
    if country in _FLAGS:
        return _FLAGS[country]
    if country not in supported_countries():
        raise ValueError(f"pays non pris en charge : {country}")
    return GENERIC_FLAGS


@lru_cache(maxsize=None)
def national_holidays(country: str, year: int) -> Set[dt.date]:
    import holidays as hol
    return set(hol.country_holidays(country, years=year).keys())


def calendar_flags(dates: pd.Series, country: str = "FR") -> Dict[str, pd.Series]:
    d = pd.to_datetime(dates).dt.date
    years = {x.year for x in d.dropna()}
    bf = {black_friday(y) for y in years}
    if country == "EC":
        holidays = set().union(*(ecuador_holidays(y) for y in years)) if years else set()
        cm = {b + dt.timedelta(days=3) for b in bf}
        md = {mothers_day_ec(y) for y in years}
        md |= {m - dt.timedelta(days=1) for m in md}
        return {
            "is_holiday": d.map(lambda x: int(x in holidays)),
            "is_black_friday": d.map(lambda x: int(x in bf)),
            "is_cyber_monday": d.map(lambda x: int(x in cm)),
            "is_mothers_day": d.map(lambda x: int(x in md)),
            "is_pre_christmas": d.map(lambda x: int(x.month == 12 and 21 <= x.day <= 24)),
            "is_new_years_eve": d.map(lambda x: int(x.month == 12 and x.day == 31)),
        }
    if country != "FR":
        event_flags(country)                     # pays inconnu : erreur explicite
        holidays = set().union(*(national_holidays(country, y) for y in years)) if years else set()
        return {
            "is_holiday": d.map(lambda x: int(x in holidays)),
            "is_black_friday": d.map(lambda x: int(x in bf)),
            "is_pre_christmas": d.map(lambda x: int(x.month == 12 and 21 <= x.day <= 24)),
            "is_new_years_eve": d.map(lambda x: int(x.month == 12 and x.day == 31)),
        }
    holidays = set().union(*(french_holidays(y) for y in years)) if years else set()
    return {
        "is_holiday": d.map(lambda x: int(x in holidays)),
        "is_black_friday": d.map(lambda x: int(x in bf)),
        "is_fete_musique": d.map(lambda x: int(x.month == 6 and x.day == 21)),
        "is_new_years_eve": d.map(lambda x: int(x.month == 12 and x.day == 31)),
    }
