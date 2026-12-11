"""Découpage temporel et origines du backtest glissant.

Le découpage train / validation / test est celui des fichiers sources
(chronologique, sans chevauchement, vérifié par `src.data.load`).

Backtest à origine glissante : à chaque origine o (une par semaine), on prévoit
les jours o+1 .. o+horizon en ne connaissant que les ventes <= o. Les origines
couvrent toute la période évaluée ; chaque jour est prévu une seule fois.
"""
from __future__ import annotations

from typing import List

import pandas as pd


def rolling_origins(start: pd.Timestamp, end: pd.Timestamp, step_days: int) -> List[pd.Timestamp]:
    """Origines o = start-1, start-1+step, ... tant que o < end."""
    if step_days < 1:
        raise ValueError("step_days doit être >= 1")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if end < start:
        raise ValueError("fin de période antérieure au début")
    origins, o = [], start - pd.Timedelta(days=1)
    while o < end:
        origins.append(o)
        o = o + pd.Timedelta(days=step_days)
    return origins


def forecast_window(origin: pd.Timestamp, horizon: int, period_end: pd.Timestamp):
    """(premier jour, dernier jour) prévus depuis `origin`, bornés à la période."""
    first = origin + pd.Timedelta(days=1)
    last = min(origin + pd.Timedelta(days=horizon), pd.Timestamp(period_end))
    return first, last
