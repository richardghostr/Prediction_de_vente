"""ML-55 (constaté sur données réelles, K5 Online Retail II) : fermeture hebdomadaire d'un magasin.

Online Retail II ne facture jamais le samedi ; le module 03 laisse ces jours inconnus (option « closed » de
`temporal.closed_weekday` comprise : quantité vide). Constat au banc `experiment_m04_k5_reel.py` (journal 318) :
14,2 % du volume prévu par M04 tombe sur ces jours fermés, et la table d'étalonnage hebdomadaire est vide (aucune
semaine de 7 jours connus), donc fourchette hebdomadaire et couverture du stock conseillé indisponibles.

Comportement attendu (xfail strict tant que le défaut est présent) :
- un jour de semaine où le magasin n'a JAMAIS de valeur connue, toutes séries confondues, est prévu à 0 ;
- une semaine dont les seuls jours inconnus sont des jours où le magasin entier est fermé reste mesurable.

Non-régression immédiate : un jour inconnu propre à UNE série (rupture, trou) rend toujours la semaine incomplète.
Données synthétiques en mémoire, graine fixe.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build import FeatureSpec
from src.models import uncertainty
from src.models.baselines import WeekdayMeanForecaster
from m04_defects import known_defect

START = pd.Timestamp("2024-01-01")          # lundi
SATURDAY = 5


def _spec() -> FeatureSpec:
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], 7, [7], [7, 28],
                       False, "FR", ["price"])


def _closed_saturdays(days: int = 140, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for p in ("P1", "P2"):
        d = pd.date_range(START, periods=days)
        q = rng.poisson(10, days).astype(float)
        q[d.dayofweek == SATURDAY] = np.nan                 # magasin fermé : aucune vente connue, aucune série
        parts.append(pd.DataFrame({"date": d, "store_id": "S1", "product_id": p, "quantity": q, "price": 10.0,
                                   "on_promo": 0.0}))
    return pd.concat(parts, ignore_index=True)


def _future(hist: pd.DataFrame) -> pd.DataFrame:
    o = hist["date"].max()
    return pd.DataFrame([{"date": o + pd.Timedelta(days=k), "store_id": "S1", "product_id": p, "price": 10.0,
                          "on_promo": 0.0} for p in ("P1", "P2") for k in range(1, 8)])


def _preds(closed_all: bool) -> pd.DataFrame:
    rows = []
    for o in pd.date_range("2024-03-03", periods=4, freq="7D"):          # dimanches : h 1-7 = lundi … dimanche
        for p in ("P1", "P2"):
            for h in range(1, 8):
                d = o + pd.Timedelta(days=h)
                y = np.nan if d.dayofweek == SATURDAY and (closed_all or p == "P1") else 10.0
                rows.append({"series_key": f"S1 / {p}", "store_id": "S1", "origin": o, "date": d, "h": h,
                             "y_true": y, "y_pred": 9.0})
    return pd.DataFrame(rows)


@known_defect("ML-55", "le jour de fermeture hebdomadaire est prévu comme un jour ouvert (repli)")
def test_recurring_store_closure_is_forecast_as_zero():
    hist = _closed_saturdays()
    fut = _future(hist)
    p = WeekdayMeanForecaster(_spec()).predict(hist, fut)
    sat = (fut["date"].dt.dayofweek == SATURDAY).to_numpy()
    assert sat.any()
    assert np.allclose(p.to_numpy()[sat], 0.0)


@known_defect("ML-55", "aucune semaine mesurable quand le magasin ferme un jour par semaine")
def test_week_with_store_wide_closure_stays_measurable():
    wk = uncertainty.weekly(_preds(closed_all=True))
    assert len(wk) == 8                                   # 4 origines x 2 séries


def test_series_specific_unknown_day_still_makes_the_week_incomplete():
    wk = uncertainty.weekly(_preds(closed_all=False))
    assert set(wk["series_key"]) == {"S1 / P2"}           # P1 a un jour inconnu qui lui est propre
    assert len(wk) == 4
