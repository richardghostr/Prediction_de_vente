"""ML-55 (constaté sur données réelles, K5 Online Retail II) : fermeture CONFIRMÉE d'un magasin.

Reformulation de la consolidation métier (`PROTOCOLE_CONSOLIDATION_METIER.md` §1.4). L'absence de transactions
sur un jour de semaine, même répétée, n'est pas une preuve de fermeture. Le défaut porte donc sur une fermeture
confirmée :
- calendrier déclaré (`calendar`, `weekly_closed`) pour la prévision ;
- statut `closed` publié par le module 03 (décision `temporal.closed_weekday`) pour la vérité.

Comportement attendu (xfail strict tant que le défaut est présent) :
- un jour fermé confirmé, connu à l'origine, est prévu à 0 avec le motif « fermeture » ;
- une semaine dont les seuls jours sans valeur sont des jours fermés confirmés reste mesurable.

Non-régression immédiate :
- huit samedis sans transaction (jours inconnus) ne sont jamais prévus à 0 d'office ;
- un jour inconnu propre à UNE série rend toujours la semaine incomplète.

Données synthétiques en mémoire, graine fixe.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from src.config import load_config
from src.evaluation.backtest import backtest
from src.features.build import FeatureSpec
from src.forecasting.target import prepare
from src.models import uncertainty
from src.models.registry import make_model
from m04_defects import known_defect

START = pd.Timestamp("2024-01-01")          # lundi
SATURDAY = 5
CALENDAR = {"version": 1, "entries": [
    {"kind": "weekly_closed", "weekdays": [SATURDAY], "store_id": "S1", "known_since": "2024-01-01",
     "source": "test : magasin fermé le samedi"}]}


def _cfg(calendar=None):
    cfg = load_config()
    raw = {k: v for k, v in cfg.raw.items() if k != "calendar"}
    if calendar is not None:
        raw["calendar"] = calendar
    data = dataclasses.replace(cfg.data, excluded_series=[], unreliable_periods=[], carried_forward=[])
    return dataclasses.replace(cfg, raw=raw, data=data)


def _saturdays_without_sales(days: int = 140, seed: int = 0, status: bool = False) -> pd.DataFrame:
    """Deux séries du magasin S1, aucune valeur connue le samedi (jamais une vente nulle)."""
    rng = np.random.default_rng(seed)
    parts = []
    for p in ("P1", "P2"):
        d = pd.date_range(START, periods=days)
        q = rng.poisson(10, days).astype(float)
        sat = d.dayofweek == SATURDAY
        q[sat] = np.nan
        df = pd.DataFrame({"date": d, "store_id": "S1", "product_id": p, "quantity": q, "price": 10.0,
                           "on_promo": 0.0})
        if status:                                        # fermeture confirmée à l'import (module 03)
            df["day_status"] = np.where(sat, "closed", "observed")
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def _backtest(cfg, panel: pd.DataFrame) -> pd.DataFrame:
    prepared, _ = prepare(panel, cfg, split_col=None)
    spec = FeatureSpec.from_config(cfg)
    model = make_model("weekday_mean", cfg)
    origins = [pd.Timestamp("2024-04-07") + pd.Timedelta(days=7 * k) for k in range(4)]   # dimanches
    model.fit(prepared[prepared["date"] <= origins[0]])
    return backtest(model, prepared, origins, 7, prepared["date"].max(), spec)


def _preds(closed_all: bool) -> pd.DataFrame:
    rows = []
    for o in pd.date_range("2024-03-03", periods=4, freq="7D"):          # dimanches : h 1-7 = lundi … dimanche
        for p in ("P1", "P2"):
            for h in range(1, 8):
                d = o + pd.Timedelta(days=h)
                sat = d.dayofweek == SATURDAY
                closed = bool(sat and closed_all)
                y = np.nan if sat and (closed_all or p == "P1") else 10.0
                rows.append({"series_key": f"S1 / {p}", "store_id": "S1", "origin": o, "date": d, "h": h,
                             "y_true": y, "y_pred": 0.0 if closed else 9.0, "closed": closed})
    return pd.DataFrame(rows)


@known_defect("ML-55", "la fermeture hebdomadaire confirmée par le calendrier est prévue comme un jour ouvert")
def test_confirmed_weekly_closure_is_forecast_as_zero():
    p = _backtest(_cfg(CALENDAR), _saturdays_without_sales())
    sat = p["date"].dt.dayofweek == SATURDAY
    assert sat.any()
    assert np.allclose(p.loc[sat, "y_pred"].to_numpy(float), 0.0)
    assert set(p.loc[sat, "fallback_method"]) == {"fermeture"}


@known_defect("ML-55", "aucune semaine mesurable quand le magasin ferme un jour par semaine (fermeture confirmée)")
def test_week_with_confirmed_store_closure_stays_measurable():
    wk = uncertainty.weekly(_preds(closed_all=True))
    assert len(wk) == 8                                   # 4 origines x 2 séries


def test_absent_transactions_are_not_a_closure():
    """Huit samedis et plus sans transaction, sans calendrier : jours inconnus, jamais mis à 0 d'office."""
    p = _backtest(_cfg(), _saturdays_without_sales())
    sat = p["date"].dt.dayofweek == SATURDAY
    assert (p.loc[sat, "y_pred"] > 0).all()
    assert "fermeture" not in set(p["fallback_method"])
    assert p.loc[sat, "y_true"].isna().all()


def test_series_specific_unknown_day_still_makes_the_week_incomplete():
    wk = uncertainty.weekly(_preds(closed_all=False))
    assert set(wk["series_key"]) == {"S1 / P2"}           # P1 a un jour inconnu qui lui est propre
    assert len(wk) == 4
