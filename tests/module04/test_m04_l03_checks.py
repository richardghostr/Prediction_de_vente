"""M04-L03, partie A : vérifications ciblées du protocole L02.

1. Dates cibles de sélection et d'étalonnage disjointes, y compris si horizon > pas des origines.
2. Aucune série inconnue à l'origine prévue par le backtest (nouveau produit ou magasin).
3. Versions successives d'un plan : résultat déterministe, indépendant de l'ordre des lignes.
4. Configuration abusive des covariables : aucune observation future transmise.

Données synthétiques (`conftest.make_panel`), dossier temporaire.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, write_config, write_dataset
from m04_defects import known_defect
from test_m04_l02_protocol import ORIGIN, _Spy, _bt, setup  # noqa: F401  (fixture réutilisée)


# --- 1. Chevauchement sélection / étalonnage ---------------------------------------------------------------

def _env(root, **overrides):
    from src.config import load_config
    from src.data.load import import_sources
    write_dataset(root, make_panel())
    cfg = load_config(write_config(root, **overrides))
    import_sources(cfg)
    return cfg


@known_defect("ML-16", "horizon 14, pas 7 : jours cibles communs aux blocs de sélection et d'étalonnage")
def test_selection_and_calibration_targets_disjoint_long_horizon(tmp_path):
    """horizon 14 > pas 7 : les jours cibles du bloc d'étalonnage ne doivent pas avoir servi à la sélection."""
    from src.models.train import run_training
    cfg = _env(tmp_path, forecast={"horizon": 14},
               features={"lags": [14, 21], "windows": [7], "calendar_events": True})
    run_dir = run_training(cfg, models=["naive", "seasonal_naive"])
    vp = pd.read_csv(run_dir / "validation_predictions.csv", parse_dates=["date", "origin"])
    sel = set(vp.loc[vp["block"] == "selection", "date"])
    cal = set(vp.loc[vp["block"] == "etalonnage", "date"])
    assert cal and not (sel & cal)


def test_selection_and_calibration_targets_disjoint_default_horizon(tmp_path):
    from src.models.train import run_training
    run_dir = run_training(_env(tmp_path), models=["naive"])
    vp = pd.read_csv(run_dir / "validation_predictions.csv", parse_dates=["date", "origin"])
    assert not (set(vp.loc[vp["block"] == "selection", "date"]) & set(vp.loc[vp["block"] == "etalonnage", "date"]))


# --- 2. Séries inconnues à l'origine -----------------------------------------------------------------------

def _with_new_series(panel, first_day):
    new = panel[(panel["store_id"] == "S1") & (panel["product_id"] == "P1") & (panel["date"] >= first_day)].copy()
    new["store_id"], new["product_id"] = "S9", "P9"
    return pd.concat([panel, new], ignore_index=True)


@known_defect("ML-17", "série apparue après l'origine prévue à cette origine")
def test_series_unknown_at_origin_not_forecast(setup):
    data, spec, _ = setup
    panel = _with_new_series(data.df, ORIGIN + pd.Timedelta(days=3))
    spy = _Spy()
    out = _bt(spy, panel, spec, data)
    assert not (spy.futures[0]["store_id"] == "S9").any()
    assert not (out["store_id"] == "S9").any()


def test_series_known_at_origin_still_forecast(setup):
    data, spec, _ = setup
    panel = _with_new_series(data.df, ORIGIN - pd.Timedelta(days=10))
    out = _bt(_Spy(), panel, spec, data)
    assert (out["store_id"] == "S9").any()


# --- 3. Versions successives d'un plan --------------------------------------------------------------------

def _versions(fut0):
    keys = fut0[["date", "store_id", "product_id"]]
    v1 = keys.assign(on_promo=1.0, known_since=ORIGIN - pd.Timedelta(days=5))
    v2 = keys.assign(on_promo=0.0, known_since=ORIGIN - pd.Timedelta(days=2))     # dernière version connue
    v3 = keys.assign(on_promo=1.0, known_since=ORIGIN + pd.Timedelta(days=1))     # connue après l'origine
    return pd.concat([v1, v2, v3], ignore_index=True)


@pytest.mark.parametrize("order", [
    "as_is",
    pytest.param("reversed", marks=known_defect("ML-18", "versions de plan : dernière ligne gagnante (ordre inversé)")),
    pytest.param("shuffled", marks=known_defect("ML-18", "versions de plan : dernière ligne gagnante (ordre mélangé)")),
])
def test_latest_plan_version_at_origin_wins_any_order(setup, order):
    data, spec, _ = setup
    spy0 = _Spy()
    _bt(spy0, data.df, spec, data)
    plan = _versions(spy0.futures[0])
    plan = {"as_is": plan, "reversed": plan.iloc[::-1],
            "shuffled": plan.sample(frac=1.0, random_state=3)}[order]
    spy = _Spy()
    _bt(spy, data.df, spec, data, scenario="plan", plan=plan)
    assert (spy.futures[0]["on_promo"] == 0.0).all()


@known_defect("ML-18", "deux versions contradictoires de même date de disponibilité acceptées")
def test_contradictory_plan_versions_refused(setup):
    data, spec, _ = setup
    spy0 = _Spy()
    _bt(spy0, data.df, spec, data)
    keys = spy0.futures[0][["date", "store_id", "product_id"]]
    ks = ORIGIN - pd.Timedelta(days=2)
    plan = pd.concat([keys.assign(on_promo=1.0, known_since=ks), keys.assign(on_promo=0.0, known_since=ks)])
    refused = False
    try:
        _bt(_Spy(), data.df, spec, data, scenario="plan", plan=plan)
    except ValueError:
        refused = True
    assert refused


# --- 4. Configuration abusive des covariables -------------------------------------------------------------

@pytest.mark.parametrize("col", [pytest.param(c, marks=known_defect("ML-19", f"`{c}` accepté comme connu d'avance"))
                                 for c in ("stock", "quantity", "quantity_returned", "day_status")])
def test_observed_columns_refused_as_known_future(tmp_path, col):
    from src.config import load_config
    from conftest import write_config as wc
    import yaml
    path = wc(tmp_path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["data"]["known_future"] = ["price", "on_promo", col]
    raw["data"]["stock_col"] = "stock"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    refused = False
    try:
        load_config(path)
    except ValueError:
        refused = True
    assert refused


@known_defect("ML-19", "stock futur réel transmis par une spécification abusive (scénario oracle)")
def test_observed_columns_never_transmitted_even_by_spec(setup):
    """Spécification construite à la main (bancs) : une colonne observée déclarée « connue d'avance » n'est
    jamais transmise avec ses valeurs futures, même dans le scénario oracle."""
    from dataclasses import replace
    data, spec, _ = setup
    df = data.df.copy()
    df["stock"] = np.arange(len(df), dtype=float)
    bad = replace(spec, known_future=[*spec.known_future, "stock"])
    leaked = False
    try:
        spy = _Spy()
        _bt(spy, df, bad, data, scenario="oracle")
        fut = spy.futures[0]
        real = df.set_index(["date", "store_id", "product_id"])["stock"]
        leaked = "stock" in fut and bool((fut.set_index(["date", "store_id", "product_id"])["stock"]
                                          == real.reindex(fut.set_index(["date", "store_id", "product_id"]).index)).any())
    except ValueError:
        leaked = False
    assert not leaked
