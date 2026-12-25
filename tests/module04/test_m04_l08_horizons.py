"""M04-L08 : multi-horizons et hiérarchies.

Données synthétiques en mémoire, graine fixe. Les défauts ML-28 à ML-31 sont démontrés par des tests `known_defect`
(xfail strict) avant correction.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from m04_defects import known_defect
from src.features.build import FeatureSpec
from src.forecasting import fallback as fb
from src.models.baselines import ETSForecaster, NaiveForecaster

START = pd.Timestamp("2024-01-01")


def _spec(h: int = 7) -> FeatureSpec:
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [max(7, h)],
                       [7, 28], False, "FR", ["price"])


def _series(store, product, values, start=START, price=10.0) -> pd.DataFrame:
    values = np.asarray(values, float)
    return pd.DataFrame({"date": pd.date_range(start, periods=len(values)), "store_id": store, "product_id": product,
                         "quantity": values, "price": price, "on_promo": 0.0})


def _run(h: int = 7, selected: str = "naive") -> dict:
    return {"run_id": "l08", "selected": selected, "spec": {"horizon": h, "lags": [7], "windows": [7]},
            "periods": {"validation": ["2024-01-01", "2024-04-29"]}}


@pytest.fixture
def cfg(tmp_path):
    from conftest import write_config
    from src.config import load_config
    return load_config(write_config(tmp_path))


def _forecast(cfg, hist, horizon, model, h=7):
    from src.inference.predict import forecast
    return forecast(hist, horizon, cfg=cfg, model=model, run=_run(h, model.name))


def _with_cold_series(n=120):
    """S1/P1 et S3/P3 observés ; S3/P1 (même produit, autre magasin) présent à l'origine sans jour observé."""
    a = _series("S1", "P1", np.full(n, 6.0))
    b = _series("S3", "P3", np.full(n, 4.0))
    c = _series("S3", "P1", np.full(10, np.nan), start=START + pd.Timedelta(days=n - 10))
    return pd.concat([a, b, c], ignore_index=True)


# --- ML-28 : une prévision réinjectée n'est jamais une vente observée ------------------------------------------

@known_defect("ML-28", "ETS ajusté au 2e bloc sur ses propres prévisions de repli")
def test_ml28_ets_not_fitted_on_reinjected_forecasts(cfg):
    """50 jours observés (< 56) : ETS n'est pas ajustable à l'origine ; il ne doit pas le devenir au bloc suivant
    parce que les 7 prévisions de repli du premier bloc ont été réinjectées comme des ventes."""
    rng = np.random.default_rng(3)
    vals = np.r_[np.full(70, np.nan), rng.poisson(5, 50)]
    hist = pd.concat([_series("S1", "P1", vals), _series("S3", "P3", rng.poisson(4, 120))], ignore_index=True)
    per = _forecast(cfg, hist, 14, ETSForecaster(_spec(), {"n_jobs": 1})).per_series
    short = per[(per["store_id"] == "S1") & (per["product_id"] == "P1")]
    assert len(short) == 14
    assert (short["fallback_method"] != fb.MODEL).all(), short[["h", "fallback_method"]].to_string()


@known_defect("ML-28", "repli « propre » au 2e bloc calculé sur les prévisions réinjectées")
def test_ml28_fallback_never_counts_reinjected_days_as_observed(cfg):
    per = _forecast(cfg, _with_cold_series(), 14, NaiveForecaster(_spec())).per_series
    cold = per[(per["store_id"] == "S3") & (per["product_id"] == "P1")].sort_values("h")
    assert len(cold) == 14
    assert set(cold["fallback_method"]) == {fb.SAME_PRODUCT}, cold[["h", "fallback_method"]].to_string()


@known_defect("ML-28", "série sans historique traitée comme observée par le modèle global au 2e bloc")
def test_ml28_global_model_keeps_cold_series_cold_after_reinjection(cfg):
    from src.models.global_gbm import GlobalGBMForecaster
    rng = np.random.default_rng(7)
    panel = pd.concat([_series(f"S{i % 3}", f"P{i}", rng.poisson(4 + i % 5, 220)) for i in range(1, 9)]
                      + [_series("S3", "P1", np.full(10, np.nan), start=START + pd.Timedelta(days=210))],
                      ignore_index=True)
    params = {"params": {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 20},
              "n_jobs": 1}
    m = GlobalGBMForecaster(_spec(), params, inner_holdout_days=28).fit(panel)
    per = _forecast(cfg, panel, 14, m).per_series
    cold = per[(per["store_id"] == "S3") & (per["product_id"] == "P1")]
    assert len(cold) == 14
    assert (cold["fallback_method"] != fb.MODEL).all(), cold[["h", "fallback_method"]].to_string()


# --- ML-29 : séries dont le dernier jour diffère ----------------------------------------------------------------

@known_defect("ML-29", "h <= 0 pour la série arrêtée plus tôt, derniers jours de l'autre jamais prévus")
def test_ml29_common_origin_for_series_ending_at_different_dates(cfg):
    a = _series("S1", "P1", np.full(120, 6.0))
    b = _series("S3", "P3", np.full(113, 4.0))                 # dernier jour : 7 jours avant S1/P1
    res = _forecast(cfg, pd.concat([a, b], ignore_index=True), 14, NaiveForecaster(_spec()))
    per = res.per_series
    origin = a["date"].max()
    for _, g in per.groupby(["store_id", "product_id"]):
        assert sorted(g["h"]) == list(range(1, 15)), g[["date", "h"]].to_string()
        assert g["date"].min() == origin + pd.Timedelta(days=1)


# --- ML-30 : prix inconnu ---------------------------------------------------------------------------------------

@known_defect("ML-30", "total de chiffre d'affaires présenté complet alors qu'un prix manque")
def test_ml30_unknown_price_never_counts_as_zero_revenue(cfg):
    a = _series("S1", "P1", np.full(120, 6.0), price=10.0)
    b = _series("S3", "P3", np.full(120, 4.0), price=np.nan)
    total = _forecast(cfg, pd.concat([a, b], ignore_index=True), 7, NaiveForecaster(_spec())).total
    assert np.allclose(total["quantity_pred"], 10.0)
    assert total["revenue_pred"].isna().all(), total.to_string()


# --- ML-31 : semaines de 7 jours --------------------------------------------------------------------------------

def _two_weeks():
    """Une série, une origine, h = 1..14 : +10 sur la 1re semaine, -10 sur la 2e (erreur de bloc nulle)."""
    y = np.full(14, 5.0)
    p = y.copy()
    p[0] += 10
    p[7] -= 10
    return pd.DataFrame({"series_key": "S1 / P1", "origin": START, "h": np.arange(1, 15), "y_true": y, "y_pred": p})


@known_defect("ML-31", "selection.metrics : bloc de 14 jours appelé semaine")
def test_ml31_selection_weekly_wape_uses_7_day_weeks():
    from src.forecasting.selection import metrics
    assert metrics(_two_weeks())["weekly_WAPE"] == pytest.approx(20 / 70)


@known_defect("ML-31", "metrics.summarize : bloc de 14 jours appelé semaine")
def test_ml31_summarize_weekly_wape_uses_7_day_weeks():
    from src.evaluation.metrics import summarize
    assert summarize(_two_weeks())["weekly_WAPE"] == pytest.approx(20 / 70)
