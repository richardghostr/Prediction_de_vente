"""M04-L00 : défauts ML reproduits sur données synthétiques (comportement attendu, xfail strict).

Aucun accès à `workspaces/`, `models/` ou `reports/` : panneaux générés en mémoire, graine fixe.
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.features.build import FeatureSpec
from src.models.baselines import SeasonalNaiveForecaster, WeekdayMeanForecaster
from src.models.global_gbm import GlobalGBMForecaster
from src.models.train import select_model
from m04_defects import KNOWN_DEFECTS, RESOLVED_DEFECTS, known_defect

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "performance"))
import m04_synth  # noqa: E402


def _panel(n_series: int = 6, days: int = 300, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = pd.date_range("2024-01-01", periods=days, freq="D")
    rows = []
    for i in range(n_series):
        lam = 5 + 3 * np.sin(2 * np.pi * d.dayofweek / 7) + i
        rows.append(pd.DataFrame({"date": d, "store_id": f"S{i % 2}", "product_id": f"P{i}",
                                  "quantity": rng.poisson(np.clip(lam, 0.1, None)).astype(float),
                                  "price": 10.0, "on_promo": 0.0}))
    return pd.concat(rows, ignore_index=True)


def _spec(h: int) -> FeatureSpec:
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [7, 14], [7, 28],
                       False, "FR", ["price"])


def _gbm(h: int) -> GlobalGBMForecaster:
    return GlobalGBMForecaster(_spec(h), {"params": {"n_estimators": 40}}, inner_holdout_days=28)


def _unknown_future(df: pd.DataFrame) -> pd.DataFrame:
    last = df["date"].max()
    return pd.DataFrame({"date": [last + pd.Timedelta(days=k) for k in range(1, 8)], "store_id": "S9",
                         "product_id": "PX", "quantity": np.nan, "price": 10.0, "on_promo": 0.0})


_CFG = SimpleNamespace(selection_metric="weekly_WAPE", selection_tolerance=0.01, selection_relative=True,
                       complexity_order=["naive", "seasonal_naive", "lightgbm"], selection_reference="lightgbm",
                       selection_reference_margin=0.25)


def _scores(**kw):
    return {k: {"overall": {"weekly_WAPE": v}} for k, v in kw.items()}


# --- ML-03 -------------------------------------------------------------------------------------------------

@known_defect("ML-03", "un score NaN ne doit jamais gagner la sélection")
def test_ml03_nan_score_never_wins():
    s = select_model(_scores(naive=float("nan"), seasonal_naive=0.5, lightgbm=0.4), _CFG)
    assert s["best_score_model"] == "lightgbm"


@known_defect("ML-03", "aucun score défini : la raison ne doit pas annoncer « nan » comme meilleur score")
def test_ml03_all_undefined_reason_is_explicit():
    s = select_model(_scores(naive=float("nan"), seasonal_naive=float("nan"), lightgbm=float("nan")), _CFG)
    assert "(nan)" not in s["reason"]


def test_ml03_defined_scores_unchanged():
    """Non-régression : avec des scores définis, la règle actuelle reste celle documentée."""
    s = select_model(_scores(naive=0.6, seasonal_naive=0.5, lightgbm=0.4), _CFG)
    assert s["best_score_model"] == "lightgbm" and s["selected"] == "lightgbm"


# --- ML-04 -------------------------------------------------------------------------------------------------

def test_ml04_gbm_horizon_14_trains():
    """Volet caractéristiques de ML-04 résolu en L04 (non-régression) ; précision au-delà de 7 jours : L08."""
    try:
        _gbm(14).fit(_panel())
        ok = True
    except KeyError:            # store_dow_8 absent (aggregates limité à h ≤ 7)
        ok = False
    assert ok


def test_ml04_gbm_horizon_7_trains():
    m = _gbm(7).fit(_panel())
    p = m.predict(_panel(), _unknown_future(_panel()).assign(store_id="S0", product_id="P0"))
    assert len(p) == 7 and np.isfinite(p.to_numpy()).all()


# --- ML-05 -------------------------------------------------------------------------------------------------

@known_defect("ML-05", "seasonal_naive : série inconnue → zéro silencieux")
def test_ml05_seasonal_naive_unknown_series_not_silent_zero():
    df = _panel()
    p = SeasonalNaiveForecaster(_spec(7)).predict(df, _unknown_future(df))
    assert not (p.fillna(-1) == 0).all()


@known_defect("ML-05", "weekday_mean : série inconnue → zéro silencieux")
def test_ml05_weekday_mean_unknown_series_not_silent_zero():
    df = _panel()
    p = WeekdayMeanForecaster(_spec(7)).fit(df).predict(df, _unknown_future(df))
    assert not (p.fillna(-1) == 0).all()


# --- ML-07 -------------------------------------------------------------------------------------------------

@known_defect("ML-07", "LightGBM : eval_set déprécié")
def test_ml07_no_lightgbm_deprecation_warning():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _gbm(7).fit(_panel())
    assert not [w for w in caught if "eval_set" in str(w.message)]


# --- Générateur et protocole -------------------------------------------------------------------------------

def test_generator_is_deterministic():
    a, ta = m04_synth.company(m04_synth.DEV_SEED, days=160, series_per_profile=1)
    b, tb = m04_synth.company(m04_synth.DEV_SEED, days=160, series_per_profile=1)
    pd.testing.assert_frame_equal(a, b)
    assert ta == tb
    c, _ = m04_synth.company(m04_synth.DEV_SEED + 1, days=160, series_per_profile=1)
    assert not a["quantity"].equals(c["quantity"])


def test_generator_values_are_valid():
    df, truth = m04_synth.company(m04_synth.DEV_SEED, days=160, series_per_profile=1)
    q = df["quantity"].to_numpy(float)
    assert np.isfinite(q).all() and (q >= 0).all()
    assert set(truth.values()) <= set(m04_synth.PROFILES)
    view = m04_synth.engine_view(df)
    assert "stock" not in view.columns
    assert view.loc[df["stock"] <= 0, "quantity"].isna().all()


def test_final_seeds_sealed():
    """Protocole : le banc de développement n'utilise jamais les graines du jeu final (scellé jusqu'à L11)."""
    src = (ROOT / "tests" / "performance" / "benchmark_m04_reference.py").read_text(encoding="utf-8")
    assert "FINAL_SEEDS" not in src
    for seed in m04_synth.FINAL_SEEDS:
        assert str(seed) not in src
    assert m04_synth.DEV_SEED not in m04_synth.FINAL_SEEDS


# --- Traçabilité -------------------------------------------------------------------------------------------

def test_registry_matches_document():
    doc = (ROOT / "docs" / "module_04" / "REGISTRE_DEFAUTS_ML.md").read_text(encoding="utf-8")
    cited = set(re.findall(r"\bML-\d{2}\b", doc))
    assert set(KNOWN_DEFECTS) | set(RESOLVED_DEFECTS) <= cited
    assert cited <= set(KNOWN_DEFECTS) | set(RESOLVED_DEFECTS)


def test_test_proofs_are_used():
    src = "".join(p.read_text(encoding="utf-8") for p in sorted(Path(__file__).parent.glob("test_m04_*.py")))
    used = set(re.findall(r'known_defect\("(ML-\d{2})"', src))
    expected = {k for k, d in KNOWN_DEFECTS.items() if d.proof == "test"}
    assert used == expected
