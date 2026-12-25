"""M04-L05 : baselines, replis (cold start), modèles statistiques et migration LightGBM.

Données synthétiques en mémoire, graine fixe. Les tests ML-05, ML-07, ML-25 et ML-26 étaient marqués `known_defect`
(xfail strict) au commit 83e6e7a, avant correction ; ils sont devenus des non-régressions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureSpec
from src.models.baselines import ETSForecaster, NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster
from src.models.global_gbm import GlobalGBMForecaster

HORIZONS = (7, 14, 28, 90)
START = pd.Timestamp("2024-01-01")


def _spec(h: int = 7) -> FeatureSpec:
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [max(7, h)],
                       [7, 28], False, "FR", ["price"])


def _series(store, product, values, start=START) -> pd.DataFrame:
    values = np.asarray(values, float)
    return pd.DataFrame({"date": pd.date_range(start, periods=len(values)), "store_id": store, "product_id": product,
                         "quantity": values, "price": 10.0, "on_promo": 0.0})


def _future(history: pd.DataFrame, h: int, keys=None) -> pd.DataFrame:
    o = history["date"].max()
    keys = keys if keys is not None else history[["store_id", "product_id"]].drop_duplicates().values.tolist()
    rows = [{"date": o + pd.Timedelta(days=k), "store_id": s, "product_id": p, "price": 10.0, "on_promo": 0.0}
            for s, p in keys for k in range(1, h + 1)]
    return pd.DataFrame(rows)


def _weekly(n_days: int = 200, seed: int = 0) -> np.ndarray:
    """Profil hebdomadaire net + bruit : chaque jour de semaine a un niveau distinct."""
    rng = np.random.default_rng(seed)
    base = np.array([2.0, 3.0, 5.0, 7.0, 11.0, 13.0, 17.0])
    return base[np.arange(n_days) % 7] + rng.integers(0, 2, n_days)


def _fb(model, future):
    fb = getattr(model, "last_fallback", None)
    assert fb is not None, "le modèle ne déclare pas la méthode utilisée pour chaque ligne"
    return fb.reindex(future.index)


# --- ML-25 : seasonal_naive / weekday_mean aux horizons longs -------------------------------------------------

@pytest.mark.parametrize("h", (14, 28, 90))
def test_seasonal_naive_long_horizon_uses_last_available_week(h):
    hist = _series("S1", "P1", _weekly(200))
    fut = _future(hist, h)
    p = SeasonalNaiveForecaster(_spec(h)).predict(hist, fut)
    y = hist.set_index("date")["quantity"]
    o = hist["date"].max()
    hh = (fut["date"] - o).dt.days.to_numpy()
    expected = [y[t - pd.Timedelta(days=7 * -(-k // 7))] for t, k in zip(fut["date"], hh)]
    assert np.allclose(p.to_numpy(), expected)


@pytest.mark.parametrize("h", (14, 28))
def test_weekday_mean_long_horizon_uses_last_available_weeks(h):
    hist = _series("S1", "P1", _weekly(200))
    fut = _future(hist, h)
    p = WeekdayMeanForecaster(_spec(h)).predict(hist, fut)
    y = hist.set_index("date")["quantity"]
    o = hist["date"].max()
    out = []
    for t in fut["date"]:
        k0 = -(-int((t - o).days) // 7)
        out.append(np.mean([y[t - pd.Timedelta(days=7 * k)] for k in range(k0, k0 + 4)]))
    assert np.allclose(p.to_numpy(), out)


def test_seasonal_naive_unknown_same_weekday_uses_previous_observed_week():
    v = _weekly(100)
    hist = _series("S1", "P1", v)
    o = hist["date"].max()
    t = o + pd.Timedelta(days=1)
    hist.loc[hist["date"] == t - pd.Timedelta(days=7), "quantity"] = np.nan     # t − 7 inconnu
    fut = _future(hist, 1)
    p = SeasonalNaiveForecaster(_spec(7)).predict(hist, fut)
    assert p.iloc[0] == hist.set_index("date")["quantity"][t - pd.Timedelta(days=14)]


def test_seasonal_naive_short_horizon_unchanged():
    hist = _series("S1", "P1", _weekly(100))
    fut = _future(hist, 7)
    p = SeasonalNaiveForecaster(_spec(7)).predict(hist, fut)
    y = hist.set_index("date")["quantity"]
    assert np.allclose(p.to_numpy(), [y[t - pd.Timedelta(days=7)] for t in fut["date"]])


@pytest.mark.parametrize("h", HORIZONS)
@pytest.mark.parametrize("cls", (NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster))
def test_baselines_never_read_after_origin(cls, h):
    one = _series("S1", "P1", _weekly(300))
    hist = pd.concat([one, one.assign(store_id="S2")], ignore_index=True)
    o = hist["date"].min() + pd.Timedelta(days=200)
    past = hist[hist["date"] <= o]
    fut = _future(past, h)
    a = cls(_spec(h)).fit(past).predict(past, fut)
    leaked = hist.copy()
    leaked.loc[leaked["date"] > o, "quantity"] *= 9                 # un futur différent, jamais transmis
    b = cls(_spec(h)).fit(past).predict(leaked[leaked["date"] <= o], fut)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    assert np.isfinite(a.to_numpy()).all() and (a.to_numpy() >= 0).all()


# --- ML-05 : séries sans historique, replis, abstention --------------------------------------------------------

def _with_new_series(values_new=None, n=120):
    """S1/P1 et S2/P1 observés ; S3/P1 (même produit, nouveau magasin) et S1/PNEW (nouveau produit) existent à
    l'origine mais sans aucun jour observé."""
    a = _series("S1", "P1", np.full(n, 6.0))
    b = _series("S2", "P1", np.full(n, 8.0))
    c = _series("S3", "P1", np.full(10, np.nan), start=START + pd.Timedelta(days=n - 10))
    d = _series("S1", "PNEW", np.full(10, np.nan), start=START + pd.Timedelta(days=n - 10))
    return pd.concat([a, b, c, d], ignore_index=True)


def test_ml05_naive_series_without_history_not_silent_zero():
    hist = _with_new_series()
    fut = _future(hist, 7)
    p = NaiveForecaster(_spec()).predict(hist, fut)
    new = (fut["product_id"] == "PNEW").to_numpy()
    assert not (p[new].fillna(-1) == 0).any()


@pytest.mark.parametrize("cls", (NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster, ETSForecaster))
def test_ml05_fallback_same_product_other_stores(cls):
    hist = _with_new_series()
    fut = _future(hist, 7)
    m = cls(_spec(), {"n_jobs": 1}).fit(hist)
    p = m.predict(hist, fut)
    s3 = (fut["store_id"] == "S3").to_numpy()
    fb = _fb(m, fut)
    assert np.allclose(p[s3], 7.0)                                 # médiane des niveaux de S1/P1 (6) et S2/P1 (8)
    assert (fb.loc[s3, "fallback_method"] == "meme_produit_autres_magasins").all()
    assert fb.loc[s3, "fallback_source"].str.contains("2 série").all()


@pytest.mark.parametrize("cls", (NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster, ETSForecaster))
def test_ml05_new_product_without_reference_abstains(cls):
    hist = _with_new_series()
    fut = _future(hist, 7)
    m = cls(_spec(), {"n_jobs": 1}).fit(hist)
    p = m.predict(hist, fut)
    new = (fut["product_id"] == "PNEW").to_numpy()
    assert p[new].isna().all()
    fb = _fb(m, fut)
    assert (fb.loc[new, "fallback_method"] == "abstention").all() and fb.loc[new, "fallback_motif"].notna().all()


def test_ml05_lightgbm_series_without_history_declared():
    rng = np.random.default_rng(0)
    base = pd.concat([_series(f"S{i % 2}", f"P{i}", rng.poisson(5, 200)) for i in range(6)], ignore_index=True)
    m = GlobalGBMForecaster(_spec(), {"params": {"n_estimators": 30}, "n_jobs": 1}, inner_holdout_days=28).fit(base)
    new = _series("S0", "P0", np.full(5, np.nan), start=START + pd.Timedelta(days=195)).assign(store_id="S9")
    hist = pd.concat([base, new], ignore_index=True)
    fut = _future(hist, 7)
    p = m.predict(hist, fut)
    fb = _fb(m, fut)
    s9 = (fut["store_id"] == "S9").to_numpy()
    assert (fb.loc[s9, "fallback_method"] == "meme_produit_autres_magasins").all()
    assert (fb.loc[~s9, "fallback_method"] == "modele").all()
    assert np.isfinite(p[~s9]).all()


def test_ml05_backtest_counts_abstentions_and_fallbacks():
    from src.evaluation.backtest import backtest
    n = 160
    a = _series("S1", "P1", np.full(n, 6.0))
    b = _series("S2", "P1", np.full(n, 8.0))
    late = _series("S1", "PNEW", np.r_[np.full(30, np.nan), np.full(20, 4.0)], start=START + pd.Timedelta(days=n - 50))
    panel = pd.concat([a, b, late], ignore_index=True)
    o = START + pd.Timedelta(days=n - 21)                  # PNEW existe à l'origine, sans jour observé
    res = backtest(NaiveForecaster(_spec()), panel, [o], 7, panel["date"].max(), _spec())
    assert len(res) == 3 * 7                               # aucune ligne retirée
    assert "fallback_method" in res
    assert (res.loc[res["series_key"] == "S1 / PNEW", "fallback_method"] == "abstention").all()
    assert res.attrs["fallback"]["abstention"] == 7


def test_justified_zero_is_kept():
    hist = _series("S1", "P1", np.zeros(90))
    fut = _future(hist, 7)
    for cls in (NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster):
        p = cls(_spec()).fit(hist).predict(hist, fut)
        assert (p == 0).all()


def test_missing_last_day_is_not_a_zero():
    v = np.full(60, 5.0)
    v[-1] = np.nan
    hist = _series("S1", "P1", v)
    p = NaiveForecaster(_spec()).predict(hist, _future(hist, 3))
    assert (p == 5.0).all()


# --- ML-26 : ETS ------------------------------------------------------------------------------------------

def test_ets_needs_enough_observed_days():
    v = np.full(60, np.nan)
    v[::10] = 5.0                                          # 6 jours observés sur 60
    hist = pd.concat([_series("S1", "P1", v), _series("S2", "P1", _weekly(60))], ignore_index=True)
    fut = _future(hist, 7, [["S1", "P1"]])
    m = ETSForecaster(_spec(), {"n_jobs": 1})
    m.predict(hist, fut)
    fb = _fb(m, fut)
    assert (fb["fallback_method"] != "modele").all() and fb["fallback_motif"].str.contains("observ").all()


def test_ets_failure_is_traced(monkeypatch):
    import src.models.baselines as bl
    monkeypatch.setattr(bl, "_ets_forecast", lambda y, steps: None)
    hist = _series("S1", "P1", _weekly(120))
    fut = _future(hist, 7)
    m = ETSForecaster(_spec(), {"n_jobs": 1})
    p = m.predict(hist, fut)
    fb = _fb(m, fut)
    assert (fb["fallback_method"] != "modele").all() and fb["fallback_motif"].str.contains("ajustement").all()
    assert np.isfinite(p).all()


# --- ML-25 / ML-26 : ETS aux horizons longs, sans fuite ---------------------------------------------------------

@pytest.mark.parametrize("h", HORIZONS)
def test_ets_horizons_finite_non_negative_and_no_leak(h):
    full = _series("S1", "P1", _weekly(400))
    o = full["date"].min() + pd.Timedelta(days=300)
    past = full[full["date"] <= o]
    fut = _future(past, h)
    m = ETSForecaster(_spec(h), {"n_jobs": 1})
    a = m.predict(past, fut)
    assert (_fb(m, fut)["fallback_method"] == "modele").all()
    leaked = full.copy()
    leaked.loc[leaked["date"] > o, "quantity"] = 1e6               # un futur absurde, transmis à tort
    b = ETSForecaster(_spec(h), {"n_jobs": 1}).predict(leaked, fut)  # le modèle doit l'ignorer (≤ origine)
    assert np.allclose(a.to_numpy(), b.to_numpy())
    assert np.isfinite(a.to_numpy()).all() and (a.to_numpy() >= 0).all()


def test_ets_unknown_days_are_not_zero_demand():
    v = _weekly(200).astype(float) + 20
    gaps = v.copy()
    gaps[50:70] = np.nan                                           # 20 jours inconnus (fermeture)
    zeros = v.copy()
    zeros[50:70] = 0.0                                             # 20 jours de ventes nulles observées
    fut = _future(_series("S1", "P1", v), 7)
    p_gap = ETSForecaster(_spec(), {"n_jobs": 1}).predict(_series("S1", "P1", gaps), fut)
    p_zero = ETSForecaster(_spec(), {"n_jobs": 1}).predict(_series("S1", "P1", zeros), fut)
    assert not np.allclose(p_gap.to_numpy(), p_zero.to_numpy())


def test_baselines_read_history_only_up_to_origin_even_if_given_more():
    full = _series("S1", "P1", _weekly(200))
    o = full["date"].min() + pd.Timedelta(days=150)
    fut = _future(full[full["date"] <= o], 7)
    for cls in (NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster):
        a = cls(_spec()).predict(full[full["date"] <= o], fut)
        b = cls(_spec()).predict(full.assign(quantity=full["quantity"].where(full["date"] <= o, 999.0)), fut)
        assert np.array_equal(a.to_numpy(), b.to_numpy()), cls.name


# --- ML-05 : niveau de repli -----------------------------------------------------------------------------------

def test_fallback_level_ignores_unknown_days():
    from src.forecasting import fallback as fb
    v = np.full(56, np.nan)
    v[::7] = 5.0                                                   # 8 jours observés à 5, le reste inconnu
    hist = _series("S1", "P1", v)
    fut = _future(hist, 3)
    p, t = fb.resolve(hist, fut, np.ones(len(fut), bool), ["store_id", "product_id"], "date", "quantity", "test")
    assert np.allclose(p, 5.0) and (t["fallback_method"] == fb.OWN).all()


def test_fallback_never_borrows_another_product_of_the_store():
    hist = pd.concat([_series("S1", "P1", np.full(90, 50.0)),
                      _series("S1", "PNEW", np.full(5, np.nan), start=START + pd.Timedelta(days=85))],
                     ignore_index=True)
    fut = _future(hist, 7)
    m = NaiveForecaster(_spec())
    p = m.predict(hist, fut)
    new = (fut["product_id"] == "PNEW").to_numpy()
    assert p[new].isna().all() and (_fb(m, fut).loc[new, "fallback_method"] == "abstention").all()
    assert np.allclose(p[~new], 50.0)


def test_short_history_uses_series_level_with_trace():
    v = np.full(20, np.nan)
    v[-9:] = 3.0                                                   # 9 jours observés, pas de même jour de semaine
    hist = _series("S1", "P1", v)                                  # à 4 semaines pour les jours lointains
    fut = _future(hist, 28)
    m = SeasonalNaiveForecaster(_spec(28))
    p = m.predict(hist, fut)
    assert np.isfinite(p).all() and np.allclose(p, 3.0)
    assert set(_fb(m, fut)["fallback_method"]) <= {"modele", "historique_serie"}


# --- Ensemble, métriques, population commune ------------------------------------------------------------------

def test_ensemble_abstains_when_a_member_abstains():
    from src.models.ensemble import EnsembleForecaster
    hist = _with_new_series()
    fut = _future(hist, 7)
    ens = EnsembleForecaster(_spec(), {"members": ["naive", "weekday_mean"]},
                             members={"naive": NaiveForecaster(_spec()),
                                      "weekday_mean": WeekdayMeanForecaster(_spec())})
    p = ens.predict(hist, fut)
    new = (fut["product_id"] == "PNEW").to_numpy()
    s3 = (fut["store_id"] == "S3").to_numpy()
    fbk = _fb(ens, fut)
    assert p[new].isna().all() and (fbk.loc[new, "fallback_method"] == "abstention").all()
    assert np.allclose(p[s3], 7.0) and (fbk.loc[s3, "fallback_method"] == "repli_membre").all()
    assert (fbk.loc[~new & ~s3, "fallback_method"] == "modele").all()


def test_summarize_counts_abstentions_without_scoring_them():
    from src.evaluation.metrics import summarize
    p = pd.DataFrame({"series_key": ["a"] * 4, "origin": [1] * 4, "y_true": [1.0, 2.0, 3.0, np.nan],
                      "y_pred": [1.0, 2.0, np.nan, 5.0]})
    s = summarize(p)
    assert s["n"] == 2 and s["abstentions"] == 1 and s["WAPE"] == 0.0


def test_common_population_is_shared_by_all_candidates():
    from src.models.train import _common_rows
    base = pd.DataFrame({"origin": [1, 1, 1], "series_key": ["a", "b", "c"], "h": [1, 1, 1],
                         "y_true": [1.0, 1.0, np.nan]})
    preds = {"m1": base.assign(y_pred=[1.0, 2.0, 3.0]), "m2": base.assign(y_pred=[1.0, np.nan, 3.0])}
    c = _common_rows(preds)
    assert c["m1"].tolist() == [True, False, False] and c["m2"].tolist() == [True, False, False]


# --- ML-27 : processus ETS bornés par la RAM -------------------------------------------------------------------

def test_ets_workers_bounded_by_available_memory(monkeypatch):
    import src.utils.memory as mem
    from src.models.baselines import ETS_RAM_RESERVE_MIB, ETS_WORKER_MIB, ets_workers
    mib = 2 ** 20
    assert ets_workers(-1, 500, available=(ETS_RAM_RESERVE_MIB + 3 * ETS_WORKER_MIB + 1) * mib) == min(3, _cpus())
    assert ets_workers(-1, 500, available=512 * mib) == 1
    assert ets_workers(8, 2, available=64 * 1024 * mib) == 2          # jamais plus que de séries
    monkeypatch.setattr(mem, "available_bytes", lambda: None)
    assert ets_workers(-1, 500) <= 2                                # RAM non mesurable : prudence


def _cpus():
    import os
    return os.cpu_count() or 1


# --- ML-07 : migration eval_set → eval_X / eval_y -------------------------------------------------------------

def _gbm_panel():
    rng = np.random.default_rng(7)
    return pd.concat([_series(f"S{i % 3}", f"P{i}", rng.poisson(4 + i % 5, 220)) for i in range(9)],
                     ignore_index=True)


def test_ml07_eval_xy_identical_to_legacy_eval_set(monkeypatch):
    import warnings as w
    import src.models.lgb_compat as compat
    panel = _gbm_panel()
    params = {"params": {"n_estimators": 400, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 20},
              "n_jobs": 1}
    with w.catch_warnings(record=True) as caught:
        w.simplefilter("always")
        new = GlobalGBMForecaster(_spec(), params, inner_holdout_days=28).fit(panel)
    assert not [x for x in caught if "eval_set" in str(x.message)]
    monkeypatch.setattr(compat, "supports_eval_xy", lambda est: False)   # ancienne forme, toujours acceptée
    with w.catch_warnings(record=True) as caught_old:
        w.simplefilter("always")
        old = GlobalGBMForecaster(_spec(), params, inner_holdout_days=28).fit(panel)
    assert [x for x in caught_old if "eval_set" in str(x.message)]       # l'avertissement n'est pas masqué
    assert new.best_iteration == old.best_iteration
    fut = _future(panel, 7)
    assert np.allclose(new.predict(panel, fut), old.predict(panel, fut), rtol=0, atol=1e-9)


def test_ml07_compat_falls_back_for_older_lightgbm():
    from src.models.lgb_compat import eval_kwargs

    class Old:
        def fit(self, X, y, eval_set=None, eval_sample_weight=None):
            pass
    assert eval_kwargs(Old(), "X", "y") == {"eval_set": [("X", "y")]}
    assert eval_kwargs(Old(), "X", "y", "w") == {"eval_set": [("X", "y")], "eval_sample_weight": ["w"]}


# --- Production : abstention signalée, jamais un 0 --------------------------------------------------------------

def test_forecast_removes_abstained_series_with_warning(tmp_path):
    from conftest import write_config
    from src.config import load_config
    from src.inference.predict import forecast
    cfg = load_config(write_config(tmp_path))
    hist = _with_new_series()
    run = {"run_id": "l05", "selected": "naive", "spec": {"horizon": 7, "lags": [7], "windows": [7]},
           "periods": {"validation": ["2024-01-01", "2024-04-29"]}}
    res = forecast(hist, 14, cfg=cfg, model=NaiveForecaster(_spec()), run=run)
    per = res.per_series
    assert not (per["product_id"] == "PNEW").any()
    assert per["quantity_pred"].notna().all() and np.allclose(per.loc[per["store_id"] == "S3", "quantity_pred"], 7.0)
    assert res.model_info["abstained_series"] == ["S1 / PNEW"]
    assert res.model_info["fallback"]["abstention"] == 14
    assert any("Aucune prévision" in x for x in res.warnings)
    assert any("repli" in x for x in res.warnings)


def test_short_horizon_cut_recomputes_fallback_report(tmp_path):
    """Le découpage d'une prévision longue (service) redonne les décomptes d'un calcul direct."""
    from conftest import write_config
    from src.config import load_config
    from src.inference.predict import fallback_report, forecast
    cfg = load_config(write_config(tmp_path))
    hist = _with_new_series()
    run = {"run_id": "l05", "selected": "naive", "spec": {"horizon": 7, "lags": [7], "windows": [7]},
           "periods": {"validation": ["2024-01-01", "2024-04-29"]}}
    long = forecast(hist, 14, cfg=cfg, model=NaiveForecaster(_spec()), run=run)
    short = forecast(hist, 7, cfg=cfg, model=NaiveForecaster(_spec()), run=run)
    cut = long.per_series[long.per_series["h"] <= 7]
    ab = long.model_info["abstained_series"]
    counts, warns = fallback_report(cut["fallback_method"], len(ab) * 7, ab)
    assert counts == short.model_info["fallback"] and warns == short.model_info["fallback_warnings"]
