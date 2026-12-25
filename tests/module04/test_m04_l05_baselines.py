"""M04-L05 : baselines, replis (cold start), modèles statistiques et migration LightGBM.

Données synthétiques en mémoire, graine fixe. Les tests marqués `known_defect` expriment le comportement attendu d'un
défaut reproduit avant correction (xfail strict).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features.build import FeatureSpec
from src.models.baselines import ETSForecaster, NaiveForecaster, SeasonalNaiveForecaster, WeekdayMeanForecaster
from src.models.global_gbm import GlobalGBMForecaster
from m04_defects import known_defect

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

@known_defect("ML-25", "seasonal_naive : aux horizons > 7, la dernière semaine observable avant l'origine")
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


@known_defect("ML-25", "weekday_mean : aux horizons > 7, les 4 dernières semaines observables avant l'origine")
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


@known_defect("ML-25", "seasonal_naive : un même jour de semaine inconnu n'est pas remplacé par la dernière vente")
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
    hist = _series("S1", "P1", _weekly(300)).pipe(lambda d: pd.concat([d, d.assign(store_id="S2")],
                                                                    ignore_index=True))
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


@known_defect("ML-05", "naive : série sans aucun jour observé → repli déclaré ou abstention, jamais 0 silencieux")
def test_ml05_naive_series_without_history_not_silent_zero():
    hist = _with_new_series()
    fut = _future(hist, 7)
    p = NaiveForecaster(_spec()).predict(hist, fut)
    new = (fut["product_id"] == "PNEW").to_numpy()
    assert not (p[new].fillna(-1) == 0).any()


@known_defect("ML-05", "repli : même produit dans les autres magasins de l'espace, méthode et source tracées")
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


@known_defect("ML-05", "nouveau produit sans référence : abstention, jamais une part des ventes du magasin")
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


@known_defect("ML-05", "LightGBM : série sans jour observé → repli déclaré (plus de fillna(0) final)")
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


@known_defect("ML-05", "le backtest compte les abstentions et les replis, sans retirer de ligne")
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

@known_defect("ML-26", "ETS : pas d'ajustement sur une fenêtre surtout interpolée ; repli tracé")
def test_ets_needs_enough_observed_days():
    v = np.full(60, np.nan)
    v[::10] = 5.0                                          # 6 jours observés sur 60
    hist = pd.concat([_series("S1", "P1", v), _series("S2", "P1", _weekly(60))], ignore_index=True)
    fut = _future(hist, 7, [["S1", "P1"]])
    m = ETSForecaster(_spec(), {"n_jobs": 1})
    m.predict(hist, fut)
    fb = _fb(m, fut)
    assert (fb["fallback_method"] != "modele").all() and fb["fallback_motif"].str.contains("observ").all()


@known_defect("ML-26", "ETS : un échec d'ajustement est tracé, pas remplacé en silence")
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
