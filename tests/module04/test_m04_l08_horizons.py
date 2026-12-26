"""M04-L08 : multi-horizons et hiérarchies.

Données synthétiques en mémoire, graine fixe. Les tests des défauts ML-28 à ML-31 étaient marqués `known_defect`
(xfail strict) au commit 31aee5e (protocole L08), avant correction ; ils sont devenus des non-régressions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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


def test_ml28_fallback_never_counts_reinjected_days_as_observed(cfg):
    per = _forecast(cfg, _with_cold_series(), 14, NaiveForecaster(_spec())).per_series
    cold = per[(per["store_id"] == "S3") & (per["product_id"] == "P1")].sort_values("h")
    assert len(cold) == 14
    assert set(cold["fallback_method"]) == {fb.SAME_PRODUCT}, cold[["h", "fallback_method"]].to_string()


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


def test_ml31_selection_weekly_wape_uses_7_day_weeks():
    from src.forecasting.selection import metrics
    assert metrics(_two_weeks())["weekly_WAPE"] == pytest.approx(20 / 70)


def test_ml31_summarize_weekly_wape_uses_7_day_weeks():
    from src.evaluation.metrics import summarize
    assert summarize(_two_weeks())["weekly_WAPE"] == pytest.approx(20 / 70)


# --- Stratégies × horizons ----------------------------------------------------------------------------------------

HORIZONS = (7, 14, 28, 90)
STRATEGIES = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "ensemble")


def _panel(days=260, seed=11):
    """Deux magasins (S1, S3) × trois produits, profil hebdomadaire, prix connus."""
    rng = np.random.default_rng(seed)
    week = np.array([3.0, 4.0, 5.0, 6.0, 9.0, 12.0, 8.0])
    parts = []
    for s in ("S1", "S3"):
        for i, prod in enumerate(("P1", "P3", "P4")):
            parts.append(_series(s, prod, rng.poisson(week[np.arange(days) % 7] * (1 + 0.3 * i)), price=5.0 + i))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def models():
    from src.models.baselines import SeasonalNaiveForecaster, WeekdayMeanForecaster
    from src.models.ensemble import EnsembleForecaster
    from src.models.global_gbm import GlobalGBMForecaster
    panel = _panel()
    gbm = GlobalGBMForecaster(_spec(), {"params": {"n_estimators": 60, "learning_rate": 0.1, "num_leaves": 7,
                                                   "min_child_samples": 20}, "n_jobs": 1},
                              inner_holdout_days=28).fit(panel)
    out = {"naive": NaiveForecaster(_spec()), "seasonal_naive": SeasonalNaiveForecaster(_spec()),
           "weekday_mean": WeekdayMeanForecaster(_spec(), {"weeks": 4}),
           "ets": ETSForecaster(_spec(), {"n_jobs": 1}), "lightgbm": gbm}
    ens = EnsembleForecaster(_spec(), {"members": ["weekday_mean", "ets", "lightgbm"]})
    ens.members = {m: out[m] for m in ens.member_names}
    out["ensemble"] = ens
    return panel, out


@pytest.mark.parametrize("name", STRATEGIES)
def test_each_strategy_covers_each_horizon_and_short_is_prefix(cfg, models, name):
    panel, ms = models
    long = _forecast(cfg, panel, 90, ms[name]).per_series
    recursive = name in ("lightgbm", "ensemble")
    for h in HORIZONS:
        res = _forecast(cfg, panel, h, ms[name])
        per = res.per_series
        days = per.groupby(["store_id", "product_id"])["h"].apply(sorted)
        assert days.map(lambda x: x == list(range(1, h + 1))).all()
        assert per["quantity_pred"].notna().all() and (per["quantity_pred"] >= 0).all()
        cut = long[long["h"] <= h].sort_values(["store_id", "product_id", "h"])
        np.testing.assert_allclose(per.sort_values(["store_id", "product_id", "h"])["quantity_pred"].to_numpy(),
                                   cut["quantity_pred"].to_numpy(), rtol=1e-9, atol=1e-9)
        assert res.model_info["strategy"] == ("récursive par blocs de 7 jours" if recursive and h > 7
                                              else "directe depuis l'origine")
        if h > 7:
            assert any(res.model_info["strategy"] in w for w in res.warnings)


@pytest.mark.parametrize("name", ("seasonal_naive", "ets", "lightgbm", "ensemble"))
def test_future_values_have_no_effect_on_any_horizon(models, name):
    """Changer les ventes et les prix APRÈS l'origine ne change aucune prévision, à 7 comme à 90 jours."""
    from src.evaluation.backtest import backtest
    from src.inference.predict import predict_path
    panel, ms = models
    m = ms[name]
    o = panel["date"].max() - pd.Timedelta(days=90)
    other = panel.copy()
    after = other["date"] > o
    other.loc[after, "quantity"] = other.loc[after, "quantity"] * 3 + 7
    other.loc[after, "price"] = 99.0
    run = lambda p: backtest(m, p, [o], 90, p["date"].max(), _spec(),         # noqa: E731
                             predictor=lambda hist, fut: predict_path(m, hist, fut, 7)[0])
    a, b = run(panel), run(other)
    assert len(a) == 6 * 90
    np.testing.assert_array_equal(a["y_pred"].to_numpy(), b["y_pred"].to_numpy())


def test_recursive_new_product_keeps_level_anchored_on_real_observations(cfg, models):
    """Nouveau magasin d'un produit connu : repli « même produit » sur les 90 jours, niveau constant (ancré sur
    les ventes observées à la vraie origine, jamais sur les prévisions réinjectées)."""
    panel, ms = models
    o = panel["date"].max()
    new = _series("S4", "P1", np.full(5, np.nan), start=o - pd.Timedelta(days=4))
    per = _forecast(cfg, pd.concat([panel, new], ignore_index=True), 90, ms["lightgbm"]).per_series
    cold = per[per["store_id"] == "S4"]
    assert len(cold) == 90 and set(cold["fallback_method"]) == {fb.SAME_PRODUCT}
    assert cold["quantity_pred"].nunique() == 1


def test_abstention_is_never_a_zero_on_long_horizons(cfg, models):
    panel, ms = models
    o = panel["date"].max()
    new = _series("S1", "PNEW", np.full(5, np.nan), start=o - pd.Timedelta(days=4))
    res = _forecast(cfg, pd.concat([panel, new], ignore_index=True), 90, ms["lightgbm"])
    assert not (res.per_series["product_id"] == "PNEW").any()
    assert res.model_info["abstained_series"] == ["S1 / PNEW"]
    assert res.total["partial"].all() and (res.total["missing_contributions"] == 1).all()
    assert res.model_info["hierarchy"]["partial_by_abstention"] is True


# --- Fenêtres, semaines et mois -----------------------------------------------------------------------------------

def _preds(origin, horizon, n_series=3, err=None):
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)
    rows = []
    for k in range(n_series):
        y = np.full(horizon, 10.0)
        f = y + (err if err is not None else np.where(np.arange(horizon) % 2 == 0, 2.0, -1.0))
        rows.append(pd.DataFrame({"series_key": f"S1 / P{k}", "origin": origin, "date": dates,
                                  "h": np.arange(1, horizon + 1), "y_true": y, "y_pred": f,
                                  "fallback_method": "modele"}))
    return pd.concat(rows, ignore_index=True)


def test_months_of_different_lengths_and_partial_periods_are_counted():
    from src.evaluation.horizons import evaluate
    o = pd.Timestamp("2025-01-31")          # fenêtre 2025-02-01 … 2025-05-01 : février (28 j), mars (31), avril (30)
    r = evaluate(_preds(o, 90), 90)
    assert r["months"] == 3 * 3 and r["partial_months"] == 3          # 1er mai : mois partiel, exclu et compté
    assert r["weeks"] == 12 * 3 and r["partial_weeks"] == 3           # j85-90 : semaine partielle
    assert [b["band"] for b in r["bands"]] == ["J1-7", "J8-14", "J15-28", "J29-90"]
    assert r["bands"][-1]["h"] == [29, 90]
    assert r["status"] == "non évalué" and "origine" in r["motif"]    # une origine : jamais qualifié


def test_horizon_qualified_only_with_enough_origins_and_rows():
    from src.evaluation.horizons import evaluate
    os_ = [pd.Timestamp("2025-01-01") + pd.Timedelta(days=14 * k) for k in range(3)]
    p = pd.concat([_preds(o, 28, n_series=4) for o in os_], ignore_index=True)
    r = evaluate(p, 28)
    assert r["origins"] == 3
    j1 = r["bands"][0]                                                # 3 × 4 × 7 = 84 lignes < 200
    assert j1["status"] == "non évalué" and "ligne" in j1["motif"]
    big = pd.concat([_preds(o, 28, n_series=10) for o in os_], ignore_index=True)
    assert evaluate(big, 28)["status"] == "évalué"


def test_cumulative_error_is_not_the_weekly_error():
    from src.evaluation.horizons import evaluate
    p = _preds(pd.Timestamp("2025-01-05"), 14, n_series=1, err=np.r_[np.full(7, 3.0), np.full(7, -3.0)])
    r = evaluate(p, 14)
    assert r["cumulative_WAPE"] == pytest.approx(0.0) and r["weekly_WAPE"] == pytest.approx(42 / 140)


def test_qualification_uses_only_complete_windows_inside_the_period(models):
    from src.evaluation.horizons import qualify
    panel, ms = models
    end = panel["date"].max()
    origins = [end - pd.Timedelta(days=d) for d in (40, 33, 26, 19, 12)]
    q = qualify(ms["naive"], panel, origins, end, _spec(), 7, horizons=(7, 14, 28, 90))
    assert q["28"]["status"] == "non évalué" and "2 origine(s)" in q["28"]["motif"]
    assert q["90"]["status"] == "non évalué"
    assert q["14"]["origins"] == 4 and q["7"]["origins"] == 5


# --- Hiérarchie ---------------------------------------------------------------------------------------------------

def test_bottom_up_levels_are_coherent(cfg, models):
    from src.forecasting import hierarchy
    panel, ms = models
    res = _forecast(cfg, panel, 28, ms["ets"])
    per = res.per_series
    assert res.model_info["hierarchy"]["controles"]["ok"] is True
    kw = dict(date_col="date", series_cols=["store_id", "product_id"], qty_col="quantity_pred")
    ent = hierarchy.aggregate(per, level="entreprise", period="jour", **kw).set_index("debut")["quantite"]
    for level in ("produit", "magasin"):
        lv = hierarchy.aggregate(per, level=level, period="jour", **kw).groupby("debut")["quantite"].sum()
        np.testing.assert_allclose(lv.to_numpy(), ent.reindex(lv.index).to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(ent.to_numpy(), res.total.set_index("date")["quantity_pred"].reindex(ent.index))
    wk = hierarchy.aggregate(per, level="entreprise", period="semaine", origin=panel["date"].max(), **kw)
    assert len(wk) == 4 and wk["periode_complete"].all()
    assert wk["quantite"].sum() == pytest.approx(per["quantity_pred"].sum())


def test_partial_weeks_and_months_are_flagged():
    from src.forecasting import hierarchy
    p = _preds(pd.Timestamp("2025-01-31"), 10).assign(store_id="S1", product_id=lambda d: d["series_key"])
    kw = dict(date_col="date", series_cols=["store_id", "product_id"], qty_col="y_pred",
              origin=pd.Timestamp("2025-01-31"), last=pd.Timestamp("2025-02-10"))
    wk = hierarchy.aggregate(p, level="entreprise", period="semaine", **kw)
    assert list(wk["periode_complete"]) == [True, False] and list(wk["partiel"]) == [False, True]
    mo = hierarchy.aggregate(p, level="entreprise", period="mois", **kw)
    assert len(mo) == 1 and not mo["periode_complete"].iloc[0] and mo["partiel"].iloc[0]


def test_units_and_currencies_are_never_added_together():
    from src.forecasting import hierarchy
    p = _preds(pd.Timestamp("2025-01-31"), 7).assign(store_id="S1", product_id=lambda d: d["series_key"])
    p["unit"] = np.where(p["series_key"] == "S1 / P0", "kg", "piece")
    p["currency"] = "EUR"
    p["revenue_pred"] = p["y_pred"] * 2.0
    a = hierarchy.aggregate(p, level="entreprise", period="jour", date_col="date",
                            series_cols=["store_id", "product_id"], qty_col="y_pred")
    assert set(a["unit"]) == {"kg", "piece"} and len(a) == 14
    assert a.groupby("unit")["series"].max().to_dict() == {"kg": 1, "piece": 2}
    assert hierarchy.summary(p, date_col="date", series_cols=["store_id", "product_id"],
                             qty_col="y_pred")["controles"]["ok"]


def test_unknown_price_makes_revenue_unknown_at_every_level():
    from src.forecasting import hierarchy
    p = _preds(pd.Timestamp("2025-01-31"), 7).assign(store_id="S1", product_id=lambda d: d["series_key"])
    p["revenue_pred"] = np.where(p["series_key"] == "S1 / P0", np.nan, p["y_pred"] * 2.0)
    kw = dict(date_col="date", series_cols=["store_id", "product_id"], qty_col="y_pred")
    for level in ("magasin", "entreprise"):
        a = hierarchy.aggregate(p, level=level, period="semaine", **kw)
        assert a["ca"].isna().all() and (a["ca_sans_prix"] == 7).all() and (a["ca_connu"] > 0).all()
    prod = hierarchy.aggregate(p, level="produit", period="jour", **kw)
    assert prod.loc[prod["product_id"] != "S1 / P0", "ca"].notna().all()
    r = hierarchy.revenue_sum(p["revenue_pred"])
    assert r["total"] is None and r["rows_without_price"] == 7 and r["known"] > 0


def test_service_revenue_kpi_never_counts_unknown_price_as_zero():
    from src.serve.service import _revenue_kpi
    per = pd.DataFrame({"revenue_pred": [10.0, np.nan, 5.0]})
    k = _revenue_kpi(per)
    assert {x: k[x] for x in ("revenue", "revenue_known", "revenue_rows_without_price")} == \
        {"revenue": None, "revenue_known": 15.0, "revenue_rows_without_price": 1}
    assert k["revenue_currency"] is None and k["revenue_currency_motif"]      # M04-L10 (ML-38) : devise non supposée
    assert _revenue_kpi(per.fillna(1.0))["revenue"] == 16.0


# --- Compatibilité des anciens runs -------------------------------------------------------------------------------

def test_old_run_without_measured_horizons_says_not_evaluated(cfg, models):
    panel, ms = models
    res = _forecast(cfg, panel, 14, ms["naive"])
    q = res.model_info["horizon_qualification"]
    assert q["status"] == "non évalué" and "non mesuré" in q["motif"]
    assert any("non évalué au-delà de J+7" in w for w in res.warnings)
    assert _forecast(cfg, panel, 7, ms["naive"]).model_info["horizon_qualification"]["status"] == "évalué"


def test_run_with_measured_horizon_publishes_measure_not_config(cfg, models):
    from src.inference.predict import forecast
    panel, ms = models
    band = {"band": "J8-14", "h": [8, 14], "weekly_WAPE": 0.2, "status": "évalué"}
    run = {**_run(7, "naive"), "horizons": {
        "14": {"horizon": 14, "status": "évalué", "origins": 6, "bands": [band]},
        "28": {"horizon": 28, "status": "non évalué", "motif": "2 origine(s) de validation", "bands": []}}}
    res = forecast(panel, 14, cfg=cfg, model=ms["naive"], run=run)
    assert res.model_info["horizon_qualification"]["status"] == "évalué"
    assert any("précision mesurée" in w and "J8-14 20%" in w for w in res.warnings)
    res = forecast(panel, 20, cfg=cfg, model=ms["naive"], run=run)        # couvert par la qualification à 28
    assert res.model_info["horizon_qualification"]["status"] == "non évalué"
    assert any("2 origine(s)" in w for w in res.warnings)


def test_old_predictions_without_h_keep_previous_weekly_definition():
    from src.evaluation.metrics import weekly_sums
    p = _two_weeks().drop(columns="h")
    assert len(weekly_sums(p)) == 1


# --- Sélection : aucun avantage à s'abstenir sur les cas difficiles (sonde) ----------------------------------------

def test_small_abstention_on_hard_cases_gives_no_selection_advantage():
    """Sous l'écart de couverture (4 % des lignes), un candidat qui s'abstient sur les séries difficiles est
    comparé sur la MÊME population que les autres : à prévisions égales ailleurs, il ne gagne rien (égalité →
    le plus simple), à horizon 28 comme à 7."""
    from src.forecasting import selection as sel
    origins = [pd.Timestamp("2025-01-05") + pd.Timedelta(days=7 * k) for k in range(4)]
    base = pd.concat([_preds(o, 28, n_series=25, err=0.0) for o in origins], ignore_index=True)
    base["y_pred"] = base["y_true"] * 1.1
    hard = base["series_key"] == "S1 / P0"                     # 1 série sur 25 : 4 % des lignes
    base.loc[hard, "y_pred"] = base.loc[hard, "y_true"] * 3.0
    sly = base.copy()
    sly.loc[hard, "y_pred"] = np.nan
    sly.loc[hard, "fallback_method"] = fb.ABSTAIN
    d = sel.select({"naive": base, "lightgbm": sly}, sel.Policy())
    assert "lightgbm" not in d["excluded"]                     # admissible (écart < 5 points)
    assert d["common_rows"] == int((~hard).sum())              # population commune : sans les cas difficiles
    assert d["metrics"]["naive"]["weekly_WAPE"] == pytest.approx(d["metrics"]["lightgbm"]["weekly_WAPE"])
    assert d["selected"] == "naive"                            # égalité : le plus simple, aucun avantage
