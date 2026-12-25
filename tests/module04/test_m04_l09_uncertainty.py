"""M04-L09 : prévisions probabilistes, étalonnage de l'incertitude, unités.

Données synthétiques en mémoire, graine fixe. Les défauts ML-32 à ML-37 ont été reproduits ici par des tests
marqués `known_defect` (xfail strict) au commit du protocole L09 (1f2d8de), avant toute correction ; un test
corrigé devient une non-régression.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from m04_defects import known_defect

from src.features.build import FeatureSpec
from src.models import uncertainty
from src.models.baselines import NaiveForecaster

START = pd.Timestamp("2024-01-01")


def _spec(h: int = 7) -> FeatureSpec:
    return FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [max(7, h)],
                       [7, 28], False, "FR", ["price"])


def _series(store, product, values, start=START, price=10.0) -> pd.DataFrame:
    values = np.asarray(values, float)
    return pd.DataFrame({"date": pd.date_range(start, periods=len(values)), "store_id": store, "product_id": product,
                         "quantity": values, "price": price, "on_promo": 0.0})


def _run(h: int = 7, selected: str = "naive") -> dict:
    return {"run_id": "l09", "selected": selected, "spec": {"horizon": h, "lags": [7], "windows": [7]},
            "periods": {"validation": ["2024-01-01", "2024-04-29"]}}


@pytest.fixture
def cfg(tmp_path):
    from conftest import write_config
    from src.config import load_config
    return load_config(write_config(tmp_path))


def _calib(n_origins=6, n_series=10, seed=0, level=None, zero_rows=0) -> pd.DataFrame:
    """Prévisions de backtest synthétiques : y ~ Poisson(niveau), prévision = niveau bruité (h 1-7)."""
    rng = np.random.default_rng(seed)
    rows = []
    for o in range(n_origins):
        origin = START + pd.Timedelta(days=7 * o)
        for s in range(n_series):
            lam = level if level is not None else 1.0 + 3.0 * s
            for h in range(1, 8):
                rows.append({"series_key": f"S1 / P{s}", "origin": origin, "h": h,
                             "date": origin + pd.Timedelta(days=h), "y_true": float(rng.poisson(lam)),
                             "y_pred": float(lam * rng.uniform(0.8, 1.2))})
    df = pd.DataFrame(rows)
    if zero_rows:
        df.loc[df.index[:zero_rows], "y_pred"] = 0.0
    return df


# --- ML-32 : unités et devises perdues entre l'import et la prévision ------------------------------------------

def _raw_with_units() -> pd.DataFrame:
    days = pd.date_range("2024-01-01", periods=120).strftime("%Y-%m-%d")
    rng = np.random.default_rng(32)
    parts = []
    for prod, unit, cur in (("P1", "kg", "EUR"), ("P2", "piece", "EUR"), ("P3", "l", "EUR")):
        parts.append(pd.DataFrame({"date": days, "magasin": "M1", "produit": prod,
                                   "qte": rng.integers(1, 9, len(days)).astype(str), "unite": unit, "devise": cur,
                                   "prix": "2.5"}))
    return pd.concat(parts, ignore_index=True)


def test_ml32_import_keeps_each_series_unit_and_currency():
    from src.workspace import ingest as ing
    m = {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte", "price": "prix"}
    _, rep = ing.normalize(_raw_with_units(), m)
    units = rep.get("series_units")
    assert units is not None, sorted(rep)
    assert units["unit_column"] == "unite" and units["currency_column"] == "devise"
    got = {(r["store_id"], r["product_id"]): (r["unit"], r["currency"]) for r in units["series"]}
    assert got == {("M1", "P1"): ("kg", "EUR"), ("M1", "P2"): ("piece", "EUR"), ("M1", "P3"): ("l", "EUR")}
    json.dumps(units, allow_nan=False)


def test_ml32_forecast_total_never_adds_different_units(cfg):
    from src.inference.predict import forecast
    rng = np.random.default_rng(5)
    hist = pd.concat([_series("S1", "P1", rng.poisson(5, 60)).assign(unit="kg", currency="EUR"),
                      _series("S1", "P3", rng.poisson(3, 60)).assign(unit="piece", currency="EUR")],
                     ignore_index=True)
    m = NaiveForecaster(_spec()).fit(hist.drop(columns=["unit", "currency"]))
    res = forecast(hist, 7, cfg=cfg, model=m, run=_run())
    assert "unit" in res.total.columns, list(res.total.columns)
    assert sorted(res.total["unit"].unique()) == ["kg", "piece"]
    assert len(res.total) == 14                                # un total par jour ET par unité
    assert (res.model_info.get("units") or {}).get("status") == "plusieurs"
    assert set(res.per_series["unit"]) == {"kg", "piece"}


# --- ML-33 : prévision manquante traitée comme une prévision nulle ------------------------------------------------

def test_ml33_missing_forecast_gets_no_quantile():
    t = uncertainty.fit_tables(_calib(zero_rows=60))["day"]
    q = uncertainty.quantile(t, np.array([np.nan, 0.0, 5.0]), 0.9)
    assert np.isnan(q[0]), q


def test_ml33_coverage_counts_abstentions_apart():
    tables = uncertainty.fit_tables(_calib(zero_rows=60))
    ev = _calib(seed=1)
    ev.loc[ev.index[:70], "y_pred"] = np.nan                    # 70 abstentions
    ev.loc[ev.index[:70], "y_true"] = 0.0
    out = uncertainty.coverage(tables, ev)
    n_pred = int(ev["y_pred"].notna().sum())
    assert all(v["n"] == n_pred for v in out["day"].values()), out["day"]


# --- ML-34 : quantiles publiés sur des effectifs insuffisants ------------------------------------------------------

def test_ml34_zero_forecast_quantile_needs_enough_rows():
    """Une seule prévision nulle : son quantile ne peut venir que d'une tranche d'au moins n_min lignes (L09 :
    plus de classe « prévision nulle » estimée sur ses seules lignes ; addendum du protocole L09)."""
    t = uncertainty.fit_tables(_calib(zero_rows=1))["day"]
    assert "zero" not in t, sorted(t)
    entry = t["levels"]["0.9"]
    assert entry["counts"][int(np.digitize([0.0], entry["edges"])[0])] >= uncertainty.n_min(0.9)
    assert np.isfinite(uncertainty.quantile(t, np.array([0.0]), 0.9)[0])


def test_ml34_tail_quantile_needs_enough_rows():
    small = _calib(n_origins=1, n_series=6).head(40)
    t = uncertainty.fit_tables(small)["day"]
    q = uncertainty.quantile(t, np.array([5.0]), 0.9)
    assert t is None or np.isnan(q[0]), q


# --- ML-35 : rapports multiplicatifs instables près de zéro --------------------------------------------------------

def test_ml35_quantile_is_continuous_near_zero():
    t = uncertainty.fit_tables(_calib(n_origins=10, zero_rows=150))["day"]
    q = uncertainty.quantile(t, np.array([0.0, 1e-9]), 0.9)
    assert abs(q[0] - q[1]) <= 1e-6, q


# --- ML-36 : P95 unilatéral présenté comme un intervalle à 95 % ---------------------------------------------------

def test_ml36_central_95_interval_is_calibrated():
    tables = uncertainty.fit_tables(_calib(n_origins=12))
    assert {0.025, 0.975} <= set(tables["levels"]), tables["levels"]


def test_ml36_coverage_is_published_for_central_intervals():
    tables = uncertainty.fit_tables(_calib(n_origins=12))
    out = uncertainty.coverage(tables, _calib(seed=3))
    assert "intervals" in out.get("day", {}), sorted(out.get("day", {}))


# --- ML-37 : fourchette tirée du test quand l'étalonnage s'abstient ----------------------------------------------

def test_ml37_no_band_from_test_when_calibration_abstains(monkeypatch):
    from src.serve import service
    monkeypatch.setattr(service, "extras", lambda ctx: {"quantiles": {"day": None, "week": None}, "profiles": None})
    monkeypatch.setattr(service, "bands", lambda ctx: {"series": {"S1 / P1": (-2.0, 3.0)}, "total": (0.8, 1.2),
                                                       "source": "test"})
    lo, hi = service.day_band(None, "S1 / P1", [4.0, 5.0])
    assert np.isnan(lo).all() and np.isnan(hi).all(), (lo, hi)


# --- Tests obligatoires L09 (non-régressions) -----------------------------------------------------------------

def test_future_data_never_changes_past_calibration(tmp_path):
    """Ventes du test multipliées par 3 : quantiles (jour, semaine, agrégats) strictement identiques."""
    from conftest import build_env, make_panel
    from src.models.registry import load_json
    from src.models.train import run_training
    base = make_panel(seed=4)
    future = base.copy()
    future.loc[future["date"] >= "2023-11-01", "quantity"] *= 3
    tabs = []
    for name, panel in (("a", base), ("b", future)):
        (tmp_path / name).mkdir()
        cfg = build_env(tmp_path / name, panel)
        tabs.append(load_json(run_training(cfg, models=["naive", "seasonal_naive"]) / "quantiles.json"))
    for k in ("day", "week", "aggregates", "levels", "method"):
        assert tabs[0][k] == tabs[1][k], k
    assert tabs[0]["day"]["levels"]["0.9"] is not None             # étalonné (pas une égalité de vides)


def _depends_on_future(fit, preds: pd.DataFrame, cutoff) -> bool:
    altered = preds.copy()
    late = altered["origin"] >= cutoff
    altered.loc[late, "y_true"] = altered.loc[late, "y_true"] * 5 + 50
    return fit(preds) != fit(altered)


def test_negative_control_detects_a_leaking_calibration():
    """Le détecteur de fuite (vérité future modifiée) signale un étalonnage qui lit l'avenir, pas l'autre."""
    p = _calib(n_origins=8)
    cutoff = START + pd.Timedelta(days=7 * 5)
    honest = lambda d: uncertainty.fit_tables(d[d["origin"] < cutoff])      # noqa: E731
    leaky = lambda d: uncertainty.fit_tables(d)                             # noqa: E731
    assert not _depends_on_future(honest, p, cutoff)
    assert _depends_on_future(leaky, p, cutoff)


def test_crossed_quantiles_are_rearranged_and_counted():
    entry = lambda off: {"edges": [], "offsets": [off], "counts": [500]}     # noqa: E731
    t = {"method": uncertainty.ADDITIVE, "levels": {"0.1": entry(4.0), "0.5": entry(1.0), "0.9": entry(-2.0)}}
    p = np.array([10.0, 3.0])
    q = uncertainty.quantiles(t, p)
    assert (q[0.1] <= q[0.5]).all() and (q[0.5] <= q[0.9]).all()
    assert uncertainty.crossings(t, p) == 2


def test_quantiles_finite_ordered_nonnegative_for_zero_and_intermittent_series():
    rng = np.random.default_rng(9)
    p = _calib(n_origins=10, level=0.3)
    p["y_true"] = np.where(rng.random(len(p)) < 0.8, 0.0, rng.poisson(3, len(p)))      # intermittent
    p.loc[p.index[:200], "y_pred"] = 0.0                                                # prévisions nulles
    t = uncertainty.fit_tables(p)["day"]
    pred = np.array([0.0, 1e-6, 0.2, 0.5, 4.0])
    q = uncertainty.quantiles(t, pred)
    arr = np.vstack([q[a] for a in sorted(q)])
    assert np.isfinite(arr).all() and (arr >= 0).all() and (np.diff(arr, axis=0) >= 0).all()


def test_new_series_and_short_history_abstain_with_motif():
    one = _calib(n_origins=1, n_series=3)                   # une origine : jours dépendants
    t = uncertainty.fit_tables(one)["day"]
    assert all(v is None for v in t["levels"].values()) and "origine" in t["motifs"]["0.5"]
    q = uncertainty.quantiles(uncertainty.fit_tables(_calib())["day"], np.array([np.nan]))   # série nouvelle
    assert all(np.isnan(v).all() for v in q.values())


def test_partial_abstention_publishes_80_but_not_95():
    t = uncertainty.fit_tables(_calib(n_origins=3, n_series=4))          # 84 lignes : < 200 pour 2,5 / 97,5 %
    d = t["day"]
    assert d["levels"]["0.1"] and d["levels"]["0.9"] and d["levels"]["0.025"] is None
    assert "200" in d["motifs"]["0.025"]
    ev = uncertainty.coverage(t, _calib(n_origins=2, n_series=4, seed=5))["day"]["intervals"]
    assert ev["80"] is not None and ev["95"] is None
    json.dumps(t, allow_nan=False)


def test_aggregate_intervals_are_calibrated_on_aggregated_errors_per_unit():
    p = _calib(n_origins=8, n_series=6).assign(store_id="S1")
    p["product_id"] = p["series_key"].str.split(" / ").str[1]
    units = pd.Series(np.where(p["product_id"].isin(["P0", "P1", "P2"]), "kg", "piece"), index=p.index)
    agg = uncertainty.fit_aggregates(p, ["store_id", "product_id"], units)
    assert set(agg["entreprise_jour"]) == {"kg", "piece"}                    # jamais kg + pièces
    e = uncertainty.aggregate_errors(p, "entreprise_jour", ["store_id", "product_id"], units)
    kg = e[e["unit"] == "kg"]
    res = np.sort(kg["y_true"].to_numpy() - kg["y_pred"].to_numpy())
    t = agg["entreprise_jour"]["kg"]
    assert t["n"] == len(kg) == 8 * 7
    assert t["levels"]["0.5"]["offsets"] == [float(np.median(res))]          # erreurs de l'agrégat lui-même
    # jamais la somme des quantiles marginaux
    marg = uncertainty.fit_tables(p[units == "kg"])["day"]
    s = sum(uncertainty.quantile(marg, np.array([v]), 0.9)[0] for v in (1.0, 4.0, 7.0))
    assert uncertainty.quantile(t, np.array([12.0]), 0.9)[0] != pytest.approx(s)
    assert agg["entreprise_7j"]["kg"]["origins"] == 8
    json.dumps(agg, allow_nan=False)


def test_aggregate_with_unknown_truth_is_not_calibrated():
    p = _calib(n_origins=4, n_series=3).assign(store_id="S1")
    p["product_id"] = p["series_key"].str.split(" / ").str[1]
    p.loc[p.index[0], "y_true"] = np.nan
    e = uncertainty.aggregate_errors(p, "entreprise_jour", ["store_id", "product_id"])
    assert int(e["y_true"].isna().sum()) == 1 and len(e) == 4 * 7


def test_calibration_is_reproducible():
    p = _calib(n_origins=6, seed=11)
    assert uncertainty.fit_tables(p) == uncertainty.fit_tables(p.sample(frac=1.0, random_state=3))


def test_legacy_ratio_tables_stay_readable():
    """Run antérieur à L09 : table multiplicative lue telle quelle (aucune réécriture), abstention = NaN."""
    old = {"edges": [2.0], "ratios": {"0.1": [0.5, 0.6], "0.9": [1.5, 1.4], "0.95": [1.8, 1.6]},
           "fallback": {"0.1": 0.55, "0.9": 1.45, "0.95": 1.7}, "zero": {"0.1": 0.0, "0.9": 2.0, "0.95": 3.0}, "n": 99}
    q = uncertainty.quantile(old, np.array([1.0, 4.0, np.nan, 0.0]), 0.9)
    assert q[:2].tolist() == [1.5, pytest.approx(5.6)] and np.isnan(q[2]) and q[3] == 2.0
    assert uncertainty.summary({"method": uncertainty.RATIO, "day": old, "week": None})["day"]["status"] \
        == "méthode antérieure à L09"
    with pytest.raises(KeyError):
        uncertainty.quantile(old, np.array([1.0]), 0.975)


def test_old_run_without_units_declares_unknown_units(tmp_path):
    from src.forecasting import units
    doc = units.for_run(tmp_path)
    assert doc["status"] == units.STATUS_UNKNOWN and "avant M04-L09" in doc["motif"]
    assert units.describe(doc)["status"] == units.STATUS_UNKNOWN


def test_units_are_read_from_each_space_only(tmp_path):
    """Isolation : chaque espace lit ses propres unités (labels.json de sa version), jamais celles d'un autre."""
    from types import SimpleNamespace
    from src.forecasting import units
    for name, unit in (("org_a", "kg"), ("org_b", "l")):
        d = tmp_path / name
        d.mkdir()
        (d / "labels.json").write_text(json.dumps({"products": {}, "stores": {}, "units": {
            "unit_column": "unite", "currency_column": None,
            "series": [{"store_id": "M1", "product_id": "P1", "unit": unit, "currency": None}]}}), encoding="utf-8")
    a = units.for_training(SimpleNamespace(source_file=tmp_path / "org_a" / "pipeline.yaml"))
    b = units.for_training(SimpleNamespace(source_file=tmp_path / "org_b" / "pipeline.yaml"))
    assert units.describe(a)["units"] == ["kg"] and units.describe(b)["units"] == ["l"]


def test_append_import_keeps_units_and_unit_change_becomes_unknown(tmp_path):
    from types import SimpleNamespace
    from src.workspace import ingest as ing
    (tmp_path / "labels.json").write_text(json.dumps({"units": {"unit_column": "unite", "currency_column": None,
        "series": [{"store_id": "M1", "product_id": "P1", "unit": "kg", "currency": None},
                   {"store_id": "M1", "product_id": "P2", "unit": "piece", "currency": None}]}}), encoding="utf-8")
    ws = SimpleNamespace(path=tmp_path)
    df = pd.DataFrame({"store_id": ["M1", "M1", "M1"], "product_id": ["P1", "P2", "P3"]})
    dep = {"unit_column": "unite", "currency_column": None,
           "series": [{"store_id": "M1", "product_id": "P2", "unit": "kg", "currency": None},
                      {"store_id": "M1", "product_id": "P3", "unit": "l", "currency": None}]}
    got = {r["product_id"]: r["unit"] for r in ing._merge_units(ws, df, dep, keep_parent=True)["series"]}
    assert got == {"P1": "kg", "P2": None, "P3": "l"}                  # P2 : kg → pièce = inconnue
    rep = {r["product_id"]: r["unit"] for r in ing._merge_units(ws, df, dep, keep_parent=False)["series"]}
    assert rep == {"P1": None, "P2": "kg", "P3": "l"}


def test_revenue_is_never_added_across_currencies():
    from src.serve.service import _revenue_kpi
    per = pd.DataFrame({"revenue_pred": [10.0, 20.0, 5.0], "currency": ["EUR", "EUR", "CHF"]})
    k = _revenue_kpi(per)
    assert k["revenue"] is None and k["revenue_by_currency"] == {"CHF": 5.0, "EUR": 30.0}


def test_band_is_null_beyond_calibrated_horizon(monkeypatch):
    from src.serve import service
    t = uncertainty.fit_tables(_calib(n_origins=8, n_series=30))      # 240 semaines : ≥ 200 pour 97,5 %
    monkeypatch.setattr(service, "extras", lambda ctx: {"quantiles": t, "profiles": None})
    lo, hi = service.day_band(None, "S1 / P1", [4.0, 4.0], h=[7, 8])
    assert np.isfinite([lo[0], hi[0]]).all() and lo[0] <= 4.0 <= hi[0]
    assert np.isnan(lo[1]) and np.isnan(hi[1])
    wq = service.week_quantiles(None, 28.0)
    assert set(wq) == {"q50", "q90", "q975"} and wq["q50"] <= wq["q90"] <= wq["q975"]
