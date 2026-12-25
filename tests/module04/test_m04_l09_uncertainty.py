"""M04-L09 : prévisions probabilistes, étalonnage de l'incertitude, unités.

Données synthétiques en mémoire, graine fixe. Les défauts ML-32 à ML-37 sont reproduits ici par des tests marqués
`known_defect` (xfail strict) au commit du protocole L09, avant toute correction.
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


@known_defect("ML-32", "l'unité et la devise de chaque série sont détectées puis perdues par l'import")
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


@known_defect("ML-32", "le total entreprise additionne des kg, des pièces et des litres")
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

@known_defect("ML-33", "une prévision manquante (abstention) reçoit le quantile des prévisions nulles")
def test_ml33_missing_forecast_gets_no_quantile():
    t = uncertainty.fit_tables(_calib(zero_rows=60))["day"]
    q = uncertainty.quantile(t, np.array([np.nan, 0.0, 5.0]), 0.9)
    assert np.isnan(q[0]), q


@known_defect("ML-33", "les abstentions sont comptées dans la couverture avec le quantile des prévisions nulles")
def test_ml33_coverage_counts_abstentions_apart():
    tables = uncertainty.fit_tables(_calib(zero_rows=60))
    ev = _calib(seed=1)
    ev.loc[ev.index[:70], "y_pred"] = np.nan                    # 70 abstentions
    ev.loc[ev.index[:70], "y_true"] = 0.0
    out = uncertainty.coverage(tables, ev)
    n_pred = int(ev["y_pred"].notna().sum())
    assert all(v["n"] == n_pred for v in out["day"].values()), out["day"]


# --- ML-34 : quantiles publiés sur des effectifs insuffisants ------------------------------------------------------

@known_defect("ML-34", "le quantile des prévisions nulles est publié à partir d'une seule ligne")
def test_ml34_zero_forecast_quantile_needs_enough_rows():
    t = uncertainty.fit_tables(_calib(zero_rows=1))["day"]
    assert np.isnan(uncertainty.quantile(t, np.array([0.0]), 0.9)[0])


@known_defect("ML-34", "un quantile 90 % est publié avec 40 lignes (4 dépassements attendus)")
def test_ml34_tail_quantile_needs_enough_rows():
    small = _calib(n_origins=1, n_series=6).head(40)
    t = uncertainty.fit_tables(small)["day"]
    q = uncertainty.quantile(t, np.array([5.0]), 0.9)
    assert t is None or np.isnan(q[0]), q


# --- ML-35 : rapports multiplicatifs instables près de zéro --------------------------------------------------------

@known_defect("ML-35", "quantile discontinu en 0 : q(0) = quantile des zéros, q(1e-9) = 1e-9 × rapport")
def test_ml35_quantile_is_continuous_near_zero():
    t = uncertainty.fit_tables(_calib(n_origins=10, zero_rows=150))["day"]
    q = uncertainty.quantile(t, np.array([0.0, 1e-9]), 0.9)
    assert abs(q[0] - q[1]) <= 1e-6, q


# --- ML-36 : P95 unilatéral présenté comme un intervalle à 95 % ---------------------------------------------------

@known_defect("ML-36", "aucun niveau 2,5 % / 97,5 % : pas d'intervalle central à 95 %")
def test_ml36_central_95_interval_is_calibrated():
    tables = uncertainty.fit_tables(_calib(n_origins=12))
    assert {0.025, 0.975} <= set(tables["levels"]), tables["levels"]


@known_defect("ML-36", "la couverture publiée est unilatérale (y ≤ q), jamais la part de y dans [q_bas, q_haut]")
def test_ml36_coverage_is_published_for_central_intervals():
    tables = uncertainty.fit_tables(_calib(n_origins=12))
    out = uncertainty.coverage(tables, _calib(seed=3))
    assert "intervals" in out.get("day", {}), sorted(out.get("day", {}))


# --- ML-37 : fourchette tirée du test quand l'étalonnage s'abstient ----------------------------------------------

@known_defect("ML-37", "étalonnage en abstention : la fourchette retombe sur les résidus du TEST")
def test_ml37_no_band_from_test_when_calibration_abstains(monkeypatch):
    from src.serve import service
    monkeypatch.setattr(service, "extras", lambda ctx: {"quantiles": {"day": None, "week": None}, "profiles": None})
    monkeypatch.setattr(service, "bands", lambda ctx: {"series": {"S1 / P1": (-2.0, 3.0)}, "total": (0.8, 1.2),
                                                       "source": "test"})
    lo, hi = service.day_band(None, "S1 / P1", [4.0, 5.0])
    assert np.isnan(lo).all() and np.isnan(hi).all(), (lo, hi)
