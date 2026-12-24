"""M04-L01 : cible et préparation scientifique (ML-08), MASE et JSON strict (ML-10).

Données synthétiques (`conftest.make_panel`) enrichies des colonnes publiées par M03 (`day_status`,
`quantity_returned`, `price_source`), écrites dans un dossier temporaire : aucune donnée réelle.
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, write_config, write_dataset
from m04_defects import known_defect

EVAL = "_eval_target"          # colonne de vérité d'évaluation (masque d'évaluation)

# jours marqués (série, date) → (statut, quantité, retours)
MARKS = {
    ("S1", "P1", "2023-03-06"): ("imputed", 0.0, 0.0),        # zéro imputé (option « zéro vente » à l'import)
    ("S1", "P1", "2023-03-07"): ("explicit_zero", 0.0, 0.0),  # zéro réel
    ("S1", "P1", "2023-03-08"): ("closed", np.nan, np.nan),   # magasin fermé
    ("S1", "P1", "2023-03-09"): ("unknown", np.nan, np.nan),  # jour inconnu
    ("S1", "P2", "2023-03-10"): ("stockout", 3.0, 0.0),       # rupture avec ventes observées
    ("S1", "P2", "2023-03-11"): ("explicit_zero", 0.0, 2.0),  # retour sans vente
    ("S1", "P2", "2023-03-12"): ("observed", 5.0, 1.0),       # vente et retour
    ("S2", "P1", "2023-03-13"): ("invalid", np.nan, np.nan),  # jour invalide
    ("S1", "P1", "2023-09-05"): ("imputed", 0.0, 0.0),        # zéro imputé en validation
}


def _panel() -> pd.DataFrame:
    df = make_panel()
    df["quantity_returned"] = 0.0
    df["price_source"] = "observed"
    df["day_status"] = np.where(df["quantity"] > 0, "observed", "explicit_zero")
    for (s, p, d), (st, q, r) in MARKS.items():
        m = (df["store_id"] == s) & (df["product_id"] == p) & (df["date"] == pd.Timestamp(d))
        assert m.sum() == 1
        df.loc[m, ["day_status", "quantity", "quantity_returned"]] = [st, q, r]
    return df


def _env(root, **overrides):
    from src.config import load_config
    from src.data.load import import_sources
    write_dataset(root, _panel())
    cfg = load_config(write_config(root, **overrides))
    import_sources(cfg)
    return cfg


def _row(df, s, p, d):
    m = (df["store_id"] == s) & (df["product_id"] == p) & (df["date"] == pd.Timestamp(d))
    assert m.sum() == 1
    return df.loc[m].iloc[0]


def _eval(row):
    return row[EVAL] if EVAL in row.index else row["quantity"]


@pytest.fixture
def env(tmp_path):
    return _env(tmp_path)


# --- ML-08 : défauts avant correction (xfail strict), comportement attendu ---------------------------------

@known_defect("ML-08", "un zéro imputé n'est pas une observation : exclu de l'évaluation")
def test_imputed_zero_not_evaluated(env):
    from src.data.load import load_sales
    df = load_sales(env).df
    assert math.isnan(_eval(_row(df, "S1", "P1", "2023-03-06")))


@known_defect("ML-08", "rupture signalée par day_status : censurée même sans colonne de stock")
def test_stockout_status_censored_without_stock_column(env):
    from src.data.load import load_sales
    row = _row(load_sales(env).df, "S1", "P2", "2023-03-10")
    assert math.isnan(row["quantity"]) and math.isnan(_eval(row))


@known_defect("ML-08", "ventes nettes : option explicite, net négatif jamais tronqué")
def test_net_target_option(tmp_path):
    from src.data.load import load_sales
    df = load_sales(_env(tmp_path, target={"kind": "net"})).df
    assert _row(df, "S1", "P2", "2023-03-12")["quantity"] == 4.0
    assert math.isnan(_row(df, "S1", "P2", "2023-03-11")["quantity"])       # 0 − 2 : non admissible


@known_defect("ML-08", "effectifs admissibles et exclus publiés au chargement")
def test_target_report_published(env):
    from src.data.load import load_sales
    rep = getattr(load_sales(env), "target_report", None)
    assert rep is not None


# --- ML-08 : invariants (vrais avant et après) -------------------------------------------------------------

def test_real_zero_closed_and_unknown_days(env):
    from src.data.load import load_sales
    df = load_sales(env).df
    zero = _row(df, "S1", "P1", "2023-03-07")
    assert zero["quantity"] == 0.0 and _eval(zero) == 0.0                     # zéro réel : appris et évalué
    for d in ("2023-03-08", "2023-03-09"):                                     # fermé, inconnu : jamais zéro
        r = _row(df, "S1", "P1", d)
        assert math.isnan(r["quantity"]) and math.isnan(_eval(r))


def test_quantities_and_dates_conserved(env):
    """Retirer une observation non admissible ne supprime ni ne décale aucune ligne."""
    from src.data.load import load_sales
    df = load_sales(env).df
    src = _panel()
    src = src[~((src["store_id"] == "S2") & (src["product_id"] == "P2"))]       # série exclue (config de test)
    assert len(df) == len(src)
    m = df.merge(src, on=["store_id", "product_id", "date"], suffixes=("", "_src"), validate="1:1")
    kept = m["quantity"].notna()
    assert np.array_equal(m.loc[kept, "quantity"].to_numpy(), m.loc[kept, "quantity_src"].to_numpy())
    for _, g in df.groupby(["store_id", "product_id"]):
        assert (g["date"].diff().dropna() == pd.Timedelta(days=1)).all()


def test_m03_sources_never_modified(env):
    from src.data.load import load_sales
    files = sorted(env.data.sources_dir.glob("*.csv")) + sorted(env.data.original_dir.glob("*.csv"))
    before = {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    load_sales(env)
    assert {f: hashlib.sha256(f.read_bytes()).hexdigest() for f in files} == before


def test_loading_is_reproducible(env):
    from src.data.load import load_sales
    pd.testing.assert_frame_equal(load_sales(env).df, load_sales(env).df)


def test_user_exclusion_and_unreliable_period(tmp_path):
    from src.data.load import load_sales
    period = {"store_id": "S1", "product_id": "P1", "start": "2023-02-01", "end": "2023-02-03"}
    root = tmp_path
    cfg = _env(root)
    import yaml
    raw = yaml.safe_load(cfg.source_file.read_text(encoding="utf-8"))
    raw["data"]["unreliable_periods"] = [period]
    cfg.source_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    from src.config import load_config
    df = load_sales(load_config(cfg.source_file)).df
    assert not ((df["store_id"] == "S2") & (df["product_id"] == "P2")).any()   # exclusion utilisateur
    for d in ("2023-02-01", "2023-02-03"):
        r = _row(df, "S1", "P1", d)
        assert math.isnan(r["quantity"]) and math.isnan(_eval(r))
    assert _row(df, "S1", "P1", "2023-02-04")["quantity"] > 0


# --- ML-10 : MASE et JSON strict ---------------------------------------------------------------------------

def _pred(keys, y=1.0, p=1.5):
    return pd.DataFrame({"series_key": keys, "origin": pd.Timestamp("2023-09-01"), "h": 1,
                         "y_true": y, "y_pred": p})


@known_defect("ML-10", "séries d'échelle nulle ou sans historique : comptées, jamais ignorées en silence")
def test_mase_exclusions_counted():
    from src.evaluation.metrics import summarize
    out = summarize(_pred(["A", "B", "C", "D"]), {"A": 1.0, "B": 0.0, "C": float("nan")})
    cov = out.get("MASE_coverage") or {}
    assert cov.get("evaluated") == 1
    assert cov.get("excluded") == {"echelle_nulle": 1, "historique_insuffisant": 1, "sans_echelle": 1}


@known_defect("ML-10", "MASE indisponible : motif explicite")
def test_mase_unavailable_reason():
    from src.evaluation.metrics import summarize
    out = summarize(_pred(["B"]), {"B": 0.0})
    assert math.isnan(out["MASE"])
    assert (out.get("unavailable") or {}).get("MASE") == "aucune_serie_avec_echelle"


@known_defect("ML-10", "JSON des runs : null, jamais NaN ni Infinity")
def test_run_json_is_strict(tmp_path):
    from src.models.registry import save_json
    p = tmp_path / "m.json"
    save_json(p, {"WAPE": float("nan"), "x": [float("inf"), 1.0], "n": np.int64(3)})
    text = p.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text) == {"WAPE": None, "x": [None, 1.0], "n": 3}


def test_all_zero_metrics_undefined_not_zero():
    """Données entièrement nulles : WAPE indéfinie (jamais 0), GAIN-NA cohérent."""
    from src.evaluation.metrics import relative_wape_gain, summarize
    out = summarize(_pred(["Z"], y=0.0, p=0.0))
    assert math.isnan(out["WAPE"]) and math.isnan(out["weekly_WAPE"]) and math.isnan(out["bias_pct"])
    assert relative_wape_gain(out["WAPE"], 0.5) is None and relative_wape_gain(0.5, out["WAPE"]) is None
