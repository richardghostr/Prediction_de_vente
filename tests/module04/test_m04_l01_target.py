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
from m04_defects import RESOLVED_DEFECTS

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

def test_imputed_zero_not_evaluated(env):
    from src.data.load import load_sales
    df = load_sales(env).df
    assert math.isnan(_eval(_row(df, "S1", "P1", "2023-03-06")))


def test_stockout_status_censored_without_stock_column(env):
    from src.data.load import load_sales
    row = _row(load_sales(env).df, "S1", "P2", "2023-03-10")
    assert math.isnan(row["quantity"]) and math.isnan(_eval(row))


def test_net_target_option(tmp_path):
    from src.data.load import load_sales
    df = load_sales(_env(tmp_path, target={"kind": "net"})).df
    assert _row(df, "S1", "P2", "2023-03-12")["quantity"] == 4.0
    assert math.isnan(_row(df, "S1", "P2", "2023-03-11")["quantity"])       # 0 − 2 : non admissible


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


def test_mase_exclusions_counted():
    from src.evaluation.metrics import summarize
    out = summarize(_pred(["A", "B", "C", "D"]), {"A": 1.0, "B": 0.0, "C": float("nan")})
    cov = out.get("MASE_coverage") or {}
    assert cov.get("evaluated") == 1
    assert cov.get("excluded") == {"echelle_nulle": 1, "historique_insuffisant": 1, "sans_echelle": 1}


def test_mase_unavailable_reason():
    from src.evaluation.metrics import summarize
    out = summarize(_pred(["B"]), {"B": 0.0})
    assert math.isnan(out["MASE"])
    assert (out.get("unavailable") or {}).get("MASE") == "aucune_serie_avec_echelle"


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


# --- Politique, effectifs et traçabilité (après correction) -----------------------------------------------

def test_defects_resolved_in_registry():
    assert {"ML-08", "ML-10"} <= set(RESOLVED_DEFECTS)


def test_target_report_counts_and_motifs(env):
    from src.data.load import load_sales
    rep = load_sales(env).target_report
    assert rep["target"]["kind"] == "gross" and "pas la demande" in rep["target"]["meaning"]
    st = rep["status_counts"]
    for s in ("imputed", "closed", "unknown", "stockout", "invalid"):
        assert st[s] >= 1
    tr, ev = rep["train"]["excluded"], rep["eval"]["excluded"]
    assert tr["jour_ferme"] == ev["jour_ferme"] == 1 and tr["jour_inconnu"] == ev["jour_inconnu"] == 1
    assert tr["rupture_demande_censuree"] == 1 and tr["jour_invalide"] == 1
    assert tr["zero_impute"] == ev["zero_impute"] == 2           # L02 : défaut « exclude » (ni appris ni évalué)
    assert rep["train"]["admissible"] == rep["eval"]["admissible"]
    assert rep["returns"]["days_return_without_sale"] == 1 and rep["returns"]["units_returned"] == 3.0
    assert rep["prices"]["price_source"] == {"observed": rep["rows"]}
    assert rep["excluded_series_rows"] > 0                                     # série exclue (config de test)
    assert set(rep["by_split"]) == {"train", "validation", "test"}
    assert rep["by_split"]["validation"]["eval_excluded"]["zero_impute"] == 1


@pytest.mark.parametrize("mode,train,ev", [("admit", 0.0, 0.0), ("exclude", None, None), ("train_only", 0.0, None)])
def test_imputed_modes(tmp_path, mode, train, ev):
    from src.data.load import load_sales
    row = _row(load_sales(_env(tmp_path, target={"imputed": mode})).df, "S1", "P1", "2023-03-06")
    for got, want in ((row["quantity"], train), (row[EVAL], ev)):
        assert (math.isnan(got) if want is None else got == want)


@pytest.mark.parametrize("bad", [{"kind": "demand"}, {"imputed": "zero"}, {"kind": "net", "extra": 1}])
def test_invalid_policy_refused(tmp_path, bad):
    from src.data.load import DataValidationError, load_sales
    with pytest.raises(DataValidationError):
        load_sales(_env(tmp_path, target=bad))


def test_unknown_day_status_refused(tmp_path):
    from src.config import load_config
    from src.data.load import DataValidationError, import_sources, load_sales
    df = _panel()
    df.loc[0, "day_status"] = "peut-etre"
    write_dataset(tmp_path, df)
    cfg = load_config(write_config(tmp_path))
    import_sources(cfg)
    with pytest.raises(DataValidationError, match="Statut"):
        load_sales(cfg)


def test_policy_fingerprint_stable_and_distinct():
    from src.forecasting.target import TargetPolicy
    a, b = TargetPolicy(), TargetPolicy(kind="net")
    assert a.fingerprint() == TargetPolicy().fingerprint() and a.fingerprint() != b.fingerprint()
    assert len(a.fingerprint()) == 64


def test_backtest_scores_eval_mask_but_model_sees_history(env):
    """Le zéro imputé de validation sert d'historique (masque d'apprentissage) mais n'est pas évalué."""
    from src.data.load import load_sales
    from src.evaluation.backtest import backtest
    from src.features.build import FeatureSpec
    from src.models.baselines import NaiveForecaster
    data = load_sales(env, splits=("train", "validation"))
    spec = FeatureSpec.from_config(env)
    seen = []

    class Spy(NaiveForecaster):
        def predict(self, history, future):
            seen.append(set(history.columns))
            return super().predict(history, future)
    origin = pd.Timestamp("2023-09-04")
    p = backtest(Spy(spec), data.df, [origin], 7, data.boundaries["validation"][1], spec)
    assert all(EVAL not in cols for cols in seen)
    r = p[(p["series_key"] == "S1 / P1") & (p["date"] == pd.Timestamp("2023-09-05"))]
    assert len(r) == 1 and math.isnan(r["y_true"].iloc[0])


def test_run_traces_data_config_target_model(fresh_env):
    """Chaque run publie la politique de cible, son empreinte et ses effectifs ; JSON strict ; une politique
    modifiée après l'entraînement est refusée à l'évaluation du test."""
    import yaml
    from src.config import load_config
    from src.evaluation.report import evaluate_test
    from src.models.train import run_training
    run_dir = run_training(fresh_env, models=["naive", "seasonal_naive"])
    text = (run_dir / "run.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    run = json.loads(text)
    t = run["target"]
    assert t["policy"]["kind"] == "gross" and len(t["policy_sha256"]) == 64
    assert run["data_checksums"] and run["selected"] in ("naive", "seasonal_naive")
    assert set(t["by_split"]) == {"train", "validation"}                       # le test n'est pas chargé
    vm = json.loads((run_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    assert all("MASE_coverage" in m["overall"] for m in vm.values())
    raw = yaml.safe_load(fresh_env.source_file.read_text(encoding="utf-8"))
    raw["target"] = {"kind": "net"}
    fresh_env.source_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    with pytest.raises(RuntimeError, match="politique de cible"):
        evaluate_test(load_config(fresh_env.source_file), run_dir.name)
