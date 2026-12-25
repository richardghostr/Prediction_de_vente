"""M04-L03 : profilage des séries à l'origine (`src/forecasting/profile.py`).

Entreprises synthétiques M04 (`tests/performance/m04_synth.py`, graine de développement) et petits scénarios
construits ici ; aucune donnée réelle, jamais les graines du jeu final.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, write_config, write_dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "performance"))
import m04_synth  # noqa: E402

COLS = ["store_id", "product_id"]


def _prof(df, origin, **kw):
    from src.forecasting.profile import profile_panel
    return profile_panel(df, "date", COLS, "quantity", origin, **kw)


@pytest.fixture(scope="module")
def company():
    raw, truth = m04_synth.company(m04_synth.DEV_SEED, series_per_profile=2)
    df = raw.copy()
    df["day_status"] = np.where(df["stock"] <= 0, "stockout", np.where(df["quantity"] > 0, "observed", "explicit_zero"))
    df.loc[df["day_status"] == "stockout", "quantity"] = np.nan          # rupture censurée (L01)
    return df.drop(columns="stock"), truth, m04_synth.splits(raw)


def _by_profile(doc, truth):
    out = {}
    for k, p in doc["series"].items():
        out.setdefault(truth[k], []).append(p)
    return out


def _one(dates, q, status=None, store="S1", product="P1"):
    df = pd.DataFrame({"date": dates, "store_id": store, "product_id": product, "quantity": q})
    if status is not None:
        df["day_status"] = status
    return df


# --- profils synthétiques attendus ------------------------------------------------------------------------

def test_expected_profiles_detected(company):
    df, truth, sp = company
    g = _by_profile(_prof(df, sp["validation"][1]), truth)
    cls = {k: [p["classes"] for p in v] for k, v in g.items()}
    assert all(c["demande"] == "regulier" and c["saisonnalite_hebdomadaire"] == "marquee" for c in cls["stable"])
    assert all(c["demande"] == "intermittent" for c in cls["intermittent"])
    assert all(c["demande"] == "aucune_vente_observee" and c["activite"] == "jamais_vendue_sur_l_historique"
               for c in cls["toujours_nul"])
    assert all(c["anomalies"] == "presentes" for c in cls["aberrations"])
    assert all(c["regime"] == "hausse_de_niveau" for c in cls["rupture_regime"])
    assert all(c["regime"] == "aucun" for c in cls["stable"])
    assert all(c["anomalies"] == "aucune" for c in cls["stable"] + cls["intermittent"])
    # faible volume (Poisson λ faible) : une queue de distribution peut être signalée ; constaté sur la graine de
    # développement : au plus 1 jour sur ~290 jours de vente (risque documenté dans RAPPORT_L03.md).
    assert all(p["statistique"]["anomalies"]["count"] <= 1 for p in g["faible_volume"])
    assert min(p["statistique"]["anomalies"]["count"] for p in g["aberrations"]) >= 3
    assert all(p["qualite"]["stockout_days"] > 0 for p in g["ruptures_stock"])


def test_yearly_seasonality_needs_two_cycles(company):
    df, truth, sp = company
    early = _by_profile(_prof(df, sp["validation"][1]), truth)          # < 104 semaines d'historique
    assert all(p["classes"]["saisonnalite_annuelle"] == "non_identifiable"
               and p["motifs"]["yearly_acf52"] == "historique_inferieur_a_deux_ans" for v in early.values() for p in v)
    late = _by_profile(_prof(df, df["date"].max()), truth)
    assert all(p["classes"]["saisonnalite_annuelle"] == "presente" for p in late["saison_tendance"])
    assert all(p["classes"]["saisonnalite_annuelle"] != "presente" for p in late["stable"])


def test_new_product_is_young_at_train_end(company):
    df, truth, sp = company
    g = _by_profile(_prof(df, sp["train"][1]), truth)
    assert all(p["classes"]["historique"] in ("jeune", "insuffisant") for p in g["nouveau_produit"])
    assert all(p["classes"]["historique"] == "etabli" for p in g["stable"])


# --- anti-fuite et reproductibilité -----------------------------------------------------------------------

def test_future_changes_do_not_change_profile(company):
    df, _, sp = company
    o = sp["train"][1]
    a = _prof(df, o)
    fut = df.copy()
    after = fut["date"] > o
    fut.loc[after, "quantity"] = fut.loc[after, "quantity"] * 7 + 3
    fut.loc[after, "day_status"] = "unknown"
    extra = fut[fut["product_id"] == fut["product_id"].iloc[0]].copy()
    extra = extra[extra["date"] > o].assign(store_id="S9")               # série apparue après l'origine
    b = _prof(pd.concat([fut, extra], ignore_index=True), o)
    assert a == b


def test_profile_reproducible_and_order_independent(company):
    from src.forecasting.profile import fingerprint
    df, _, sp = company
    o = sp["validation"][1]
    a = _prof(df, o)
    b = _prof(df.sample(frac=1.0, random_state=7), o)
    assert a == b and a["fingerprint"] == fingerprint() and len(a["fingerprint"]) == 64 and a["version"] == 1


def test_input_never_modified(company):
    df, _, sp = company
    before = df.copy()
    _prof(df, sp["validation"][1])
    pd.testing.assert_frame_equal(df, before)


def test_no_mixing_between_spaces(company):
    """Un profil de série ne dépend que de sa série : deux espaces profilés ensemble ou séparément donnent les
    mêmes profils (aucun calcul ne traverse les séries)."""
    df, _, sp = company
    o = sp["validation"][1]
    other = make_panel(seed=3).assign(store_id=lambda d: "Z" + d["store_id"])
    other = other[other["date"] <= o][["date", "store_id", "product_id", "quantity"]]
    alone = _prof(df, o)["series"]
    both = _prof(pd.concat([df, other], ignore_index=True), o)["series"]
    assert {k: both[k] for k in alone} == alone


# --- cas limites ------------------------------------------------------------------------------------------

def test_all_zero_series_no_invalid_division():
    d = pd.date_range("2023-01-01", periods=400)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        p = _prof(_one(d, 0.0), d[-1])["series"]["S1 / P1"]
    s = p["statistique"]
    assert p["classes"]["demande"] == "aucune_vente_observee" and s["adi"] is None and s["cv2"] is None
    assert p["motifs"]["adi"] == "aucune vente observée" and s["zero_share"] == 1.0
    assert s["weekly_strength"] is None and p["motifs"]["weekly_strength"] == "variance_nulle"
    text = json.dumps(p, allow_nan=False)                                # JSON strict : aucun NaN
    assert "NaN" not in text


def test_intermittent_not_confused_with_incomplete():
    rng = np.random.default_rng(1)
    d = pd.date_range("2023-01-01", periods=300)
    q_int = np.where(rng.random(300) < 0.2, rng.integers(1, 5, 300), 0).astype(float)
    intermittent = _one(d, q_int, np.where(q_int > 0, "observed", "explicit_zero"))
    q_inc = rng.poisson(10, 300).astype(float) + 1
    known = rng.random(300) < 0.3                                         # 70 % de jours inconnus
    incomplete = _one(d, np.where(known, q_inc, np.nan), np.where(known, "observed", "unknown"), product="P2")
    doc = _prof(pd.concat([intermittent, incomplete], ignore_index=True), d[-1])["series"]
    a, b = doc["S1 / P1"], doc["S1 / P2"]
    assert a["classes"]["demande"] == "intermittent" and a["qualite"]["coverage"] == 1.0
    assert b["classes"]["demande"] == "regulier" and b["qualite"]["coverage"] < 0.4
    assert b["qualite"]["missing_days"] > 150 and b["statistique"]["true_zero_days"] == 0


@pytest.mark.parametrize("days,expected", [(20, "insuffisant"), (60, "jeune"), (200, "etabli")])
def test_young_and_insufficient_series(days, expected):
    d = pd.date_range("2023-01-01", periods=days)
    p = _prof(_one(d, 5.0), d[-1])["series"]["S1 / P1"]
    assert p["classes"]["historique"] == expected
    if expected == "insuffisant":
        assert p["classes"]["demande"] == "indetermine" and "historique" in p["motifs"]
        assert p["classes"]["activite"] == "indeterminee"


def test_recent_absence_is_not_abandonment():
    d = pd.date_range("2023-01-01", periods=300)
    q = np.where(np.arange(300) < 240, 6.0, 0.0)
    p = _prof(_one(d, q), d[-1])["series"]["S1 / P1"]
    assert p["classes"]["activite"] == "sans_vente_recente" and p["statistique"]["days_since_last_sale"] == 60
    assert "abandon" not in json.dumps(p, ensure_ascii=False)


def test_unknown_closed_imputed_stockout_never_zero():
    d = pd.date_range("2023-01-01", periods=120)
    st = np.array(["observed"] * 120, dtype=object)
    q = np.full(120, 4.0)
    for i, s in zip(range(10, 50, 4), ("unknown", "closed", "stockout", "invalid", "imputed") * 2):
        st[i] = s
        q[i] = 0.0 if s == "imputed" else np.nan
    p = _prof(_one(d, q, st), d[-1])["series"]["S1 / P1"]
    assert p["statistique"]["true_zero_days"] == 0 and p["statistique"]["zero_share"] == 0.0
    q2 = p["qualite"]
    assert q2["imputed_days"] == q2["missing_days"] == q2["closed_days"] == q2["stockout_days"] == q2["invalid_days"] == 2
    assert q2["observed_days"] == 110


def test_identifiers_preserved():
    d = pd.date_range("2023-01-01", periods=60)
    df = pd.concat([_one(d, 3.0, store="Épicerie-東京", product="007"), _one(d, 2.0, store="00", product="0042")])
    doc = _prof(df, d[-1])["series"]
    assert set(doc) == {"Épicerie-東京 / 007", "00 / 0042"}
    assert doc["00 / 0042"]["ids"] == {"store_id": "00", "product_id": "0042"}
    with pytest.raises(ValueError, match="zéros initiaux"):
        _prof(df.assign(product_id=pd.to_numeric(df["product_id"])), d[-1])


# --- politique L01 et intégration -------------------------------------------------------------------------

def _l01_env(root, **overrides):
    from src.config import load_config
    from src.data.load import import_sources
    df = make_panel()
    df["day_status"] = np.where(df["quantity"] > 0, "observed", "explicit_zero")
    marks = {("S1", "P1", "2023-03-06"): ("imputed", 0.0), ("S1", "P1", "2023-03-07"): ("stockout", 3.0),
             ("S1", "P1", "2023-03-08"): ("closed", np.nan)}
    for (s, p, day), (status, q) in marks.items():
        m = (df["store_id"] == s) & (df["product_id"] == p) & (df["date"] == pd.Timestamp(day))
        df.loc[m, ["day_status", "quantity"]] = [status, q]
    write_dataset(root, df)
    cfg = load_config(write_config(root, **overrides))
    import_sources(cfg)
    return cfg


@pytest.mark.parametrize("imputed", ["exclude", "train_only"])
def test_profile_respects_target_policy_and_exclusions(tmp_path, imputed):
    from src.data.load import load_sales
    cfg = _l01_env(tmp_path, target={"imputed": imputed})
    data = load_sales(cfg, splits=("train", "validation"))
    doc = _prof(data.df, data.boundaries["validation"][1], excluded=cfg.data.excluded_keys(),
                target_report=data.target_report)
    assert "S2 / P2" not in doc["series"] and doc["excluded"][0]["key"] == "S2 / P2"
    assert doc["target_policy_sha256"] == data.target_report["policy_sha256"]
    q = doc["series"]["S1 / P1"]["qualite"]
    assert q["imputed_days"] == q["stockout_days"] == q["closed_days"] == 1
    base = _prof(load_sales(_l01_env(tmp_path / "ref", target={"imputed": imputed}), splits=("train", "validation")).df,
                 data.boundaries["validation"][1])["series"]["S1 / P1"]["statistique"]["true_zero_days"]
    assert doc["series"]["S1 / P1"]["statistique"]["true_zero_days"] == base       # imputé jamais compté zéro


def test_run_publishes_series_profiles(tmp_path):
    from src.models.train import run_training
    cfg = _l01_env(tmp_path)
    run_dir = run_training(cfg, models=["naive"])
    text = (run_dir / "series_profiles.json").read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
    doc = json.loads(text)
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert doc["origin"] == run["periods"]["validation"][1] and doc["version"] == 1
    assert doc["n_series"] == len(run["series"]) and "aucune sélection de modèle" in doc["note"]
    assert doc["target_policy_sha256"] == run["target"]["policy_sha256"]
