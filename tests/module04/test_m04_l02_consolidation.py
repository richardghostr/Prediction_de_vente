"""M04-L02, partie A : micro-consolidation de la couche cible L01.

Politique par défaut `imputed: exclude`, `train_only` sur choix explicite, runs anciens relus sans politique
rétroactive, concordance `price_source` / `carried_forward` avec M03, intégrité de l'empreinte et de la
version. Données synthétiques (`conftest.make_panel`) dans un dossier temporaire.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from conftest import make_panel, write_config, write_dataset

EVAL = "_eval_target"
DAY = ("S1", "P1", "2023-03-06")            # zéro imputé (option « zéro vente » de l'import)


def _panel(price_source=False) -> pd.DataFrame:
    df = make_panel()
    df["quantity_returned"] = 0.0
    df["day_status"] = np.where(df["quantity"] > 0, "observed", "explicit_zero")
    m = (df["store_id"] == DAY[0]) & (df["product_id"] == DAY[1]) & (df["date"] == pd.Timestamp(DAY[2]))
    df.loc[m, ["day_status", "quantity"]] = ["imputed", 0.0]
    if price_source:                        # valeurs publiées par M03 (ingest / delta) : observed, carried_forward,
        df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)   # unknown
        first = df.groupby(["store_id", "product_id"]).cumcount() == 0
        df["price_source"] = np.where(first, "unknown", np.where(df.index % 3 == 0, "carried_forward", "observed"))
        df.loc[first, "price"] = np.nan
    return df


def _env(root, price_source=False, **overrides):
    from src.config import load_config
    from src.data.load import import_sources
    write_dataset(root, _panel(price_source))
    cfg = load_config(write_config(root, **overrides))
    import_sources(cfg)
    return cfg


def _row(df):
    m = (df["store_id"] == DAY[0]) & (df["product_id"] == DAY[1]) & (df["date"] == pd.Timestamp(DAY[2]))
    return df.loc[m].iloc[0]


# --- A1 : défaut `exclude`, `train_only` explicite ----------------------------------------------------------

def test_default_policy_excludes_imputed_zeros(tmp_path):
    from src.data.load import load_sales
    from src.forecasting.target import TargetPolicy
    assert TargetPolicy().imputed == "exclude"
    data = load_sales(_env(tmp_path))
    row = _row(data.df)
    assert math.isnan(row["quantity"]) and math.isnan(row[EVAL])
    rep = data.target_report
    assert rep["policy"]["imputed"] == "exclude" and rep["policy"]["version"] == 2
    assert rep["train"]["excluded"]["zero_impute"] == rep["eval"]["excluded"]["zero_impute"] == 1


def test_explicit_train_only_kept(tmp_path):
    from src.data.load import load_sales
    data = load_sales(_env(tmp_path, target={"imputed": "train_only"}))
    row = _row(data.df)
    assert row["quantity"] == 0.0 and math.isnan(row[EVAL])          # appris, jamais une vérité d'évaluation
    assert data.target_report["policy"]["imputed"] == "train_only"


@pytest.mark.parametrize("imputed", ["exclude", "train_only"])
def test_no_imputed_zero_is_evaluation_truth(tmp_path, imputed):
    from src.data.load import load_sales
    df = load_sales(_env(tmp_path, target={"imputed": imputed})).df
    assert df.loc[df["day_status"] == "imputed", EVAL].isna().all()


# --- A2 : runs anciens et configurations explicites préservés ----------------------------------------------

def test_legacy_run_gets_no_retroactive_policy():
    from src.forecasting.target import LEGACY_POLICY, policy_conflict, policy_of_run, policy_source
    run = {"run_id": "ancien"}                                       # run antérieur à L01
    assert policy_source(run) == "anterieure_L01"
    assert policy_of_run(run) == LEGACY_POLICY and LEGACY_POLICY.imputed == "train_only"   # masque d'apprentissage
    assert policy_conflict(run, None) is None                                             # de son entraînement


def test_l01_v1_policy_still_verifies():
    """Une politique v1 enregistrée en L01 (défaut d'alors : train_only) se relit à l'identique."""
    from src.forecasting.target import TargetPolicy, policy_of_run
    v1 = TargetPolicy(kind="gross", imputed="train_only", version=1)
    doc = v1.to_dict()
    assert "net_returns" not in doc and doc["version"] == 1
    assert policy_of_run({"target": {"policy": doc, "policy_sha256": v1.fingerprint()}}) == v1


def test_default_change_is_not_a_user_change():
    """Run L01 (v1, train_only implicite) + configuration sans section `target` : pas de conflit ; une
    demande explicite différente est un conflit."""
    from types import SimpleNamespace
    from src.forecasting.target import TargetPolicy, policy_conflict
    v1 = TargetPolicy(kind="gross", imputed="train_only", version=1)
    run = {"target": {"policy": v1.to_dict(), "policy_sha256": v1.fingerprint()}}
    assert policy_conflict(run, SimpleNamespace(raw={})) is None
    assert policy_conflict(run, SimpleNamespace(raw={"target": {"imputed": "train_only"}})) is None
    assert "imputés" in policy_conflict(run, SimpleNamespace(raw={"target": {"imputed": "exclude"}}))
    assert "net" in policy_conflict(run, SimpleNamespace(raw={"target": {"kind": "net"}}))


def test_history_frame_keeps_status_for_run_policy(tmp_path):
    """L'historique servi à l'inférence garde les zéros imputés et leur statut : la politique DU RUN décide."""
    from src.workspace.plan import history_frame
    h = history_frame(_env(tmp_path))
    assert "day_status" in h.columns
    r = h[(h["store_id"] == DAY[0]) & (h["product_id"] == DAY[1]) & (h["date"] == pd.Timestamp(DAY[2]))]
    assert len(r) == 1 and r["quantity"].iloc[0] == 0.0 and r["day_status"].iloc[0] == "imputed"


def test_inference_applies_run_policy(tmp_path):
    from src.forecasting.target import TargetPolicy, prepare
    cfg = _env(tmp_path)
    df = _panel()
    for pol, want in ((TargetPolicy(imputed="train_only"), 0.0), (TargetPolicy(), None)):
        out, _ = prepare(df, cfg, pol, split_col=None)
        got = _row(out)["quantity"]
        assert (math.isnan(got) if want is None else got == want)


# --- A3 : concordance `price_source` (M03) -----------------------------------------------------------------

def test_price_source_values_match_m03_contract(tmp_path):
    """M03 publie `carried_forward` (ingest, delta, contrat) : un prix reporté est un prix connu."""
    from src.data.load import load_sales
    from src.ingestion.contract import PriceSource
    from src.ingestion.delta import CARRIED_PRICE
    from src.forecasting.target import KNOWN_PRICE_SOURCES
    assert CARRIED_PRICE == PriceSource.CARRIED_FORWARD.value == "carried_forward"
    assert set(KNOWN_PRICE_SOURCES) == {PriceSource.OBSERVED.value, PriceSource.CARRIED_FORWARD.value}
    data = load_sales(_env(tmp_path, price_source=True))
    p = data.target_report["prices"]
    assert set(p["price_source"]) == {"observed", "carried_forward", "unknown"}
    df = data.df
    unknown_admitted = int((df["quantity"].notna() & (df["price_source"] == "unknown")).sum())
    assert p["train_admissible_without_known_price"] == unknown_admitted


def test_carried_forward_declared_iff_price_published():
    """La configuration générée par l'import déclare `price` reporté dès que la colonne existe (M03)."""
    import inspect
    from src.workspace import config_migrations, ingest
    assert '"carried_forward": ["price"] if "price" in columns else []' in inspect.getsource(ingest)
    assert 'd["carried_forward"] = ["price"] if "price" in' in inspect.getsource(config_migrations)


# --- A4 : retours en cible nette ----------------------------------------------------------------------------

def test_net_scope_declared_not_exhaustive(tmp_path):
    from src.data.load import load_sales
    rep = load_sales(_env(tmp_path, target={"kind": "net"})).target_report
    assert "pas une évaluation exhaustive" in rep["target"]["scope"]
    assert {"unknown_days", "invalid_days"} <= set(rep["returns"])
    assert set(rep["policy"]["net_returns"]) == {"unknown", "invalid"}


def test_gross_target_ignores_returns(tmp_path):
    """Cible brute : un retour absent n'exclut rien (il n'entre pas dans la valeur)."""
    from src.data.load import load_sales
    from src.config import load_config
    from src.data.load import import_sources
    df = _panel()
    df.loc[df.index[:5], "quantity_returned"] = np.nan
    write_dataset(tmp_path, df)
    cfg = load_config(write_config(tmp_path))
    import_sources(cfg)
    rep = load_sales(cfg).target_report
    assert rep["returns"]["unknown_days"] == 0 and "retours_inconnus" not in rep["train"]["excluded"]


# --- A5 : intégrité de l'empreinte -------------------------------------------------------------------------

def test_fingerprint_is_canonical_sha256():
    import hashlib
    from src.forecasting.target import TargetPolicy
    p = TargetPolicy(kind="net", imputed="train_only")
    doc = json.dumps(p.to_dict(), sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    assert p.fingerprint() == hashlib.sha256(doc.encode("ascii")).hexdigest()
    assert len({TargetPolicy(version=v).fingerprint() for v in (1, 2)}) == 2


@pytest.mark.parametrize("field", ["policy_sha256", "rules"])
def test_any_alteration_refused(field):
    from src.data.load import DataValidationError
    from src.forecasting.target import TargetPolicy, policy_of_run
    p = TargetPolicy()
    tgt = {"policy": p.to_dict(), "policy_sha256": p.fingerprint()}
    if field == "policy_sha256":
        tgt["policy_sha256"] = "f" * 64
    else:
        tgt["policy"]["rules"]["imputed"]["eval"] = True                # règle altérée, champs conservés
    with pytest.raises(DataValidationError, match="altérée"):
        policy_of_run({"target": tgt})


def test_unreadable_policy_refused():
    from src.data.load import DataValidationError
    from src.forecasting.target import policy_of_run
    with pytest.raises(DataValidationError):
        policy_of_run({"target": {"policy": {"kind": "gross"}, "policy_sha256": "0" * 64}})
