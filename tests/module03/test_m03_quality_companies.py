"""M03-L04 — entreprises synthétiques Y à AN : chaque règle de qualité sur un cas d'entreprise complet,
lu par le lecteur de production ; références calculées par le générateur (m03_quality_synth)."""
from __future__ import annotations

import json
import time

import pandas as pd
import pytest
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_quality_synth import QUALITY_COMPANIES

from src.data.load import DataValidationError
from src.ingestion.quality.quarantine import Quarantine
from src.workspace import assemble as asm
from src.workspace import ingest as ing

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
M = {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"}


def _raw(tmp_path, key: str, name: str = None) -> pd.DataFrame:
    c = QUALITY_COMPANIES[key]()
    name = name or next(iter(c.files))
    p = tmp_path / name
    p.write_bytes(c.files[name])
    raw, _ = asm.read_csv_path(p, {"rows": 0, "cells": 0})        # lecteur de production
    return raw


def _rules(rep):
    return {a["rule_id"]: a for a in rep["data_quality"]["anomalies"]}


def _check_strict_json(rep):
    json.dumps(rep["data_quality"], allow_nan=False)
    c = rep["data_quality"]["counts"]
    assert c["accepted"] + c["quarantined"] + c["excluded"] == c["received"]


@pytest.mark.parametrize("key", sorted(QUALITY_COMPANIES))
def test_generators_are_deterministic(key):
    assert QUALITY_COMPANIES[key]().digest() == QUALITY_COMPANIES[key]().digest()


def test_generators_are_fast():
    t0 = time.perf_counter()
    for make in QUALITY_COMPANIES.values():
        make()
    assert time.perf_counter() - t0 < 20


def test_y_unicode_and_leading_zeros_stay_distinct(tmp_path):
    c = QUALITY_COMPANIES["Y"]()
    df, rep = ing.normalize(_raw(tmp_path, "Y"), M)
    _check_strict_json(rep)
    assert df.groupby("product_id")["quantity"].sum().to_dict() == c.expected["per_code"]
    a = _rules(rep)["identifiers.similar_product_id"]
    assert a["default"] == "keep_distinct" and len(a["examples"]) == c.expected["groups"]
    assert set(df["store_id"]) == {"Mägäsïn-01"}


def test_z_gross_returns_and_cancellations(tmp_path):
    c = QUALITY_COMPANIES["Z"]()
    df, rep = ing.normalize(_raw(tmp_path, "Z"), M)
    _check_strict_json(rep)
    assert df["quantity"].sum() == c.expected["gross"]
    assert df["quantity_returned"].sum() == c.expected["returns"]
    assert rep["stats"]["target"] == "quantity_sold"
    assert rep["data_quality"]["counts"]["excluded"] == c.expected["cancelled_lines"]
    assert _rules(rep)["returns.cancelled_lines"]["state"]


def test_aa_absent_days_are_unknown_and_written_zeros_stay_zero(tmp_path):
    c = QUALITY_COMPANIES["AA"]()
    df, rep = ing.normalize(_raw(tmp_path, "AA"), M)
    _check_strict_json(rep)
    got = df["day_status"].value_counts().to_dict()
    assert got == c.expected["status"]
    assert df.loc[df["day_status"] == "unknown", "quantity"].isna().all()
    assert (df.loc[df["day_status"] == "explicit_zero", "quantity"] == 0).all()
    assert df["quantity"].sum() == c.expected["qty"]


def test_ab_closed_on_sunday_is_proposed_then_applied_on_decision(tmp_path):
    c = QUALITY_COMPANIES["AB"]()
    raw = _raw(tmp_path, "AB")
    df, rep = ing.normalize(raw, M)
    a = _rules(rep)["temporal.closed_weekday"]
    assert a["default"] == "unknown" and "dimanche" in a["description"]
    assert (df["day_status"] == "unknown").sum() == c.expected["closed_days"]          # défaut : inconnu
    df2, rep2 = ing.normalize_with(raw, M, {"temporal.closed_weekday": "closed"})
    _check_strict_json(rep2)
    assert (df2["day_status"] == "closed").sum() == c.expected["closed_days"]
    assert df2.loc[df2["day_status"] == "closed", "quantity"].isna().all()           # fermé ≠ zéro vente
    assert df2["quantity"].sum() == c.expected["qty"]


def test_ac_stockouts_are_marked(tmp_path):
    c = QUALITY_COMPANIES["AC"]()
    df, rep = ing.normalize(_raw(tmp_path, "AC"), {**M, "stock": "stock"})
    _check_strict_json(rep)
    assert (df["day_status"] == "stockout").sum() == c.expected["stockout_days"]
    assert rep["stats"]["stockout_days"] == c.expected["stockout_days"]


def test_ad_missing_prices_never_filled_from_the_future(tmp_path):
    c = QUALITY_COMPANIES["AD"]()
    df, rep = ing.normalize(_raw(tmp_path, "AD"), {**M, "price": "prix", "on_promo": "promo"})
    _check_strict_json(rep)
    assert df["price_source"].value_counts().to_dict() == c.expected["price_source"]
    assert df.loc[df["price_source"] == "unknown", "price"].isna().all()                # pas de remplissage arrière
    assert int(df["on_promo"].sum()) == c.expected["promo_days"]
    assert "prices.unknown_before_first" in _rules(rep)


def test_ae_identical_legitimate_sales_are_all_kept(tmp_path):
    c = QUALITY_COMPANIES["AE"]()
    df, rep = ing.normalize(_raw(tmp_path, "AE"), M)
    _check_strict_json(rep)
    assert df["quantity"].sum() == c.expected["qty"]
    assert rep["data_quality"]["counts"]["excluded"] == 0
    assert "duplicates.identical_kept" in _rules(rep)


def test_af_technical_duplicates_counted_once(tmp_path):
    c = QUALITY_COMPANIES["AF"]()
    raw = _raw(tmp_path, "AF")
    df, rep = ing.normalize(raw, M)
    _check_strict_json(rep)
    assert df["quantity"].sum() == c.expected["qty"]
    assert rep["data_quality"]["counts"]["excluded"] == c.expected["duplicates"]
    kept, _ = ing.normalize_with(raw, M, {"duplicates.technical": "keep"})                # réversible
    assert kept["quantity"].sum() > c.expected["qty"]


def test_ag_legitimate_extremes_are_reported_not_removed(tmp_path):
    c = QUALITY_COMPANIES["AG"]()
    df, rep = ing.normalize(_raw(tmp_path, "AG"), M)
    _check_strict_json(rep)
    assert df["quantity"].sum() == c.expected["qty"]                                  # ni suppression ni écrêtage
    assert sorted(df["quantity"].nlargest(2).astype(int)) == sorted(c.expected["spikes"])
    assert _rules(rep)["outliers.robust"]["severity"] == "INFO"


def test_ah_currencies_and_units_are_never_converted_or_mixed(tmp_path):
    c = QUALITY_COMPANIES["AH"]()
    m = {**M, "price": "prix"}
    df, rep = ing.normalize(_raw(tmp_path, "AH", "ventes_ah.csv"), m)
    _check_strict_json(rep)
    r = _rules(rep)
    assert "units.several" in r and "prices.several_currencies" in r
    assert rep["stats"]["n_series"] == c.expected["series"]
    assert df.groupby("store_id")["price"].max().to_dict() == pytest.approx({"GENEVE": 18.5, "LYON": 18.5})  # rien converti
    with pytest.raises(DataValidationError, match="plusieurs unités"):
        ing.normalize(_raw(tmp_path, "AH", "unites_melees.csv"), m)
    df3, rep3 = ing.normalize(_raw(tmp_path, "AH", "devises_melees.csv"), m)
    assert df3["price"].isna().all() and (df3["price_source"] == "unknown").all()
    assert _rules(rep3)["prices.mixed_currency"]["rows"] == c.expected["mixed_currency_rows"]


def test_ai_quarantine_needs_a_decision_and_export_is_formula_safe(tmp_path):
    c = QUALITY_COMPANIES["AI"]()
    raw = _raw(tmp_path, "AI")
    with pytest.raises(ing.QualityDecisionRequired) as err:
        ing.normalize(raw, M)
    assert err.value.report["counts"]["quarantined"] == c.expected["quarantined"]
    df, rep = ing.normalize_with(raw, M, {"quarantine.rows": "exclude"})
    _check_strict_json(rep)
    assert df["quantity"].sum() == c.expected["qty_valid"]
    q, rows = rep["_quarantine"]
    text = q.to_csv(rows)
    assert "'=HYPERLINK" in text and "'=1+1" in text
    for line in text.splitlines():
        assert not any(cell.startswith(("=", "+", "@")) for cell in line.split(";"))
    # aucune de ces lignes ne peut être rattachée à sa série : leurs jours ne sont jamais « observés »
    assert (df["day_status"] == "unknown").sum() == c.expected["quarantined"]


def test_aj_interrupted_import_keeps_previous_state(new_ws, tmp_path, monkeypatch):
    c = QUALITY_COMPANIES["AJ"]()
    ws = new_ws("AJ")
    ing.ingest(ws, _raw(tmp_path, "AJ", "depot1.csv"), M, holidays="none")
    before = {p: (ws.path / p).read_bytes() for p in ("data_quality.json", "quarantine.csv", "workspace.json")}
    train_before = (ws.path / "data" / "original" / "train.csv").read_bytes()

    def boom(self, *a, **kw):
        raise OSError("disque plein (simulé)")
    monkeypatch.setattr(Quarantine, "to_csv", boom)
    with pytest.raises(OSError):
        # L07 : dépôt différent du premier → remplacement demandé et confirmé (jamais implicite)
        ing.ingest(ws, _raw(tmp_path, "AJ", "depot2.csv"), M, holidays="none", mode="replace", confirm=True)
    assert (ws.path / "data" / "original" / "train.csv").read_bytes() == train_before
    for p, b in before.items():
        assert (ws.path / p).read_bytes() == b, p
    total = sum(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")["quantity"].sum()
                for s in ("train", "validation", "test"))
    assert total == c.expected["qty1"]


def test_ak_short_history_is_refused_with_explanation(new_ws, tmp_path):
    ws = new_ws("AK")
    with pytest.raises(DataValidationError, match="Historique de 60 jours"):
        ing.ingest(ws, _raw(tmp_path, "AK"), M, holidays="none")
    assert not (ws.path / "data_quality.json").exists()


def test_al_weight_sales_keep_their_decimals(tmp_path):
    c = QUALITY_COMPANIES["AL"]()
    df, rep = ing.normalize(_raw(tmp_path, "AL"), M, number_conventions={"qte": "comma"})
    _check_strict_json(rep)
    assert round(df["quantity"].sum() * 1000) == c.expected["kg_total_grams"]
    assert "outliers.round_quantity" not in _rules(rep) and "units.mixed" not in _rules(rep)


def test_am_na_and_null_are_identifiers(tmp_path):
    c = QUALITY_COMPANIES["AM"]()
    df, rep = ing.normalize(_raw(tmp_path, "AM"), M)
    _check_strict_json(rep)
    assert df.groupby("product_id")["quantity"].sum().to_dict() == c.expected["per_code"]
    assert "identifiers.na_marker_kept" in _rules(rep)
    assert rep["data_quality"]["counts"]["quarantined"] == 0


def test_an_net_only_needs_an_explicit_choice_and_is_never_truncated(tmp_path):
    c = QUALITY_COMPANIES["AN"]()
    raw = _raw(tmp_path, "AN")
    with pytest.raises(ing.QualityDecisionRequired) as err:
        ing.normalize(raw, M)
    assert any(a["rule_id"] == "returns.net_only" and a["default"] is None for a in err.value.report["anomalies"])
    df, rep = ing.normalize_with(raw, M, {"returns.net_only": "net"})
    _check_strict_json(rep)
    assert rep["stats"]["target"] == "quantity_net"
    assert (df["day_status"] == "invalid").sum() == c.expected["negative_days"]
    assert df.loc[df["day_status"] == "invalid", "quantity"].isna().all()           # jamais ramené à zéro
    assert (df["quantity"].dropna() >= 0).all() and df["quantity"].sum() == c.expected["positive_total"]


def test_numeric_column_named_like_a_unit_is_not_a_unit():
    """« Unités vendues » (nombres) n'est pas une colonne d'unité : aucun refus « plusieurs unités »."""
    from m03_synth import days
    d = days(150)
    raw = pd.DataFrame({"date": d, "magasin": "M1", "produit": "P1", "qte": "3",
                        "Unités vendues": [str(i % 7) for i in range(150)]})
    df, rep = ing.normalize(raw, M)
    assert not any(r.startswith("units.") for r in _rules(rep)) and df["quantity"].sum() == 450
