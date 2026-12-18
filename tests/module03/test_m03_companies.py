"""L00 — entreprises synthétiques A à J : déterminisme, oracles et comportement actuel."""
from __future__ import annotations

import time

import pandas as pd
import pytest
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_defects import known_defect
from m03_synth import COMPANIES

from src.data.load import DataValidationError
from src.workspace import assemble as asm
from src.workspace import ingest as ing

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.mark.parametrize("key", sorted(COMPANIES))
def test_b_generators_are_deterministic(key):
    assert COMPANIES[key]().digest() == COMPANIES[key]().digest()


def test_b_all_generators_are_fast():
    t0 = time.perf_counter()
    for make in COMPANIES.values():
        make()
    assert time.perf_counter() - t0 < 30


def _write(tmp_path, company):
    out = []
    for name, data in company.files.items():
        p = tmp_path / name
        p.write_bytes(data)
        out.append((name, p))
    return out


def _assemble(tmp_path, company):
    tables, _ = asm.read_tables(_write(tmp_path, company))
    return asm.assemble(tables)


def test_c_company_a_single_file_import(tmp_path):
    from src.serve import web
    c = COMPANIES["A"]()
    (name, path), = _write(tmp_path, c)
    preview = web._read_csv(path, 200)
    mapping, _ = web._suggest(preview, {})
    raw, _ = asm.read_csv_path(path, {"rows": 0, "cells": 0})
    try:
        df, _ = ing.normalize(raw, mapping)
    except DataValidationError as exc:
        raise AssertionError(str(exc)) from exc
    assert df["quantity"].sum() == c.expected["qty_total"]


def test_b_company_a_through_assembly_conserves_quantities(tmp_path):
    """[B] Contournement actuel (assemblage) : Σ quantités et nombre de séries conformes à l'oracle."""
    c = COMPANIES["A"]()
    out, _ = _assemble(tmp_path, c)
    assert float(pd.to_numeric(out["quantity"]).sum()) == c.expected["qty_total"]
    assert out.groupby(["store_id", "product_id"]).ngroups == c.expected["n_series"]


def test_b_company_b_excel_roles_and_quantities(tmp_path):
    c = COMPANIES["B"]()
    out, rep = _assemble(tmp_path, c)
    roles = {t["name"].split(" ")[-1]: t["role"] for t in rep["tables"]}
    assert roles.get("Sales") == "sales"
    assert float(pd.to_numeric(out["quantity"]).sum()) == c.expected["qty_total"]


def test_b_company_c_multi_file_conserves_sales(tmp_path):
    c = COMPANIES["C"]()
    out, _ = _assemble(tmp_path, c)
    assert len(out) == c.expected["sales_rows"]
    assert float(pd.to_numeric(out["quantity"]).sum()) == c.expected["qty_total"]


def test_a_company_d_without_product_is_refused(tmp_path):
    """[A] Décision 10 : refus actuel ; ingestion agrégée future sur confirmation explicite."""
    c = COMPANIES["D"]()
    with pytest.raises(asm.NoSalesError):
        _assemble(tmp_path, c)


def test_b_company_e_conserves_quantities():
    c = COMPANIES["E"]()
    raw = pd.read_csv(pd.io.common.BytesIO(c.files["volume_e.csv"]), dtype=str)
    df, rep = ing.normalize(raw, {"date": "date", "store_id": "store", "product_id": "sku", "quantity": "qty"})
    # séries commencées à leur première vente : on compare au total du générateur (zéros initiaux exclus)
    assert df["quantity"].sum() == c.expected["qty_total"]
    assert rep["stats"]["n_series"] == c.expected["n_series"]


def test_b_company_f_anomalies_are_counted():
    c = COMPANIES["F"]()
    raw = pd.read_csv(pd.io.common.BytesIO(c.files["qualite_f.csv"]), dtype=str)
    mapping = {"date": "date", "product_id": "produit", "quantity": "qte"}
    with pytest.raises(ing.QualityDecisionRequired):            # lignes en quarantaine : jamais d'import implicite
        ing.normalize(raw, mapping)
    kept, rep0 = ing.normalize_with(raw, mapping, {"quarantine.rows": "exclude"})
    assert str(kept["date"].min().date()) == "1970-01-01"          # date isolée gardée sans décision (ING-10)
    df, rep = ing.normalize_with(raw, mapping, {"quarantine.rows": "exclude", "temporal.isolated_dates": "exclude"})
    c_ = rep["data_quality"]["counts"]
    assert c_["quarantined"] == c.expected["unreadable_dates"] and c_["received"] == c.expected["rows"]
    notes = " ".join(rep["notes"])
    assert f"{c.expected['exact_duplicates']} ligne(s) en double" in notes
    assert f"{c.expected['unreadable_dates']} ligne(s) à date illisible" in notes
    assert df["quantity"].sum() == c.expected["valid_qty_total"]


def test_b_company_g_gross_and_returns_kept():
    """ING-07 corrigé (L04) : tickets G — brut et retours conservés séparément."""
    c = COMPANIES["G"]()
    raw = pd.read_csv(pd.io.common.BytesIO(c.files["tickets_g.csv"]), dtype=str)
    df, _ = ing.normalize(raw, {"date": "date", "product_id": "produit", "quantity": "qte"})
    assert "quantity_returned" in df.columns and df["quantity_returned"].sum() == c.expected["returns"]


def test_a_company_g_current_target_is_gross_without_cancellations():
    """[A] Fichier ligne à ligne (> 5 % de lignes multiples) : retours écartés, annulations écartées →
    la cible actuelle vaut les ventes brutes. Décision 02 : brute par défaut, mais explicite (L04)."""
    c = COMPANIES["G"]()
    raw = pd.read_csv(pd.io.common.BytesIO(c.files["tickets_g.csv"]), dtype=str)
    df, _ = ing.normalize(raw, {"date": "date", "product_id": "produit", "quantity": "qte"})
    assert df["quantity"].sum() == c.expected["gross"]


@known_defect("ING-06", "entreprise H : le dépôt 2 remplace le dépôt 1 au lieu de s'y ajouter")
def test_c_company_h_second_deposit_appends(new_ws):
    c = COMPANIES["H"]()
    ws = new_ws("H")
    m = {"date": "date", "product_id": "produit", "quantity": "qte"}
    for name in ("depot1.csv", "depot2.csv"):
        ing.ingest(ws, pd.read_csv(pd.io.common.BytesIO(c.files[name]), dtype=str), m, holidays="none")
    allrows = pd.concat(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")
                        for s in ("train", "validation", "test"))
    assert allrows["quantity"].sum() == c.expected["qty_h1"] + c.expected["qty_h2"]


def test_b_company_i_day_status_counts():
    """ING-08 corrigé (L04) : chaque jour publié porte un statut (observé, zéro écrit, inconnu, rupture…)."""
    c = COMPANIES["I"]()
    raw = pd.read_csv(pd.io.common.BytesIO(c.files["ventes_i.csv"]), dtype=str)
    df, _ = ing.normalize(raw, {"date": "date", "product_id": "produit", "quantity": "qte", "stock": "stock"})
    assert "day_status" in df.columns
    assert set(df["day_status"]) <= {"observed", "explicit_zero", "unknown", "stockout", "invalid", "closed"}
    assert (df.loc[df["day_status"] == "unknown", "quantity"].isna()).all()


def test_b_company_j_identifiers(tmp_path):
    """ING-01 corrigé (L04) : les 6 codes distincts restent distincts (rapprochement seulement proposé)."""
    c = COMPANIES["J"]()
    raw = pd.read_csv(pd.io.common.BytesIO(c.files["ventes_j.csv"]), dtype=str)
    mapping = {"date": "date", "product_id": "code", "quantity": "qte"}
    with pytest.raises(DataValidationError, match="jour/mois ou mois/jour"):     # MM/JJ tous ≤ 12 : question (D29)
        ing.normalize(raw, mapping)
    df, _ = ing.normalize(raw, mapping, date_orders={"date": "month_first"})
    assert df["product_id"].nunique() == c.expected["n_products"]
