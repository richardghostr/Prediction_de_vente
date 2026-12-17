"""L01 — contrat canonique `horizon.sales` : définition, validation, sérialisation, versions."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingestion import contract as C
from src.ingestion.contract import (
    ALL_PRODUCTS, SINGLE_ENTITY, ContractError, ContractVersionError, DatasetMetadata, EntityLevel, ImportMetadata,
    ProductLevel, SourceFile, TransformationRecord,
)
from src.ingestion.document import from_json, json_schema, rows_to_frame, schema_json, to_json
from src.ingestion.ids import canonical_fingerprint, dataset_version_id, new_import_id
from src.ingestion.validation import assert_valid, validate_frame

META = DatasetMetadata(organization_id="org-1", workspace_id="ws-1")


def minimal(n=3, **extra):
    d = pd.date_range("2024-01-01", periods=n, freq="D")
    df = pd.DataFrame({"date": d, "entity_id": "S1", "product_id": "P1",
                       "observation_status": "observed", "quantity_sold": np.arange(1, n + 1, dtype=float)})
    for k, v in extra.items():
        df[k] = v
    return df


def codes(df, meta=META):
    return validate_frame(df, meta).codes()


# --- jeux valides ------------------------------------------------------------
def test_minimal_dataset_is_valid():
    r = validate_frame(minimal(), META)
    assert r.ok and r.quality_level == "conforme" and r.violations == []


def test_enriched_dataset_is_valid():
    df = minimal(3, quantity_returned=[0.0, 1.0, 0.0], quantity_net=[1.0, 1.0, 3.0], quantity_cancelled=[0.0, 0.0, 2.0],
                 unit_price=[2.5, 2.5, 2.5], price_source="observed", revenue_gross=[2.5, 5.0, 7.5],
                 revenue_net=[2.5, 2.5, 7.5], stock_on_hand=[10.0, 8.0, 5.0], on_promo=[False, True, False],
                 currency="EUR", unit_of_measure="unit", source_row_id=["L1", "L2", "L3"], source_file_id="f1",
                 source_line=[1.0, 2.0, 3.0], x_canal="web")
    meta = replace(META, currency="EUR", unit_of_measure="unit")
    r = validate_frame(df, meta)
    assert r.ok, r.to_document()


def test_confirmed_single_store_company():
    df = minimal(entity_id=SINGLE_ENTITY)
    meta = replace(META, entity_level=EntityLevel.SINGLE_IMPLICIT)
    assert validate_frame(df, meta).ok and meta.entity_implicit


def test_reserved_single_store_without_declaration_is_refused():
    assert "reserved_identifier" in codes(minimal(entity_id=SINGLE_ENTITY))


def test_implicit_level_refuses_real_store_ids():
    meta = replace(META, entity_level=EntityLevel.SINGLE_IMPLICIT)
    assert "implicit_level_mismatch" in codes(minimal(), meta)


def test_aggregated_company_without_product():
    df = minimal(product_id=ALL_PRODUCTS)
    meta = replace(META, product_level=ProductLevel.AGGREGATE)
    assert validate_frame(df, meta).ok and meta.product_aggregate
    assert "reserved_identifier" in codes(df)


# --- identifiants --------------------------------------------------------------
def test_leading_zero_identifiers_are_valid_text():
    df = minimal(3).assign(product_id=["00123", "123", "0012345678905"])
    assert validate_frame(df, META).ok


def test_numeric_identifiers_are_refused():
    df = minimal(2).assign(product_id=[123, 456])
    assert "identifier_not_text" in codes(df)


@pytest.mark.parametrize("value,code", [("", "identifier_empty"), (" P1", "identifier_untrimmed"),
                                        (None, "identifier_empty")])
def test_bad_identifiers(value, code):
    df = minimal(1).assign(entity_id=[value])
    assert code in codes(df)


# --- quantités, statuts ---------------------------------------------------------
def test_explicit_zero_quantity():
    df = minimal(1).assign(quantity_sold=[0.0], observation_status="explicit_zero")
    assert validate_frame(df, META).ok


def test_zero_marked_observed_is_a_conflict():
    assert "status_value_conflict" in codes(minimal(1).assign(quantity_sold=[0.0]))


def test_absent_quantity_is_missing_not_zero():
    ok = minimal(1).assign(quantity_sold=[np.nan], observation_status="missing")
    bad = minimal(1).assign(quantity_sold=[0.0], observation_status="missing")
    assert validate_frame(ok, META).ok
    assert "status_value_conflict" in codes(bad)


def test_absent_quantity_marked_observed_is_a_conflict():
    assert "status_value_conflict" in codes(minimal(1).assign(quantity_sold=[np.nan]))


@pytest.mark.parametrize("status", ["stockout", "censored"])
def test_stockout_and_censored_accept_observed_sales(status):
    assert validate_frame(minimal(1).assign(observation_status=status), META).ok


def test_imputed_rows_require_a_declared_policy():
    df = minimal(1).assign(observation_status="imputed", quantity_sold=[0.0])
    assert "imputation_policy_missing" in codes(df)
    assert validate_frame(df, replace(META, imputation_policy="zero_if_absent_v1")).ok


def test_explicit_returns_are_a_separate_measure():
    df = minimal(1).assign(quantity_sold=[10.0], quantity_returned=[4.0], quantity_net=[6.0])
    assert validate_frame(df, META).ok


def test_inconsistent_net_quantity_is_refused():
    df = minimal(1).assign(quantity_sold=[10.0], quantity_returned=[4.0], quantity_net=[10.0])
    assert "net_inconsistent" in codes(df)


def test_ambiguous_negative_quantity_is_not_a_sale_nor_a_return():
    """D02 : une quantité négative n'est pas convertie en retour ; dans quantity_sold elle est refusée."""
    assert "below_minimum" in codes(minimal(1).assign(quantity_sold=[-4.0]))
    df = minimal(1).assign(quantity_sold=[np.nan], quantity_net=[-4.0])     # net négatif : légitime
    assert validate_frame(df, replace(META, target_measure="quantity_net")).ok


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_non_finite_values_are_refused(value):
    assert "non_finite" in codes(minimal(1).assign(quantity_sold=[value]))


def test_nan_quantity_with_missing_status_is_accepted():
    assert validate_frame(minimal(1).assign(quantity_sold=[np.nan], observation_status="missing"), META).ok


def test_text_measures_are_refused_not_coerced():
    df = minimal(1).assign(quantity_sold=["1,5"])
    assert "measure_not_numeric" in codes(df)


def test_excess_precision_and_fractional_units_are_warnings():
    meta = replace(META, unit_of_measure="unit")
    r = validate_frame(minimal(1).assign(quantity_sold=[1.1234567]), meta)
    assert r.ok and {"excess_precision", "fractional_units"} <= set(r.codes())
    assert validate_frame(minimal(1).assign(quantity_sold=[1.5]), replace(META, unit_of_measure="kg")).ok


# --- dates -----------------------------------------------------------------------
@pytest.mark.parametrize("value,code", [("2024-02-30", "date_invalid"), ("01/02/2024", "date_invalid"),
                                        ("2024-1-5", "date_invalid"), (None, "date_invalid")])
def test_invalid_text_dates(value, code):
    df = minimal(1).astype({"date": object})
    df["date"] = [value]
    assert code in codes(df)


def test_iso_text_dates_and_leap_day_are_valid():
    df = minimal(1).astype({"date": object})
    df["date"] = ["2024-02-29"]
    assert validate_frame(df, META).ok


def test_dates_with_time_or_timezone_are_refused():
    assert "date_has_time" in codes(minimal(1).assign(date=pd.to_datetime(["2024-01-01 10:00"])))
    assert "date_timezone" in codes(minimal(1).assign(date=pd.to_datetime(["2024-01-01"]).tz_localize("UTC")))


def test_duplicate_primary_key_is_refused():
    df = pd.concat([minimal(1), minimal(1)], ignore_index=True)
    assert "duplicate_key" in codes(df)


# --- montants, unités, devises ----------------------------------------------------
def test_amount_without_quantity_is_refused():
    no_qty_col = pd.DataFrame({"date": pd.to_datetime(["2024-01-01"]), "entity_id": ["S1"], "product_id": ["P1"],
                               "observation_status": ["observed"], "revenue_gross": [99.9]})
    assert {"no_quantity_measure", "target_missing"} <= set(codes(no_qty_col, replace(META, currency="EUR")))
    row_level = minimal(1).assign(quantity_sold=[np.nan], revenue_gross=[99.9])
    assert "amount_without_quantity" in codes(row_level, replace(META, currency="EUR"))


def test_quantity_without_amount_is_valid():
    assert validate_frame(minimal(), META).ok


def test_money_requires_a_dataset_currency():
    df = minimal(1).assign(unit_price=[2.0])
    assert "currency_missing" in codes(df)
    assert validate_frame(df, replace(META, currency="EUR")).ok


def test_different_currencies_are_refused():
    df = minimal(2).assign(unit_price=[2.0, 2.0], currency=["EUR", "USD"])
    assert "currency_mixed" in codes(df, replace(META, currency="EUR"))


def test_invalid_currency_code_is_refused():
    assert "currency_invalid" in codes(minimal(1), replace(META, currency="euro"))


def test_incompatible_units_for_one_product_are_refused():
    df = minimal(2).assign(unit_of_measure=["kg", "unit"])
    assert "unit_mixed" in codes(df)
    assert "enum_invalid" in codes(minimal(1).assign(unit_of_measure=["caisse"]))


def test_promo_must_be_boolean():
    assert "flag_not_boolean" in codes(minimal(1).assign(on_promo=[15]))


def test_price_must_be_positive_and_negative_stock_warns():
    assert "not_positive" in codes(minimal(1).assign(unit_price=[0.0]), replace(META, currency="EUR"))
    r = validate_frame(minimal(1).assign(stock_on_hand=[-2.0]), META)
    assert r.ok and "negative_stock" in r.codes()


# --- structure ------------------------------------------------------------------------
@pytest.mark.parametrize("col", ["date", "entity_id", "product_id", "observation_status"])
def test_missing_required_columns(col):
    assert "column_missing" in codes(minimal().drop(columns=[col]))


def test_unknown_columns_are_refused_extensions_accepted():
    assert "column_unknown" in codes(minimal(quantite=1))
    assert validate_frame(minimal(x_note="libre"), META).ok


def test_empty_dataset_is_blocking():
    assert "empty_dataset" in codes(minimal(0))


def test_violations_are_aggregated_per_field_with_examples():
    df = minimal(10).assign(quantity_sold=[-1.0] * 10)
    v = [x for x in validate_frame(df, META).errors if x.code == "below_minimum"]
    assert len(v) == 1 and v[0].count == 10 and v[0].field == "quantity_sold" and v[0].examples == (0, 1, 2, 3, 4)
    assert validate_frame(df, META).by_field()["quantity_sold"]


def test_validation_does_not_modify_input():
    df = minimal(5, unit_price=[1.0] * 5)
    before = df.copy(deep=True)
    validate_frame(df, META)
    pd.testing.assert_frame_equal(df, before)


def test_assert_valid_raises_with_codes():
    with pytest.raises(ContractError, match="below_minimum"):
        assert_valid(minimal(1).assign(quantity_sold=[-1.0]), META)


def test_metadata_problems():
    assert "metadata_missing" in codes(minimal(), replace(META, organization_id=" "))
    assert "target_invalid" in codes(minimal(), replace(META, target_measure="revenue_gross"))
    assert validate_frame(minimal(), replace(META, target_measure=None)).ok


# --- sérialisation, provenance, versions -------------------------------------------------
def _import_meta():
    return ImportMetadata(import_id="imp-1", organization_id="org-1", workspace_id="ws-1",
                          received_at="2026-12-17T10:00:00Z",
                          sources=(SourceFile("f1", "ventes.csv", "a" * 64, 123, "cp1252", ";"),),
                          column_mapping={"quantity_sold": "Qté vendue"},
                          rules_applied=(TransformationRecord("trim_ids", "1", "espaces de bord retirés", 2),))


def test_json_round_trip_preserves_values_types_and_provenance():
    df = minimal(3, unit_price=[2.5, np.nan, 2.5], on_promo=pd.array([True, None, False], dtype="boolean"),
                 source_file_id="f1", source_line=[1.0, 2.0, 3.0]).assign(product_id=["00123"] * 3)
    meta = replace(META, currency="EUR", transformations=(TransformationRecord("r", "1", "d"),))
    text = to_json(df, meta, _import_meta())
    back, meta2, imp2 = from_json(text)
    assert meta2 == meta and imp2 == _import_meta()
    assert back["product_id"].tolist() == ["00123"] * 3
    assert canonical_fingerprint(back) == canonical_fingerprint(df)
    assert to_json(back, meta2, imp2) == text                           # mêmes octets


def test_json_is_strict():
    assert "NaN" not in to_json(minimal(1).assign(quantity_sold=[np.nan], observation_status="missing"), META)
    with pytest.raises(ContractError):
        to_json(minimal(1).assign(quantity_sold=[np.inf]), META)
    doc = json.loads(to_json(minimal(1), META))
    with pytest.raises(ContractError):
        from_json(json.dumps(doc).replace("1.0", "NaN"))


def test_json_reader_does_not_coerce_wrong_types():
    df = rows_to_frame([{"date": "2024-01-01", "entity_id": 12, "product_id": "P1",
                         "observation_status": "observed", "quantity_sold": "3"}])
    assert {"identifier_not_text", "measure_not_numeric"} <= set(codes(df))


def test_json_unknown_fields_are_refused():
    doc = json.loads(to_json(minimal(1), META))
    doc["rows"][0]["quantite"] = 1
    with pytest.raises(ContractError, match="hors contrat"):
        from_json(json.dumps(doc))
    doc = json.loads(to_json(minimal(1), META))
    doc["dataset"]["couleur"] = "bleu"
    with pytest.raises(ContractError, match="inconnu"):
        from_json(json.dumps(doc))


@pytest.mark.parametrize("version,ok", [("1.0.0", True), ("1.0.7", True), ("1.1.0", False), ("2.0.0", False),
                                        ("0.9.0", False), ("v1", False)])
def test_version_compatibility(version, ok):
    doc = json.loads(to_json(minimal(1), META))
    doc["contract"]["version"] = version
    if ok:
        from_json(json.dumps(doc))
    else:
        with pytest.raises(ContractVersionError):
            from_json(json.dumps(doc))


def test_unknown_contract_name_is_refused():
    doc = json.loads(to_json(minimal(1), META))
    doc["contract"]["name"] = "autre.contrat"
    with pytest.raises(ContractVersionError):
        from_json(json.dumps(doc))


def test_json_schema_snapshot_is_stable():
    path = Path(C.__file__).parent / "schemas" / f"{C.CONTRACT_NAME}-{C.CONTRACT_VERSION}.schema.json"
    assert json.loads(path.read_text(encoding="utf-8")) == json_schema()
    assert schema_json() == schema_json()
    rows = json_schema()["properties"]["rows"]["items"]
    assert set(rows["required"]) == set(C.REQUIRED_COLUMNS)
    assert set(rows["properties"]) == set(C.FIELD_BY_NAME)


# --- identifiants et empreintes -----------------------------------------------------------
def test_fingerprint_ignores_row_column_order_and_storage_type():
    a = minimal(5)
    b = a.iloc[::-1][list(reversed(a.columns))].reset_index(drop=True)
    c = a.astype({"date": object}).assign(date=a["date"].dt.strftime("%Y-%m-%d"))
    assert canonical_fingerprint(a) == canonical_fingerprint(b) == canonical_fingerprint(c)
    assert canonical_fingerprint(a) != canonical_fingerprint(a.assign(product_id="0P1"))
    assert canonical_fingerprint(a.assign(product_id="00123")) != canonical_fingerprint(a.assign(product_id="123"))


def test_fingerprint_is_unambiguous_for_text_boundaries():
    a = minimal(2).assign(entity_id=["ab", "c"])
    b = minimal(2).assign(entity_id=["a", "bc"])
    assert canonical_fingerprint(a) != canonical_fingerprint(b)


def test_dataset_version_id_is_deterministic_and_semantic():
    df = minimal(5)
    assert dataset_version_id(df, META) == dataset_version_id(df.copy(), META)
    assert dataset_version_id(df, META) != dataset_version_id(df, replace(META, target_measure="quantity_net"))
    assert dataset_version_id(df, META) == dataset_version_id(df, replace(META, import_ids=("imp-x",)))


def test_import_ids_are_unique():
    assert len({new_import_id() for _ in range(200)}) == 200


# --- propriété (générative, graine fixe, sans dépendance) ------------------------------------
@pytest.mark.parametrize("seed", range(5))
def test_property_valid_random_frames_round_trip(seed):
    rng = np.random.default_rng(seed)
    n = 200
    sold = rng.integers(0, 20, n).astype(float)
    ret = np.minimum(rng.integers(0, 3, n), sold).astype(float)
    df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n), "entity_id": "S1",
                       "product_id": [f"{rng.integers(0, 999):05d}" for _ in range(n)],
                       "quantity_sold": sold, "quantity_returned": ret, "quantity_net": sold - ret})
    df["observation_status"] = np.where((sold == 0) & (ret == 0), "explicit_zero", "observed")
    assert validate_frame(df, META).ok
    back, _, _ = from_json(to_json(df, META))
    assert canonical_fingerprint(back) == canonical_fingerprint(df)
    broken = df.copy()
    i = int(rng.integers(0, n))
    broken.loc[i, "quantity_net"] += 1
    v = [x for x in validate_frame(broken, META).errors if x.code == "net_inconsistent"]
    assert v and v[0].count == 1 and v[0].examples == (i,)
