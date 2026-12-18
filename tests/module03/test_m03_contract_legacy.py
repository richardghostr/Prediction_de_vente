"""L01 — compatibilité : sortie actuelle de `normalize` → contrat, via l'adaptateur en lecture seule."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from m03_synth import COMPANIES, days

from src.ingestion.contract import SINGLE_ENTITY
from src.ingestion.legacy import (L04_COLUMNS, LegacyContext, LegacyConversionError, from_legacy_frame,
                                  infer_context_from_meta)
from src.ingestion.validation import validate_frame
from src.workspace import ingest as ing

MAP = {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"}
CTX = LegacyContext("org-1", "ws-1", quantity_semantics="gross", missing_days="zero", implicit_store=False)


def _historical(df):
    """Format historique (avant L04, fichiers `data/original` des espaces existants) : sans statut des jours,
    sans provenance des prix, magasin implicite écrit « MAGASIN »."""
    out = df.drop(columns=[c for c in L04_COLUMNS if c in df.columns])
    return out.assign(store_id=out["store_id"].replace({ing.SINGLE_STORE: "MAGASIN"}))


def _legacy(missing_days="zero", with_price=False):
    d = days(200)
    raw = pd.DataFrame({"date": np.repeat(d[::2], 2), "magasin": ["S1", "S2"] * 100, "produit": "00123",
                        "qte": [3, 0] * 100})
    m = dict(MAP)
    if with_price:
        raw["prix"] = "2,50"
        m["price"] = "prix"
    df, rep = ing.normalize(raw, m, missing_days=missing_days)
    return _historical(df)


def test_l04_output_converts_with_statuses_and_price_provenance():
    """Sortie L04 : statut de chaque jour et provenance des prix repris tels quels, sans perte annoncée."""
    d = days(200)
    raw = pd.DataFrame({"date": np.repeat(d[::2], 2), "magasin": ["S1", "S2"] * 100, "produit": "00123",
                        "qte": [3, 0, 0, 3] * 50, "prix": "2,50"})      # ventes et zéros écrits, jours sur deux
    df, _ = ing.normalize(raw, {**MAP, "price": "prix"})
    conv = from_legacy_frame(df, LegacyContext("o", "w", "gross", "unknown", False, currency="EUR"))
    assert validate_frame(conv.frame, conv.metadata).ok
    assert {"observed", "explicit_zero", "missing"} == set(conv.frame["observation_status"])
    assert set(conv.frame["price_source"].dropna()) <= {"observed", "carried_forward"}
    assert not any("provenance des prix" in x for x in conv.losses)
    single, _ = ing.normalize(raw.drop(columns="magasin").drop_duplicates("date"),
                              {"date": "date", "product_id": "produit", "quantity": "qte"})
    conv = from_legacy_frame(single, LegacyContext("o", "w", "gross", "unknown", None))   # réservé : implicite
    assert conv.frame["entity_id"].unique().tolist() == [SINGLE_ENTITY] and conv.metadata.entity_implicit


def test_current_normalize_output_converts_to_a_valid_contract_frame():
    legacy = _legacy()
    conv = from_legacy_frame(legacy, CTX)
    r = validate_frame(conv.frame, conv.metadata)
    assert r.ok, r.to_document()
    assert conv.frame["product_id"].unique().tolist() == ["00123"]
    assert conv.frame["quantity_sold"].sum() == legacy["quantity"].sum()          # conservation
    assert len(conv.frame) == len(legacy)
    assert set(conv.frame["observation_status"]) <= {"observed", "imputed"}
    assert conv.metadata.imputation_policy == "legacy.missing_days_zero"
    assert any("imputed" in x for x in conv.losses)


def test_unknown_missing_days_mode_gives_missing_and_explicit_zero():
    conv = from_legacy_frame(_legacy("unknown"), LegacyContext("o", "w", "gross", "unknown", False))
    assert validate_frame(conv.frame, conv.metadata).ok
    assert {"missing", "explicit_zero", "observed"} >= set(conv.frame["observation_status"])
    assert "missing" in set(conv.frame["observation_status"])


def test_input_is_never_modified():
    legacy = _legacy(with_price=True)
    before = legacy.copy(deep=True)
    from_legacy_frame(legacy, LegacyContext("o", "w", "gross", "zero", False, currency="EUR"))
    pd.testing.assert_frame_equal(legacy, before)


@pytest.mark.parametrize("field,expected", [("quantity_semantics", "sémantique"), ("missing_days", "jours absents")])
def test_unknown_semantics_are_refused(field, expected):
    ctx = LegacyContext("o", "w", **{**{"quantity_semantics": "gross", "missing_days": "zero",
                                        "implicit_store": False}, field: None})
    with pytest.raises(LegacyConversionError, match=expected):
        from_legacy_frame(_legacy(), ctx)


def test_price_without_currency_is_refused_not_invented():
    with pytest.raises(LegacyConversionError, match="devise"):
        from_legacy_frame(_legacy(with_price=True), CTX)
    conv = from_legacy_frame(_legacy(with_price=True), LegacyContext("o", "w", "gross", "zero", False, currency="EUR"))
    assert conv.metadata.currency == "EUR" and set(conv.frame["price_source"].dropna()) == {"unknown"}
    assert any("provenance des prix" in x for x in conv.losses)
    assert validate_frame(conv.frame, conv.metadata).ok


def test_net_semantics_never_rebuild_gross():
    conv = from_legacy_frame(_legacy(), LegacyContext("o", "w", "net", "zero", False))
    assert "quantity_sold" not in conv.frame and conv.metadata.target_measure == "quantity_net"
    assert any("aucune reconstruction du brut" in x for x in conv.losses)


def test_implicit_store_is_declared_not_guessed():
    raw = pd.DataFrame({"date": days(150), "produit": "A", "qte": 2})
    legacy, _ = ing.normalize(raw, {"date": "date", "product_id": "produit", "quantity": "qte"})
    legacy = _historical(legacy)                          # espace importé avant L04
    with pytest.raises(LegacyConversionError, match="MAGASIN"):
        from_legacy_frame(legacy, LegacyContext("o", "w", "gross", "zero", None))
    conv = from_legacy_frame(legacy, LegacyContext("o", "w", "gross", "zero", True))
    assert conv.frame["entity_id"].unique().tolist() == [SINGLE_ENTITY] and conv.metadata.entity_implicit
    assert validate_frame(conv.frame, conv.metadata).ok
    real = from_legacy_frame(legacy, LegacyContext("o", "w", "gross", "zero", False))   # vrai magasin « MAGASIN »
    assert real.frame["entity_id"].unique().tolist() == ["MAGASIN"]


def test_implicit_store_refused_for_multi_store_history():
    with pytest.raises(LegacyConversionError, match="plusieurs magasins"):
        from_legacy_frame(_legacy(), LegacyContext("o", "w", "gross", "zero", True))


def test_promo_rates_are_refused_as_ambiguous():
    legacy = _legacy().assign(on_promo=[15.0] + [0.0] * (len(_legacy()) - 1))
    with pytest.raises(LegacyConversionError, match="on_promo"):
        from_legacy_frame(legacy, CTX)


def test_context_inference_only_uses_recorded_facts():
    ctx = infer_context_from_meta({"mapping": {"store_id": None}, "missing_days": "zero",
                                   "notes": ["3 ligne(s) de retour (quantité négative) écartée(s) : …"]}, "o", "w")
    assert ctx.implicit_store is True and ctx.quantity_semantics == "gross" and ctx.missing_days == "zero"
    ctx = infer_context_from_meta({}, "o", "w")
    assert ctx.implicit_store is None and ctx.quantity_semantics is None and ctx.missing_days is None


@pytest.mark.parametrize("key,mapping", [
    ("E", {"date": "date", "store_id": "store", "product_id": "sku", "quantity": "qty"}),
    ("F", {"date": "date", "product_id": "produit", "quantity": "qte"}),
    ("G", {"date": "date", "product_id": "produit", "quantity": "qte"}),
])
def test_synthetic_companies_current_output_is_contract_compatible(key, mapping):
    c = COMPANIES[key]()
    name = next(iter(c.files))
    raw = pd.read_csv(pd.io.common.BytesIO(c.files[name]), dtype=str)
    legacy, _ = ing.normalize_with(raw, mapping, {"quarantine.rows": "exclude"} if key == "F" else {})
    conv = from_legacy_frame(legacy, LegacyContext("o", "w", "gross", "unknown", "store_id" not in mapping))
    r = validate_frame(conv.frame, conv.metadata)
    assert r.ok, r.to_document()
    assert conv.frame["quantity_sold"].sum() == pytest.approx(legacy["quantity"].sum())
