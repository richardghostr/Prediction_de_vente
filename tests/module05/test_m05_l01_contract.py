"""M05-L01, parties B à D : contrat `horizon.inventory`, temporalité, import transactionnel, ancienne colonne de stock.

Toutes les valeurs attendues sont calculées à la main dans le commentaire du test, jamais tirées du code testé.
Données synthétiques ; chaque test a son propre espace temporaire (`tmp_path`).
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.inventory import contract as C
from src.inventory import mapping as M
from src.inventory import store as S
from src.inventory import temporal as T

ORG = "org-A"
D = pd.Timestamp


def snap(rows):
    """rows : (magasin, produit, mesure, quantité, unité, effet, connu)."""
    return pd.DataFrame(rows, columns=["store_id", "product_id", "measure", "quantity", "unit", "effective_date",
                                       "known_at"]).assign(source="test")


def imp(ws, kind, df, **kw):
    return S.import_table(ws, kind, df, {c: c for c in df.columns}, ORG, "test", **kw)


# ----------------------------------------------------------------------------------------------- zéro et inconnu
def test_blank_is_unknown_never_zero_and_zero_is_known():
    v = C.validate("stock_snapshot", snap([("S1", "P1", "disponible", "0", "u", "2026-12-01", "2026-12-01"),
                                           ("S1", "P2", "disponible", "", "u", "2026-12-01", "2026-12-01")]), ORG)
    f = v.frame
    assert f.loc[0, "quantity"] == 0.0 and f.loc[0, "value_status"] == C.KNOWN
    assert np.isnan(f.loc[1, "quantity"]) and f.loc[1, "value_status"] == C.UNKNOWN
    assert v.rejected == 0


def test_blank_declared_as_known_is_rejected_and_estimated_is_not_importable():
    df = snap([("S1", "P1", "disponible", "", "u", "2026-12-01", "2026-12-01"),
               ("S1", "P2", "disponible", "3", "u", "2026-12-01", "2026-12-01")])
    df["value_status"] = ["connue", "estimée"]
    v = C.validate("stock_snapshot", df, ORG)
    codes = {i["code"] for i in v.issues}
    assert v.rejected == 2 and {"valeur_absente_mais_connue", "statut_estime_importe"} <= codes


# --------------------------------------------------------------------------------------- négatifs et incohérences
def test_negative_values_follow_business_semantics():
    """physique −1 : rejeté ; disponible −2 : accepté avec avertissement ; réservé −1 : rejeté."""
    v = C.validate("stock_snapshot", snap([("S1", "P1", "physique", "-1", "u", "2026-12-01", "2026-12-01"),
                                           ("S1", "P1", "disponible", "-2", "u", "2026-12-01", "2026-12-01"),
                                           ("S1", "P1", "reserve", "-1", "u", "2026-12-01", "2026-12-01")]), ORG)
    assert v.frame["validation_status"].tolist() == [C.REJECTED, C.WARNING, C.REJECTED]


def test_order_lines_reject_inconsistent_quantities_and_dates():
    df = pd.DataFrame({"order_id": ["C1", "C2", "C3"], "line_id": ["1", "1", "1"], "supplier_id": "F1",
                       "store_id": "S1", "product_id": "P1", "ordered_quantity": ["10", "-5", "10"],
                       "cancelled_quantity": ["12", "", ""], "unit": "u",
                       "order_date": ["2026-12-05", "2026-12-05", "2026-12-05"],
                       "expected_receipt_date": ["2026-12-10", "2026-12-10", "2026-12-01"],
                       "status": "ouverte", "effective_date": "2026-12-05", "known_at": "2026-12-05",
                       "source": "t"})
    v = C.validate("purchase_order_line", df, ORG)
    codes = {i["code"] for i in v.issues}
    assert v.rejected == 3
    assert {"annulation_superieure", "ordered_quantity_negatif", "reception_avant_commande"} <= codes


# --------------------------------------------------------------------------------------------------------- unités
def test_incompatible_units_are_rejected_never_converted(tmp_path):
    df = snap([("S1", "P1", "disponible", "12", "kg", "2026-12-01", "2026-12-01"),
               ("S1", "P2", "disponible", "5", "u", "2026-12-01", "2026-12-01")])
    rep = imp(tmp_path, "stock_snapshot", df, reference_units={"P1": "u", "P2": "u"})
    assert rep["accepted"] == 1 and rep["rejected"] == 1
    got = S.read(tmp_path, "stock_snapshot")
    assert got["product_id"].tolist() == ["P2"] and got["quantity"].tolist() == [5.0]


# --------------------------------------------------------------------------------------------- identifiants
def test_unicode_ids_and_leading_zeros_are_kept_as_written(tmp_path):
    ids = ["0042", "Café-Crème", "產品-７", "00"]
    df = snap([("Ｓ０１", p, "final", "1", "u", "2026-12-01", "2026-12-01") for p in ids])
    imp(tmp_path, "stock_snapshot", df)
    got = S.read(tmp_path, "stock_snapshot")
    assert sorted(got["product_id"]) == sorted(ids) and set(got["store_id"]) == {"Ｓ０１"}


# ------------------------------------------------------------------------------------ doublons et idempotence
def test_same_file_twice_is_idempotent_and_technical_duplicates_are_counted(tmp_path):
    row = ("S1", "P1", "final", "4", "u", "2026-12-01", "2026-12-01")
    df = snap([row, row, ("S1", "P2", "final", "6", "u", "2026-12-01", "2026-12-01")])
    a = imp(tmp_path, "stock_snapshot", df)
    assert a["status"] == "importe" and a["accepted"] == 2
    assert any(i["code"] == "doublon_technique" and i["count"] == 1 for i in a["issues"])
    b = imp(tmp_path, "stock_snapshot", df)
    assert b["status"] == "deja_importe"
    assert len(S.manifest(tmp_path)["batches"]) == 1 and len(S.read(tmp_path, "stock_snapshot")) == 2


def test_conflicting_values_with_same_knowledge_date_are_rejected(tmp_path):
    """Dans un même fichier : 4 et 5 pour la même clé, le même effet et la même connaissance → 2 rejets. Contre un
    lot antérieur : 9 au lieu de 4 à la même date de connaissance → rejet ; la correction connue plus tard passe."""
    clash = snap([("S1", "P1", "final", "4", "u", "2026-12-01", "2026-12-01"),
                  ("S1", "P1", "final", "5", "u", "2026-12-01", "2026-12-01")])
    with pytest.raises(C.ContractError):
        imp(tmp_path, "stock_snapshot", clash)
    imp(tmp_path, "stock_snapshot", snap([("S1", "P1", "final", "4", "u", "2026-12-01", "2026-12-01")]))
    with pytest.raises(C.ContractError):
        imp(tmp_path, "stock_snapshot", snap([("S1", "P1", "final", "9", "u", "2026-12-01", "2026-12-01")]))
    ok = imp(tmp_path, "stock_snapshot", snap([("S1", "P1", "final", "9", "u", "2026-12-01", "2026-12-03")]))
    assert ok["status"] == "importe"


# ------------------------------------------------------------------------------------------- temporalité (C)
def test_planned_delivery_is_known_today_even_if_in_the_future(tmp_path):
    """Commande passée le 01/12, connue le 01/12, réception prévue le 20/12 : visible dès le 02/12."""
    po = pd.DataFrame({"order_id": ["C1"], "line_id": ["1"], "supplier_id": ["F1"], "store_id": ["S1"],
                       "product_id": ["P1"], "ordered_quantity": ["50"], "cancelled_quantity": ["0"], "unit": ["u"],
                       "order_date": ["2026-12-01"], "expected_receipt_date": ["2026-12-20"], "status": ["ouverte"],
                       "effective_date": ["2026-12-01"], "known_at": ["2026-12-01"]})
    imp(tmp_path, "purchase_order_line", po)
    st = T.order_lines_as_of(S.read(tmp_path, "purchase_order_line"), S.read(tmp_path, "receipt"), "2026-12-02")
    assert len(st) == 1 and st.loc[0, "expected_receipt_date"] == D("2026-12-20")
    assert st.loc[0, "remaining"] == 50.0 and not st.loc[0, "late"]
    assert T.order_lines_as_of(S.read(tmp_path, "purchase_order_line"), S.read(tmp_path, "receipt"),
                               "2026-11-30").empty


def test_real_receipt_is_never_known_retroactively(tmp_path):
    """Reçue le 10/12, enregistrée le 12/12 : invisible le 11/12, visible le 12/12."""
    rc = pd.DataFrame({"receipt_id": ["R1"], "order_id": ["C1"], "line_id": ["1"], "store_id": ["S1"],
                       "product_id": ["P1"], "received_quantity": ["30"], "unit": ["u"],
                       "effective_date": ["2026-12-10"], "known_at": ["2026-12-12"]})
    imp(tmp_path, "receipt", rc)
    r = S.read(tmp_path, "receipt")
    assert T.as_known_at(r, "2026-12-11", C.TABLES["receipt"]["key"]).empty
    assert len(T.as_known_at(r, "2026-12-12", C.TABLES["receipt"]["key"])) == 1


def test_backdated_correction_does_not_rewrite_the_past(tmp_path):
    """Relevé du 05/12 = 10 (connu le 05/12) ; correction du même relevé = 7, connue le 09/12.
    Décision du 06/12 : 10 ; décision du 09/12 : 7."""
    imp(tmp_path, "stock_snapshot", snap([("S1", "P1", "final", "10", "u", "2026-12-05", "2026-12-05")]))
    imp(tmp_path, "stock_snapshot", snap([("S1", "P1", "final", "7", "u", "2026-12-05", "2026-12-09")]))
    assert S.known_at(tmp_path, "stock_snapshot", "2026-12-06")["quantity"].tolist() == [10.0]
    assert S.known_at(tmp_path, "stock_snapshot", "2026-12-09")["quantity"].tolist() == [7.0]


def test_snapshot_known_before_its_effective_date_is_rejected():
    v = C.validate("stock_snapshot", snap([("S1", "P1", "final", "1", "u", "2026-12-05", "2026-12-04")]), ORG)
    assert v.rejected == 1 and v.issues[0]["code"] == "connu_avant_effet"


def test_knowledge_date_is_never_guessed():
    df = snap([("S1", "P1", "final", "1", "u", "2026-12-05", "2026-12-05")]).drop(columns="known_at")
    with pytest.raises(C.ContractError, match="Date de connaissance requise"):
        S.prepare("stock_snapshot", df, {c: c for c in df.columns}, ORG, "t")
    v = S.prepare("stock_snapshot", df, {c: c for c in df.columns}, ORG, "t", known_at="2026-12-06")
    assert v.frame.loc[0, "known_at"] == D("2026-12-06")


# ------------------------------------------------------------------------ réceptions partielles, annulations
def _po(cancelled, status="partiellement_recue", expected="2026-12-08"):
    return pd.DataFrame({"order_id": ["C1"], "line_id": ["1"], "supplier_id": ["F1"], "store_id": ["S1"],
                         "product_id": ["P1"], "ordered_quantity": ["100"], "cancelled_quantity": [cancelled],
                         "unit": ["u"], "order_date": ["2026-12-01"], "expected_receipt_date": [expected],
                         "status": [status], "effective_date": ["2026-12-01"], "known_at": ["2026-12-01"]})


def _receipts():
    return pd.DataFrame({"receipt_id": ["R1", "R2"], "order_id": ["C1", "C1"], "line_id": ["1", "1"],
                         "store_id": ["S1", "S1"], "product_id": ["P1", "P1"], "received_quantity": ["30", "20"],
                         "unit": ["u", "u"], "effective_date": ["2026-12-05", "2026-12-08"],
                         "known_at": ["2026-12-05", "2026-12-08"]})


def test_partial_receipts_and_cancellations(tmp_path):
    """Commandé 100, annulé 10, reçu 30 (05/12) puis 20 (08/12).
    Le 06/12 : reste 100 − 10 − 30 = 60 ; le 09/12 : 100 − 10 − 50 = 40, et en retard (prévu le 08/12)."""
    imp(tmp_path, "purchase_order_line", _po("10"))
    imp(tmp_path, "receipt", _receipts())
    L, R = S.read(tmp_path, "purchase_order_line"), S.read(tmp_path, "receipt")
    a = T.order_lines_as_of(L, R, "2026-12-06").iloc[0]
    b = T.order_lines_as_of(L, R, "2026-12-09").iloc[0]
    assert (a["received_known"], a["remaining"], a["late"]) == (30.0, 60.0, False)
    assert (b["received_known"], b["remaining"], b["late"]) == (50.0, 40.0, True)


def test_unknown_cancellation_leaves_the_remainder_unknown_with_an_upper_bound(tmp_path):
    """Annulation inconnue : reste inconnu (jamais 100 − 0 − 30 présenté comme sûr), borne haute 100 − 30 = 70."""
    imp(tmp_path, "purchase_order_line", _po(""))
    imp(tmp_path, "receipt", _receipts())
    s = T.order_lines_as_of(S.read(tmp_path, "purchase_order_line"), S.read(tmp_path, "receipt"), "2026-12-06")
    assert np.isnan(s.loc[0, "remaining"]) and s.loc[0, "remaining_status"] == C.UNKNOWN
    assert s.loc[0, "remaining_max"] == 70.0


def test_cancelled_line_has_nothing_left_and_no_observed_lead_time(tmp_path):
    imp(tmp_path, "purchase_order_line", _po("100", status="annulee"))
    L, R = S.read(tmp_path, "purchase_order_line"), S.read(tmp_path, "receipt")
    s = T.order_lines_as_of(L, R, "2026-12-20")
    assert s.loc[0, "remaining"] == 0.0 and not s.loc[0, "late"]
    assert T.observed_lead_times(L, R, "2026-12-20").empty


def test_observed_lead_time_uses_only_receipts_known_at_t(tmp_path):
    """Commandé 50 le 01/12, reçu en entier le 08/12 (connu le 08/12) : délai 7 jours, inconnu avant le 08/12."""
    po = _po("0", status="recue")
    po["ordered_quantity"] = ["50"]
    imp(tmp_path, "purchase_order_line", po)
    rc = _receipts().iloc[[1]].assign(received_quantity="50")
    imp(tmp_path, "receipt", rc)
    L, R = S.read(tmp_path, "purchase_order_line"), S.read(tmp_path, "receipt")
    assert T.observed_lead_times(L, R, "2026-12-07").empty
    assert T.observed_lead_times(L, R, "2026-12-08")["lead_time_days"].tolist() == [7.0]


# --------------------------------------------------------------------------------- fraîcheur et mesures
def test_freshness_requires_an_explicit_threshold_and_measures_are_never_summed(tmp_path):
    """Relevés du 01/12 : physique 10 et disponible 8 (même marchandise). Le 06/12 : âge 5 jours ; seuil 3 jours :
    périmé. Deux lignes distinctes, aucune somme (pas de 18)."""
    imp(tmp_path, "stock_snapshot", snap([("S1", "P1", "physique", "10", "u", "2026-12-01", "2026-12-01"),
                                          ("S1", "P1", "disponible", "8", "u", "2026-12-01", "2026-12-01")]))
    k = T.latest_snapshots(S.read(tmp_path, "stock_snapshot"), "2026-12-06")
    assert len(k) == 2 and k["frais"].isna().all() and set(k["age_days"]) == {5.0}
    assert 18.0 not in k["quantity"].tolist()
    k3 = T.latest_snapshots(S.read(tmp_path, "stock_snapshot"), "2026-12-06", max_age_days=3)
    assert (~k3["frais"].astype(bool)).all()
    assert T.measure(k, "disponible")["quantity"].tolist() == [8.0]


# ---------------------------------------------------------------------------------- isolation, transactions
def test_rows_of_another_organization_are_rejected_and_spaces_are_isolated(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    df = snap([("S1", "P1", "final", "1", "u", "2026-12-01", "2026-12-01"),
               ("S1", "P2", "final", "2", "u", "2026-12-01", "2026-12-01")])
    df["organization_id"] = [ORG, "org-B"]
    rep = imp(a, "stock_snapshot", df)
    assert rep["accepted"] == 1 and any(i["code"] == "organisation_etrangere" for i in rep["issues"])
    assert S.read(b, "stock_snapshot").empty


def test_interrupted_import_publishes_nothing(tmp_path, monkeypatch):
    df = snap([("S1", "P1", "final", "1", "u", "2026-12-01", "2026-12-01")])

    def boom(tx):
        raise RuntimeError("panne simulée avant publication")
    with pytest.raises(RuntimeError):
        imp(tmp_path, "stock_snapshot", df, _before_publish=boom)
    assert not (tmp_path / "inventory").exists()
    from src.workspace import publish
    real, calls = publish._replace, []

    def fail_second(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError("panne simulée pendant la bascule")
        return real(src, dst)
    monkeypatch.setattr(publish, "_replace", fail_second)
    with pytest.raises(Exception):
        imp(tmp_path, "stock_snapshot", df)
    monkeypatch.setattr(publish, "_replace", real)
    assert S.manifest(tmp_path)["batches"] == [] and not list((tmp_path / "inventory").glob("batches/*.csv"))
    assert imp(tmp_path, "stock_snapshot", df)["status"] == "importe"


# ------------------------------------------------------------------------------------------ mapping
def test_mapping_proposes_in_words_and_asks_the_meaning_of_a_bare_stock_column():
    cols = ["Code magasin", "Article", "Stock", "Unité", "Date"]
    props = {p["column"]: p for p in M.propose(cols, "stock_snapshot")}
    assert props["Code magasin"]["field"] == "store_id" and props["Code magasin"]["level"] == M.SURE
    assert props["Stock"]["level"] == M.CONFIRM and props["Stock"]["question"] == "measure"
    assert all(p["level"] in (M.SURE, M.LIKELY, M.CONFIRM) for p in props.values())


def test_mapping_validation_is_server_side():
    errs = M.validate_mapping("stock_snapshot", {"Stock": "quantity", "X": "prix_magique"}, {"measure": "beaucoup"},
                              ["Stock", "X"])
    joined = " ".join(errs)
    assert "hors contrat" in joined and "hors liste" in joined and "store_id" in joined


# --------------------------------------------------------------------- ancienne colonne de stock (D)
def test_legacy_stock_column_is_never_reinterpreted_without_explicit_qualification(tmp_path):
    hist = pd.DataFrame({"date": pd.to_datetime(["2026-12-01", "2026-12-02"]), "store": ["S1", "S1"],
                         "product": ["P1", "P1"], "stock": [5.0, 0.0], "sales": [2.0, 3.0]})
    before = sorted(p.name for p in tmp_path.iterdir())
    assert S.legacy_stock_status(tmp_path)["meaning"] == "non_qualifiee"
    with pytest.raises(C.ContractError, match="qualifiez"):
        S.legacy_snapshots(tmp_path, hist, "stock", "store", "product", "date", ORG, "2026-12-03", "u")
    with pytest.raises(C.ContractError):
        S.qualify_legacy_stock(tmp_path, "disponible_courant", "qa")
    S.qualify_legacy_stock(tmp_path, "final_physique", "qa")
    snaps = S.legacy_snapshots(tmp_path, hist, "stock", "store", "product", "date", ORG, "2026-12-03", "u")
    assert snaps["measure"].tolist() == ["final", "final"]
    assert (snaps["known_at"] == D("2026-12-03")).all()           # connus à l'import, pas à leur date d'effet
    # seuls `inventory/` et le verrou de publication M03 (`jobs/.publish.lock`, hors racine des espaces) apparaissent
    assert set(p.name for p in tmp_path.iterdir()) - set(before) <= {"inventory", "jobs"}
    assert json.loads((tmp_path / "inventory" / "legacy_stock.json").read_text(encoding="utf-8"))["decided_by"] == "qa"


def test_sales_only_space_has_an_empty_inventory_and_nothing_is_written(tmp_path):
    assert S.manifest(tmp_path)["batches"] == [] and S.read(tmp_path, "receipt").empty
    assert not (tmp_path / "inventory").exists()


def test_contract_schema_is_published_with_all_tables():
    sch = C.schema()
    assert sch["schema"] == "horizon.inventory" and set(sch["tables"]) == set(C.TABLES)
    cal = {f["name"] for f in sch["tables"]["calendar"]["fields"]}
    assert {"kind", "day_status", "known_at", "effective_date", "source"} <= cal
