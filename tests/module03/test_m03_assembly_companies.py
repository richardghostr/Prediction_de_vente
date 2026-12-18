"""M03-L05 — entreprises synthétiques AO à BB : assemblage multi-fichiers, cardinalités, conflits, rapprochements,
jointures temporelles, conservation. Valeurs attendues calculées par le générateur (`m03_assembly_synth`)."""
from __future__ import annotations

from decimal import Decimal

import pandas as pd
import pytest
from m03_assembly_synth import ASSEMBLY_COMPANIES

from src.workspace import assemble as asm

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _tables(key):
    c = ASSEMBLY_COMPANIES[key]()
    tables, _ = asm.read_tables(list(c.files.items()))
    return c, tables


def _q(rep, kind):
    return [q for q in rep["questions"] if q.get("kind") == kind]


def _qty(out) -> float:
    return float(pd.to_numeric(out["quantity"]).sum())


def _conserved(rep):
    cons = rep["conservation"]
    assert cons["complete"] and not cons["errors"]
    assert all(s.get("check", {"status": "ok"})["status"] == "ok" for s in cons["stages"])
    return cons


def test_ao_valid_n_to_1_joins_keep_ids_and_rows():
    c, tables = _tables("AO")
    out, rep = asm.assemble(tables)
    assert not rep["blocking"] and len(out) == c.expected["rows"] and _qty(out) == c.expected["qty"]
    assert set(out["product_id"]) == {"A1", "B2", "C3"} and set(out["store_id"]) == {"M1", "M2"}
    assert rep["labels"]["products"] == c.expected["labels"]
    assert rep["labels"]["stores"] == c.expected["store_labels"]
    rels = {r["role"]: r for r in rep["relations"]}
    assert rels["catalog"]["observed"] == "n-1" and rels["catalog"]["matched"] == 1.0
    assert rels["catalog"]["cardinality"]["observed"] == "n-1"
    assert rels["stores"]["observed"] == "n-1"
    cons = _conserved(rep)
    assert cons["summary"]["rows_in"] == cons["summary"]["rows_out"] == c.expected["rows"]
    assert Decimal(cons["summary"]["quantity_out"]["non précisée"]["sum"]) == c.expected["qty"]


def test_ap_duplicated_catalog_key_is_a_conflict_never_first_or_last():
    c, tables = _tables("AP")
    out, rep = asm.assemble(tables)
    rel = next(r for r in rep["relations"] if r["role"] == "catalog")
    assert rel["conflicting_keys"] == c.expected["conflicting_keys"] and rel["strict_duplicates"] == c.expected["strict"]
    q = _q(rep, "reference_duplicate")[0]
    assert not q["blocking"] and q["default"] == "code" and q["value"] is None
    assert rep["labels"]["products"] == c.expected["labels_default"]         # A1 : aucun libellé choisi
    out2, rep2 = asm.assemble(tables, {"decisions": {q["id"]: "join"}})
    assert rep2["labels"]["products"] == c.expected["labels_join"]
    for o in (out, out2):
        assert len(o) == c.expected["rows"] and _qty(o) == c.expected["qty"]


def test_aq_accidental_n_to_n_never_multiplies_sales():
    c, tables = _tables("AQ")
    out, rep = asm.assemble(tables)
    assert len(out) == c.expected["rows"] and _qty(out) == c.expected["qty"]   # pas ×2
    q = _q(rep, "stock_duplicate")[0]
    assert q["details"]["keys"] == c.expected["stock_conflicting_keys"] and q["default"] == "unknown"
    assert out["stock"].isna().all()                                         # neutre : inconnu
    out2, _ = asm.assemble(tables, {"decisions": {q["id"]: "sum"}})
    assert len(out2) == c.expected["rows"] and out2["stock"].eq(c.expected["stock_sum"]).all()
    _conserved(rep)


def test_ar_two_products_same_label_stay_distinct():
    c, tables = _tables("AR")
    out, rep = asm.assemble(tables)
    assert set(out["product_id"]) == c.expected["ids"] and _qty(out) == c.expected["qty"]
    assert rep["labels"]["products"] == {"A1": "Yaourt nature", "A2": "Yaourt nature"}
    rel = next(r for r in rep["relations"] if r["role"] == "catalog")
    assert rel["shared_labels"] == 2


def test_as_leading_zeros_csv_excel_are_proposed_not_applied():
    c, tables = _tables("AS")
    out, rep = asm.assemble(tables)
    q = _q(rep, "id_link")[0]
    assert sorted(q["details"]["pairs"]) == c.expected["pairs"] and not q["blocking"]
    assert rep["labels"]["products"] == {} and set(out["product_id"]) == {"42", "7"}
    out2, rep2 = asm.assemble(tables, {"decisions": {q["id"]: "link"}})
    assert rep2["labels"]["products"] == c.expected["labels_linked"]
    assert set(out2["product_id"]) == {"42", "7"} and _qty(out2) == c.expected["qty"]


def test_at_ten_files_without_overlap_need_no_question():
    c, tables = _tables("AT")
    out, rep = asm.assemble(tables)
    assert not rep["questions"] and not rep["blocking"]
    assert len(out) == c.expected["rows"] and _qty(out) == c.expected["qty"]
    assert len(_conserved(rep)["stages"][0]["by_source"]) == c.expected["files"]


def test_au_partial_contradictory_overlap_requires_a_decision():
    c, tables = _tables("AU")
    out, rep = asm.assemble(tables)
    q = _q(rep, "sales_overlap")[0]
    assert q["blocking"] and q["id"] in rep["blocking"] and not q["details"]["identical"]
    assert q["details"]["keys"] == c.expected["common_days"]
    per = q["details"]["per_file"]
    assert Decimal(per["export_t1.csv"]["quantity"]) == c.expected["qa_common"]
    assert Decimal(per["export_t2.csv"]["quantity"]) == c.expected["qb_common"]
    assert "dedupe_identical" not in {o["value"] for o in q["options"]}      # rien n'est identique
    assert _qty(out) == c.expected["keep_all"]                               # rien retiré sans décision
    opts = {o["label"]: o["value"] for o in q["options"]}
    for name, key in (("export_t1.csv", "prefer_t1"), ("export_t2.csv", "prefer_t2")):
        o, r = asm.assemble(tables, {"decisions": {q["id"]: opts[f"Sur les jours communs, garder « {name} »"]}})
        assert _qty(o) == c.expected[key] and not r["blocking"]
        assert r["set_aside"]["rows"] == c.expected["common_days"]
        _conserved(r)
    o, r = asm.assemble(tables, {"decisions": {q["id"]: "refuse"}})
    assert q["id"] in r["blocking"]                                          # « je corrige » reste bloquant


def test_av_identical_legit_transactions_are_never_removed_by_default():
    c, tables = _tables("AV")
    out, rep = asm.assemble(tables)
    q = _q(rep, "sales_overlap")[0]
    assert q["details"]["identical"] and q["value"] is None and q["blocking"]
    assert _qty(out) == c.expected["keep_all"]
    o, r = asm.assemble(tables, {"decisions": {q["id"]: "keep_all"}})
    assert _qty(o) == c.expected["keep_all"] and not r["blocking"]
    o, r = asm.assemble(tables, {"decisions": {q["id"]: "dedupe_identical"}})
    assert _qty(o) == c.expected["dedupe"] and r["set_aside"]["rows"] == 150


def test_aw_two_stores_without_store_column_need_confirmation():
    c, tables = _tables("AW")
    names = sorted(t.name for t in tables)
    assert len(set(names)) == 2, names                                       # mêmes noms, dossiers distincts
    out, rep = asm.assemble(tables)
    q = _q(rep, "sales_overlap")[0]
    assert "store_id" not in out.columns and q["blocking"]
    o, r = asm.assemble(tables, {"decisions": {q["id"]: "split_stores"}})
    assert set(o["store_id"]) == {"lyon/ventes", "nice/ventes"} and len(o) == c.expected["rows"]
    by = o.groupby("store_id")["quantity"].sum()
    assert by["lyon/ventes"] == c.expected["qty_lyon"] and by["nice/ventes"] == c.expected["qty_nice"]


def test_ax_catalog_price_and_contradictory_price_history():
    c, tables = _tables("AX")
    out, rep = asm.assemble(tables)
    got = dict(zip(out["date"], out["price"]))
    exp = c.expected["price_default"]
    assert all((pd.isna(got[d]) if exp[d] is None else got[d] == exp[d]) for d in exp)
    assert 9.99 not in set(out["price"].dropna()) and 4.0 not in set(out["price"].dropna())   # ING-19, futur
    q = _q(rep, "price_conflict")[0]
    assert q["default"] == "unknown" and not q["blocking"]
    out2, _ = asm.assemble(tables, {"decisions": {q["id"]: "lowest"}})
    assert dict(zip(out2["date"], out2["price"])) == c.expected["price_lowest"]


def test_ay_overlapping_promotions_count_once():
    c, tables = _tables("AY")
    out, rep = asm.assemble(tables)
    p1 = out[out["product_id"] == "P1"]
    assert int(p1["on_promo"].sum()) == c.expected["promo_days_p1"]
    assert out.loc[out["product_id"] == "P2", "on_promo"].eq(0).all()
    rel = next(r for r in rep["relations"] if r["role"] == "promotions")
    assert rel["stacked"] == c.expected["stacked"] and rel["contradictions"] == 0
    assert len(out) == c.expected["rows"]


def test_az_stock_by_location_is_summed_only_on_decision():
    c, tables = _tables("AZ")
    out, rep = asm.assemble(tables)
    q = _q(rep, "stock_duplicate")[0]
    assert q["details"]["keys"] == c.expected["conflicting_keys"] and out["stock"].isna().all()
    out2, _ = asm.assemble(tables, {"decisions": {q["id"]: "sum"}})
    assert out2["stock"].eq(c.expected["stock_sum"]).all() and len(out2) == c.expected["rows"]


def test_ba_quantities_and_amounts_by_unit_and_currency():
    c, tables = _tables("BA")
    out, rep = asm.assemble(tables)
    assert {"unit", "currency"} <= set(out.columns) and len(out) == c.expected["rows"]
    s = _conserved(rep)["summary"]
    q, a = s["quantity_out"], s["amount_out"]
    assert set(q) == {"kg", "pièce"} and set(a) == {"EUR", "CHF"}            # jamais additionnés entre eux
    assert Decimal(q["kg"]["sum"]) == Decimal(str(c.expected["kg"])) and q["kg"]["status"] == "exact"
    assert Decimal(q["pièce"]["sum"]) == c.expected["piece"]
    assert Decimal(a["EUR"]["sum"]) == Decimal(str(c.expected["EUR"])) and a["EUR"]["status"] == "exact"
    assert Decimal(a["CHF"]["sum"]) == Decimal(str(c.expected["CHF"]))


def test_bb_invalid_rows_stay_with_their_provenance():
    c, tables = _tables("BB")
    out, rep = asm.assemble(tables)
    assert len(out) == c.expected["rows"]                                     # rien ne disparaît
    for (src, rec), what in c.expected["bad"].items():
        row = out[(out["_source"] == src) & (out["_record"] == rec)]
        assert len(row) == 1, (src, rec)
        col = {"date": "date", "produit": "product_id", "quantité": "quantity"}[what]
        assert row[col].isna().all(), (src, rec, what)
    assert {"statut", "commande"} <= set(out.columns)                       # pour les règles L04
    assert not rep["set_aside"]["rows"]


def test_file_order_does_not_change_questions_or_decisions():
    c = ASSEMBLY_COMPANIES["AU"]()
    items = list(c.files.items())
    t1, _ = asm.read_tables(items)
    t2, _ = asm.read_tables(items[::-1])
    _, r1 = asm.assemble(t1)
    _, r2 = asm.assemble(t2)
    assert [q["id"] for q in r1["questions"]] == [q["id"] for q in r2["questions"]]
    q = _q(r1, "sales_overlap")[0]
    v = q["options"][2]["value"]
    o1, _ = asm.assemble(t1, {"decisions": {q["id"]: v}})
    o2, _ = asm.assemble(t2, {"decisions": {q["id"]: v}})
    pd.testing.assert_frame_equal(o1, o2)


def test_unknown_option_is_refused_and_stale_answers_are_reported():
    _, tables = _tables("AU")
    _, rep = asm.assemble(tables)
    q = _q(rep, "sales_overlap")[0]
    with pytest.raises(ValueError):
        asm.assemble(tables, {"decisions": {q["id"]: "keep_last"}})
    with pytest.raises(ValueError):
        asm.assemble(tables, {"decisions": {"pas une clé": "x"}})
    _, r = asm.assemble(tables, {"decisions": {"sales_overlap:0123456789": "keep_all"}})
    assert r["stale_decisions"] == ["sales_overlap:0123456789"] and q["id"] in r["blocking"]


def test_store_attribution_for_a_file_without_store_column():
    a = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=150).strftime("%Y-%m-%d"), "magasin": "M1",
                      "produit": "P1", "qte": "2"})
    b = a.drop(columns="magasin").assign(qte="5")
    tables = [asm.Table("t0", "ventes_m1.csv", a), asm.Table("t1", "ventes_autre.csv", b)]
    out, rep = asm.assemble(tables)
    q = _q(rep, "store_attribution")[0]
    assert q["default"] == "unknown" and not q["blocking"] and out["store_id"].isna().sum() == 150
    o, r = asm.assemble(tables, {"decisions": {q["id"]: "new_store"}})
    assert set(o["store_id"]) == {"M1", "ventes_autre"}
    m1 = next(x["value"] for x in q["options"] if x["label"] == "Magasin « M1 »")
    o, r = asm.assemble(tables, {"decisions": {q["id"]: m1}})
    assert set(o["store_id"]) == {"M1"}
    ov = _q(r, "sales_overlap")                                              # même magasin, mêmes jours : question
    assert ov and ov[0]["blocking"]
    o, r = asm.assemble(tables, {"decisions": {q["id"]: "exclude"}})
    assert len(o) == 150 and r["set_aside"]["rows"] == 150


def test_ing24_files_of_an_assembly_read_promo_numbers_and_separator_like_a_single_file():
    """ING-24 (partie assemblage, M03-L05) : chaque fichier d'un assemblage est lu comme un import seul —
    même séparateur détecté, même vocabulaire oui/non et même lecture des remises en %, même conversion des
    nombres ; deux fichiers aux conventions différentes ne s'influencent pas."""
    from src.ingestion import numbers
    from src.workspace import clean
    a = "Date;Magasin;Produit;Quantité;Promo\n" + "".join(
        f"2025-01-{d:02d};M1;P1;{d},5;{p}\n" for d, p in zip(range(1, 7), ["Oui", "non", "20 %", "", "VRAI", "0"]))
    b = "Date,Magasin,Produit,Quantité,Promo\n" + "".join(
        f"2025-02-{d:02d},M1,P1,{d}.25,{p}\n" for d, p in zip(range(1, 7), ["faux", "yes", "1", "N", "10%", "x"]))
    tables, _ = asm.read_tables([("a.csv", a.encode()), ("b.csv", b.encode())])
    out, rep = asm.assemble(tables)
    _conserved(rep)
    assert not [q for q in rep["questions"] if q.get("blocking")]
    for name, text, sep in (("a.csv", a, ";"), ("b.csv", b, ",")):
        raw = pd.read_csv(pd.io.common.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
        got = out[out["_source"] == name].sort_values("date")
        exp_promo, _ = clean.to_promo(raw["Promo"].mask(raw["Promo"] == ""), "Promo")
        assert got["on_promo"].fillna(-1).tolist() == pd.Series(exp_promo).fillna(-1).tolist(), name
        exp_q = numbers.to_float_series(raw["Quantité"])
        assert pd.to_numeric(got["quantity"]).tolist() == exp_q.tolist(), name
