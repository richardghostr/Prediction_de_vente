"""M03-L03 — entreprises A à X face au moteur de mapping.

Pour chaque entreprise K à X (`m03_mapping_cases`) : mapping de référence, suggestions, ambiguïtés, affectations
interdites, confirmations et résultat final validé côté serveur. A à J (`m03_synth`) sont réutilisées : leurs
en-têtes réels doivent produire la correspondance qu'un humain attend.

Règle de lecture d'un écart : un champ non suggéré (abstention) n'est pas une erreur, sauf s'il fait partie des
suggestions attendues ; une suggestion différente de la référence en est toujours une.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest
from m03_fixtures import fixture_ws_root  # noqa: F401 (fixture)
from m03_mapping_cases import SINGLE_CASES, UNICODE_CODES, case_t, case_v, case_w
from m03_synth import COMPANIES

from src.ingestion import mapping as M
from src.ingestion import memory as mem
from src.workspace import assemble as asm

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _proposal(case, memory=()):
    return M.propose_frame(case.frame, memory)


# ---------------------------------------------------------------------------
# K à X : un test par aspect, paramétré par entreprise
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_reference_mapping_no_wrong_suggestion(key):
    case = SINGLE_CASES[key]()
    p, _ = _proposal(case)
    got = p.mapping()
    for fld, col in case.reference.items():
        if got.get(fld) is not None:
            assert got[fld] == col, f"{key} : {fld} → {got[fld]!r}, référence {col!r}"
    for fld in case.suggested:
        assert got.get(fld) == case.reference[fld], f"{key} : {fld} devait être suggéré"


@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_expected_questions_and_no_spurious_blocking(key):
    case = SINGLE_CASES[key]()
    p, _ = _proposal(case)
    ids = [q["id"] for q in p.questions]
    for q in case.questions:
        assert any(i == q or i.startswith(q + ":") for i in ids), f"{key} : question {q} absente ({ids})"
    if not case.questions:
        assert not [q for q in p.questions if q.get("blocking")], f"{key} : question bloquante inattendue {ids}"


@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_forbidden_assignments_are_never_proposed(key):
    case = SINGLE_CASES[key]()
    p, _ = _proposal(case)
    got = p.mapping()
    for fld, col in case.forbidden:
        assert got.get(fld) != col, f"{key} : {fld} ← {col} proposé"


@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_guarded_assignments_need_confirmation_or_are_refused(key):
    case = SINGLE_CASES[key]()
    p, eng = _proposal(case)
    for fld, col in case.guarded:
        assert eng.check_pair(fld, p.column_id(col))["status"] in ("confirm", "refused"), f"{key} : {fld} ← {col}"
    for fld, col in case.refused:
        assert eng.check_pair(fld, p.column_id(col))["status"] == "refused", f"{key} : {fld} ← {col}"


@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_refusals_cannot_be_bypassed_by_a_confirmation(key):
    case = SINGLE_CASES[key]()
    p, eng = _proposal(case)
    for fld, col in case.refused:
        base = {f: c for f, c in case.final.items() if c != col}
        imp = {v: k for k, v in M.IMPORT_FIELDS.items()}.get(fld, fld)
        base[imp] = col
        everything = {f"role:{fld}:{p.column_id(col)}": "yes"}
        v = M.validate(eng, base, everything)
        assert any(r.get("column") == col for r in v.refused), f"{key} : refus contourné pour {fld} ← {col}"


@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_final_mapping_validates_after_answers_only(key):
    case = SINGLE_CASES[key]()
    _, eng = _proposal(case)
    v = M.validate(eng, case.final, case.answers)
    assert v.ok, (key, v.refused, v.pending)
    if case.answers:
        before = M.validate(eng, case.final, {})
        assert not before.ok and {q["id"] for q in before.pending} == set(case.answers), key


@pytest.mark.parametrize("key", sorted(SINGLE_CASES))
def test_proposal_is_explainable_and_carries_no_cell_value(key):
    case = SINGLE_CASES[key]()
    p, _ = _proposal(case)
    blob = json.dumps(p.to_dict(), ensure_ascii=False, allow_nan=False)
    for fld, s in p.fields.items():
        assert s["level"] in M.LEVELS and s["reasons"], (key, fld)
        assert "probabilit" not in " ".join(s["reasons"]).lower()
    sample = {str(v) for v in case.frame.iloc[:, 1].head(20)}
    names = set(case.frame.columns)
    assert not [v for v in sample if v not in names and len(v) > 3 and f'"{v}"' in blob], key


def test_k_french_abbreviations_are_all_strong():
    p, _ = _proposal(SINGLE_CASES["K"]())
    assert {f: s["level"] for f, s in p.fields.items()} == {f: "fort" for f in p.fields}


def test_l_sales_amount_is_explained_as_quantity_times_price():
    p, _ = _proposal(SINGLE_CASES["L"]())
    kinds = [(r["kind"], tuple(r["columns"])) for r in p.relations]
    assert ("quantity_x_price", ("c3", "c4", "c5")) in kinds


def test_n_several_dates_choose_the_sale_date_and_explain_why():
    case = SINGLE_CASES["N"]()
    p, eng = _proposal(case)
    assert p.fields["date"]["column"] == "Verkaufsdatum"
    chk = eng.check_pair("date", p.column_id("Lieferdatum"))
    assert chk["status"] == "confirm" and "Verkaufsdatum" in chk["reason"]


def test_o_weight_sale_is_medium_never_strong():
    p, _ = _proposal(SINGLE_CASES["O"]())
    assert p.fields["quantity"]["column"] == "Peso (kg)" and p.fields["quantity"]["level"] != "fort"
    assert p.fields["product_label"]["column"] == "Produto"


def test_q_revenue_only_is_never_turned_into_a_quantity():
    case = SINGLE_CASES["Q"]()
    p, eng = _proposal(case)
    assert p.mapping()["quantity"] is None and p.pending == {"quantity": "Chiffre d'affaires"}
    q = next(q for q in p.questions if q["id"] == "role:quantity")
    assert q["blocking"] and q["abstained"] and {o["value"] for o in q["options"]} == {"c2", ""}


def test_s_tax_and_discount_rate_are_not_quantities():
    p, eng = _proposal(SINGLE_CASES["S"]())
    assert p.fields["promo"]["column"] == "Remise %"
    assert p.fields["price"]["level"] == "ambigu"                     # HT ou TTC : à l'utilisateur de choisir
    assert {a["column"] for a in p.fields["price"]["alternatives"]} == {"Prix TTC"}


def test_u_unicode_headers_and_identifiers_are_kept_verbatim():
    case = SINGLE_CASES["U"]()
    p, eng = _proposal(case)
    assert [c["name"] for c in p.columns] == ["日付", "商品コード", "数量"]
    assert all(s["level"] != "fort" for s in p.fields.values())        # rien de sûr sans nom parlant
    spec = M.build_spec(eng, p, case.final, M.validate(eng, case.final, {}), numbers={}, orders={},
                        source={"file": "u.csv"}, audit={"user": "u"})
    assert {a[2] for a in spec.assignments} == {"日付", "商品コード", "数量"}
    assert set(case.frame["商品コード"]) == set(UNICODE_CODES)          # aucune normalisation des valeurs
    assert "cafe\u0301" in set(case.frame["商品コード"]) and "café" in set(case.frame["商品コード"])


def test_x_ambiguous_columns_lead_to_abstention():
    p, _ = _proposal(SINGLE_CASES["X"]())
    assert p.mapping()["quantity"] is None and "quantity" in p.pending


# ---------------------------------------------------------------------------
# T : réimport, schéma modifié — la mémoire apprise après publication ne s'applique plus si le contenu change
# ---------------------------------------------------------------------------
def _publish(case, org, ws, memory=()):
    p, eng = _proposal(case, memory)
    v = M.validate(eng, case.final, case.answers)
    assert v.ok, (v.refused, v.pending)
    spec = M.build_spec(eng, p, case.final, v, numbers={}, orders={}, source={"file": case.key},
                        audit={"user": "u"})
    mem.remember(org, ws, M.learnable(spec, eng), spec.fingerprint)
    return spec


def test_t_reimport_reuses_memory_then_invalidates_it_when_content_changes(ws_root):
    v1, v2 = case_t()
    p0, _ = _proposal(v1)
    assert p0.fields["quantity"]["origin"] == "content" and p0.fields["quantity"]["level"] == "faible"
    _publish(v1, "org-t", "espace-t")
    p1, _ = _proposal(v1, mem.hints("org-t", "espace-t"))
    assert p1.fields["quantity"]["column"] == "Mesure" and p1.fields["quantity"]["origin"] == "memory"
    p2, _ = _proposal(v2, mem.hints("org-t", "espace-t"))
    assert p2.mapping()["quantity"] == "Qté"
    assert p2.mapping().get("price") != "Mesure" or p2.fields["price"]["origin"] != "memory"
    assert any(x["column"] == "Mesure" for x in p2.memory.get("ignored", [])), p2.memory


# ---------------------------------------------------------------------------
# V : deux organisations, mêmes noms, sens différents
# ---------------------------------------------------------------------------
def test_v_same_header_means_different_things_per_organisation(ws_root):
    df, meaning = case_v()
    for org, fld in meaning.items():
        p, eng = M.propose_frame(df)
        imp = {v: k for k, v in M.IMPORT_FIELDS.items()}[fld]
        final = {"date": "Date", "product_id": "Code", imp: "Volume"}
        if fld == "stock":
            final["quantity"] = None
        v = M.validate(eng, {k: c for k, c in final.items() if c}, {})
        spec = M.build_spec(eng, p, final, v, numbers={}, orders={}, source={"file": "v"}, audit={"user": org})
        mem.remember(org, "commun", M.learnable(spec, eng), spec.fingerprint)
    for org, fld in meaning.items():
        p, _ = M.propose_frame(df, mem.hints(org, "commun"))
        assert p.mapping()[fld] == "Volume", (org, p.mapping())
        other = "stock" if fld == "quantity" else "quantity"
        assert p.mapping()[other] != "Volume"
    assert mem.hints("org-3", "commun") == []


# ---------------------------------------------------------------------------
# W : fichiers aux conventions incompatibles — chaque fichier garde sa lecture
# ---------------------------------------------------------------------------
def test_w_each_file_keeps_its_own_number_and_date_conventions():
    from src.ingestion import profiler
    tables = []
    for i, (name, df) in enumerate(case_w().items()):
        t = asm.Table(f"t{i}", name, df)
        t.reading = {"ambiguities": profiler.profile_frame(df)["ambiguities"]}
        tables.append(t)
    _, rep = asm.assemble(tables)
    # M03-L05 : deux fichiers sans magasin aux mêmes jours et produits → décision explicite (un par magasin)
    overlap = [q["id"] for q in rep["questions"] if q["id"].startswith("sales_overlap:")]
    assert rep["blocking"] == overlap and len(overlap) == 1
    out, rep = asm.assemble(tables, {"decisions": {overlap[0]: "split_stores"}})
    assert not rep["blocking"], rep["blocking"]
    dates = pd.to_datetime(out["date"])
    assert dates.dt.month.eq(3).all() and dates.dt.day.max() == 28
    prices = sorted(set(pd.to_numeric(out["price"]).round(2)))
    assert prices == [1.75, 2.5]


# ---------------------------------------------------------------------------
# A à J : les en-têtes des entreprises L00 donnent la correspondance attendue
# ---------------------------------------------------------------------------
REFERENCE_A_J = {
    "A": ("ventes_a.csv", {"date": "Date", "store_id": "Magasin", "product_id": "Code article",
                           "product_label": "Libellé", "quantity": "Qté vendue", "price": "Prix unitaire"}),
    "B": ("Sales", {"date": "Date", "product_id": "SKU", "quantity": "Units sold"}),
    "C": ("ventes.csv", {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"}),
    "E": ("volume_e.csv", {"date": "date", "store_id": "store", "product_id": "sku", "quantity": "qty"}),
    "F": ("qualite_f.csv", {"date": "date", "product_id": "produit", "quantity": "qte"}),
    "G": ("tickets_g.csv", {"date": "date", "product_id": "produit", "quantity": "qte"}),
    "I": ("ventes_i.csv", {"date": "date", "product_id": "produit", "quantity": "qte", "stock": "stock"}),
    "J": ("ventes_j.csv", {"date": "date", "product_id": "code", "quantity": "qte"}),
}


@pytest.mark.parametrize("key", sorted(REFERENCE_A_J))
def test_companies_a_to_j_reference_mapping(key, tmp_path):
    company = COMPANIES[key]()
    paths = []
    for name, data in company.files.items():
        path = tmp_path / name
        path.write_bytes(data)
        paths.append((name, path))
    tables, _ = asm.read_tables(paths)
    table_name, ref = REFERENCE_A_J[key]
    table = next(t for t in tables if table_name in t.name)
    got, _conf, proposal, _eng = asm.propose_columns(table.df)
    for fld, col in ref.items():
        assert got.get(fld) == col, (key, fld, got.get(fld), col)
    assert not [q for q in proposal.questions if q.get("blocking")], (key, proposal.questions)


@pytest.mark.parametrize("header", ["Returns", "Retours", "Devoluciones"])
def test_a_named_non_sales_column_is_never_taken_for_sales_by_its_content(header):
    """Constat du benchmark L03 : « Returns » (entiers) était proposé comme quantité vendue d'après le contenu
    seul. Un nom qui évoque autre chose que des ventes n'est jamais pris pour la cible."""
    df = pd.DataFrame({"Date": C_DAYS, "Code": ["P1"] * len(C_DAYS), header: ["3"] * len(C_DAYS)})
    p, eng = M.propose_frame(df)
    assert p.mapping()["quantity"] != header
    assert eng.check_pair("quantity", p.column_id(header))["status"] != "ok"


def test_orders_alone_are_proposed_only_behind_a_blocking_confirmation():
    """Des commandes peuvent être les ventes (e-commerce) ou non (commandes fournisseur) : jamais sans question."""
    df = pd.DataFrame({"Date": C_DAYS, "Code": ["P1"] * len(C_DAYS), "Commandes": ["3"] * len(C_DAYS)})
    p, eng = M.propose_frame(df)
    if p.mapping()["quantity"] == "Commandes":
        q = [q for q in p.questions if q["field"] == "quantity" and q["blocking"]]
        assert q and "commande" in q[0]["question"].lower()
    v = M.validate(eng, {"date": "Date", "product_id": "Code", "quantity": "Commandes"}, {})
    assert not v.ok and v.pending


C_DAYS = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-01-01", periods=60)]
