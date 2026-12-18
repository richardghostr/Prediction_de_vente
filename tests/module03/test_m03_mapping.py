"""M03-L03 — moteur de mapping : en-têtes, concepts, scores, relations, conflits, validation serveur,
MappingSpec, mémoire par organisation, ordre des dates. Données synthétiques uniquement."""
from __future__ import annotations

import json
import threading

import numpy as np
import pandas as pd
import pytest
from m03_fixtures import fixture_ws_root  # noqa: F401 (fixture)
from m03_synth import days

from src.ingestion import concepts as K
from src.ingestion import dates as dates_mod
from src.ingestion import mapping as M
from src.ingestion import memory as mem
from src.workspace import assemble as asm
from src.workspace import clean

N = 120
RNG = np.random.default_rng(7)
D = days(N)
CODES = [f"A{i % 9:03d}" for i in range(N)]
QTY = [str(x) for x in RNG.integers(1, 20, N)]
PRICE = [f"{x:.2f}" for x in RNG.uniform(0.5, 9.9, N)]


def propose(cols, memory=()):
    p, e = M.propose_frame(pd.DataFrame(cols), memory)
    return p, e


def chosen(cols, memory=()):
    p, _ = propose(cols, memory)
    return {k: v for k, v in p.mapping().items() if v}


# ---------------------------------------------------------------------------
# En-têtes
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("header, words, currency, unit", [
    ("QTE_VENDUE", ("qte", "vendue"), None, None),
    ("Qté vendue", ("qte", "vendue"), None, None),
    ("QuantiteVendue", ("quantite", "vendue"), None, None),
    ("quantité-vendue", ("quantite", "vendue"), None, None),
    ("Sales.Qty", ("sales", "qty"), None, None),
    ("Unit Price (€)", ("unit", "price"), "EUR", None),
    ("Revenue_USD", ("revenue",), "USD", None),
    ("Prix_Unitaire_HT", ("prix", "unitaire", "ht"), None, None),
    ("Poids [kg]", ("poids",), None, "kg"),
    ("Remise (%)", ("remise",), None, "%"),
    ("Verkaufsmenge", ("verkaufs", "menge"), None, None),
    ("Qté\u00a0vendue", ("qte", "vendue"), None, None),          # espace insécable
])
def test_headers_are_normalised_without_losing_the_original(header, words, currency, unit):
    h = K.read_header(header, 3)
    assert h.original == header and h.position == 3 and h.column_id == "c3"
    assert h.words == words and h.currency == currency and h.unit == unit


def test_memory_key_ignores_case_accents_and_punctuation_but_keeps_non_latin_scripts():
    assert K.memory_key("Qté vendue") == K.memory_key("QTE_VENDUE") == K.memory_key("qte-vendue")
    assert K.memory_key("数量") == "数量" and K.memory_key("Количество") != ""


def test_colliding_headers_are_reported_and_never_merged():
    p, e = propose({"Qté": QTY, "QTE": QTY, "Date": D, "Article": CODES})
    assert p.collisions == [["c0", "c1"]]
    assert [c["name"] for c in p.columns][:2] == ["Qté", "QTE"]
    assert any("gardées séparées" in n for n in p.notes)


def test_new_language_needs_no_engine_change(monkeypatch):
    """Ajouter une langue = ajouter des mots : « quantità » (italien) devient une quantité."""
    vocab = {w: set(c) for w, c in K.WORD_CLASSES.items()}
    vocab.setdefault("quantita", set()).add("QTY")
    monkeypatch.setattr(K, "WORD_CLASSES", {w: frozenset(c) for w, c in vocab.items()})
    assert "quantity_sold" in K.name_evidence(K.read_header("Quantità", 0))


# ---------------------------------------------------------------------------
# Reconnaissance multilingue
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("header, concept", [
    ("quantité", "quantity_sold"), ("qte", "quantity_sold"), ("qté", "quantity_sold"),
    ("quantité vendue", "quantity_sold"), ("units_sold", "quantity_sold"), ("quantity", "quantity_sold"),
    ("qty", "quantity_sold"), ("cantidad", "quantity_sold"), ("unidades_vendidas", "quantity_sold"),
    ("menge", "quantity_sold"), ("verkaufsmenge", "quantity_sold"), ("quantidade", "quantity_sold"),
    ("article", "product_id"), ("référence", "sku"), ("ref_article", "sku"), ("produit", "product_id"),
    ("product_id", "product_id"), ("item_id", "product_id"), ("sku", "sku"), ("codigo_producto", "product_id"),
    ("artículo", "product_id"), ("artikelnummer", "product_id"), ("codigo_produto", "product_id"),
    ("chiffre_affaires", "revenue"), ("CA", "revenue"), ("montant", "amount"), ("montant_total", "amount"),
    ("revenue", "revenue"), ("sales_amount", "revenue"), ("total_amount", "revenue"), ("importe", "amount"),
    ("facturación", "revenue"), ("umsatz", "revenue"), ("faturamento", "revenue"),
    ("Date de commande", "order_date"), ("Lieferdatum", "delivery_date"), ("Rechnungsdatum", "invoice_date"),
    ("Qté retournée", "quantity_returned"), ("Bestellmenge", "quantity_ordered"), ("Stock final", "stock_end"),
    ("Stock initial", "stock_start"), ("PU TTC", "unit_price_gross"), ("Prix HT", "unit_price_net"),
    ("Code barre", "barcode"), ("EAN", "barcode"), ("Marque", "brand"), ("Canal de vente", "channel"),
    ("Devise", "currency"), ("Point de vente", "store_id"), ("Nom magasin", "store_name"),
    ("Taux de remise", "discount_rate"), ("Sous-catégorie", "subcategory"), ("Warengruppe", "category"),
])
def test_multilingual_headers_designate_their_concept(header, concept):
    ev = K.name_evidence(K.read_header(header, 0))
    assert concept in ev and ev[concept][0] == max(v[0] for v in ev.values()), ev


@pytest.mark.parametrize("header", ["Sales", "Ventes", "ventas", "Vendas", "Verkauf"])
def test_sales_alone_is_ambiguous_between_units_and_revenue(header):
    ev = K.name_evidence(K.read_header(header, 0))
    assert {"quantity_sold", "revenue"} <= set(ev) and ev["quantity_sold"][0] < M.STRONG


def test_currency_in_header_excludes_the_unit_reading():
    ev = K.name_evidence(K.read_header("Ventes (€)", 0))
    assert "revenue" in ev and "quantity_sold" not in ev


# ---------------------------------------------------------------------------
# Montant / quantité (ING-02), quantité / stock, prix
# ---------------------------------------------------------------------------
def test_revenue_only_file_never_gets_a_quantity_without_question():
    p, _ = propose({"Order Date": D, "Product ID": CODES, "Sales": PRICE})
    assert p.mapping()["quantity"] is None
    assert p.pending == {"quantity": "Sales"}
    q = next(q for q in p.questions if q["id"] == "role:quantity")
    assert q["blocking"] and "montants" in q["question"]


def test_integer_sales_is_proposed_as_quantity_but_must_be_confirmed():
    p, e = propose({"Date": D, "Article": CODES, "Sales": QTY})
    assert p.mapping()["quantity"] == "Sales"
    assert any(q["id"] == "role:quantity:c2" and q["blocking"] for q in p.questions)


def test_explicit_quantity_wins_and_revenue_is_recognised_but_not_used():
    p, _ = propose({"Date": D, "Article": CODES, "Quantité": QTY, "CA TTC": PRICE})
    assert p.mapping()["quantity"] == "Quantité" and not p.questions
    ca = next(c for c in p.columns if c["name"] == "CA TTC")
    assert ca["recognized"] == "revenue_gross" and ca["used_for"] is None


def test_monetary_values_are_an_integrity_violation_for_quantity():
    money = [f"{x} €" for x in PRICE]
    p, e = propose({"Date": D, "Article": CODES, "Valeur": money})
    check = e.check_pair("quantity", "c2", p.fields)
    assert check["status"] == "refused" and "monétaire" in check["reason"]


def test_stock_is_never_taken_for_sales():
    p, _ = propose({"Date": D, "Article": CODES, "Stock": QTY, "Ventes unités": QTY})
    assert p.mapping()["quantity"] == "Ventes unités" and p.mapping()["stock"] == "Stock"
    p, e = propose({"Date": D, "Article": CODES, "Stock dispo": QTY})
    assert p.mapping()["quantity"] is None
    assert e.check_pair("quantity", "c2", p.fields)["status"] == "confirm"


def test_quantity_times_price_equals_amount_is_used_as_evidence_not_to_create_data():
    q = RNG.integers(1, 9, N)
    pr = np.round(RNG.uniform(1, 9, N), 2)
    cols = {"Date": D, "Article": CODES, "Units": q.astype(str), "Unit Price": [f"{x:.2f}" for x in pr],
            "Amount": [f"{x:.2f}" for x in q * pr]}
    p, e = propose(cols)
    assert p.mapping()["quantity"] == "Units" and p.mapping()["price"] == "Unit Price"
    assert p.relations and p.relations[0]["columns"] == ["c2", "c3", "c4"]
    assert e.check_pair("quantity", "c4", p.fields)["status"] == "confirm"     # le montant n'est pas une quantité
    assert "Amount" not in p.mapping().values()


def test_relation_with_constant_tax_factor_is_recognised():
    q = RNG.integers(1, 9, N)
    pr = np.round(RNG.uniform(1, 9, N), 2)
    cols = {"Date": D, "Article": CODES, "Qté": q.astype(str), "PU HT": [f"{x:.2f}" for x in pr],
            "Montant TTC": [f"{x:.4f}" for x in q * pr * 1.2]}
    p, _ = propose(cols)
    assert p.relations and "facteur constant" in p.relations[0]["text"]


def test_gross_and_net_quantities_together_require_a_decision():
    p, e = propose({"Date": D, "Article": CODES, "Qté brute": QTY, "Qté nette": QTY})
    cid = p.fields["quantity"]["column_id"]
    assert e.check_pair("quantity", cid, p.fields)["status"] == "confirm"


def test_returned_quantity_is_never_the_sold_quantity():
    p, e = propose({"Date": D, "Article": CODES, "Qté retournée": QTY})
    assert p.mapping()["quantity"] is None
    assert e.check_pair("quantity", "c2", p.fields)["status"] == "confirm"


def test_ordered_quantity_needs_confirmation():
    p, e = propose({"Date": D, "Article": CODES, "Quantité commandée": QTY})
    cid = "c2"
    assert e.check_pair("quantity", cid, p.fields)["status"] == "confirm"


def test_decimal_quantity_is_accepted_for_sales_by_weight():
    w = [f"{x:.3f}" for x in RNG.uniform(0.1, 3, N)]
    p, e = propose({"Data": D, "Produto": CODES, "Peso (kg)": w})
    assert p.mapping()["quantity"] == "Peso (kg)"
    assert any("poids" in r for r in p.fields["quantity"]["reasons"])


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def test_several_dates_without_sale_date_require_a_choice():
    p, e = propose({"Bestelldatum": D, "Lieferdatum": D, "Artikel": CODES, "Menge": QTY})
    cid = p.fields["date"]["column_id"]
    assert p.fields["date"]["column"] == "Bestelldatum"
    check = e.check_pair("date", cid, p.fields)
    assert check["status"] == "confirm" and "plusieurs dates" in check["reason"]


def test_explicit_sale_date_wins_over_order_and_delivery_dates():
    p, e = propose({"Date commande": D, "Date de vente": D, "Date livraison": D, "Article": CODES, "Qté": QTY})
    assert p.mapping()["date"] == "Date de vente"
    assert e.check_pair("date", "c1", p.fields)["status"] == "ok"


def test_delivery_date_alone_is_not_silently_the_sale_date():
    p, e = propose({"Delivery date": D, "SKU": CODES, "Qty": QTY})
    assert e.check_pair("date", "c0", p.fields)["status"] == "confirm"


def test_date_column_is_refused_as_quantity_even_by_hand():
    p, e = propose({"Date": D, "Article": CODES, "Qté": QTY, "Valeur": D})
    assert e.check_pair("quantity", "c3", p.fields)["status"] == "refused"


def test_date_order_from_row_sequence():
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    assert dates_mod.sequence_order(*dates_mod.split_dmy(pd.Series(us))) == dates_mod.MONTH_FIRST
    fr = [f"{d:02d}/{m:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    assert dates_mod.sequence_order(*dates_mod.split_dmy(pd.Series(fr))) == dates_mod.DAY_FIRST


def test_date_order_shuffled_stays_a_question():
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    mixed = [us[(i * 37) % len(us)] for i in range(len(us))]
    assert dates_mod.sequence_order(*dates_mod.split_dmy(pd.Series(mixed))) is None
    parsed, fmt = clean.parse_text_dates(pd.Series(mixed))
    assert parsed.isna().all() and set(fmt) == {"?"}     # jamais lu d'office (D29 révisée, L04-A)
    assert dates_mod.profile_series(pd.Series(mixed)).needs_confirmation


def test_date_order_product_sorted_file_is_not_overconfident():
    """Fichier trié par produit puis date : un retour en arrière par produit ; avec beaucoup de produits et
    peu de jours, la succession ne prouve rien et la question reste posée."""
    rows = [f"{m:02d}/{d:02d}/2024" for _p in range(40) for m in (1, 2) for d in (3, 4)]
    assert dates_mod.sequence_order(*dates_mod.split_dmy(pd.Series(rows))) is None


def test_date_order_sequence_is_streamed_across_batches():
    us = [f"{m:02d}/{d:02d}/2024" for m in range(1, 13) for d in range(1, 13)]
    acc = dates_mod.ColumnDates()
    for chunk in (us[:50], us[50:100], us[100:]):
        s = pd.Series(chunk)
        acc.observe_sequence(s)
        for v in chunk:
            acc.add(v)
    # L04-A (D29 révisée) : la succession, suivie lot après lot, n'est qu'un indice ; la question reste posée
    assert acc.order("/4") is None and acc.order_evidence("/4") is None
    assert acc.order_hint("/4") == dates_mod.MONTH_FIRST and acc.needs_confirmation


def _sorted_dates(kind):
    """Dates MM/JJ toutes ≤ 12, rangées selon différents tris d'export."""
    import random
    days = [(m, d) for m in range(1, 13) for d in range(1, 13)]
    rows = []
    if kind == "produit":
        rows = [(p, m, d) for p in range(15) for m, d in days[::7]]
    elif kind == "magasin":
        rows = [(s, m, d) for s in range(6) for m, d in days[::3]]
    elif kind == "client":
        rnd = random.Random(1)
        rows = sorted(((rnd.randrange(40), m, d) for m, d in days), key=lambda r: r[0])
    elif kind == "facture":
        rnd = random.Random(2)
        rows = [(i, *days[rnd.randrange(len(days))]) for i in range(200)]
    elif kind == "decroissant":
        rows = [(0, m, d) for m, d in reversed(days)]
    elif kind == "groupes":
        rows = [(0, m, d) for m, d in days for _ in range(5)]
    elif kind == "aleatoire":
        rnd = random.Random(3)
        rows = [(0, *days[rnd.randrange(len(days))]) for _ in range(300)]
    elif kind == "chronologique":
        rows = [(0, m, d) for m, d in days]
    return pd.Series([f"{m:02d}/{d:02d}/2024" for _k, m, d in rows])


@pytest.mark.parametrize("kind", ["produit", "magasin", "client", "facture", "decroissant", "groupes",
                                  "aleatoire", "chronologique"])
def test_date_order_is_always_asked_whatever_the_row_order(kind):
    """L04-A : quel que soit le tri du fichier (produit, magasin, client, facture, décroissant, groupes,
    aléatoire, et même chronologique), des dates lisibles dans les deux ordres donnent une question ; aucune
    lecture n'est choisie d'office. L'ordre des lignes peut seulement recommander une réponse."""
    s = _sorted_dates(kind)
    prof = dates_mod.profile_series(s)
    assert prof.needs_confirmation and prof.order("/4") is None
    parsed, fmt = clean.parse_text_dates(s)
    assert parsed.isna().all()
    hint = prof.order_hint("/4")
    assert hint in (None, dates_mod.MONTH_FIRST)          # un indice, s'il existe, n'est jamais faux ici
    for order in (dates_mod.DAY_FIRST, dates_mod.MONTH_FIRST):
        assert clean.parse_text_dates(s, order=order)[0].notna().all()


# ---------------------------------------------------------------------------
# Conflits, abstention, identifiants
# ---------------------------------------------------------------------------
def test_no_column_is_used_twice_and_abstention_is_valid():
    p, _ = propose({"Date": D, "Colonne mystère": QTY, "Notes": ["texte libre"] * N})
    m = {k: v for k, v in p.mapping().items() if v}
    assert len(set(m.values())) == len(m)
    assert p.mapping()["product_id"] is None


def test_mute_columns_are_proposed_from_content_at_low_level():
    p, _ = propose({"A": D, "B": CODES, "C": QTY})
    assert {k: v for k, v in p.mapping().items() if v} == {"date": "A", "product_id": "B", "quantity": "C"}
    assert all(p.fields[k]["level"] == "faible" for k in ("date", "product_id", "quantity"))


def test_ambiguous_columns_make_the_engine_abstain_or_ask():
    p, _ = propose({"Date": D, "Code": CODES, "Valeur": PRICE, "Total": PRICE})
    assert p.mapping()["quantity"] is None


def test_unicode_identifiers_are_kept_verbatim_in_proposals():
    codes = ["茶-01", "茶-02", "Café-É", "кофе-1"] * (N // 4)
    p, _ = propose({"Date": D, "Produit": codes, "Qté": QTY})
    assert p.mapping()["product_id"] == "Produit"
    assert "茶" not in json.dumps(p.to_dict(), ensure_ascii=False)        # aucune valeur conservée


def test_large_numeric_codes_are_not_quantities():
    ids = [str(4000000000000 + i * 7919) for i in range(N)]
    p, e = propose({"Date": D, "EAN": ids, "Qté": QTY})
    assert p.mapping()["product_id"] == "EAN" and p.mapping()["quantity"] == "Qté"


def test_product_code_and_store_code_are_not_confused():
    stores = [["S1", "S2"][i % 2] for i in range(N)]
    p, _ = propose({"Date": D, "Code magasin": stores, "Code article": CODES, "Qté": QTY})
    assert p.mapping()["store_id"] == "Code magasin" and p.mapping()["product_id"] == "Code article"


def test_category_only_file_is_forecast_at_aggregated_level():
    fam = [["Boissons", "Épicerie", "Frais"][i % 3] for i in range(N)]
    p, _ = propose({"date": D, "family": fam, "sales": QTY})
    assert p.mapping()["product_id"] == "family" and p.implicit["product_level"] == "category"


def test_proposal_is_deterministic():
    cols = {"Date": D, "Article": CODES, "Sales": QTY, "Prix": PRICE}
    a = json.dumps(propose(cols)[0].to_dict(), sort_keys=True)
    b = json.dumps(propose(cols)[0].to_dict(), sort_keys=True)
    assert a == b


def test_scores_are_never_exposed_as_probabilities_in_the_view():
    from src.serve import web
    p, _ = propose({"Date": D, "Article": CODES, "Qté": QTY})
    view = web._proposal_view(p)
    text = json.dumps(view, ensure_ascii=False)
    assert '"score"' not in text and "%" not in "".join(f["level"] for f in view["fields"].values())
    assert {f["level"] for f in view["fields"].values()} <= set(M.LEVELS)


# ---------------------------------------------------------------------------
# Validation serveur
# ---------------------------------------------------------------------------
def _engine(cols):
    return propose(cols)[1]


def test_server_refuses_unknown_column_unknown_field_and_double_use():
    e = _engine({"Date": D, "Article": CODES, "Qté": QTY})
    v = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Inconnue"}, {})
    assert any("n'existe pas" in r["reason"] for r in v.refused)
    v = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Qté", "hack": "Qté"}, {})
    assert any("champ inconnu" in r["reason"] for r in v.refused)
    v = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Qté", "price": "Qté"}, {})
    assert any("déjà utilisée" in r["reason"] for r in v.refused)


def test_server_refuses_missing_required_fields():
    e = _engine({"Date": D, "Article": CODES, "Qté": QTY})
    v = M.validate(e, {"date": "Date", "product_id": "Article"}, {})
    assert any("obligatoire" in r["reason"] for r in v.refused)


def test_human_confirmation_cannot_bypass_an_integrity_rule():
    e = _engine({"Date": D, "Article": CODES, "Qté": QTY, "Valeur": D})
    v = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Valeur"},
                   {"role:quantity:c3": "yes"})
    assert v.refused and not v.ok


def test_confirmation_is_bound_to_field_and_column():
    e = _engine({"Date": D, "Article": CODES, "Sales": QTY, "Units": QTY})
    v = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Sales"}, {})
    assert [q["id"] for q in v.pending] == ["role:quantity:c2"]
    ok = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Sales"}, {"role:quantity:c2": "yes"})
    assert ok.ok
    # une ancienne réponse ne valide pas une autre colonne ni un autre rôle
    v = M.validate(e, {"date": "Date", "product_id": "Article", "quantity": "Units", "stock": "Sales"},
                   {"role:quantity:c2": "yes"})
    assert any(q["id"] == "role:stock:c2" for q in v.pending)


# ---------------------------------------------------------------------------
# MappingSpec
# ---------------------------------------------------------------------------
def _spec(cols, mapping, audit=None, source=None):
    p, e = propose(cols)
    v = M.validate(e, mapping, {})
    return M.build_spec(e, p, mapping, v, numbers={}, orders={}, source=source or {"file_sha256": "a"},
                        audit=audit or {"validated_by": "u1", "validated_at": "2026-12-17T10:00:00+00:00"})


COLS = {"Date": D, "Article": CODES, "Qté": QTY, "Prix": PRICE}
MAP = {"date": "Date", "product_id": "Article", "quantity": "Qté", "price": "Prix"}


def test_spec_fingerprint_is_stable_and_ignores_audit_and_file():
    a = _spec(COLS, MAP)
    b = _spec(COLS, MAP, audit={"validated_by": "u2", "validated_at": "2027-01-01T00:00:00+00:00"},
              source={"file_sha256": "b"})
    assert a.fingerprint == b.fingerprint and a.audit != b.audit
    c = _spec(COLS, {**MAP, "price": None})
    assert c.fingerprint != a.fingerprint


def test_spec_round_trips_through_strict_json_and_detects_tampering():
    spec = _spec(COLS, MAP)
    d = json.loads(json.dumps(spec.to_dict(), allow_nan=False))
    assert M.MappingSpec.from_dict(d).fingerprint == spec.fingerprint
    d["assignments"][0]["column"] = "Autre"
    d["assignments"][0]["column_id"] = "c9"
    with pytest.raises(ValueError, match="Empreinte"):
        M.MappingSpec.from_dict(d)


def test_spec_is_immutable_and_records_implicit_single_store():
    spec = _spec(COLS, MAP)
    with pytest.raises(Exception):
        spec.ignored = ()          # type: ignore[misc]
    assert ("store", "single_store") in spec.implicit
    assert spec.to_dict()["contract"] == M.CONTRACT_REF


def test_spec_rejects_non_finite_values():
    spec = _spec(COLS, MAP, audit={"x": float("nan")})          # type: ignore[dict-item]
    with pytest.raises(ValueError):
        spec.to_dict()


# ---------------------------------------------------------------------------
# Mémoire (ING-13, isolation, invalidation, concurrence)
# ---------------------------------------------------------------------------
ORG_A, ORG_B = "11111111-1111-4111-8111-111111111111", "22222222-2222-4222-8222-222222222222"
SIG_NUM = {"kind": "number", "currency": False, "percent": False, "decimals": False, "convention": None}
SIG_DEC = {"kind": "number", "currency": False, "percent": False, "decimals": True, "convention": "point"}


def test_memory_suggests_only_within_its_organization(ws_root):
    mem.remember(ORG_A, "espace-a", [(K.memory_key("Mesure"), "quantity", SIG_DEC, "Mesure")], "f1")
    cols = {"Date": D, "Article": CODES, "Mesure": PRICE}       # décimales : jamais proposé sans mémoire
    a = chosen(cols, mem.hints(ORG_A, "espace-a"))
    b = chosen(cols, mem.hints(ORG_B, "espace-a"))
    assert a.get("quantity") == "Mesure" and "quantity" not in b
    assert mem.hints(ORG_B, "espace-b") == []


def test_memory_never_overrides_content(ws_root):
    mem.remember(ORG_A, "espace-a", [(K.memory_key("Valeur"), "quantity", SIG_NUM, "Valeur")])
    p, _ = propose({"Date": D, "Article": CODES, "Valeur": D}, mem.hints(ORG_A, "espace-a"))
    assert p.mapping()["quantity"] is None
    assert any("le contenu" in r["reason"] for r in p.memory["ignored"])


def test_memory_is_invalidated_when_content_signature_changes(ws_root):
    mem.remember(ORG_A, "espace-a", [(K.memory_key("Mesure"), "quantity", SIG_NUM, "Mesure")])
    money = [f"{x} €" for x in PRICE]
    p, _ = propose({"Date": D, "Article": CODES, "Mesure": money}, mem.hints(ORG_A, "espace-a"))
    assert p.mapping()["quantity"] is None and p.memory["ignored"]
    p, _ = propose({"Date": D, "Article": CODES, "Mesure": PRICE}, mem.hints(ORG_A, "espace-a"))
    assert p.mapping()["quantity"] is None and "contenu a changé" in p.memory["ignored"][0]["reason"]


def test_workspace_memory_overrides_organization_memory(ws_root):
    mem.remember(ORG_A, "espace-a", [(K.memory_key("Mesure"), "quantity", SIG_DEC, "Mesure")])
    mem.remember(ORG_A, "espace-b", [(K.memory_key("Mesure"), "stock", SIG_DEC, "Mesure")])
    cols = {"Date": D, "Article": CODES, "Mesure": PRICE}
    assert chosen(cols, mem.hints(ORG_A, "espace-b"))["stock"] == "Mesure"
    assert chosen(cols, mem.hints(ORG_A, "espace-a"))["quantity"] == "Mesure"
    # espace sans souvenir propre : l'organisation a deux sens contradictoires → aucune suggestion
    c = chosen(cols, mem.hints(ORG_A, "espace-c"))
    assert "quantity" not in c and "stock" not in c


def test_memory_can_be_listed_and_forgotten(ws_root):
    mem.remember(ORG_A, "espace-a", [(K.memory_key("Mesure"), "quantity", SIG_NUM, "Mesure"),
                                     (K.memory_key("Jour"), "date", {"kind": "date"}, "Jour")])
    assert {e["header"] for e in mem.entries(ORG_A, "espace-a")} == {"Mesure", "Jour"}
    assert mem.forget(ORG_A, "espace-a", "workspace", K.memory_key("Mesure"), "quantity") == 1
    assert mem.forget(ORG_A, "espace-a", "organization") == 2
    assert all(e["scope"] == "workspace" for e in mem.entries(ORG_A, "espace-a"))
    assert mem.forget(ORG_B, "espace-a", "workspace") == 0


def test_memory_rejects_bad_identifiers(ws_root):
    with pytest.raises(ValueError):
        mem.hints("../../etc", "espace-a")
    with pytest.raises(ValueError):
        mem.remember(ORG_A, "../x", [])


def test_memory_ignores_other_contract_major_versions(ws_root, monkeypatch):
    mem.remember(ORG_A, "espace-a", [(K.memory_key("Mesure"), "quantity", SIG_NUM, "Mesure")])
    monkeypatch.setattr(mem, "CONTRACT_REF", "horizon.sales@2.0.0")
    assert mem.hints(ORG_A, "espace-a") == []


def test_memory_concurrent_writes_stay_consistent(ws_root):
    errors = []

    def worker(i):
        try:
            for j in range(15):
                mem.remember(ORG_A, f"espace-{i % 3}", [(f"col{j % 5}", "quantity", SIG_NUM, f"Col{j % 5}")])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    org_rows = [e for e in mem.entries(ORG_A, "espace-0") if e["scope"] == "organization"]
    assert len(org_rows) == 5 and sum(e["confirmations"] for e in org_rows) == 6 * 15


def test_legacy_memory_is_read_only_hint(ws_root):
    hints = M.legacy_hints({"mesure": "quantity", "bad": "not-a-field"})
    assert [h.field for h in hints] == ["quantity"] and hints[0].scope == "legacy"
    assert chosen({"Date": D, "Article": CODES, "Mesure": PRICE}, hints)["quantity"] == "Mesure"


# ---------------------------------------------------------------------------
# Assemblage : questions par fichier (décision 2)
# ---------------------------------------------------------------------------
def test_assembly_questions_are_scoped_per_file_and_block():
    a = pd.DataFrame({"date": days(160), "produit": "P1", "qte": "1", "prix": "1.234"})
    b = pd.DataFrame({"date": days(160), "produit": "P2", "qte": "2", "prix": "2.5"})
    ta, tb = asm.Table("t0", "a.csv", a), asm.Table("t1", "b.csv", b)
    for t in (ta, tb):
        from src.ingestion import profiler
        prof = profiler.profile_frame(t.df)
        t.reading = {"ambiguities": prof["ambiguities"]}
    _, rep = asm.assemble([ta, tb])
    ids = [q["id"] for q in rep["questions"] if q["kind"] == "number"]
    assert ids == ["t0:number:prix"] and rep["blocking"] == ids        # « 1.234 » seul : virgule ? point ?
    _, rep2 = asm.assemble([ta, tb], {"confirm": {"t0:number:prix": "comma"}})
    assert not rep2["blocking"]


def test_assembly_revenue_only_asks_and_blocks_until_answered():
    sales = pd.DataFrame({"Order Date": days(200), "Product ID": "FUR-1",
                          "Sales": [f"{x:.2f}" for x in np.random.default_rng(0).uniform(10, 900, 200)]})
    _, rep = asm.assemble([asm.Table("t0", "orders.csv", sales)])
    q = next(q for q in rep["questions"] if q["id"] == "t0:role:quantity")
    assert q["blocking"] and rep["blocking"] == ["t0:role:quantity"]
    with pytest.raises(asm.NoSalesError):
        asm.assemble([asm.Table("t0", "orders.csv", sales)], {"confirm": {"t0:role:quantity": ""}})
    _, rep = asm.assemble([asm.Table("t0", "orders.csv", sales)], {"confirm": {"t0:role:quantity": "c2"}})
    assert not rep["blocking"] and rep["tables"][0]["used"]["quantity"] == "Sales"
