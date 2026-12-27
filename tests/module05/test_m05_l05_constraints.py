"""M05-L05 : contraintes fournisseurs, quantité admissible, EOQ et proposition.

Fixture L04 : décision le 10/12/2026, consommation prévue 3 u/jour, disponible 18, délai 5 j (P = 5), table
qualifiée unitaire L03. (s, S) écart 10 → besoin théorique 13 ; niveau max 85 → besoin 67. Valeurs attendues
calculées à la main dans les docstrings.
"""
import dataclasses
import json
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from src.inventory import constraints as CS
from src.inventory import contract as C
from src.inventory import economics as EC
from src.inventory import eligibility as E
from src.inventory import policies as POL
from src.inventory.policies import base as BS
from tests.module05.test_m05_l02_projection import ORG, T0, cons, lines
from tests.module05.test_m05_l04_policies import GOOD_HIST, SQ, SS, build, cont, per12, RS

ONLY_MULTIPLE = CS.Declarations(none_declared=frozenset({"pack_size", "min_order_quantity", "max_order_quantity"}))
ALL_NONE = CS.Declarations(none_declared=frozenset(CS.FIELDS))
S67 = {"service_level": 0.95, "max_level": 85, "unit": "u"}


def _s(v):
    return "" if v is None else str(v)


def oc(rows, org=ORG):
    """(fournisseur, produit, unité, colis, minimum, multiple, plafond, fréquence[, connu, effet])"""
    df = pd.DataFrame([{"supplier_id": r[0], "product_id": r[1], "unit": r[2], "pack_size": _s(r[3]),
                        "min_order_quantity": _s(r[4]), "order_multiple": _s(r[5]), "max_order_quantity": _s(r[6]),
                        "review_period_days": _s(r[7]), "known_at": r[8] if len(r) > 8 else "2026-12-01",
                        "effective_date": r[9] if len(r) > 9 else "2026-12-01", "source": "t",
                        "organization_id": org} for r in rows])
    return C.validate("order_constraint", df, org).frame


def costs(rows, org=ORG):
    """(produit, fournisseur, nature, montant, devise)"""
    df = pd.DataFrame([{"product_id": p, "supplier_id": _s(s), "kind": k, "amount": _s(a), "currency": _s(c),
                        "effective_date": "2026-12-01", "known_at": "2026-12-01", "source": "t",
                        "organization_id": org} for p, s, k, a, c in rows])
    return C.validate("cost", df, org).frame


M12 = oc([("F1", "P1", "u", None, None, 12, None, None)])


def run(policy, params, x=None, *, constraints=M12, declarations=ONLY_MULTIPLE, **kw):
    x = x if x is not None else build(cont(), {5: 15.0})
    r = POL.evaluate(policy, x, params)
    return r, CS.propose(r, x, constraints=constraints, declarations=declarations, organization_id=ORG, **kw)


def codes(p):
    return [r["code"] for r in p["reasons"]]


def wcodes(p):
    return [w["code"] for w in p["warnings"]]


# --------------------------------------------------------------------------------------------- résolution pure
def test_need_67_multiples_of_12():
    """67 avec des multiples de 12 : voisins 60 (déficit 7) et 72 (excédent 5). Arrondi supérieur par défaut → 72 ;
    inférieur déclaré → 60 ; plus proche → 72 (|72 − 67| = 5 < 7). La quantité théorique 67 reste publiée."""
    nb = CS.admissible(Fraction(67), step=Fraction(12), lo=None, hi=None)
    assert (nb["down"], nb["up"]) == (60, 72)
    r, p = run(POL.MIN_MAX, S67)
    assert r["quantity"] == 67.0 and p["theoretical"]["quantity"] == 67.0
    assert (p["admissible"]["down"], p["admissible"]["up"]) == (60.0, 72.0)
    assert (p["proposed"]["quantity"], p["proposed"]["excess"], p["proposed"]["deficit"]) == (72.0, 5.0, 0.0)
    assert p["level"] == E.A and p["orderable"] and "excedent_arrondi" in wcodes(p)
    down = run(POL.MIN_MAX, S67, declarations=dataclasses.replace(ONLY_MULTIPLE, rounding=CS.DOWN))[1]
    assert (down["proposed"]["quantity"], down["proposed"]["deficit"]) == (60.0, 7.0)
    assert down["level"] == E.A and "deficit_arrondi" in wcodes(down)
    near = run(POL.MIN_MAX, S67, declarations=dataclasses.replace(ONLY_MULTIPLE, rounding=CS.NEAREST))[1]
    assert near["proposed"]["quantity"] == 72.0


def test_minimum_above_need():
    """Besoin 13, minimum 50, multiple 12 : premier admissible ⌈50/12⌉ × 12 = 60 ; proposé 60, excédent 47,
    « minimum imposé ». Arrondi inférieur déclaré : impossible (0 n'est pas une commande) → 60 et motif B."""
    k = oc([("F1", "P1", "u", None, 50, 12, None, None)])
    d = CS.Declarations(none_declared=frozenset({"pack_size", "max_order_quantity"}))
    p = run(POL.MIN_MAX, SS, constraints=k, declarations=d)[1]
    assert (p["proposed"]["quantity"], p["proposed"]["excess"]) == (60.0, 47.0)
    assert "minimum_impose_excedent" in wcodes(p) and p["level"] == E.A
    p = run(POL.MIN_MAX, SS, constraints=k, declarations=dataclasses.replace(d, rounding=CS.DOWN))[1]
    assert p["proposed"]["quantity"] == 60.0 and p["level"] == E.B and "regle_arrondi_non_applicable" in codes(p)


def test_minimum_incompatible_with_ceiling_and_no_admissible_multiple():
    """Minimum 100, plafond 107, multiple 12 : 96 < 100 et 108 > 107 → aucune quantité, C (conflit publié).
    Plafond 10 < multiple 12 : C. Un minimum supérieur au plafond est rejeté dès l'import (L01) : la ligne n'est
    jamais utilisée, les contraintes sont inconnues (B), pas inventées."""
    for row in (("F1", "P1", "u", None, 100, 12, 107, None), ("F1", "P1", "u", None, None, 12, 10, None)):
        p = run(POL.MIN_MAX, SS, constraints=oc([row]),
                declarations=CS.Declarations(none_declared=frozenset({"pack_size", "min_order_quantity"})))[1]
        assert p["level"] == E.C and "contraintes_incompatibles" in codes(p)
        assert p["proposed"]["quantity"] is None and not p["orderable"]
    assert CS.admissible(Fraction(5), step=None, lo=Fraction(100), hi=Fraction(90))["empty"]
    bad = oc([("F1", "P1", "u", None, 100, 12, 90, None)])
    assert (bad["validation_status"] == C.REJECTED).all()
    p = run(POL.MIN_MAX, SS, constraints=bad, declarations=CS.Declarations())[1]
    assert p["level"] == E.B and "contraintes_fournisseur_inconnues" in codes(p) and not p["orderable"]


def test_need_above_ceiling_gives_published_deficit():
    """Besoin 67, plafond 50, multiple 12 : 48 admissible (déficit 19), 72 > 50 → proposé 48, B."""
    k = oc([("F1", "P1", "u", None, None, 12, 50, None)])
    p = run(POL.MIN_MAX, S67, constraints=k,
            declarations=CS.Declarations(none_declared=frozenset({"pack_size", "min_order_quantity"})))[1]
    assert (p["proposed"]["quantity"], p["proposed"]["deficit"]) == (48.0, 19.0)
    assert p["level"] == E.B and "quantite_plafonnee_deficit" in codes(p) and not p["orderable"]


def test_zero_need_never_triggers_the_minimum():
    """s = 15 < position 18 : aucune commande ; le minimum 50 ne s'applique pas → 0 proposé, rien à commander."""
    x = build(cont(), {5: 15.0}, 1.0)
    p = run(POL.MIN_MAX, SS, x, constraints=oc([("F1", "P1", "u", None, 50, 12, None, None)]),
            declarations=CS.Declarations(none_declared=frozenset({"pack_size", "max_order_quantity"})))[1]
    assert p["proposed"]["status"] == BS.NO_ORDER and p["proposed"]["quantity"] == 0.0 and not p["orderable"]


def test_unknown_quantity_is_never_zero():
    """Reste inconnu : besoin entre 0 et 13 (L04) → aucune quantité proposée ; plage admissible [0 ; 24]."""
    x = build(cont(), {5: 15.0}, order_lines=lines([("O1", 20, None, "2026-12-12", "ouverte")]))
    p = run(POL.MIN_MAX, SS, x)[1]
    assert p["proposed"]["quantity"] is None and p["proposed"]["status"] == BS.UNCERTAIN
    assert p["proposed"]["admissible_range"] == [0.0, 24.0] and p["level"] == E.B


def test_fixed_q_conflict_is_never_silently_changed():
    """(s, Q) Q = 24, multiple 10 : 24 non admissible → C, Q inchangé, variantes conditionnelles 20 et 30 pour une
    décision humaine. Multiple 12 : 24 admissible → proposé 24, A."""
    r, p = run(POL.REORDER_POINT, SQ, constraints=oc([("F1", "P1", "u", None, None, 10, None, None)]))
    assert r["fixed_quantity"] == 24.0 and p["theoretical"]["quantity"] == 24.0
    assert p["level"] == E.C and "quantite_fixe_incompatible" in codes(p) and p["proposed"]["quantity"] is None
    assert [v["quantity"] for v in p["proposed"]["variants_for_human_decision"]] == [20.0, 30.0]
    assert all(v["conditional"] for v in p["proposed"]["variants_for_human_decision"])
    p = run(POL.REORDER_POINT, SQ)[1]
    assert p["proposed"]["quantity"] == 24.0 and p["proposed"]["rule"] == "quantite_fixe" and p["orderable"]


def test_legitimate_fractional_units():
    """Série en kg, s = 15 × 1,42 = 21,3, S = 31,3, besoin 13,3 kg. Multiple 0,5 kg : 13,0 et 13,5 → 13,5
    (excédent 0,2). Sans multiple (déclaré absent) : 13,3 tel quel, avertissement « non entière »."""
    kg = [("S1", "P1", "final", "20", "2026-12-09", "2026-12-09", "kg"),
          ("S1", "P1", "disponible", "18", "2026-12-09", "2026-12-09", "kg")]
    x = build(cont(), {5: 15.0}, 1.42, base=kg, consumption=cons([3] * 12, unit="kg"), unit="kg")
    params = {**SS, "unit": "kg"}
    p = run(POL.MIN_MAX, params, x, constraints=oc([("F1", "P1", "kg", None, None, 0.5, None, None)]))[1]
    assert p["proposed"]["quantity"] == 13.5 and p["proposed"]["excess"] == pytest.approx(0.2)
    p = run(POL.MIN_MAX, params, x, constraints=oc([("F1", "P1", "kg", None, None, None, None, None)]),
            declarations=ALL_NONE)[1]
    assert p["proposed"]["quantity"] == pytest.approx(13.3) and "quantite_fractionnaire_sans_multiple" in wcodes(p)


def test_packaging_and_unqualified_conversions():
    """Conditionnement 6 et multiple 4 : pas = PPCM 12 → 24 pour un besoin 13. Contraintes en cartons pour une
    série en unités : aucune conversion supposée → C."""
    p = run(POL.MIN_MAX, SS, constraints=oc([("F1", "P1", "u", 6, None, 4, None, None)]),
            declarations=CS.Declarations(none_declared=frozenset({"min_order_quantity", "max_order_quantity"})))[1]
    assert p["admissible"]["step"] == 12.0 and p["proposed"]["quantity"] == 24.0
    p = run(POL.MIN_MAX, SS, constraints=oc([("F1", "P1", "carton", 12, None, 1, None, None)]))[1]
    assert p["level"] == E.C and "unite_commande_incompatible" in codes(p) and p["proposed"]["quantity"] is None


def test_unknown_constraints_and_explicit_absence():
    """Ligne avec seul le multiple : minimum, conditionnement et plafond inconnus → B, non commandable (la quantité
    est publiée comme simulation). Déclarés absents → A, commandable. Aucune ligne et rien de déclaré → B."""
    p = run(POL.MIN_MAX, SS, declarations=CS.Declarations())[1]
    assert p["level"] == E.B and "contraintes_fournisseur_inconnues" in codes(p)
    assert p["proposed"]["quantity"] == 24.0 and not p["orderable"]
    assert {f: v["status"] for f, v in p["constraints"]["fields"].items()} == {
        "pack_size": "inconnue", "min_order_quantity": "inconnue", "order_multiple": "connue",
        "max_order_quantity": "inconnue"}
    assert run(POL.MIN_MAX, SS)[1]["orderable"]
    p = run(POL.MIN_MAX, SS, constraints=None, declarations=CS.Declarations())[1]
    assert p["level"] == E.B and not p["orderable"] and p["proposed"]["quantity"] == 13.0


def test_several_suppliers_need_a_declared_rule():
    """Deux fournisseurs : C sans règle déclarée ; fournisseur F2 déclaré : ses contraintes (multiple 10 → 20)."""
    k = oc([("F1", "P1", "u", None, None, 12, None, None), ("F2", "P1", "u", None, None, 10, None, None)])
    p = run(POL.MIN_MAX, SS, constraints=k)[1]
    assert p["level"] == E.C and "fournisseur_non_determine" in codes(p)
    p = run(POL.MIN_MAX, SS, constraints=k, declarations=dataclasses.replace(ONLY_MULTIPLE, supplier_id="F2"))[1]
    assert p["constraints"]["supplier_id"] == "F2" and p["proposed"]["quantity"] == 20.0


def test_storage_capacity_is_distinct_from_order_ceiling():
    """Stock projeté à l'arrivée (15/12) : 18 − 5 × 3 = 3. Capacité 30 → q ≤ 27 : 24 admissible. Capacité 20 → q ≤ 17 :
    12 (déficit 1, B) — même avec un plafond par commande de 100. Capacité en kg : C."""
    d = dataclasses.replace(ONLY_MULTIPLE, storage_capacity=30, storage_capacity_unit="u")
    p = run(POL.MIN_MAX, SS, declarations=d)[1]
    assert p["admissible"]["stock_at_arrival"] == 3.0 and p["proposed"]["quantity"] == 24.0
    k = oc([("F1", "P1", "u", None, None, 12, 100, None)])
    d2 = CS.Declarations(none_declared=frozenset({"pack_size", "min_order_quantity"}), storage_capacity=20,
                         storage_capacity_unit="u")
    p = run(POL.MIN_MAX, SS, constraints=k, declarations=d2)[1]
    assert p["admissible"]["max_order"] == 100.0 and p["admissible"]["max_after_capacity"] == 17.0
    assert (p["proposed"]["quantity"], p["proposed"]["deficit"], p["level"]) == (12.0, 1.0, E.B)
    p = run(POL.MIN_MAX, SS, declarations=dataclasses.replace(d, storage_capacity_unit="kg"))[1]
    assert p["level"] == E.C and "unite_capacite_incompatible" in codes(p)
    assert "capacite_inconnue" in wcodes(run(POL.MIN_MAX, SS)[1])


def test_order_frequency_and_supplier_delivery_calendar():
    """(R, S) R = 7 et fréquence fournisseur 14 : B. Calendrier de livraison du fournisseur fermé le 15/12 : B."""
    x = build(per12(), {12: 36.0}, 1.25)
    p = run(POL.PERIODIC, RS, x, constraints=oc([("F1", "P1", "u", None, None, 12, None, 14)]))[1]
    assert p["level"] == E.B and "frequence_commande_differente" in codes(p)
    k = C.validate("calendar", pd.DataFrame([{"kind": "livraison", "store_id": "S1", "supplier_id": "F1",
                                              "day_status": "ferme", "effective_date": "2026-12-15",
                                              "known_at": "2026-12-01", "source": "t"}]), ORG).frame
    p = run(POL.MIN_MAX, SS, calendars=k)[1]
    assert p["level"] == E.B and "livraison_fournisseur_fermee" in codes(p)


# --------------------------------------------------------------------------------------------- économie
EUR = [("P1", None, "commande_fixe", 50, "EUR"), ("P1", None, "possession_taux_annuel", 0.2, None),
       ("P1", None, "achat_unitaire", 4, "EUR")]
DEMAND = {"quantity": 21, "unit": "u", "period_days": 7, "source": "prevision"}


def test_eoq_computed_by_hand_and_never_replaces_the_proposal():
    """D = 21 u / 7 j × 365 = 1 095 u/an ; K = 50 € ; H = 0,20 × 4 € = 0,80 €/u/an ; EOQ = √(2 × 1 095 × 50 / 0,8)
    = √136 875 = 369,97. Multiples de 12 : 360 → CT = 1 095/360 × 50 + 180 × 0,8 = 296,08 ; 372 → 147,18 + 148,80
    = 295,98 (meilleur). La proposition reste 24 (politique inchangée) ; écart simulé publié, jamais « obtenu »."""
    p = run(POL.MIN_MAX, SS, costs=costs(EUR), demand=DEMAND, perishable=False)[1]
    e = p["economic"]
    assert e["status"] == "calculee" and e["demand_per_year"] == 1095.0 and e["holding_cost_per_unit_year"] == 0.8
    assert e["eoq"] == pytest.approx(369.9662, abs=1e-4) and e["currency"] == "EUR"
    assert [r["quantity"] for r in e["admissible_around_eoq"]] == [360.0, 372.0]
    assert e["admissible_around_eoq"][0]["cycle_cost"] == pytest.approx(296.0833, abs=1e-4)
    assert e["best_admissible_lot"]["quantity"] == 372.0
    assert e["best_admissible_lot"]["cycle_cost"] == pytest.approx(295.9774, abs=1e-4)
    assert p["proposed"]["quantity"] == 24.0 and "pas une économie obtenue" in e["proposed_as_lot"]["note"]
    assert e["costs"]["peremption_unitaire"]["status"] == "inconnu" and e["rupture_cost_used"] is False
    assert e["costs"]["commande_fixe"]["scope"] == "produit"
    assert e["costs"]["possession_taux_annuel"]["currency"] is None


def test_eoq_period_coherence():
    """La même demande exprimée sur 365 j (1 095) donne la même EOQ ; aucune autre conversion n'est faite."""
    a = run(POL.MIN_MAX, SS, costs=costs(EUR), demand=DEMAND, perishable=False)[1]["economic"]["eoq"]
    b = run(POL.MIN_MAX, SS, costs=costs(EUR), demand={**DEMAND, "quantity": 1095, "period_days": 365},
            perishable=False)[1]["economic"]["eoq"]
    assert a == pytest.approx(b)


@pytest.mark.parametrize("rows,demand,code", [
    ([r for r in EUR if r[2] != "commande_fixe"], DEMAND, "cout_commande_inconnu"),
    ([("P1", None, "commande_fixe", 0, "EUR"), *EUR[1:]], DEMAND, "cout_commande_nul"),
    ([r for r in EUR if r[2] != "possession_taux_annuel"], DEMAND, "taux_possession_inconnu"),
    ([r for r in EUR if r[2] != "achat_unitaire"], DEMAND, "cout_achat_inconnu"),
    ([("P1", None, "commande_fixe", 50, "USD"), *EUR[1:]], DEMAND, "devises_differentes"),
    (EUR, {**DEMAND, "source": "ventes_observees"}, "demande_non_qualifiee"),
    (EUR, {**DEMAND, "period_days": 0}, "periode_demande_invalide"),
    (EUR, {**DEMAND, "unit": "kg"}, "unite_demande_incompatible"),
])
def test_eoq_refusals(rows, demand, code):
    e = run(POL.MIN_MAX, SS, costs=costs(rows), demand=demand, perishable=False)[1]["economic"]
    assert e["status"] == "refusee" and e["eoq"] is None and code in [r["code"] for r in e["reasons"]]


def test_eoq_invalid_costs_and_applicability():
    """Coût négatif : rejeté à l'import (inconnu) ; en direct : `cout_invalide`. Intermittent, tendance, Z1,
    historique court, périssable : refus. Péremption inconnue : avertissement."""
    neg = costs([("P1", None, "commande_fixe", -5, "EUR")])
    assert (neg["validation_status"] == C.REJECTED).all()
    cs = EC.costs_at(costs(EUR), ORG, "P1", None, T0)
    bad = {**cs, "commande_fixe": {"amount": -5.0, "currency": "EUR"}}
    kw = dict(demand=DEMAND, series_unit="u", history=GOOD_HIST)
    refused = EC.eoq(costs=bad, profile_classes={}, perishable=False, **kw)
    assert "cout_invalide" in [r["code"] for r in refused["reasons"]]
    for cl, hist, per, code in (({"demande": "intermittent"}, GOOD_HIST, False, "demande_intermittente"),
                                ({"tendance": "hausse"}, GOOD_HIST, False, "demande_instable"),
                                ({}, {**GOOD_HIST, "z1": True}, False, "z1_ou_reprise"),
                                ({}, {**GOOD_HIST, "age_days": 120}, False, "historique_court"),
                                ({}, GOOD_HIST, True, "perissable_sans_cout_peremption")):
        e = EC.eoq(demand=DEMAND, costs=cs, series_unit="u", profile_classes=cl, history=hist, perishable=per)
        assert e["status"] == "refusee" and code in [r["code"] for r in e["reasons"]]
    e = EC.eoq(demand=DEMAND, costs=cs, series_unit="u", profile_classes={}, history=GOOD_HIST, perishable=None)
    assert e["status"] == "calculee" and e["warnings"] == ["peremption_inconnue"]


# --------------------------------------------------------------------------------------------- surstock
def test_late_receipts_overstock_risk():
    """(s, Q) Q = 24, 60 u attendus le 20/12 (après la fenêtre de 5 j). Stock : 18 → 3 en fin de 14/12, 3 + 24 = 27
    le 15, puis 12 en fin de 19/12, 12 + 60 = 72 le 20 : pic 72 > s + Q = 45 → surstock possible (27 de plus).
    Réception le 30/12, hors projection : surstock non évaluable."""
    x = build(cont(), {5: 15.0}, order_lines=lines([("O1", 60, 0, "2026-12-20", "ouverte")]))
    p = run(POL.REORDER_POINT, SQ, x)[1]
    ov = p["overstock"]
    assert ov["evaluated"] and ov["projected_max_stock"] == 72.0 and ov["reference_level"] == 45.0
    assert ov["excess_over_reference"] == 27.0 and "surstock_possible" in wcodes(p)
    x = build(cont(), {5: 15.0}, order_lines=lines([("O1", 60, 0, "2026-12-30", "ouverte")]))
    p = run(POL.REORDER_POINT, SQ, x)[1]
    assert not p["overstock"]["evaluated"] and "surstock_non_evaluable" in wcodes(p)


# --------------------------------------------------------------------------------------------- A / B / C
def test_z1_short_history_and_b_c_contexts_are_never_improved():
    """Z1 : C, aucune quantité, aucune EOQ. Historique court : B, EOQ refusée. Stock déclaré : B, non commandable
    même avec toutes les contraintes connues. Une EOQ calculée n'améliore jamais le niveau."""
    xz = build(cont(), {5: 15.0}, history={**GOOD_HIST, "z1": True})
    p = run(POL.MIN_MAX, SS, xz, costs=costs(EUR), demand=DEMAND, perishable=False)[1]
    assert p["level"] == E.C and p["proposed"]["quantity"] is None and p["economic"]["eoq"] is None
    assert p["admissible"]["down"] is None and p["admissible"]["up"] is None
    xs = build(cont(), {5: 15.0}, history={**GOOD_HIST, "age_days": 120})
    p = run(POL.MIN_MAX, SS, xs, costs=costs(EUR), demand=DEMAND, perishable=False)[1]
    assert p["level"] == E.B and not p["orderable"] and p["economic"]["status"] == "refusee"
    xd = build(cont(), {5: 15.0}, base=None, declared_stock={("S1", "P1"): 18})
    p = run(POL.MIN_MAX, SS, xd, costs=costs(EUR), demand=DEMAND, perishable=False)[1]
    assert p["level"] == E.B and p["proposed"]["quantity"] == 24.0 and not p["orderable"]
    assert p["economic"]["status"] == "calculee" and "hypothese_stock_declaree" in [h["code"] for h in p["hypotheses"]]


def test_organizations_are_isolated():
    """Contraintes et coûts d'une autre organisation pour le même produit : ignorés (multiple 7 et coûts B ignorés)."""
    other = oc([("F9", "P1", "u", None, None, 7, None, None)], org="org-B")
    p = run(POL.MIN_MAX, SS, constraints=pd.concat([M12, other], ignore_index=True))[1]
    assert p["constraints"]["candidates"] == ["F1"] and p["proposed"]["quantity"] == 24.0
    p = run(POL.MIN_MAX, SS, constraints=other, declarations=CS.Declarations())[1]
    assert p["constraints"]["supplier_id"] is None and "contraintes_fournisseur_inconnues" in codes(p)
    p = run(POL.MIN_MAX, SS, costs=costs(EUR, org="org-B"), demand=DEMAND, perishable=False)[1]
    assert p["economic"]["status"] == "refusee"
    assert "cout_commande_inconnu" in [r["code"] for r in p["economic"]["reasons"]]


def test_no_temporal_leak_and_reproducible():
    """Contrainte connue le 11/12 ou effective le 15/12 : invisible le 10/12. Mêmes entrées → même empreinte ;
    autre déclaration → autre empreinte."""
    late = oc([("F1", "P1", "u", None, None, 7, None, None, "2026-12-11"),
               ("F1", "P1", "u", None, None, 5, None, None, "2026-12-01", "2026-12-15")])
    p = run(POL.MIN_MAX, SS, constraints=pd.concat([M12, late], ignore_index=True))[1]
    assert p["constraints"]["fields"]["order_multiple"]["value"] == 12.0 and p["proposed"]["quantity"] == 24.0
    a, b = run(POL.MIN_MAX, SS)[1], run(POL.MIN_MAX, SS)[1]
    assert a == b and a["digests"]["proposal"] == b["digests"]["proposal"]
    c = run(POL.MIN_MAX, SS, declarations=dataclasses.replace(ONLY_MULTIPLE, rounding=CS.DOWN))[1]
    assert c["digests"]["proposal"] != a["digests"]["proposal"]
    full = run(POL.MIN_MAX, SS, costs=costs(EUR), demand=DEMAND, perishable=False)[1]
    json.dumps(full, allow_nan=False)                     # JSON strict, sans type non sérialisable


def test_every_published_admissible_quantity_respects_all_constraints():
    """Graine de développement 50550 : 3 000 scénarios aléatoires (pas, minimum, plafond, besoin, fractions). 100 %
    des voisins publiés sont admissibles, encadrent le besoin et sont les plus proches (aucun admissible entre eux et
    le besoin)."""
    rng = np.random.default_rng(50550)
    steps = [None, Fraction(1, 2), Fraction(1), Fraction(6), Fraction(12), Fraction(24), Fraction(5, 2)]
    checked = 0
    for _ in range(3000):
        step = steps[rng.integers(len(steps))]
        lo = None if rng.random() < .4 else Fraction(int(rng.integers(0, 120)))
        hi = None if rng.random() < .4 else Fraction(int(rng.integers(1, 200)))
        need = Fraction(int(rng.integers(1, 2000)), 10)
        nb = CS.admissible(need, step=step, lo=lo, hi=hi)
        for q in (nb["down"], nb["up"]):
            if q is not None:
                assert CS.is_admissible(q, step=step, lo=lo, hi=hi)
                checked += 1
        if nb["up"] is not None:
            assert nb["up"] >= need
            if step is not None and nb["up"] - step >= need:
                assert not CS.is_admissible(nb["up"] - step, step=step, lo=lo, hi=hi)
        if nb["down"] is not None:
            assert nb["down"] <= need
            if step is not None:
                assert not CS.is_admissible(nb["down"] + step, step=step, lo=lo, hi=hi) or nb["down"] + step > need
        if nb["empty"]:
            assert nb["down"] is None and nb["up"] is None
    assert checked > 3000
