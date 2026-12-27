"""M05-L08-A-BIS, STK-14 : quantités exécutables (protocole `PROTOCOLE_L08_A_BIS.md` §4).

Fixture L05 : besoin théorique (s, S) 13,3 u (multiplicateur 1,42) ou 13 u ; (s, Q) Q = 24. Règles :
pas déclaré → appliqué ; pas déclaré absent + unité dénombrable → commande à l'unité (`pas_unite_denombrable`) ;
pas déclaré absent + unité divisible → quantité telle quelle ; nature inconnue et besoin non entier → B
`pas_de_commande_inconnu` avec la question L09. Une quantité fixe n'est jamais modifiée. Règle d'exécutabilité
unique partagée par la chaîne et le simulateur.
"""
import dataclasses
import inspect

import pytest

from src.inventory import constraints as CS
from src.inventory import eligibility as E
from src.inventory import policies as POL
from src.inventory import sim_deciders as SD
from src.inventory.policies import base as BS
from tests.module05.test_m05_l04_policies import SQ, SS, build, cont
from tests.module05.test_m05_l05_constraints import ALL_NONE, ONLY_MULTIPLE, codes, oc, run, wcodes

NONE_U = oc([("F1", "P1", "u", None, None, None, None, None)])
COUNT = dataclasses.replace(ALL_NONE, unit_kind=CS.COUNTABLE)
DIV = dataclasses.replace(ALL_NONE, unit_kind=CS.DIVISIBLE)


def frac_x():
    return build(cont(), {5: 15.0}, 1.42)        # besoin 13,3 u


def test_reproduction_fractional_need_unknown_unit_kind():
    """Défaut L08-A (STK-14) : sans pas ni nature d'unité, 13,3 u était A « commandable » alors qu'aucun exécutant
    ne commande 13,3 unités. Désormais B `pas_de_commande_inconnu`, quantité publiée NON modifiée, question L09."""
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=NONE_U, declarations=ALL_NONE)[1]
    assert p["level"] == E.B and not p["orderable"]
    assert "pas_de_commande_inconnu" in codes(p) and "quantite_fractionnaire_sans_multiple" in wcodes(p)
    assert p["proposed"]["quantity"] == pytest.approx(13.3)
    qc = p["quantity_contract"]
    assert qc["step"] == {"value": None, "source": CS.STEP_UNKNOWN} and qc["question"]["code"] == \
        "pas_de_commande_inconnu" and CS.COUNTABLE in qc["question"]["answers"]
    assert CS.executable(p) == {"executable": False, "quantity": 0, "motif": "niveau_B"}


def test_integer_need_unknown_kind_unchanged():
    """Besoin entier (13 u) sans nature déclarée : rien à arrondir, aucune question (comportement L05 conservé)."""
    p = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}), constraints=NONE_U, declarations=ALL_NONE)[1]
    assert p["level"] == E.A and p["proposed"]["quantity"] == 13.0 and "pas_de_commande_inconnu" not in codes(p)
    assert p["quantity_contract"]["question"] is None


def test_countable_without_step_orders_by_unit():
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=NONE_U, declarations=COUNT)[1]
    assert p["level"] == E.A and p["proposed"]["quantity"] == 14.0
    assert p["proposed"]["excess"] == pytest.approx(0.7) and "pas_unite_denombrable" in wcodes(p)
    qc = p["quantity_contract"]
    assert qc["step"] == {"value": 1.0, "source": CS.STEP_UNIT} and qc["unit_kind"] == CS.COUNTABLE
    assert qc["theoretical_need"] == pytest.approx(13.3) and qc["admissible"]["down"] == 13.0 and \
        qc["admissible"]["up"] == 14.0 and qc["excess"] == pytest.approx(0.7) and qc["deficit"] == 0.0


def test_divisible_without_step_kept_as_is():
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=NONE_U, declarations=DIV)[1]
    assert p["proposed"]["quantity"] == pytest.approx(13.3) and "pas_de_commande_inconnu" not in codes(p)
    assert "quantite_fractionnaire_sans_multiple" not in wcodes(p)
    assert p["quantity_contract"]["step"]["source"] == CS.STEP_NONE
    # un exécutant à unités entières ne l'exécute pas, avec un motif explicite ; à unités divisibles, oui
    assert CS.executable(p, integer_units=True)["executable"] is False
    # capacité non déclarée : logistique non démontrée, donc non exécutable, quel que soit l'exécutant
    assert p["orderable"] and CS.executable(p, integer_units=False)["motif"] == "logistique_non_demontree"


def test_fractional_step_for_countable_unit_is_conflict():
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=oc([("F1", "P1", "u", None, None, 0.5, None, None)]),
            declarations=dataclasses.replace(ONLY_MULTIPLE, unit_kind=CS.COUNTABLE))[1]
    assert p["level"] == E.C and "pas_incompatible_unite" in codes(p) and p["proposed"]["quantity"] is None
    assert p["feasibility"]["compliance"]["status"] == CS.CONFLICT


def test_simultaneous_multiples_lcm():
    """Colis 6 et multiple 4 : pas = ppcm 12 ; besoin 13 → 24 (excédent 11)."""
    p = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}), constraints=oc([("F1", "P1", "u", 6, None, 4, None, None)]),
            declarations=CS.Declarations(none_declared=frozenset({"min_order_quantity", "max_order_quantity"})))[1]
    assert p["admissible"]["step"] == 12.0 and p["proposed"]["quantity"] == 24.0 and p["proposed"]["excess"] == 11.0
    assert p["quantity_contract"]["step"]["source"] == CS.STEP_DECLARED


def test_incompatible_step_and_max():
    """Multiple 12, plafond 10 : aucune quantité admissible → C conflit, aucune quantité inventée."""
    p = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}),
            constraints=oc([("F1", "P1", "u", None, None, 12, 10, None)]),
            declarations=CS.Declarations(none_declared=frozenset({"pack_size", "min_order_quantity"})))[1]
    assert p["level"] == E.C and "contraintes_incompatibles" in codes(p) and p["proposed"]["quantity"] is None


def test_minimum_with_countable_unit():
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=oc([("F1", "P1", "u", None, 20, None, None, None)]),
            declarations=CS.Declarations(none_declared=frozenset({"pack_size", "order_multiple",
                                                                  "max_order_quantity"}),
                                         unit_kind=CS.COUNTABLE))[1]
    assert p["proposed"]["quantity"] == 20.0 and "minimum_impose_excedent" in wcodes(p)


def test_fixed_lot_never_modified():
    """(s, Q) Q = 24 compatible ; Q = 7,5 : nature inconnue → Q publiée telle quelle en B ; dénombrable → conflit
    `quantite_fixe_incompatible` avec variantes 7 et 8 pour décision humaine, jamais d'arrondi silencieux."""
    p = run(POL.REORDER_POINT, SQ, constraints=NONE_U, declarations=COUNT)[1]
    assert p["proposed"]["quantity"] == 24.0 and p["proposed"]["rule"] == "quantite_fixe"
    q75 = {**SQ, "Q": 7.5}
    p = run(POL.REORDER_POINT, q75, constraints=NONE_U, declarations=ALL_NONE)[1]
    assert p["proposed"]["status"] == BS.ORDER and p["proposed"]["quantity"] == 7.5
    assert codes(p) == ["pas_de_commande_inconnu"] and p["level"] == E.B and not p["orderable"]
    p = run(POL.REORDER_POINT, q75, constraints=NONE_U, declarations=COUNT)[1]
    assert p["theoretical"]["outcome"] == BS.ORDER and p["level"] == E.C
    assert "quantite_fixe_incompatible" in codes(p) and p["proposed"]["quantity"] is None
    assert sorted(v["quantity"] for v in p["proposed"]["variants_for_human_decision"]) == [7.0, 8.0]


def test_need_below_step():
    """Besoin 13 < multiple 50 : supérieur → 50 (excédent 37 publié) ; inférieur → aucune quantité admissible dans
    ce sens, l'autre sens est publié (`regle_arrondi_non_applicable`), jamais 0 silencieux."""
    c50 = oc([("F1", "P1", "u", None, None, 50, None, None)])
    p = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}), constraints=c50)[1]
    assert p["proposed"]["quantity"] == 50.0 and p["quantity_contract"]["excess"] == 37.0
    p = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}), constraints=c50,
            declarations=dataclasses.replace(ONLY_MULTIPLE, rounding=CS.DOWN))[1]
    assert p["level"] == E.B and codes(p) == ["regle_arrondi_non_applicable"]
    assert p["proposed"]["quantity"] == 50.0 and p["proposed"]["excess"] == 37.0 and not p["orderable"]


def test_capacity_caps_proposal_with_published_deficit():
    """Capacité 20 : place 17 à l'arrivée ≥ 13 → commande 13. Capacité 12 : place 9 < 13 → déficit 4 publié."""
    c1 = oc([("F1", "P1", "u", None, None, 1, None, None)])
    d = dataclasses.replace(ONLY_MULTIPLE, storage_capacity=20, storage_capacity_unit="u")
    qc = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}), constraints=c1, declarations=d)[1]["quantity_contract"]
    assert qc["admissible"]["max"] == 17.0 and qc["proposal"] == 13.0 and qc["orderable"]
    d = dataclasses.replace(d, storage_capacity=12)
    p = run(POL.MIN_MAX, SS, build(cont(), {5: 15.0}), constraints=c1, declarations=d)[1]
    qc = p["quantity_contract"]
    assert qc["admissible"]["max"] == 9.0 and qc["proposal"] == 9.0 and qc["deficit"] == 4.0
    assert "quantite_plafonnee_deficit" in codes(p) and not p["orderable"]


def test_unknown_constraints_and_unit_kind_question_together():
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=NONE_U, declarations=CS.Declarations())[1]
    assert {"contraintes_fournisseur_inconnues"} <= set(codes(p)) and p["level"] in (E.B, E.C)
    assert not p["orderable"]


def test_exact_representation():
    """Multiple 0,1 et besoin 13,3 (flottant 13,299999…) : proposition exacte 13,3, excédent nul."""
    p = run(POL.MIN_MAX, SS, frac_x(), constraints=oc([("F1", "P1", "u", None, None, "0.1", None, None)]),
            declarations=dataclasses.replace(ONLY_MULTIPLE, unit_kind=CS.DIVISIBLE))[1]
    assert p["proposed"]["quantity"] == 13.3 and p["proposed"]["excess"] == pytest.approx(0.0, abs=1e-12)


def test_unit_kind_validated_and_digest_stable():
    with pytest.raises(ValueError):
        run(POL.MIN_MAX, SS, constraints=NONE_U, declarations=dataclasses.replace(ALL_NONE, unit_kind="kilo"))
    assert "unit_kind" not in ALL_NONE.as_dict() and COUNT.as_dict()["unit_kind"] == CS.COUNTABLE


def test_single_executability_rule_shared_with_simulator():
    """La chaîne et le simulateur appellent la même règle : `sim_deciders` délègue à `constraints.executable`."""
    src = inspect.getsource(SD)
    assert "CS.executable(prop, integer_units=True)" in src
    for decl, x in ((ALL_NONE, frac_x()), (COUNT, frac_x()), (DIV, frac_x()), (ALL_NONE, build(cont(), {5: 15.0}))):
        p = run(POL.MIN_MAX, SS, x, constraints=NONE_U, declarations=decl)[1]
        ex = CS.executable(p)
        old = bool(p["level"] == E.A and ((p["proposed"]["status"] == BS.ORDER and p["orderable"] and
                                           p["feasibility"]["logistics"]["status"] == CS.DEMONSTRATED and
                                           float(p["proposed"]["quantity"]).is_integer()) or
                                          p["proposed"]["status"] == BS.NO_ORDER))
        assert ex["executable"] == old
