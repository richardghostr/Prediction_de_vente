"""M05-L06-A : revue ciblée de L05 — conformité, faisabilité logistique, décision humaine.

Tests de reproduction écrits AVANT correction (protocole `docs/module_05/PROTOCOLE_L06.md` §9). Fixture L04/L05 :
décision le 10/12/2026, consommation prévue 3 u/jour, disponible 18, délai 5 j, (s, S) écart 10 → besoin 13,
multiple 12 → 24. Projection de 12 jours (10/12 → 21/12), ventes perdues, réceptions avant ventes.
"""
import dataclasses

import pandas as pd

from src.inventory import constraints as CS
from src.inventory import contract as C
from src.inventory import eligibility as E
from src.inventory import policies as POL
from tests.module05.test_m05_l02_projection import ORG, lines
from tests.module05.test_m05_l04_policies import SS, build, cont
from tests.module05.test_m05_l05_constraints import ALL_NONE, EUR, M12, ONLY_MULTIPLE, codes, costs, oc, run, wcodes


def cap(c, base=ONLY_MULTIPLE):
    return dataclasses.replace(base, storage_capacity=c, storage_capacity_unit="u")


def open_cal(days=("2026-12-15",), status="ouvert"):
    return C.validate("calendar", pd.DataFrame([{"kind": "livraison", "store_id": "S1", "supplier_id": "F1",
                                                 "day_status": status, "effective_date": d,
                                                 "known_at": "2026-12-01", "source": "t"} for d in days]), ORG).frame


LATE60 = lines([("O1", 60, 0, "2026-12-20", "ouverte")])


# ------------------------------------------------------------------------- capacité au-delà du jour d'arrivée
def test_capacity_is_checked_over_the_projection_not_only_on_arrival_day():
    """Capacité 70, 60 u attendus le 20/12. Sans commande : 3 u le 15/12, rupture du 16 au 19 (12 u perdues), 60 le
    20/12. Avec q : le 20/12 le stock vaut 60 + max(0, q − 12) ≤ 70 ⇔ q ≤ 22 (le jour d'arrivée seul donnait
    q ≤ 67). 24 dépasserait la capacité (72) → 12 proposé (déficit 1), B, non commandable tel quel."""
    x = build(cont(), {5: 15.0}, order_lines=LATE60)
    p = run(POL.MIN_MAX, SS, x, declarations=cap(70))[1]
    assert p["admissible"]["max_after_capacity"] == 22.0
    assert (p["proposed"]["quantity"], p["proposed"]["deficit"]) == (12.0, 1.0)
    assert p["level"] == E.B and "quantite_plafonnee_deficit" in codes(p) and not p["orderable"]


def test_exact_capacity_bound_is_reached_and_never_exceeded():
    """Capacité 72 : borne 24 exactement (60 + 24 − 12 = 72) → 24 proposé, A. Le stock simulé avec 24 ne dépasse
    jamais 72 sur la projection."""
    x = build(cont(), {5: 15.0}, order_lines=LATE60)
    p = run(POL.MIN_MAX, SS, x, declarations=cap(72), calendars=open_cal())[1]
    assert p["admissible"]["max_after_capacity"] == 24.0 and p["proposed"]["quantity"] == 24.0
    assert p["level"] == E.A and p["overstock"]["projected_max_stock"] == 72.0


def test_planned_receipts_alone_exceed_capacity_need_a_human_decision():
    """Capacité 50 < 60 u déjà attendus le 20/12 : la capacité est dépassée même sans commande → C (décision
    humaine), aucune quantité ; ce n'est pas un conflit des contraintes fournisseur."""
    x = build(cont(), {5: 15.0}, order_lines=LATE60)
    p = run(POL.MIN_MAX, SS, x, declarations=cap(50))[1]
    assert p["level"] == E.C and "capacite_stockage_depassee" in codes(p)
    assert "contraintes_incompatibles" not in codes(p) and p["proposed"]["quantity"] is None
    assert p["feasibility"]["logistics"]["status"] == CS.HUMAN


# ------------------------------------------------------------------------- statuts de faisabilité
def test_unknown_capacity_is_never_presented_as_verified():
    """Capacité non déclarée, quantité commandable (A, contraintes connues) : conforme aux contraintes connues, mais
    faisabilité logistique « non vérifiable » (capacité) ; l'explication le dit."""
    p = run(POL.MIN_MAX, SS, calendars=open_cal())[1]
    assert p["orderable"] and p["level"] == E.A
    f = p["feasibility"]
    assert f["compliance"]["status"] == CS.COMPLIANT
    assert f["logistics"]["status"] == CS.NOT_VERIFIABLE and "capacite_stockage" in f["logistics"]["unverified"]
    assert any("non vérifiable" in line for line in p["explanation"])


def test_absent_supplier_calendar_is_flagged_not_assumed_open():
    """Aucun calendrier fournisseur : avertissement « calendrier inconnu », faisabilité non vérifiable. Calendrier
    renseigné pour d'autres jours seulement : idem (incomplet)."""
    p = run(POL.MIN_MAX, SS, declarations=cap(30))[1]
    assert "calendrier_fournisseur_inconnu" in wcodes(p)
    assert "calendrier_fournisseur" in p["feasibility"]["logistics"]["unverified"]
    p = run(POL.MIN_MAX, SS, declarations=cap(30), calendars=open_cal(("2026-12-16",)))[1]
    assert "calendrier_fournisseur_inconnu" in wcodes(p)
    assert p["feasibility"]["logistics"]["status"] == CS.NOT_VERIFIABLE


def test_logistics_demonstrated_only_with_capacity_calendar_and_horizon():
    """Capacité 30 déclarée, calendrier ouvert le 15/12, aucune réception hors projection : faisabilité démontrée
    jusqu'à la fin de la projection (21/12), jamais au-delà."""
    p = run(POL.MIN_MAX, SS, declarations=cap(30), calendars=open_cal())[1]
    lg = p["feasibility"]["logistics"]
    assert lg["status"] == CS.DEMONSTRATED and lg["verified_through"] == "2026-12-21" and lg["unverified"] == []


def test_receipt_beyond_projection_makes_capacity_not_verifiable():
    """60 u attendus le 30/12, hors projection : la capacité n'est pas vérifiable au-delà du 21/12."""
    x = build(cont(), {5: 15.0}, order_lines=lines([("O1", 60, 0, "2026-12-30", "ouverte")]))
    p = run(POL.MIN_MAX, SS, x, declarations=cap(200), calendars=open_cal())[1]
    lg = p["feasibility"]["logistics"]
    assert lg["status"] == CS.NOT_VERIFIABLE and "capacite_au_dela_de_la_projection" in lg["unverified"]


def test_compliance_status_distinguishes_unknown_and_conflict():
    """Contraintes inconnues → conformité « incomplete » ; contraintes incompatibles → « conflit » et décision
    humaine."""
    p = run(POL.MIN_MAX, SS, declarations=CS.Declarations())[1]
    assert p["feasibility"]["compliance"]["status"] == CS.INCOMPLETE
    k = oc([("F1", "P1", "u", None, 100, 12, 107, None)])
    p = run(POL.MIN_MAX, SS, constraints=k,
            declarations=CS.Declarations(none_declared=frozenset({"pack_size"})))[1]
    assert p["feasibility"]["compliance"]["status"] == CS.CONFLICT
    assert p["feasibility"]["logistics"]["status"] == CS.HUMAN


# ------------------------------------------------------------------------- commande en retard
def test_overdue_open_order_without_date_never_yields_an_orderable_quantity():
    """Commande ouverte de 60 u attendue le 08/12 (passée, non reçue) : date inconnue. La politique ne peut pas
    savoir si elle arrivera dans la fenêtre → aucune quantité commandable ; surstock possible signalé."""
    x = build(cont(), {5: 15.0}, order_lines=lines([("O1", 60, 0, "2026-12-08", "ouverte")]))
    p = run(POL.MIN_MAX, SS, x, declarations=cap(30), calendars=open_cal())[1]
    assert not p["orderable"] and p["proposed"]["quantity"] is None


# ------------------------------------------------------------------------- informations postérieures à t
def test_costs_and_constraints_changed_after_decision_are_ignored():
    """Coûts connus le 11/12 (ou effectifs le 15/12) et capacité de commande modifiée après t : invisibles le 10/12 ;
    la décision est identique à celle sans ces lignes."""
    base = run(POL.MIN_MAX, SS, costs=costs(EUR), demand={"quantity": 21, "unit": "u", "period_days": 7,
                                                          "source": "prevision"}, perishable=False)[1]
    later = pd.DataFrame([{"product_id": "P1", "supplier_id": "", "kind": "commande_fixe", "amount": "500",
                           "currency": "EUR", "effective_date": e, "known_at": k, "source": "t",
                           "organization_id": ORG} for e, k in (("2026-12-01", "2026-12-11"),
                                                                ("2026-12-15", "2026-12-01"))])
    allc = pd.concat([costs(EUR), C.validate("cost", later, ORG).frame], ignore_index=True)
    kk = pd.concat([M12, oc([("F1", "P1", "u", None, None, 12, 10, None, "2026-12-11")])], ignore_index=True)
    p = run(POL.MIN_MAX, SS, constraints=kk, costs=allc,
            demand={"quantity": 21, "unit": "u", "period_days": 7, "source": "prevision"}, perishable=False)[1]
    assert p["economic"]["eoq"] == base["economic"]["eoq"] and p["proposed"] == base["proposed"]
    assert p["feasibility"] == base["feasibility"]


def test_all_none_declared_still_requires_capacity_for_demonstrated_logistics():
    """Toutes les contraintes déclarées absentes : conforme, mais sans capacité déclarée la logistique reste non
    vérifiable."""
    p = run(POL.MIN_MAX, SS, declarations=ALL_NONE, calendars=open_cal())[1]
    assert p["feasibility"]["compliance"]["status"] == CS.COMPLIANT
    assert p["feasibility"]["logistics"]["status"] == CS.NOT_VERIFIABLE
