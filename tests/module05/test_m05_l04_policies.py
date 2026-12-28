"""M05-L04 : politiques de réapprovisionnement — couverture en jours, (s, Q), (s, S), (R, S).

Décision au début du jeudi 10/12/2026 (`T0`), consommation prévue 3 u/jour, relevés « final » 20 et « disponible »
18 du 09/12 (2 u réservées) sauf mention contraire. Valeurs attendues calculées à la main dans les docstrings.
Les cas arithmétiques utilisent la table qualifiée unitaire de L03 (`_scoped`) ; le **contrôle positif A** passe,
lui, par l'étalonnage et le contrôle réels de L03 sur des données synthétiques (graine de développement 50540).
"""
import ast
import dataclasses
import functools
import inspect
import json

import numpy as np
import pandas as pd
import pytest

from src.forecasting.profile import profile_series
from src.inventory import eligibility as E
from src.inventory import policies as POL
from src.inventory import position as P
from src.inventory import protection as PR
from src.inventory.policies import base as BS
from src.inventory.policies import rules as RU
from tests.module05.test_m05_l02_projection import ORG, T0, cal, cons, lines, recs, snaps
from tests.module05.test_m05_l03_protection import _scoped

TH = PR.Thresholds()
DELIV = {d: "ouvert" for d in pd.date_range(T0, periods=60)}
GOOD_HIST = {"age_days": 700, "observed_days": 700, "censored_share": 0.0, "z1": False, "reprise": False}
GOOD_CL = {"historique": "etabli", "demande": "regulier", "saisonnalite_annuelle": "non_detectee",
           "tendance": "sans_tendance_nette"}
BASE = [("S1", "P1", "final", "20", "2026-12-09", "2026-12-09"),
        ("S1", "P1", "disponible", "18", "2026-12-09", "2026-12-09")]


def open_cal(closed_open=(), closed_delivery=(), days=30):
    closed = {"ouverture": closed_open, "livraison": closed_delivery}
    return cal([(k, "S1", str(d.date()), "ferme" if str(d.date()) in closed[k] else "ouvert")
                for k in ("ouverture", "livraison") for d in pd.date_range(T0, periods=days)])


def cont(lead=5, deliv=DELIV, **kw):
    return PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=lead, lead_unit=PR.CALENDAR_DAYS,
                                delivery_calendar=deliv, **kw)


def per12(deliv=DELIV):
    return PR.protection_period(T0, review=PR.PERIODIC, review_days=7, lead_days=5, lead_unit=PR.CALENDAR_DAYS,
                                delivery_calendar=deliv)


def build(period, central, rq=1.4, *, scoped=None, horizon=12, base=BASE, order_lines=None, receipts=None,
          calendars=None, history=GOOD_HIST, classes=GOOD_CL, horizon_evaluated=28, level=0.95, unit="u",
          declared_stock=None, consumption=None, open_orders_known=True, t=T0):
    s = snaps(base) if base else None
    pr = P.project(t, horizon, consumption if consumption is not None else cons([3] * horizon), ORG, snapshots=s,
                   order_lines=order_lines, receipts=receipts,
                   calendars=calendars if calendars is not None else open_cal(), intraday=P.RECEIPTS_FIRST,
                   max_age_days=TH.freshness_days, declared_stock=declared_stock)
    row = pr.series.iloc[0].to_dict()
    prot = PR.protect("S1/P1", period=period, central=central, central_kind=PR.MEAN, level=level,
                      scoped=scoped if scoped is not None else {p: _scoped(rq) for p in period["durations"]})
    d = E.qualify("S1/P1", projection_row=row, projection_pins=pr.pins, protection=prot, history=history,
                  profile_classes=classes, open_orders_known=open_orders_known, horizon_evaluated=horizon_evaluated)
    return BS.Inputs("S1/P1", "S1", "P1", t, pr, period, prot, d, unit)


SQ = {"service_level": 0.95, "Q": 24, "unit": "u"}
SS = {"service_level": 0.95, "gap": 10, "unit": "u"}
RS = {"service_level": 0.95, "review_days": 7, "review_anchor": "2026-12-03"}
CV = {"cover_days": 10}


def codes(r):
    return [x["code"] for x in r["reasons"]]


def assert_abstention(r):
    assert r["level"] == E.C and r["usage"] == "abstention" and r["outcome"] == BS.UNDETERMINED
    assert r["quantity"] is None and r["threshold"] is None and r["target"] is None and r["quantity_bounds"] is None


# --------------------------------------------------------------------------------------------- (s, Q)
def test_reorder_point_below_equal_above_threshold():
    """Délai 5 j (P = 5), prévision centrale 15, position 18 (disponible, aucun en-cours).
    - rapport 1,4 : s = 21 > 18 → commander Q = 24 (jamais S − position) ;
    - rapport 1,2 : s = 18 = position → déclenché (≤), Q = 24 ;
    - rapport 1,0 : s = 15 < 18 → aucune commande nécessaire, quantité 0 (et non « inconnue »)."""
    for rq, s, out, q in ((1.4, 21.0, BS.ORDER, 24.0), (1.2, 18.0, BS.ORDER, 24.0), (1.0, 15.0, BS.NO_ORDER, 0.0)):
        r = POL.evaluate(POL.REORDER_POINT, build(cont(), {5: 15.0}, rq), SQ)
        assert r["level"] == E.A and r["usage"] == "candidat"
        assert r["threshold"] == pytest.approx(s) and r["position"]["policy"] == 18.0
        assert r["outcome"] == out and r["quantity"] == q and r["triggered"] is (out == BS.ORDER)
        assert r["fixed_quantity"] == 24.0 and r["target"] is None
        assert r["central"] == 15.0 and r["safety_stock"] == pytest.approx(s - 15.0)
    r = POL.evaluate(POL.REORDER_POINT, build(cont(), {5: 15.0}, 1.4), SQ)
    assert r["trigger_date"] == "2026-12-10" and r["expected_receipt_dates"] == ["2026-12-15"]


def test_fixed_quantity_is_never_adjusted():
    """s = 21, position 18, Q = 2 : on commande 2 (quantité fixe), 18 + 2 = 20 ≤ 21 → avertissement, jamais 2 × Q."""
    r = POL.evaluate(POL.REORDER_POINT, build(cont(), {5: 15.0}), {**SQ, "Q": 2})
    assert r["quantity"] == 2.0 and "quantite_fixe_insuffisante" in [w["code"] for w in r["warnings"]]
    for bad in (0, -3, None):
        assert_abstention(POL.evaluate(POL.REORDER_POINT, build(cont(), {5: 15.0}), {**SQ, "Q": bad}))


# --------------------------------------------------------------------------------------------- (s, S)
def test_min_max_order_up_to_and_parameters():
    """s = 21, position 18. Écart 10 → S = 31, quantité 31 − 18 = 13 (et non 31). Niveau max 40 → 22.
    Niveau max 20 ≤ s, écart et niveau à la fois, ou aucun : paramètre invalide (C). s = 15 < 18 : rien, même si
    S = 25 > 18 (la cible n'est pas une quantité à acheter)."""
    x = build(cont(), {5: 15.0})
    r = POL.evaluate(POL.MIN_MAX, x, SS)
    assert (r["threshold"], r["target"], r["quantity"], r["outcome"]) == (21.0, 31.0, 13.0, BS.ORDER)
    assert POL.evaluate(POL.MIN_MAX, x, {"service_level": 0.95, "max_level": 40, "unit": "u"})["quantity"] == 22.0
    for p in ({"max_level": 20}, {"gap": 5, "max_level": 40}, {}, {"gap": -1}):
        r = POL.evaluate(POL.MIN_MAX, x, {"service_level": 0.95, "unit": "u", **p})
        assert_abstention(r)
        assert "parametre_politique_invalide" in codes(r)
    r = POL.evaluate(POL.MIN_MAX, build(cont(), {5: 15.0}, 1.0), SS)
    assert (r["target"], r["outcome"], r["quantity"]) == (25.0, BS.NO_ORDER, 0.0)


# --------------------------------------------------------------------------------------------- (R, S)
def test_periodic_review_calendar_and_target_already_reached():
    """R = 7, délai 5 → P = 12 ; prévision centrale 36, rapport 1,25 : S = 45.
    - ancre 03/12 : le 10/12 est une date de révision ; quantité 45 − 18 = 27 (jamais 45) ;
    - disponible 45 : cible déjà atteinte → aucune commande, 0 ;
    - ancre 04/12 : pas une date de révision, prochaine le 11/12 ; aucune quantité (ce n'est pas « rien à commander ») ;
    - ancre future 17/12 : prochaine révision le 17/12."""
    x = build(per12(), {12: 36.0}, 1.25)
    r = POL.evaluate(POL.PERIODIC, x, RS)
    assert r["level"] == E.A and r["is_review_date"] and r["target"] == 45.0
    assert r["quantity"] == 27.0 and r["quantity"] == r["target"] - r["position"]["policy"]
    assert r["expected_receipt_dates"] == ["2026-12-15"] and r["position"]["window_days"] == 12
    full = [("S1", "P1", "final", "47", "2026-12-09", "2026-12-09"),
            ("S1", "P1", "disponible", "45", "2026-12-09", "2026-12-09")]
    r = POL.evaluate(POL.PERIODIC, build(per12(), {12: 36.0}, 1.25, base=full), RS)
    assert (r["outcome"], r["quantity"]) == (BS.NO_ORDER, 0.0)
    r = POL.evaluate(POL.PERIODIC, x, {**RS, "review_anchor": "2026-12-04"})
    assert r["outcome"] == BS.NOT_REVIEW_DAY and r["quantity"] is None and r["next_review_date"] == "2026-12-11"
    assert POL.evaluate(POL.PERIODIC, x, {**RS, "review_anchor": "2026-12-17"})["next_review_date"] == "2026-12-17"


def test_review_mode_must_match_policy():
    """(R, S) sur une protection continue, (s, Q) ou (s, S) sur une protection périodique, R différent de la
    période qualifiée : C."""
    r = POL.evaluate(POL.PERIODIC, build(cont(), {5: 15.0}), RS)
    assert_abstention(r)
    assert "revue_incompatible_avec_la_politique" in codes(r)
    for pol, p in ((POL.REORDER_POINT, SQ), (POL.MIN_MAX, SS)):
        r = POL.evaluate(pol, build(per12(), {12: 36.0}), p)
        assert_abstention(r)
        assert "revue_incompatible_avec_la_politique" in codes(r)
    r = POL.evaluate(POL.PERIODIC, build(per12(), {12: 36.0}), {**RS, "review_days": 14})
    assert_abstention(r)
    assert "qualification_autre_duree" in codes(r)


# --------------------------------------------------------------------------------------------- couverture
def test_coverage_in_days_with_closure_and_reopening():
    """Magasin fermé les 12 et 13/12. Couverture 10 j (10 … 19/12) : 8 jours ouverts × 3 = 24 ; position 18 →
    quantité 6. Couverture 7 j (10 … 16/12) : 5 × 3 = 15 ≤ 18 → rien. Couverture 3 j < P = 5 : avertissement.
    Couverture 30 j > horizon évalué 28 : B ; au-delà de la projection (12 j) : C."""
    k = open_cal(closed_open=("2026-12-12", "2026-12-13"))
    x = build(cont(), {5: 15.0}, calendars=k, horizon=25)
    r = POL.evaluate(POL.COVERAGE, x, CV)
    assert (r["target"], r["quantity"], r["outcome"], r["level"]) == (24.0, 6.0, BS.ORDER, E.A)
    assert "couverture_sans_risque_explicite" in [w["code"] for w in r["warnings"]]
    assert POL.evaluate(POL.COVERAGE, x, {"cover_days": 7})["outcome"] == BS.NO_ORDER
    w3 = POL.evaluate(POL.COVERAGE, x, {"cover_days": 3})
    assert "couverture_inferieure_a_la_protection" in [w["code"] for w in w3["warnings"]]
    r = POL.evaluate(POL.COVERAGE, build(cont(), {5: 15.0}, calendars=k, horizon=30), {"cover_days": 29})
    assert r["level"] == E.B and "horizon_non_evalue" in codes(r) and r["quantity"] is not None
    r = POL.evaluate(POL.COVERAGE, build(cont(), {5: 15.0}), {"cover_days": 13})
    assert_abstention(r)
    assert "horizon_projection_insuffisant" in codes(r)
    for bad in (0, 2.5, None, True):
        assert_abstention(POL.evaluate(POL.COVERAGE, x, {"cover_days": bad}))


def test_arrival_on_closed_delivery_day_is_conditional():
    """Livraison fermée le 15/12 (arrivée d'une commande passée le 10 avec un délai de 5 j) : B, quantité publiée
    comme simulation conditionnelle, hypothèse visible."""
    deliv = {**DELIV, pd.Timestamp("2026-12-15"): "ferme"}
    r = POL.evaluate(POL.MIN_MAX, build(cont(deliv=deliv), {5: 15.0}), SS)
    assert r["level"] == E.B and r["usage"] == "simulation_conditionnelle" and r["quantity"] == 13.0
    assert "arrivee_jour_livraison_ferme" in [h["code"] for h in r["hypotheses"]]


# --------------------------------------------------------------------------------------------- en-cours
def test_late_receipt_despite_positive_position():
    """Disponible 6, commande de 30 attendue le 14/12 (dans la fenêtre de 5 j). Position de la politique 36 > s = 21 :
    aucune commande. Mais la projection centrale manque 3 le 12 et 3 le 13 (6 − 3 − 3 = 0) : rupture avant réception
    signalée — une position positive ne prouve pas l'absence de rupture."""
    base = [("S1", "P1", "final", "8", "2026-12-09", "2026-12-09"),
            ("S1", "P1", "disponible", "6", "2026-12-09", "2026-12-09")]
    x = build(cont(), {5: 15.0}, base=base, order_lines=lines([("O1", 30, 0, "2026-12-14", "ouverte")]))
    r = POL.evaluate(POL.REORDER_POINT, x, SQ)
    assert r["position"]["policy"] == 36.0 and r["outcome"] == BS.NO_ORDER
    rk = r["risk_before_receipt"]
    assert rk["projected_shortfall"] == 6.0 and rk["first_date"] == "2026-12-12" and rk["until"] == "2026-12-14"
    assert "rupture_projetee_avant_reception" in [w["code"] for w in r["warnings"]]


def test_receipt_beyond_protection_window_is_not_counted():
    """Commande de 30 attendue le 20/12. (s, Q) fenêtre 5 j (10 … 14) : non comptée, position 18 (globale 48)
    → commande de 24, avertissement. (R, S) fenêtre 12 j (10 … 21) : comptée, position 48 ≥ S = 45 → rien."""
    ol = lines([("O1", 30, 0, "2026-12-20", "ouverte")])
    r = POL.evaluate(POL.REORDER_POINT, build(cont(), {5: 15.0}, order_lines=ol), SQ)
    p = r["position"]
    assert (p["policy"], p["global_position"], p["receipts_after_window"]) == (18.0, 48.0, 30.0)
    assert r["quantity"] == 24.0 and "reception_apres_fenetre_non_comptee" in [w["code"] for w in r["warnings"]]
    r = POL.evaluate(POL.PERIODIC, build(per12(), {12: 36.0}, 1.25, order_lines=ol), RS)
    assert r["position"]["policy"] == 48.0 and r["outcome"] == BS.NO_ORDER


def test_partial_receipts_cancellations_and_reservations():
    """Ligne de 20 partiellement reçue (8 le 05/12, comprise dans le relevé du 09/12) : reste 12, attendu le 12/12.
    Ligne de 10 annulée : 0. Physique 20, disponible 18 (2 réservés). Position 18 + 12 = 30 ; (s, S) s = 21 → rien."""
    ol = lines([("O1", 20, 0, "2026-12-12", "partiellement_recue"), ("O2", 10, 10, "2026-12-12", "annulee")])
    rc = recs([("R1", "O1", 8, "2026-12-05", "2026-12-05")])
    r = POL.evaluate(POL.MIN_MAX, build(cont(), {5: 15.0}, order_lines=ol, receipts=rc), SS)
    p = r["position"]
    assert (p["physical"], p["available"], p["reserved_or_unavailable"]) == (20.0, 18.0, 2.0)
    assert (p["on_order_known"], p["receipts_in_window"], p["policy"]) == (12.0, 12.0, 30.0)
    assert r["outcome"] == BS.NO_ORDER and r["level"] == E.A


def test_unknown_quantity_never_becomes_zero():
    """Ligne de 20 dont l'annulation est inconnue : reste inconnu (borne haute 20), B. Position 18 … 38.
    (s, S) s = 21, S = 31 : déclenchement incertain → quantité inconnue (None), bornes [0 ; 13].
    Couverture 10 j (cible 30) : bornes [0 ; 12]. Jamais 0 ni la borne haute présentée comme la quantité."""
    ol = lines([("O1", 20, None, "2026-12-12", "ouverte")])
    x = build(cont(), {5: 15.0}, order_lines=ol)
    r = POL.evaluate(POL.MIN_MAX, x, SS)
    assert r["level"] == E.B and "reste_a_recevoir_inconnu" in codes(r)
    assert (r["position"]["policy"], r["position"]["policy_max"]) == (18.0, 38.0)
    assert r["outcome"] == BS.UNCERTAIN and r["quantity"] is None and r["quantity_bounds"] == [0.0, 13.0]
    c = POL.evaluate(POL.COVERAGE, build(cont(), {5: 15.0}, order_lines=ol, horizon=12), CV)
    assert c["quantity"] is None and c["quantity_bounds"] == [0.0, 12.0]
    q = POL.evaluate(POL.REORDER_POINT, x, SQ)
    assert q["quantity"] is None and q["quantity_bounds"] == [0.0, 24.0]


def test_variable_lead_times():
    """Scénarios déclarés : délai 3 ou 5 j (½ chacun). Mélange : 9 × {1 ; 1,4} et 15 × {1 ; 1,4}, poids ¼ →
    {9 ; 12,6 ; 15 ; 21}, quantile 95 % = 21 = s. Fenêtre de position = plus courte durée (3 j). B (scénarios,
    mélange non contrôlé) ; deux dates de réception possibles ; risque lu jusqu'à la plus tardive."""
    per = PR.protection_period(T0, review=PR.CONTINUOUS, lead_scenarios={3: 0.5, 5: 0.5}, lead_unit=PR.CALENDAR_DAYS,
                               delivery_calendar=DELIV)
    sc = {p: _scoped(1.4, ratios=[1.0, 1.4]) for p in (3, 5)}
    r = POL.evaluate(POL.REORDER_POINT, build(per, {3: 9.0, 5: 15.0}, scoped=sc), SQ)
    assert r["level"] == E.B and r["threshold"] == pytest.approx(21.0) and r["quantity"] == 24.0
    assert {"scenarios_delai_declares", "melange_delais_non_controle"} <= {h["code"] for h in r["hypotheses"]}
    assert r["position"]["window_days"] == 3
    assert r["expected_receipt_dates"] == ["2026-12-13", "2026-12-15"]
    assert r["risk_before_receipt"]["until"] == "2026-12-14"


# --------------------------------------------------------------------------------------------- A / B / C
def test_incompatible_units():
    """Q en kg pour une série en unités : C. Unité de série inconnue : C. Projection à unités incompatibles : C."""
    x = build(cont(), {5: 15.0})
    for unit, series_unit in (("kg", "u"), ("u", None), (None, "u")):
        y = dataclasses.replace(x, series_unit=series_unit)
        r = POL.evaluate(POL.REORDER_POINT, y, {**SQ, "unit": unit})
        assert_abstention(r)
        assert "unite_incompatible" in codes(r)
    xk = build(cont(), {5: 15.0}, consumption=cons([3] * 12, unit="kg"))
    for pol, p in ((POL.REORDER_POINT, SQ), (POL.COVERAGE, CV), (POL.MIN_MAX, SS)):
        r = POL.evaluate(pol, xk, p)
        assert_abstention(r)
        assert r["primary_reason"] == "unite_incompatible"


def test_c_priority_z1_reprise_and_no_number_leaks():
    """Z1 avec horizon non évalué : C, motif principal Z1 ; aucun seuil, cible ni quantité publiés (même si le
    quantile existe). Reprise après absence : C."""
    for hist, code in (({**GOOD_HIST, "z1": True}, "z1_revue_humaine"),
                       ({**GOOD_HIST, "reprise": True}, "reprise_apres_absence")):
        x = build(per12(), {12: 36.0}, history=hist, horizon_evaluated=3)
        for pol, p in ((POL.PERIODIC, RS), (POL.COVERAGE, CV)):
            r = POL.evaluate(pol, x, p)
            assert_abstention(r)
            assert r["primary_reason"] == code and "horizon_non_evalue" in codes(r)
            assert r["safety_stock"] is None and r["central"] is None
            assert r["missing_information"] and r["expected_actions"]


def test_short_history_without_quantile_is_c_for_every_policy():
    """Historique de 120 j, aucune table qualifiée : C (`quantile_non_qualifie`) pour toutes les politiques, y
    compris la couverture qui n'utilise pas le quantile (la qualification reste la source de vérité)."""
    x = build(cont(), {5: 15.0}, scoped={5: (None, None, None, ["quantile_non_qualifie"])},
              history={**GOOD_HIST, "age_days": 120}, classes={**GOOD_CL, "historique": "jeune"})
    for pol, p in ((POL.REORDER_POINT, SQ), (POL.MIN_MAX, SS), (POL.COVERAGE, CV)):
        r = POL.evaluate(pol, x, p)
        assert_abstention(r)
        assert {"quantile_non_qualifie", "historique_court_ML45"} <= set(codes(r))


def test_declared_stock_is_b_and_never_becomes_a():
    """Aucun relevé, stock déclaré 18 : B (`hypothese_stock_declaree`), quantité conditionnelle 13 ; un résultat
    falsifié en A est refusé (C, `qualification_alteree`)."""
    x = build(cont(), {5: 15.0}, base=None, declared_stock={("S1", "P1"): 18})
    r = POL.evaluate(POL.MIN_MAX, x, SS)
    assert r["level"] == E.B and r["quantity"] == 13.0
    assert "hypothese_stock_declaree" in [h["code"] for h in r["hypotheses"]]
    fake = dataclasses.replace(x, decision=dataclasses.replace(x.decision, level=E.A))
    r = POL.evaluate(POL.MIN_MAX, fake, SS)
    assert_abstention(r)
    assert "qualification_alteree" in codes(r)


L03_RULES = [({"history": {**GOOD_HIST, "censored_share": 0.03}}, E.B),
             ({"history": {**GOOD_HIST, "age_days": 120}}, E.B),
             ({"classes": {**GOOD_CL, "historique": "insuffisant"}}, E.C),
             ({"classes": {**GOOD_CL, "saisonnalite_annuelle": "presente", "tendance": "hausse"}}, E.B),
             ({"classes": {**GOOD_CL, "demande": "intermittent"}}, E.B),
             ({"classes": {**GOOD_CL, "demande": "sporadique_volumineux"}}, E.B),
             ({"history": {**GOOD_HIST, "censored_share": 0.2}}, E.C),
             ({"open_orders_known": False}, E.B),
             ({"horizon_evaluated": 3}, E.B),
             ({"base": [("S1", "P1", "final", "20", "2026-12-05", "2026-12-05")]}, E.B),
             ({"base": None}, E.C),
             ({"consumption": cons([3] * 4 + [None] * 8)}, E.C)]


@pytest.mark.parametrize("over,level", L03_RULES)
def test_l03_b_and_c_scenarios_are_never_bypassed(over, level):
    """Les scénarios B et C de L03 rejoués dans chaque politique : niveau = niveau de la qualification ; C →
    aucune quantité ; B → hypothèses visibles."""
    for period, central, pol, p in ((cont(), {5: 15.0}, POL.REORDER_POINT, SQ), (cont(), {5: 15.0}, POL.MIN_MAX, SS),
                                    (per12(), {12: 36.0}, POL.PERIODIC, RS), (cont(), {5: 15.0}, POL.COVERAGE, CV)):
        x = build(period, central, **over)
        assert x.decision.level == level
        r = POL.evaluate(pol, x, p)
        assert r["level"] == level
        if level == E.C:
            assert_abstention(r)
        else:
            assert r["usage"] == "simulation_conditionnelle" and r["hypotheses"]


# --------------------------------------------------------------------------------------------- admissibilité
def test_inadmissible_qualification_is_c():
    """Qualification absente, d'une autre série, d'une autre date, d'une autre durée ou d'un autre niveau,
    incohérente avec la projection, altérée, ou établie avec d'autres seuils : C, aucune quantité."""
    x = build(cont(), {5: 15.0})
    base30 = [("S1", "P1", "final", "30", "2026-12-09", "2026-12-09"),
              ("S1", "P1", "disponible", "28", "2026-12-09", "2026-12-09")]
    other = build(cont(), {5: 15.0}, base=base30)
    tampered = dict(x.protection, target_stock=1.0)
    cases = [
        (dataclasses.replace(x, decision=None), "qualification_absente"),
        (dataclasses.replace(x, protection=None), "qualification_absente"),
        (dataclasses.replace(x, series_key="S1/P2"), "qualification_autre_serie"),
        (dataclasses.replace(x, product_id="P2"), "qualification_autre_serie"),
        (dataclasses.replace(x, t="2026-12-11"), "qualification_autre_date"),
        (dataclasses.replace(x, period=per12()), "qualification_autre_duree"),
        (dataclasses.replace(x, decision=other.decision), "qualification_incoherente"),
        (dataclasses.replace(x, projection=other.projection), "qualification_incoherente"),
        (dataclasses.replace(x, protection=tampered), "qualification_alteree"),
        (dataclasses.replace(x, thresholds=PR.Thresholds(freshness_days=2)), "qualification_perimee"),
    ]
    for y, code in cases:
        r = POL.evaluate(POL.MIN_MAX, y, SS)
        assert_abstention(r)
        assert code in codes(r), code
    r = POL.evaluate(POL.MIN_MAX, x, {**SS, "service_level": 0.9})
    assert_abstention(r)
    assert "qualification_autre_duree" in codes(r)
    assert POL.evaluate(POL.MIN_MAX, x, SS)["level"] == E.A
    with pytest.raises(ValueError):
        POL.evaluate("eoq", x, {})


def test_reproducible_digests_and_no_temporal_leak():
    """Mêmes entrées → même résultat et mêmes empreintes. Changer un paramètre change l'empreinte des paramètres et
    du résultat. Une prévision émise après t, un relevé et une commande connus après t ne changent ni la position,
    ni le seuil, ni la quantité."""
    a = POL.evaluate(POL.MIN_MAX, build(cont(), {5: 15.0}), SS)
    b = POL.evaluate(POL.MIN_MAX, build(cont(), {5: 15.0}), SS)
    assert a == b
    assert set(a["digests"]) == {"data", "forecast", "projection", "protection", "qualification", "parameters",
                                 "thresholds", "result"} and all(a["digests"].values())
    c = POL.evaluate(POL.MIN_MAX, build(cont(), {5: 15.0}), {**SS, "gap": 11})
    assert c["digests"]["parameters"] != a["digests"]["parameters"] and c["digests"]["result"] != a["digests"]["result"]
    late_cons = pd.concat([cons([3] * 12), cons([300] * 12, issued="2026-12-11", version="run-futur")])
    future = [*BASE, ("S1", "P1", "final", "500", "2026-12-12", "2026-12-12")]
    late_line = lines([("O9", 99, 0, "2026-12-11", "ouverte")]).assign(known_at=pd.Timestamp("2026-12-11"))
    d = POL.evaluate(POL.MIN_MAX, build(cont(), {5: 15.0}, consumption=late_cons, base=future,
                                        order_lines=late_line), SS)
    for k in ("level", "threshold", "target", "quantity", "outcome", "position", "risk_before_receipt"):
        assert d[k] == a[k], k
    json.dumps(a, allow_nan=False, default=str)


def test_policies_never_read_old_stock_90_or_write_anything():
    """Aucune politique ne lit `stock_90` ni le service web, n'importe FastAPI ni n'écrit de fichier (code, hors
    docstrings)."""
    for mod in (BS, RU, POL):
        tree = ast.parse(inspect.getsource(mod))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
            {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imports = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | \
            {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not names & {"stock_90", "open", "to_csv", "write_text", "replace_file", "to_parquet"}
        assert not {m for m in imports if m and ("fastapi" in m or "serve" in m or m == "os")}


# --------------------------------------------------------------------------------------------- contrôle positif A
@functools.lru_cache(maxsize=1)
def _positive_control():
    """Graine de développement 50540 : 8 séries Poisson indépendantes de moyenne 8, 160 semaines jusqu'à la veille
    de T0 ; prévision à chaque origine hebdomadaire = moyenne des 28 jours précédents (passé seulement), h = 1 … 14.
    Groupes et classes = profil M04 réel ; étalonnage jusqu'à T0 − 365 j, contrôle ensuite (L03 inchangé). Chaque
    série est qualifiée avec le même relevé (disponible 18), sa prévision centrale et son propre historique."""
    rng = np.random.default_rng(50540)
    t = pd.Timestamp(T0)
    n = 7 * 160
    dates = pd.date_range(t - pd.Timedelta(days=n), periods=n)
    rows, hist = [], {}
    for i in range(8):
        k = f"P{i}"
        y = rng.poisson(8.0, n).astype(float)
        hist[k] = y
        for o in range(28, n - 14 + 1, 7):
            f = y[o - 28:o].mean()
            for h in range(1, 15):
                rows.append({"series_key": k, "origin": dates[o - 1], "h": h, "y_true": y[o - 1 + h], "y_pred": f})
    preds = pd.DataFrame(rows)
    st = np.array(["observed"] * n, dtype=object)
    cal_end = t - pd.Timedelta(days=365)
    m_cal = dates < cal_end
    groups = {k: profile_series(dates[m_cal].to_numpy(), y[m_cal], st[m_cal], cal_end - pd.Timedelta(days=1))
              ["classes"]["demande"] for k, y in hist.items()}
    w = PR.disjoint(PR.windows(preds, 5), 5)
    tb = PR.calibrate(w, 0.9, t, groups=groups, calibration_end=cal_end)
    ct = PR.control(tb, w, t, groups=groups)
    per = cont()
    out = {}
    for k, y in hist.items():
        f = float(y[-28:].mean())
        sc = PR.select_scope(k, groups[k], tb, ct)
        prot = PR.protect("S1/P1", period=per, central={5: 5 * f}, central_kind=PR.MEAN, level=0.9, scoped={5: sc})
        pr = P.project(t, 12, cons([f] * 12), ORG, snapshots=snaps(BASE), calendars=open_cal(),
                       intraday=P.RECEIPTS_FIRST, max_age_days=TH.freshness_days)
        cl = profile_series(dates.to_numpy(), y, st, t - pd.Timedelta(days=1))["classes"]
        d = E.qualify("S1/P1", projection_row=pr.series.iloc[0].to_dict(), projection_pins=pr.pins, protection=prot,
                      history=PR.history_flags(dates, y, st, t), profile_classes=cl, open_orders_known=True,
                      horizon_evaluated=14)
        out[k] = (BS.Inputs("S1/P1", "S1", "P1", t, pr, per, prot, d, "u"), sc, f, ct["series"].get(k))
    return out, groups, ct


def test_positive_control_genuinely_admissible_at_level_a():
    """Données synthétiques réellement qualifiées par L03 (aucune table fabriquée, aucun seuil modifié).
    Constat : 7 séries sur 8 ont une table propre qualifiée au contrôle et obtiennent A ; P0, tirée de la même loi,
    a une table propre couverte à 80,4 % sur 51 fenêtres (bruit binomial) → `couverture_insuffisante`, C, même si
    son profil est qualifié. La règle L03 n'est pas assouplie (piste L06 : effectifs minimaux par série).
    Quantité vérifiée par recalcul : s = 5 × prévision × rapport étalonné ; (s, S) écart 10 → s + 10 − 18 si
    18 ≤ s, sinon 0."""
    out, groups, ct = _positive_control()
    assert set(groups.values()) == {"regulier"} and ct["groups"]["regulier"]["verdict"] == PR.QUALIFIED
    levels = {k: v[0].decision.level for k, v in out.items()}
    assert levels == {"P0": E.C, **{f"P{i}": E.A for i in range(1, 8)}}
    assert [r["code"] for r in out["P0"][0].decision.reasons] == ["couverture_insuffisante"]
    assert out["P0"][3]["coverage"] == pytest.approx(41 / 51) and out["P0"][3]["n"] == 51
    for k, (x, (scope, tb, ctl, why), f, own) in out.items():
        r = POL.evaluate(POL.MIN_MAX, x, {"service_level": 0.9, "gap": 10, "unit": "u"})
        if k == "P0":
            assert_abstention(r)
            continue
        assert scope == PR.SCOPE_SERIES and ctl["verdict"] in (PR.QUALIFIED, PR.QUALIFIED_DISCRETE) and why == []
        s = 5 * f * tb["ratio_quantile"]
        assert r["level"] == E.A and r["usage"] == "candidat" and r["threshold"] == pytest.approx(s)
        if 18 <= s:
            assert r["quantity"] == pytest.approx(s + 10 - 18) and r["outcome"] == BS.ORDER
        else:
            assert r["quantity"] == 0.0 and r["outcome"] == BS.NO_ORDER
        assert "n'est pas validée" in r["usage_text"] and r["supplier_constraints"]["applied"] is False
