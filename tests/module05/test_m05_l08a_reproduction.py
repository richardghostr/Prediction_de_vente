"""M05-L08-A — tests de reproduction écrits AVANT toute correction (`PROTOCOLE_L08_A.md` §3).

Chaque test décrit un défaut démontré en L07 ou par l'audit causal, avec une valeur attendue calculée à la main :

- STK-14a : les commandes clients en attente n'ont pas de mesure ; l'adaptateur les encodait en « disponible
  négatif », motif B `disponible_negatif_declare` (« réservations supérieures au stock ») ;
- STK-14b : en révision continue, le secours n'agit que le lundi ; aucun secours quotidien ni sur risque ;
- STK-14c : indicateur de besoin de commande indépendant du moteur (dénominateur calculé sur la vérité) ;
- STK-15 : un seul jour censuré dans l'année donne B ; règle alternative pré-enregistrée (la référence reste) ;
- STK-16 : un jour de rupture sans vente masque une reprise ; jours fermés et jours inconnus confondus ;
- STK-17 : délais « mesurés » incluant les reports calendaires connus → mélange artificiel de durées ;
- STK-18 : quantité consommable avant expiration (FEFO sur prévision centrale).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.inventory import eligibility as E
from src.inventory import perishability as PE
from src.inventory import position as P
from src.inventory import protection as PR
from src.inventory import sim_deciders as D
from src.inventory import sim_metrics as M
from src.inventory import simulate as S
from tests.module05.test_m05_l02_projection import ORG, T0, cons, snaps
from tests.module05.test_m05_l07_decisions import CHAIN, START, _env, _Stub

TH = PR.Thresholds()


# ============================================================================================ STK-14a : attente
def test_attente_clients_mesure_explicite_sans_disponible_negatif():
    """Physique 0, disponible 0, 5 u en attente ; prévision 2/j ; commandes en attente. Jour 1 : besoin 2 + 5 = 7,
    servi 0 ; position = 0 − 5 = −5 ; jamais « disponible négatif déclaré »."""
    s = snaps([("S1", "P1", "final", "0", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "disponible", "0", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "attente_clients", "5", "2026-12-09", "2026-12-09")])
    pr = P.project(T0, 3, cons([2, 2, 2]), ORG, snapshots=s, intraday=P.RECEIPTS_FIRST, mode=P.BACKORDER,
                   max_age_days=1)
    row = pr.series.iloc[0]
    assert "disponible_negatif_declare" not in row["reasons"]
    assert row["inventory_position"] == pytest.approx(-5.0)
    d0 = pr.days.iloc[0]
    assert d0["backlog_start"] == pytest.approx(5.0) and d0["need"] == pytest.approx(7.0)


def test_attente_clients_en_ventes_perdues_signalee():
    s = snaps([("S1", "P1", "final", "4", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "attente_clients", "3", "2026-12-09", "2026-12-09")])
    pr = P.project(T0, 2, cons([1, 1]), ORG, snapshots=s, intraday=P.RECEIPTS_FIRST, mode=P.LOST, max_age_days=1)
    assert "attente_clients_hors_mode" in pr.series.iloc[0]["reasons"]
    assert pr.days.iloc[0]["backlog_start"] == 0.0


def test_adaptateur_transmet_l_attente_sans_la_deduire_du_disponible():
    e = _env(n_days=3, stock=0, mode=S.BACKORDER)
    r = S._Run(e)
    dec = D.HorizonDecider("min_max", {"service_level": 0.9, "unit": "u"}, review=PR.CONTINUOUS)
    dec._static_frames(S.InfoView(r, 0))
    view = S.InfoView(r, 0)
    view.backlog = lambda key: 4                                       # 4 u en attente connues au début du jour
    f = dec._dynamic_frames(0, view)["snapshots"]
    m = dict(zip(f["measure"], f["quantity"].astype(float)))
    assert m["disponible"] == 0.0 and m["attente_clients"] == 4.0


# ============================================================================================ STK-14b : secours
def _hist_env(n_days=9, stock=10, **kw):
    return _env(n_days=n_days, hist=[2.0] * 400, stock=stock, **kw)


def _v(e, t):
    """Vue au début de t : jours < t simulés à 2 ventes observées, stock de fin de veille = stock initial."""
    r = S._Run(e)
    for s in e.series:
        r.phys_end[s.key][:t] = s.initial_stock
        r.obs_y[s.key][:t] = 2.0
        r.obs_st[s.key][:t] = "observed"
    return S.InfoView(r, t)


def test_secours_f0_inchange_seulement_le_lundi():
    e = _hist_env()
    assert D.Fallback().is_day(1, _v(e, 1)) is False


def test_secours_f1_quotidien_sous_le_seuil():
    """m = 2/j, L = 2, R = 7 : seuil m × (L + R) = 18 ; position 10 ≤ 18 un mardi → commande jusqu'à
    m × (R + L + R) = 32 → 22. Position 20 > 18 : aucune action."""
    fb = D.Fallback(mode=D.FB_DAILY)
    e = _hist_env(stock=10)
    v = _v(e, 1)
    assert fb.trigger(1, v, "S|A") == "quotidien_sous_seuil"
    assert fb.quantity(1, v, "S|A") == 22
    e = _hist_env(stock=20)
    assert fb.trigger(1, _v(e, 1), "S|A") is None


def test_secours_f2_risque_avant_la_prochaine_revision():
    """Mardi (t = 1) : prochain lundi dans 6 jours ; risque si position < m × (6 + L) = 16. Position 10 → action ;
    position 16 → aucune. Le lundi, F2 agit comme F0."""
    fb = D.Fallback(mode=D.FB_RISK)
    assert fb.trigger(1, _v(_hist_env(stock=10), 1), "S|A") == "risque_avant_prochaine_revision"
    assert fb.trigger(1, _v(_hist_env(stock=16), 1), "S|A") is None
    assert fb.trigger(0, _v(_hist_env(stock=500), 0), "S|A") == "revision_hebdomadaire"


def test_secours_inadmissible_alerte_sans_commande():
    """Aucune vente observée exploitable : le secours ne commande pas, il émet une alerte de revue humaine."""
    e = _env(n_days=3, hist=[np.nan] * 400, stock=0)
    fb = D.Fallback(mode=D.FB_DAILY)
    v = S.InfoView(S._Run(e), 1)                                           # jour 0 : aucune observation
    ok, why = fb.admissible(v, "S|A")
    assert not ok and why == "secours_ventes_observees_insuffisantes"
    assert fb.decide(1, v) == {} and fb.alerts[-1]["reason"] == "secours_ventes_observees_insuffisantes"


def test_secours_quotidien_quand_la_chaine_ne_peut_pas_agir():
    """Mardi, chaîne B et C non exécutables : F0 ne fait rien (défaut L07), F1 commande pour B et C."""
    e = _env(n_days=2, keys=("S|A", "S|B", "S|C"), hist=[2.0] * 400, stock=10)
    view = lambda: _v(e, 1)                                                          # noqa: E731
    f0 = _Stub(CHAIN).decide(1, view())
    assert set(f0) == {"S|A"}
    f1 = _Stub(CHAIN, fallback=D.Fallback(mode=D.FB_DAILY)).decide(1, view())
    assert f1["S|B"].source == S.FALLBACK and f1["S|B"].quantity == 22
    assert f1["S|B"].detail["fallback_trigger"] == "quotidien_sous_seuil"
    assert f1["S|A"].source == S.HORIZON_A                                         # A exécutable : jamais remplacé


def test_humain_simule_seulement_le_jour_de_revue_et_seulement_sur_b():
    e = _env(n_days=2, keys=("S|A", "S|B", "S|C"), hist=[2.0] * 400, stock=10)
    mon = _Stub(CHAIN, strategy=D.HORIZON_PLUS_HUMAN).decide(0, _v(e, 0))
    assert mon["S|B"].source == S.HUMAN and mon["S|B"].quantity == 3
    assert mon["S|C"].source == S.FALLBACK  # C : jamais une décision humaine simulée
    tue = _Stub(CHAIN, strategy=D.HORIZON_PLUS_HUMAN).decide(1, _v(e, 1))
    assert "S|B" not in tue


# ============================================================================================ STK-14c : besoin
def test_besoin_de_commande_calcule_sur_la_verite():
    """Stock 10, demande 5/j, délai 2, révision continue, aucune commande : jour 0, la prochaine commande possible
    (jour 1) arrive le jour 3 ; demande des jours 0-2 = 15 > 10 → besoin. Jour 2 : position 0 < 15 → besoin."""
    spec = S.SeriesSpec(key="S|A", store_id="S", product_id="A", supplier_id="F", demand=np.full(6, 5),
                        store_open=np.ones(6, bool), delivery_open=np.ones(6, bool), lead=np.full(6, 2),
                        initial_stock=10, history_y=np.full(60, 5.0),
                        history_status=np.array(["observed"] * 60, dtype=object))
    env = S.Environment("o", START, 6, [spec], mode=S.LOST, planned_lead=2)
    res = S.run(env, S.Scripted({}))
    nd = M.order_needs(env, res, review="continue")
    assert bool(nd.loc[(nd["key"] == "S|A") & (nd["day"] == 0), "need"].iloc[0])
    assert nd.loc[nd["day"] == 0, "demand_until_arrival"].iloc[0] == 15
    assert nd.loc[nd["day"] == 2, "position"].iloc[0] == 0
    assert nd.loc[nd["day"] == 0, "response"].iloc[0] == "aucune"


# ============================================================================================ STK-15 : censure
def _dates():
    t = pd.Timestamp(T0)
    return t, pd.date_range(end=t - pd.Timedelta(days=1), periods=364)


def _qualify(h, th):
    return E.qualify("k", projection_row={"reasons": [], "assumptions": [], "age_days": 0.0},
                     projection_pins={}, protection={"operational": True, "reasons": [], "scope": "serie",
                                                     "durations": {"5": 1.0}},
                     history=h, profile_classes={"historique": "suffisant", "demande": "reguliere"},
                     open_orders_known=True, horizon_evaluated=28, thresholds=th)


def test_censure_isolee_reference_inchangee_et_regle_alternative():
    """Un jour de rupture il y a 300 jours : référence → B `censure_partielle` ; règle « qualite_fenetres » → aucun
    motif bloquant (information `censure_isolee`). Rupture récente (≤ 28 j) ou prolongée (≥ 3 jours consécutifs)
    → `censure_partielle` dans les deux règles."""
    t, d = _dates()
    st = ["observed"] * 364
    st[64] = "stockout"
    h = PR.history_flags(d, [5] * 364, st, t)
    assert h["censored_days"] == 1 and h["censored_recent"] is False and h["censored_max_run"] == 1
    assert _qualify(h, TH).primary == "censure_partielle"
    alt = PR.Thresholds(censure_rule="qualite_fenetres")
    q = _qualify(h, alt)
    assert q.level == E.A and "censure_isolee" in q.informations
    st2 = list(st)
    st2[360] = "stockout"                                    # rupture d'il y a 4 jours
    assert _qualify(PR.history_flags(d, [5] * 364, st2, t), alt).primary == "censure_partielle"
    st3 = ["observed"] * 364
    st3[100:103] = ["stockout"] * 3                          # rupture prolongée (3 jours)
    h3 = PR.history_flags(d, [5] * 364, st3, t)
    assert h3["censored_max_run"] == 3 and _qualify(h3, alt).primary == "censure_partielle"
    st4 = ["observed"] * 364
    for i in (20, 80, 140, 200, 260):                        # ruptures répétées : 5 / 364 > 1 %
        st4[i] = "stockout"
    assert _qualify(PR.history_flags(d, [5] * 364, st4, t), alt).primary == "censure_partielle"


# ============================================================================================ STK-16 : reprises
def test_rupture_sans_vente_ne_masque_plus_une_reprise():
    """60 jours sans vente, dont un jour de rupture sans vente au milieu, puis une vente il y a 3 jours : la reprise
    ne peut être ni affirmée ni exclue → `inactivite_indeterminee` (C), jamais un A."""
    t, d = _dates()
    y = [5] * 301 + [0] * 60 + [4, 0, 0]
    st = ["observed" if v else "explicit_zero" for v in y]
    st[330] = "stockout"
    h = PR.history_flags(d, y, st, t)
    assert not h["reprise"] and h["inactivity_undetermined"]
    q = _qualify(h, TH)
    assert q.level == E.C and q.primary == "inactivite_indeterminee"


def test_reprise_brutale_sans_rupture_inchangee():
    t, d = _dates()
    y = [5] * 301 + [0] * 60 + [9, 7, 8]
    h = PR.history_flags(d, y, ["observed" if v else "explicit_zero" for v in y], t)
    assert h["reprise"] and not h["inactivity_undetermined"]


def test_reprise_detectee_malgre_les_dimanches_fermes():
    """Magasin fermé le dimanche : 70 jours calendaires sans vente (60 ouverts), puis une vente il y a 2 jours.
    Les jours fermés ne sont ni des zéros ni des inconnus : la reprise est détectée."""
    t, d = _dates()
    y = [5.0] * 292 + [0.0] * 70 + [3.0, 0.0]
    st = ["observed" if v else "explicit_zero" for v in y]
    for i, day in enumerate(d):
        if day.dayofweek == 6:
            y[i], st[i] = np.nan, "closed"
    h = PR.history_flags(d, y, st, t)
    assert h["reprise"] and not h["z1"]


def test_vente_pendant_une_rupture_est_une_vente():
    """Jour de rupture avec 2 ventes : la demande existait, ce n'est pas un jour inconnu ; ni Z1, ni indéterminé."""
    t, d = _dates()
    y = [5] * 300 + [0] * 63 + [2]
    st = ["observed"] * 300 + ["explicit_zero"] * 63 + ["stockout"]
    h = PR.history_flags(d, y, st, t)
    assert not h["z1"] and not h["inactivity_undetermined"]


def test_reprise_intermittente_et_progressive():
    """Ventes intermittentes (une tous les 10 jours) : ni Z1, ni reprise, ni indéterminé. Progressive : 60 zéros puis
    ventes rares croissantes, la première il y a 20 jours → reprise."""
    t, d = _dates()
    y = [2 if i % 10 == 0 else 0 for i in range(364)]
    h = PR.history_flags(d, y, ["observed" if v else "explicit_zero" for v in y], t)
    assert not (h["z1"] or h["reprise"] or h["inactivity_undetermined"])
    y = [5] * 284 + [0] * 60 + [1] + [0] * 9 + [1, 0, 0, 2, 0, 1, 0, 0, 2, 1]
    h = PR.history_flags(d, y, ["observed" if v else "explicit_zero" for v in y], t)
    assert h["reprise"]


def test_z1_inchange_m04():
    t, d = _dates()
    z = PR.history_flags(d, [5] * 308 + [0] * 56, ["observed"] * 364, t)
    assert z["z1"] and not z["inactivity_undetermined"]


# ============================================================================================ STK-17 : délais
def _deliv(closed=(), unknown=(), start="2026-12-01", n=60):
    out = {}
    for i in range(n):
        day = pd.Timestamp(start) + pd.Timedelta(days=i)
        if day in [pd.Timestamp(u) for u in unknown]:
            continue
        out[day] = "ferme" if day in [pd.Timestamp(c) for c in closed] else "ouvert"
    return out


def test_report_calendaire_connu_duree_unique():
    """Jeudi 10/12, délai 3 j → dimanche 13 fermé : report au lundi 14 (connu à t) → durée unique 4, sans motif B."""
    p = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.CALENDAR_DAYS,
                             delivery_calendar=_deliv(closed=["2026-12-13"]),
                             delivery_postponement="jour_ouvert_suivant")
    assert p["durations"] == {4: 1.0} and "arrivee_jour_livraison_ferme" not in p["reasons"]
    assert p["postponed_days"] == {3.0: 1}
    # sans règle de report : comportement de référence (durée 3, motif B)
    p0 = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.CALENDAR_DAYS,
                              delivery_calendar=_deliv(closed=["2026-12-13"]))
    assert p0["durations"] == {3: 1.0} and "arrivee_jour_livraison_ferme" in p0["reasons"]


def test_plusieurs_jours_fermes_consecutifs_et_jour_inconnu():
    p = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.CALENDAR_DAYS,
                             delivery_calendar=_deliv(closed=["2026-12-13", "2026-12-14", "2026-12-15"]),
                             delivery_postponement="jour_ouvert_suivant")
    assert p["durations"] == {6: 1.0}
    q = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.CALENDAR_DAYS,
                             delivery_calendar=_deliv(closed=["2026-12-13"], unknown=["2026-12-14"]),
                             delivery_postponement="jour_ouvert_suivant")
    assert "calendrier_livraison_inconnu" in q["reasons"]


def test_delais_observes_sans_reports_ambigus():
    """Commandes du lundi, délai fournisseur 2 j. Une réception le lundi après une fermeture (sam.-dim.) : le délai
    nominal est indéterminable (5, 6 ou 7) → exclue et comptée. Délai réellement variable (2 et 3 hors fermeture)
    conservé. Autre fournisseur et commande non reçue exclus."""
    cal = _deliv(closed=["2026-12-12", "2026-12-13"])
    rows = [{"placed": "2026-12-01", "receipt": "2026-12-03", "status": "recue", "supplier_id": "F"},
            {"placed": "2026-12-02", "receipt": "2026-12-05", "status": "recue", "supplier_id": "F"},
            {"placed": "2026-12-09", "receipt": "2026-12-14", "status": "recue", "supplier_id": "F"},
            {"placed": "2026-12-08", "receipt": "2026-12-10", "status": "recue", "supplier_id": "G"},
            {"placed": "2026-12-15", "receipt": None, "status": "ouverte", "supplier_id": "F"}]
    out = PR.unambiguous_leads(rows, cal, supplier_id="F")
    assert out["leads"] == [2, 3]
    assert out["excluded"] == {"report_calendaire_ambigu": 1, "autre_fournisseur": 1, "non_recue": 1}


def test_calendrier_annonce_apres_la_decision_jamais_utilise():
    """La fermeture du dimanche 13 est annoncée après la décision : le calendrier connu à t ne la contient pas
    (jour ouvert) → durée 3, aucune connaissance du futur."""
    p = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.CALENDAR_DAYS,
                             delivery_calendar=_deliv(), delivery_postponement="jour_ouvert_suivant")
    assert p["durations"] == {3: 1.0}


# ============================================================================================ STK-18 : péremption
def test_quantite_consommable_avant_expiration_fefo():
    """Décision le 10, arrivée le 11, durée de vie 3 j (expire fin du 13). Prévision 10/j. Stock existant : 15 u
    expirant le 12. FEFO : le 10, 10 u du lot existant ; restent 5, consommées le 11 avant le nouveau lot.
    Fenêtre du nouveau lot (11-13) : 30 u de consommation − 5 u existantes = 25 u au plus."""
    cons_ = {pd.Timestamp("2026-12-10") + pd.Timedelta(days=i): 10.0 for i in range(6)}
    out = PE.shelf_life_cap(t=T0, consumption=cons_, lots=[{"quantity": 15, "expiry_date": "2026-12-12"}],
                            arrival="2026-12-11", shelf_life_days=3)
    assert out["max_quantity"] == pytest.approx(25.0) and out["status"] == PE.VERIFIED
    miss = PE.shelf_life_cap(t=T0, consumption=cons_, lots=None, arrival="2026-12-11", shelf_life_days=3)
    assert miss["max_quantity"] is None and "dates_expiration_lots" in miss["missing"]


def test_categorie_de_chaine_lit_le_statut_publie_par_la_politique():
    """Défaut de mesure L08-A (constaté sur les fichiers « avant ») : la catégorie comparait le statut à « commande »
    alors que la politique publie `BS.ORDER` ; toute décision A tombait dans « A sans commande »."""
    from src.inventory.policies import base as BS
    assert M._category({"d_chain_level": "A", "d_proposed_status": BS.ORDER, "executable": True}) == \
        "A_commande_executable"
    assert M._category({"d_chain_level": "A", "d_proposed_status": BS.ORDER, "executable": False}) == \
        "A_commande_non_executable"
    assert M._category({"d_chain_level": "A", "d_proposed_status": BS.NO_ORDER, "executable": True}) == \
        "A_sans_commande"
