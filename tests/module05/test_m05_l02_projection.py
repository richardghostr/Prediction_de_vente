"""M05-L02 : disponibilité, position et projection journalière (`src/inventory/position.py`).

Les valeurs attendues sont calculées à la main, dans le commentaire de chaque test, sans exécuter le moteur. Décision
au début du 10/12/2026 (`T0`) ; relevé de base « final » du 09/12 sauf mention contraire. Mode « ventes perdues » et
ordre « réceptions avant ventes » sauf mention contraire.
"""
import numpy as np
import pandas as pd
import pytest

from src.inventory import contract as C
from src.inventory import position as P

ORG, T0 = "org-A", "2026-12-10"


def snaps(rows, org=ORG):
    """(magasin, produit, mesure, quantité, effet, connu[, unité])"""
    df = pd.DataFrame([r if len(r) == 7 else (*r, "u") for r in rows],
                      columns=["store_id", "product_id", "measure", "quantity", "effective_date", "known_at",
                               "unit"]).assign(source="t", organization_id=org)
    return C.validate("stock_snapshot", df.astype(str), org).frame


def cons(qtys, store="S1", product="P1", start=T0, issued="2026-12-09", unit="u", version="run-1", org=ORG):
    d = pd.date_range(start, periods=len(qtys))
    return pd.DataFrame({"organization_id": org, "store_id": store, "product_id": product, "date": d,
                         "quantity": [np.nan if q is None else float(q) for q in qtys], "unit": unit,
                         "issued_at": pd.Timestamp(issued), "version": version, "source": "prévision"})


def lines(rows):
    """(commande, commandé, annulé, prévu, statut[, magasin, produit])"""
    out = []
    for r in rows:
        o, q, c, e, s = r[:5]
        store, prod = (r[5], r[6]) if len(r) > 5 else ("S1", "P1")
        out.append({"order_id": o, "line_id": "1", "supplier_id": "F1", "store_id": store, "product_id": prod,
                    "ordered_quantity": str(q), "cancelled_quantity": "" if c is None else str(c), "unit": "u",
                    "order_date": "2026-12-01", "expected_receipt_date": e or "", "status": s,
                    "effective_date": "2026-12-01", "known_at": "2026-12-01", "source": "t"})
    return C.validate("purchase_order_line", pd.DataFrame(out), ORG).frame


def recs(rows):
    """(réception, commande, quantité, effet, connu)"""
    out = [{"receipt_id": r, "order_id": o, "line_id": "1", "store_id": "S1", "product_id": "P1",
            "received_quantity": str(q), "unit": "u", "effective_date": e, "known_at": k, "source": "t"}
           for r, o, q, e, k in rows]
    return C.validate("receipt", pd.DataFrame(out), ORG).frame


def cal(rows):
    """(type, magasin, jour, statut)"""
    df = pd.DataFrame([{"kind": k, "store_id": s, "day_status": st, "effective_date": d, "known_at": "2026-12-01",
                        "source": "t"} for k, s, d, st in rows])
    return C.validate("calendar", df, ORG).frame


def run(c, **kw):
    kw.setdefault("intraday", P.RECEIPTS_FIRST)
    kw.setdefault("snapshots", snaps([("S1", "P1", "final", "20", "2026-12-09", "2026-12-09")]))
    return P.project(T0, len(c) if "horizon" not in kw else kw.pop("horizon"), c, ORG, **kw)


def col(pr, name, product="P1", store="S1"):
    d = pr.days[(pr.days["product_id"] == product) & (pr.days["store_id"] == store)]
    return [None if pd.isna(x) else x for x in d[name].tolist()]


def ser(pr, product="P1", store="S1"):
    return pr.series[(pr.series["product_id"] == product) & (pr.series["store_id"] == store)].iloc[0]


# 1 ---------------------------------------------------------------------------------------------------------------
def test_01_enough_stock_no_receipt():
    """20 − 3 par jour sur 5 jours : 17, 14, 11, 8, 5 ; aucun manque ; position 20."""
    pr = run(cons([3] * 5))
    assert col(pr, "sellable_end") == [17, 14, 11, 8, 5] and col(pr, "shortfall") == [0] * 5
    assert ser(pr)["inventory_position"] == 20 and ser(pr)["first_risk_date"] is None
    assert P.conservation_errors(pr.days) == 0


# 2 ---------------------------------------------------------------------------------------------------------------
def test_02_total_and_partial_stockout_lost_sales_and_backorders():
    """Stock 5, consommation 3/3/3.
    Ventes perdues : servi 3, 2, 0 ; manque 0, 1, 3 ; ruptures —, partielle, totale ; fin 2, 0, 0.
    Commandes en attente : besoin 3, 3 + 0, 3 + 1 = 4 ; servi 3, 2, 0 ; attente 0, 1, 4 (jamais une vente)."""
    s = snaps([("S1", "P1", "final", "5", "2026-12-09", "2026-12-09")])
    pr = run(cons([3, 3, 3]), snapshots=s)
    assert col(pr, "served") == [3, 2, 0] and col(pr, "shortfall") == [0, 1, 3]
    assert col(pr, "stockout") == [None, "partielle", "totale"] and col(pr, "sellable_end") == [2, 0, 0]
    bo = run(cons([3, 3, 3]), snapshots=s, mode=P.BACKORDER)
    assert col(bo, "need") == [3, 3, 4] and col(bo, "served") == [3, 2, 0] and col(bo, "backlog_end") == [0, 1, 4]
    assert ser(bo)["first_risk_date"] == "2026-12-11"


# 3 ---------------------------------------------------------------------------------------------------------------
def test_03_receipt_before_consumption_late_receipt_and_conditional_order():
    """Stock 2, consommation 3, réception prévue de 10 le jour même.
    Réceptions d'abord : servi 3, fin 9. Ventes d'abord : servi 2, manque 1 (rupture temporaire), fin 10.
    Conditionnel : manque 0 au mieux, 1 au pire."""
    s = snaps([("S1", "P1", "final", "2", "2026-12-09", "2026-12-09")])
    L = lines([("C1", 10, 0, "2026-12-10", "ouverte")])
    a = run(cons([3]), snapshots=s, order_lines=L)
    b = run(cons([3]), snapshots=s, order_lines=L, intraday=P.SALES_FIRST)
    c = run(cons([3]), snapshots=s, order_lines=L, intraday=P.CONDITIONAL)
    assert (col(a, "served"), col(a, "sellable_end")) == ([3], [9])
    assert (col(b, "served"), col(b, "shortfall"), col(b, "sellable_end")) == ([2], [1], [10])
    assert col(b, "temporary_stockout") == [True]
    assert col(c, "shortfall") == [0] and col(c, "shortfall_max") == [1]


def test_03b_late_receipt_after_stockout():
    """Stock 2, consommation 3/3/3, réception de 10 le 3e jour : servi 2, 0, 3 ; manque 1, 3, 0 ; fin 0, 0, 7."""
    s = snaps([("S1", "P1", "final", "2", "2026-12-09", "2026-12-09")])
    pr = run(cons([3, 3, 3]), snapshots=s, order_lines=lines([("C1", 10, 0, "2026-12-12", "ouverte")]))
    assert col(pr, "served") == [2, 0, 3] and col(pr, "shortfall") == [1, 3, 0] and col(pr, "sellable_end") == [0, 0, 7]


# 4 ---------------------------------------------------------------------------------------------------------------
def test_04_several_partial_receipts_are_never_counted_twice():
    """Commande de 100, réceptions de 30 (05/12) et 20 (09/12), déjà dans le relevé final du 09/12 = 60.
    Réception de 25 le 10/12 (connue le 10/12) : ajoutée le 10/12. Reste 100 − 75 = 25, prévu le 12/12.
    Réception de 5 le 10/12 connue le 11/12 : invisible. Sans consommation : 60 + 25 = 85, puis 85 + 25 = 110."""
    s = snaps([("S1", "P1", "final", "60", "2026-12-09", "2026-12-09")])
    L = lines([("C1", 100, 0, "2026-12-12", "partiellement_recue")])
    R = recs([("R1", "C1", 30, "2026-12-05", "2026-12-05"), ("R2", "C1", 20, "2026-12-09", "2026-12-09"),
              ("R3", "C1", 25, "2026-12-10", "2026-12-10"), ("R4", "C1", 5, "2026-12-10", "2026-12-11")])
    pr = run(cons([0, 0, 0]), snapshots=s, order_lines=L, receipts=R)
    assert col(pr, "receipts_confirmed") == [25, 0, 0] and col(pr, "receipts_planned") == [0, 0, 25]
    assert col(pr, "sellable_end") == [85, 85, 110]
    assert ser(pr)["on_order_known"] == 25


# 5 ---------------------------------------------------------------------------------------------------------------
def test_05_cancelled_late_and_unknown_remainder():
    """C1 annulée : rien. C2 de 40 prévue le 08/12 (avant la décision) : en retard, aucune date inventée, 40 hors
    projection, dans la position. C3 de 100 sans annulation connue : reste inconnu, borne haute 100, hors projection.
    Position = 20 + 40 = 60 ; borne haute 60 + 100 = 160."""
    L = lines([("C1", 50, 50, "2026-12-11", "annulee"), ("C2", 40, 0, "2026-12-08", "ouverte"),
               ("C3", 100, None, "2026-12-11", "ouverte")])
    pr = run(cons([0, 0]), order_lines=L)
    s = ser(pr)
    assert col(pr, "receipts_planned") == [0, 0]
    assert (s["late_unscheduled"], s["on_order_uncertain_max"]) == (40, 100)
    assert (s["inventory_position"], s["inventory_position_max"]) == (60, 160)
    assert {"commande_en_retard_date_inconnue", "reste_a_recevoir_inconnu"} <= set(s["reasons"])


# 6, 7 -------------------------------------------------------------------------------------------------------------
def test_06_physical_and_available_describe_the_same_goods():
    """Physique 10 et disponible 8 au même instant : vendable 8, physique 10, jamais 18.
    Consommation 3 : vendable 5, physique 7."""
    s = snaps([("S1", "P1", "physique", "10", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "disponible", "8", "2026-12-09", "2026-12-09")])
    pr = run(cons([3]), snapshots=s)
    assert col(pr, "sellable_start") == [8] and col(pr, "physical_start") == [10]
    assert col(pr, "sellable_end") == [5] and col(pr, "physical_end") == [7]
    assert "moment_releve_suppose_fin_de_journee" in ser(pr)["assumptions"]


def test_07_reservation_already_deducted_is_not_deducted_again():
    """Physique 10, réservé 2, disponible 8 : vendable 8 (pas 6). Physique 10 et réservé 2 seuls : 10 − 2 = 8.
    Physique seul : vendable 10 avec le motif « réservations inconnues »."""
    a = run(cons([0]), snapshots=snaps([("S1", "P1", "physique", "10", "2026-12-09", "2026-12-09"),
                                        ("S1", "P1", "reserve", "2", "2026-12-09", "2026-12-09"),
                                        ("S1", "P1", "disponible", "8", "2026-12-09", "2026-12-09")]))
    b = run(cons([0]), snapshots=snaps([("S1", "P1", "physique", "10", "2026-12-09", "2026-12-09"),
                                        ("S1", "P1", "reserve", "2", "2026-12-09", "2026-12-09")]))
    c = run(cons([0]), snapshots=snaps([("S1", "P1", "physique", "10", "2026-12-09", "2026-12-09")]))
    assert col(a, "sellable_start") == [8] and col(b, "sellable_start") == [8]
    assert col(c, "sellable_start") == [10] and "reservations_inconnues" in ser(c)["reasons"]


# 8 ---------------------------------------------------------------------------------------------------------------
def test_08_negative_available_kept_and_invalid_physical_rejected():
    """Physique 0, disponible −2 (réservations excédentaires), réception 5, consommation 1 :
    vendable −2 + 5 = 3, servi 1, vendable fin 2 ; physique 0 + 5 − 1 = 4 ; avertissement conservé.
    Physique −1 : rejeté par le contrat → stock inconnu → non chiffrable."""
    s = snaps([("S1", "P1", "physique", "0", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "disponible", "-2", "2026-12-09", "2026-12-09")])
    pr = run(cons([1]), snapshots=s, order_lines=lines([("C1", 5, 0, "2026-12-10", "ouverte")]))
    assert col(pr, "sellable_start") == [-2] and col(pr, "served") == [1]
    assert col(pr, "sellable_end") == [2] and col(pr, "physical_end") == [4]
    assert "disponible_negatif_declare" in ser(pr)["reasons"]
    bad = run(cons([1]), snapshots=snaps([("S1", "P1", "physique", "-1", "2026-12-09", "2026-12-09")]))
    assert ser(bad)["status"] == P.NOT_NUMERIC and "stock_inconnu" in ser(bad)["reasons"]


# 9 ---------------------------------------------------------------------------------------------------------------
def test_09_closed_day_forbidden_delivery_day_and_unknown_calendar():
    """Magasin fermé le 10/12 : consommation 5 ignorée (0). Livraison de 30 prévue le 11/12, jour de livraison
    fermé : non planifiée, date incertaine. Avec la règle déclarée « jour ouvert suivant » et le 12/12 ouvert :
    planifiée le 12/12. Le 12/12 sans calendrier d'ouverture : consommation conservée, motif « inconnu »."""
    k = cal([("ouverture", "S1", "2026-12-10", "ferme"), ("ouverture", "S1", "2026-12-11", "ouvert"),
             ("livraison", "S1", "2026-12-11", "ferme"), ("livraison", "S1", "2026-12-12", "ouvert")])
    L = lines([("C1", 30, 0, "2026-12-11", "ouverte")])
    a = run(cons([5, 2, 2]), order_lines=L, calendars=k)
    assert col(a, "consumption") == [0, 2, 2] and col(a, "receipts_planned") == [0, 0, 0]
    assert ser(a)["forbidden_day_unscheduled"] == 30
    assert {"livraison_jour_interdit_date_incertaine", "consommation_jour_ferme_ignoree",
            "calendrier_ouverture_inconnu"} <= set(ser(a)["reasons"])
    b = run(cons([5, 2, 2]), order_lines=L, calendars=k, delivery_postponement="jour_ouvert_suivant")
    assert col(b, "receipts_planned") == [0, 0, 30] and col(b, "sellable_end") == [20, 18, 46]
    u = run(cons([0]), order_lines=lines([("C1", 30, 0, "2026-12-10", "ouverte")]))
    assert col(u, "receipts_planned") == [30] and "calendrier_livraison_inconnu" in ser(u)["reasons"]


def test_09b_historic_receipt_on_a_closed_delivery_day_is_kept_and_flagged():
    """Réception réelle de 4 le 10/12 alors que la livraison est fermée ce jour-là : conservée (20 + 4), anomalie."""
    k = cal([("livraison", "S1", "2026-12-10", "ferme")])
    pr = run(cons([0]), receipts=recs([("R1", "C9", 4, "2026-12-10", "2026-12-10")]), calendars=k)
    assert col(pr, "sellable_end") == [24] and pr.anomalies[0]["code"] == "reception_hors_calendrier"


# 10 --------------------------------------------------------------------------------------------------------------
def test_10_backdated_correction_and_forecast_issued_after_decision():
    """Relevé du 09/12 = 10 (connu le 09/12), corrigé à 7 le 11/12 : à la décision du 10/12, base 10.
    Prévision émise le 11/12 : écartée ; seule celle émise le 09/12 (3 par jour) sert : 10 − 3 = 7."""
    s = snaps([("S1", "P1", "final", "10", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "final", "7", "2026-12-09", "2026-12-11")])
    c = pd.concat([cons([3], version="run-1"), cons([9], issued="2026-12-11", version="run-2")])
    pr = run(c, snapshots=s, horizon=1)
    assert col(pr, "sellable_start") == [10] and col(pr, "sellable_end") == [7]
    assert pr.pins["forecast_versions"] == ["run-1"] and pr.pins["forecast_rows_after_decision"] == 1
    assert "prevision_emise_apres_decision_ecartee" in ser(pr)["reasons"]


def test_10b_future_snapshot_is_not_current_stock():
    """Relevé final du 10/12 (même jour que la décision, pris en fin de journée) : pas un stock courant. Relevé
    initial du 10/12 : stock du début de journée, utilisé."""
    s = snaps([("S1", "P1", "final", "20", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "final", "3", "2026-12-10", "2026-12-10")])
    pr = run(cons([0]), snapshots=s)
    assert col(pr, "sellable_start") == [20] and pr.pins["future_snapshots_ignored"] == 1
    i = run(cons([0]), snapshots=snaps([("S1", "P1", "initial", "12", "2026-12-10", "2026-12-10")]))
    assert col(i, "sellable_start") == [12]


# 11 --------------------------------------------------------------------------------------------------------------
def test_11_unknown_stock_and_unknown_consumption():
    """Sans relevé : non chiffrable. Avec un stock déclaré de 6 : conditionnelle, 6 − 2 = 4.
    Consommation inconnue le 2e jour : la suite est inconnue (jamais zéro)."""
    pr = P.project(T0, 2, cons([2, 2]), ORG, intraday=P.RECEIPTS_FIRST)
    assert ser(pr)["status"] == P.NOT_NUMERIC and pr.days.empty
    d = P.project(T0, 2, cons([2, 2]), ORG, intraday=P.RECEIPTS_FIRST, declared_stock={("S1", "P1"): 6})
    assert ser(d)["status"] == P.CONDITIONAL_STATUS and col(d, "sellable_end") == [4, 2]
    u = run(cons([2, None, 2]))
    assert col(u, "sellable_end") == [18, None, None] and "consommation_inconnue" in ser(u)["reasons"]


def test_11b_intraday_order_is_never_invented():
    with pytest.raises(C.ContractError, match="Ordre intrajournalier obligatoire"):
        P.project(T0, 1, cons([1]), ORG, intraday="au_hasard")


# 12 --------------------------------------------------------------------------------------------------------------
def test_12_incompatible_units():
    s = snaps([("S1", "P1", "final", "20", "2026-12-09", "2026-12-09", "kg")])
    pr = run(cons([3]), snapshots=s)
    assert ser(pr)["status"] == P.NOT_NUMERIC and ser(pr)["reasons"] == ["unite_incompatible"]


# 13 --------------------------------------------------------------------------------------------------------------
def test_13_products_stores_and_organizations_are_kept_apart():
    """S1/P1 = 20, S1/P2 = 5, S2/P1 = 1 ; une ligne d'une autre organisation est ignorée. Consommation 2 :
    18, 3, 0 (manque 1)."""
    s = pd.concat([snaps([("S1", "P1", "final", "20", "2026-12-09", "2026-12-09"),
                          ("S1", "P2", "final", "5", "2026-12-09", "2026-12-09"),
                          ("S2", "P1", "final", "1", "2026-12-09", "2026-12-09")]),
                   snaps([("S1", "P1", "final", "999", "2026-12-09", "2026-12-09")], org="org-B")])
    c = pd.concat([cons([2]), cons([2], product="P2"), cons([2], store="S2"), cons([50], org="org-B")])
    pr = run(c, snapshots=s, horizon=1)
    assert col(pr, "sellable_end") == [18] and col(pr, "sellable_end", product="P2") == [3]
    assert col(pr, "sellable_end", store="S2") == [0] and col(pr, "shortfall", store="S2") == [1]
    assert set(pr.days["organization_id"]) == {ORG} and len(pr.series) == 3


# 14 --------------------------------------------------------------------------------------------------------------
def test_14_long_closure_then_reopening():
    """Fermé du 10 au 14/12, ouvert le 15/12. Stock 4 ; livraison de 20 le 12/12 (livraison ouverte) ; prévision 5
    par jour pendant la fermeture (ignorée), 10 le 15/12. Stock à la réouverture 4 + 20 = 24 ; servi 10 ; fin 14."""
    days = pd.date_range("2026-12-10", "2026-12-15")
    k = cal([("ouverture", "S1", str(d.date()), "ferme" if d.day < 15 else "ouvert") for d in days]
            + [("livraison", "S1", "2026-12-12", "ouvert")])
    s = snaps([("S1", "P1", "final", "4", "2026-12-09", "2026-12-09")])
    pr = run(cons([5, 5, 5, 5, 5, 10]), snapshots=s, calendars=k,
             order_lines=lines([("C1", 20, 0, "2026-12-12", "ouverte")]))
    assert col(pr, "consumption") == [0, 0, 0, 0, 0, 10]
    assert col(pr, "sellable_start")[-1] == 24 and col(pr, "served")[-1] == 10 and col(pr, "sellable_end")[-1] == 14


# 15 --------------------------------------------------------------------------------------------------------------
def test_15_sales_only_space(tmp_path):
    """Ancien espace sans données opérationnelles : tables vides, projection non chiffrable (stock inconnu)."""
    from src.inventory import store as S
    pr = P.project(T0, 3, cons([1, 1, 1]), ORG, snapshots=S.read(tmp_path, "stock_snapshot"),
                   order_lines=S.read(tmp_path, "purchase_order_line"), receipts=S.read(tmp_path, "receipt"),
                   calendars=S.read(tmp_path, "calendar"), intraday=P.RECEIPTS_FIRST)
    assert ser(pr)["status"] == P.NOT_NUMERIC and "stock_inconnu" in ser(pr)["reasons"]
    assert not (tmp_path / "inventory").exists()


# fraîcheur, ruptures constatées, conservation, reproductibilité ----------------------------------------------------
def test_old_snapshot_age_threshold_and_gap_days():
    """Relevé final du 05/12 = 30, décision le 10/12 : âge 5 jours. Seuil 3 : « trop ancien », conditionnelle.
    Jours du 06 au 09/12 comblés avec la consommation fournie (2 par jour) : 30 − 8 = 22 au début du 10/12."""
    s = snaps([("S1", "P1", "final", "30", "2026-12-05", "2026-12-05")])
    c = cons([2, 2, 2, 2, 2], start="2026-12-06")
    pr = P.project(T0, 1, c, ORG, snapshots=s, intraday=P.RECEIPTS_FIRST, max_age_days=3)
    r = ser(pr)
    assert r["age_days"] == 5 and r["status"] == P.CONDITIONAL_STATUS
    assert {"releve_trop_ancien", "jours_comblés_depuis_le_releve"} <= set(r["reasons"])
    assert col(pr, "sellable_start") == [22]
    fresh = run(cons([1]), max_age_days=3)
    assert "fraicheur_non_qualifiee" not in ser(fresh)["reasons"] and ser(fresh)["status"] == P.NUMERIC


def test_observed_end_of_day_zero_is_not_a_dated_intraday_stockout():
    s = snaps([("S1", "P1", "final", "0", "2026-12-09", "2026-12-09")])
    o = P.observed_end_of_day_zero(s)
    assert o["kind"].tolist() == ["fin_de_journee_a_zero"] and o["intraday_time"].tolist() == ["inconnu"]


def test_conservation_holds_and_projection_is_reproducible():
    s = snaps([("S1", "P1", "physique", "7", "2026-12-09", "2026-12-09"),
               ("S1", "P1", "disponible", "5", "2026-12-09", "2026-12-09")])
    L = lines([("C1", 12, 0, "2026-12-12", "ouverte")])
    rng = np.random.default_rng(50503)
    c = cons(rng.integers(0, 6, 14).tolist())
    for mode in (P.LOST, P.BACKORDER):
        for order in (P.RECEIPTS_FIRST, P.SALES_FIRST, P.CONDITIONAL):
            a = run(c, snapshots=s, order_lines=L, mode=mode, intraday=order)
            b = run(c, snapshots=s, order_lines=L, mode=mode, intraday=order)
            assert P.conservation_errors(a.days) == 0
            assert (a.days["physical_end"].dropna() >= 0).all()
            pd.testing.assert_frame_equal(a.days, b.days)
            assert a.pins == b.pins and a.pins["digest"]
