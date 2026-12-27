"""M05-L03 : durée de protection, étalonnage direct des totaux, stock de sécurité et niveaux A/B/C.

Valeurs attendues calculées à la main dans les docstrings. Décision au début du jeudi 10/12/2026 (`T0`).
"""
import numpy as np
import pandas as pd
import pytest

from src.inventory import eligibility as E
from src.inventory import position as P
from src.inventory import protection as PR
from src.models import uncertainty as U
from tests.module05.test_m05_l02_projection import ORG, T0, cal, cons, snaps

TH = PR.Thresholds()


def preds(rows):
    """(série, origine, [réels…], [prévus…][, censuré par jour][, fermé par jour]) → lignes h = 1 … n"""
    out = []
    for r in rows:
        k, o, ys, ps = r[:4]
        cs = r[4] if len(r) > 4 else [False] * len(ys)
        cl = r[5] if len(r) > 5 else [False] * len(ys)
        for h, (y, p, c, f) in enumerate(zip(ys, ps, cs, cl), start=1):
            out.append({"series_key": k, "origin": pd.Timestamp(o), "h": h, "y_true": y, "y_pred": p,
                        "censored": c, "closed": f})
    return pd.DataFrame(out)


def ratio_windows(ratios, series=("s1",), start="2025-01-01", step=7, duration=3):
    """Fenêtres disjointes de prévision cumulée 10 et de réel 10 × rapport, réparties sur les séries."""
    rows = []
    for i, r in enumerate(ratios):
        k = series[i % len(series)]
        o = pd.Timestamp(start) + pd.Timedelta(days=step * (i // len(series)))
        rows.append({"series_key": k, "origin": o, "y_cum": 10.0 * r, "p_cum": 10.0,
                     "last_day": o + pd.Timedelta(days=duration)})
    w = pd.DataFrame(rows)
    w.attrs["duration"] = duration
    return w


# --------------------------------------------------------------------------------------------- durée de protection
def test_continuous_and_periodic_review_durations():
    """Continue, délai 5 j calendaires : P = 5. Périodique, délai 5 + révision 7 : P = 12. Ventes avant la
    réception le jour d'arrivée : un jour de plus (13). Délai 20 j : P = 20 (jamais ramené à 7)."""
    f = PR.protection_period
    assert f(T0, review=PR.CONTINUOUS, lead_days=5, lead_unit=PR.CALENDAR_DAYS)["durations"] == {5: 1.0}
    assert f(T0, review=PR.PERIODIC, review_days=7, lead_days=5, lead_unit=PR.CALENDAR_DAYS)["durations"] == {12: 1.0}
    assert f(T0, review=PR.PERIODIC, review_days=7, lead_days=5, lead_unit=PR.CALENDAR_DAYS,
             receipts_before_sales=False)["durations"] == {13: 1.0}
    assert f(T0, review=PR.CONTINUOUS, lead_days=20, lead_unit=PR.CALENDAR_DAYS)["durations"] == {20: 1.0}
    assert f(T0, review=PR.PERIODIC, lead_days=5,
             lead_unit=PR.CALENDAR_DAYS)["reasons"] == ["periode_revision_inconnue"]


def test_lead_time_in_delivery_days_and_unknown_convention():
    """Livraisons du lundi au vendredi. Délai 3 jours de livraison commandé le jeudi 10 : ven. 11 (1), lun. 14 (2),
    mar. 15 (3) → 5 jours calendaires. Sans convention : abstention. Calendrier incomplet : abstention."""
    days = pd.date_range("2026-12-10", "2026-12-31")
    deliv = {d: ("ferme" if d.dayofweek >= 5 else "ouvert") for d in days}
    r = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.DELIVERY_DAYS,
                             delivery_calendar=deliv)
    assert r["durations"] == {5: 1.0} and r["reasons"] == []
    assert PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=None)["reasons"] == \
        ["convention_delai_inconnue"]
    part = {d: s for d, s in deliv.items() if d.day != 14}
    assert PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=3, lead_unit=PR.DELIVERY_DAYS,
                                delivery_calendar=part)["reasons"] == ["calendrier_livraison_incomplet"]
    assert PR.protection_period(T0, review=PR.CONTINUOUS, lead_unit=PR.CALENDAR_DAYS)["reasons"] == ["delai_inconnu"]


def test_variable_lead_time_observed_distribution_or_declared():
    """10 délais observés (5 × 3 j, 5 × 5 j), révision 7 : P = 10 ou 12, probabilité 1/2 chacune, source mesurée.
    9 délais seulement : délai déclaré (4 j → P = 11) et motif. Arrivée un samedi fermé : motif."""
    r = PR.protection_period(T0, review=PR.PERIODIC, review_days=7, observed_leads=[3] * 5 + [5] * 5,
                             lead_unit=None)
    assert r["durations"] == {10: 0.5, 12: 0.5} and r["lead_source"] == PR.LEAD_MEASURED
    r9 = PR.protection_period(T0, review=PR.PERIODIC, review_days=7, observed_leads=[3] * 9, lead_days=4,
                              lead_unit=PR.CALENDAR_DAYS)
    assert r9["durations"] == {11: 1.0} and "delais_observes_insuffisants" in r9["reasons"]
    sc = PR.protection_period(T0, review=PR.CONTINUOUS, lead_scenarios={2: 1, 4: 3}, lead_unit=PR.CALENDAR_DAYS)
    assert sc["durations"] == {2: 0.25, 4: 0.75} and "scenarios_delai_declares" in sc["reasons"]
    sat = {pd.Timestamp("2026-12-12"): "ferme"}
    assert "arrivee_jour_livraison_ferme" in PR.protection_period(
        T0, review=PR.CONTINUOUS, lead_days=2, lead_unit=PR.CALENDAR_DAYS, delivery_calendar=sat)["reasons"]


# --------------------------------------------------------------------------------------------- fenêtres cumulées
def test_cumulative_windows_closed_unknown_censored_incomplete():
    """Durée 3. a : réels 1, 2, 3 / prévus 2, 2, 2 → 6 / 6. b : jour 2 fermé (réel vide) → réel 0 → 1 + 0 + 3 = 4.
    c : jour 2 inconnu → exclue. d : jour 3 en rupture → exclue. e : h = 3 absent → incomplète."""
    p = preds([("a", "2026-01-01", [1, 2, 3], [2, 2, 2]),
               ("b", "2026-01-01", [1, None, 3], [2, 2, 2], [False] * 3, [False, True, False]),
               ("c", "2026-01-01", [1, None, 3], [2, 2, 2]),
               ("d", "2026-01-01", [1, 2, 3], [2, 2, 2], [False, False, True]),
               ("e", "2026-01-01", [1, 2], [2, 2])])
    w = PR.windows(p, 3)
    assert dict(zip(w["series_key"], w["y_cum"])) == {"a": 6.0, "b": 4.0}
    assert set(w["p_cum"]) == {6.0}
    assert w.attrs["excluded"] == {"incompletes": 1, "censurees": 1, "jour_inconnu": 1}
    assert (w["last_day"] == pd.Timestamp("2026-01-04")).all()


def test_overlapping_windows_are_removed():
    """Origines quotidiennes 0 … 9, durée 3 : fenêtres disjointes aux origines 0, 3, 6, 9 ; 6 retirées."""
    w = ratio_windows([1.0] * 10, step=1)
    d = PR.disjoint(w, 3)
    assert [o.day for o in d["origin"]] == [1, 4, 7, 10] and d.attrs["overlapping_removed"] == 6


def test_direct_cumulative_quantile_is_never_a_sum_of_daily_quantiles():
    """Deux jours de prévision 1 chacun, réels alternés (0, 2) puis (2, 0) : chaque jour a un quantile 90 % de 2,
    leur somme ferait 4. Le total vaut toujours 2 : le quantile direct du total est 2 (rapport 1)."""
    rows = [("s", pd.Timestamp("2025-01-01") + pd.Timedelta(days=2 * i), [0, 2] if i % 2 else [2, 0], [1, 1])
            for i in range(60)]
    w = PR.disjoint(PR.windows(preds(rows), 2), 2)
    tb = PR.calibrate(w, 0.9, "2026-01-01")
    assert tb["series"]["s"]["ratio_quantile"] == 1.0          # q = 2 × 1 = 2, jamais 2 + 2
    daily = preds(rows).groupby("h")["y_true"].quantile(0.9).sum()
    assert daily == 4.0


# --------------------------------------------------------------------------------------------- étalonnage
def test_order_statistic_minimum_sample_and_group_rules():
    """50 rapports 0,02 … 1,00, τ = 90 % : n_min = ⌈5 / 0,1⌉ = 50 ; rang ⌈51 × 0,9⌉ = 46 → 0,92. 49 fenêtres :
    effectif insuffisant. Groupe d'une seule série : trop petit ; 5 séries : qualifié pour l'effectif."""
    r = [round(0.02 * i, 2) for i in range(1, 51)]
    tb = PR.calibrate(ratio_windows(r), 0.9, "2027-12-01", groups={"s1": "g"})
    assert U.n_min(0.9) == 50 and tb["series"]["s1"]["ratio_quantile"] == pytest.approx(0.92)
    assert "trop petit" in tb["groups"]["g"]["motif"] and tb["groups"]["g"]["ratio_quantile"] is None
    small = PR.calibrate(ratio_windows(r[:49]), 0.9, "2027-12-01")
    assert small["series"]["s1"]["ratio_quantile"] is None and "effectif insuffisant" in small["series"]["s1"]["motif"]
    five = [f"s{i}" for i in range(1, 6)]
    tg = PR.calibrate(ratio_windows(r, series=five), 0.9, "2027-12-01", groups={k: "g" for k in five})
    assert tg["groups"]["g"]["ratio_quantile"] == pytest.approx(0.92) and tg["groups"]["g"]["n_series"] == 5
    dom = ratio_windows(r, series=["s1"] * 6 + ["s2", "s3", "s4", "s5"])        # s1 : 60 % des fenêtres
    td = PR.calibrate(dom, 0.9, "2027-12-01", groups={k: "g" for k in five})
    assert "non homogène" in td["groups"]["g"]["motif"]


def test_no_window_ending_on_or_after_decision_is_read():
    """Mêmes 50 fenêtres, plus 50 fenêtres aux rapports 10 qui se terminent après la décision : table identique."""
    r = [round(0.02 * i, 2) for i in range(1, 51)]
    w = ratio_windows(r)
    t = w["last_day"].max() + pd.Timedelta(days=1)
    late = ratio_windows([10.0] * 50, start=str(t.date()))
    both = pd.concat([w, late], ignore_index=True)
    both.attrs["duration"] = 3
    a, b = PR.calibrate(w, 0.9, t), PR.calibrate(both, 0.9, t)
    assert a["series"] == b["series"] and a["global"] == b["global"]
    assert b["excluded"]["posterieures_a_l_etalonnage"] == 50


def test_zero_forecast_windows_are_counted_not_hidden():
    """3 fenêtres à prévision nulle, dont 2 avec des ventes : exclues du rapport, comptées."""
    w = ratio_windows([1.0] * 50)
    z = pd.DataFrame([{"series_key": "s1", "origin": pd.Timestamp("2026-06-01") + pd.Timedelta(days=7 * i),
                       "y_cum": y, "p_cum": 0.0} for i, y in enumerate([0, 4, 2])])
    z["last_day"] = z["origin"] + pd.Timedelta(days=3)
    tb = PR.calibrate(pd.concat([w, z], ignore_index=True), 0.9, "2027-01-01")
    assert tb["series"]["s1"]["excluded_zero_forecast"] == 3
    assert tb["series"]["s1"]["excluded_zero_forecast_with_sales"] == 2


def test_control_verdicts_and_discrete_excess():
    """Rapport étalonné 0,92 (τ = 90 %). Contrôle de 50 fenêtres :
    - rapports 0,02 … 1,00 : couverts si ≤ 0,92 → 46/50 = 92 % → qualifié (|92 − 90| ≤ 5) ;
    - 40 fenêtres à 0,5 et 10 à 1,5 : 80 % → insuffisant ;
    - toutes à 0,5 : 100 %, P(Y < q) = 100 % > 90 % + marge → excessif ;
    - discret : 44 à 0,5, 6 à 0,92 (atome sur la borne) : inclusive 100 %, P(Y < q) = 88 % → qualifié discret."""
    r = [round(0.02 * i, 2) for i in range(1, 51)]
    tb = PR.calibrate(ratio_windows(r), 0.9, "2026-01-01", calibration_end="2026-01-01")

    def ctl(ratios):
        w = ratio_windows(ratios, start="2026-01-01")
        return PR.control(tb, w, "2027-12-01")["series"]["s1"]
    assert ctl(r)["verdict"] == PR.QUALIFIED and ctl(r)["coverage"] == pytest.approx(0.92)
    assert ctl([0.5] * 40 + [1.5] * 10)["verdict"] == PR.INSUFFICIENT
    assert ctl([0.5] * 50)["verdict"] == PR.EXCESSIVE
    assert ctl([0.5] * 44 + [0.92] * 6)["verdict"] == PR.QUALIFIED_DISCRETE
    assert ctl([0.5] * 10)["verdict"] == PR.NOT_MEASURABLE


# --------------------------------------------------------------------------------------------- stock de sécurité
def _scoped(rq, ratios=None, verdict=PR.QUALIFIED, scope=PR.SCOPE_GROUP):
    tb = {"ratio_quantile": rq, "ratios": ratios or [rq], "n": 200, "n_series": 10, "n_origins": 20,
          "period": ["2025-01-01", "2026-06-01"], "excluded_zero_forecast": 0, "excluded_zero_forecast_with_sales": 0}
    ct = {"n": 120, "coverage": 0.93, "relative_width": rq - 1, "verdict": verdict, "series_measured": 10,
          "series_below_gap": 0}
    return (scope, tb, ct, [])


def test_safety_stock_definition_mean_median_unknown():
    """P = 12, prévision centrale 100, rapport 1,3 : quantile 130, stock cible 130, stock de sécurité 30 (moyenne).
    Médiane : 30 au-dessus de la médiane, jamais convertie en moyenne. Nature inconnue : aucun stock de sécurité."""
    per = PR.protection_period(T0, review=PR.PERIODIC, review_days=7, lead_days=5, lead_unit=PR.CALENDAR_DAYS)
    r = PR.protect("k", period=per, central={12: 100.0}, central_kind=PR.MEAN, level=0.95, scoped={12: _scoped(1.3)})
    assert r["quantile"] == pytest.approx(130) and r["target_stock"] == pytest.approx(130)
    assert r["safety_stock"] == pytest.approx(30) and r["operational"] and "moyenne" in r["safety_stock_definition"]
    assert r["nominal_cycle_service"] == 0.95 and r["fill_rate"] is None and r["service_obtenu"] is None
    m = PR.protect("k", period=per, central={12: 100.0}, central_kind=PR.MEDIAN, level=0.95, scoped={12: _scoped(1.3)})
    assert "mediane" in m["safety_stock_definition"] and m["central"] == 100.0
    u = PR.protect("k", period=per, central={12: 100.0}, central_kind=None, level=0.95, scoped={12: _scoped(1.3)})
    assert u["safety_stock"] is None and u["quantile"] == pytest.approx(130)
    assert "nature_prevision_centrale_inconnue" in u["reasons"]


def test_no_quantity_without_qualified_quantile_or_forecast():
    per = PR.protection_period(T0, review=PR.CONTINUOUS, lead_days=5, lead_unit=PR.CALENDAR_DAYS)
    none = PR.protect("k", period=per, central={5: 50.0}, central_kind=PR.MEAN, level=0.95,
                      scoped={5: (None, None, None, ["couverture_insuffisante", "quantile_non_qualifie"])})
    assert none["quantile"] is None and none["safety_stock"] is None and not none["operational"]
    assert {"couverture_insuffisante", "quantile_non_qualifie"} <= set(none["reasons"])
    miss = PR.protect("k", period=per, central={5: None}, central_kind=PR.MEAN, level=0.95, scoped={5: _scoped(1.2)})
    assert miss["quantile"] is None and "prevision_indisponible" in miss["reasons"]
    zero = PR.protect("k", period=per, central={5: 0.0}, central_kind=PR.MEAN, level=0.95, scoped={5: _scoped(1.2)})
    assert zero["quantile"] is None and "prevision_nulle_revue_humaine" in zero["reasons"]


def test_variable_lead_time_mixture_quantile():
    """P = 10 ou 12 (1/2 chacune), prévisions 100 et 120, rapports étalonnés 0,5 / 1 / 1,5 / 2 pour les deux.
    Valeurs 50, 100, 150, 200 et 60, 120, 180, 240, poids 1/8 : triées 50, 60, 100, 120, 150, 180, 200, 240 ;
    τ = 75 % atteint au 6e rang → 180. Centrale = 110. Jamais la moyenne des deux quantiles."""
    per = {"durations": {10: 0.5, 12: 0.5}, "reasons": [], "review": PR.PERIODIC, "lead_source": PR.LEAD_MEASURED}
    rr = [0.5, 1.0, 1.5, 2.0]
    r = PR.protect("k", period=per, central={10: 100.0, 12: 120.0}, central_kind=PR.MEAN, level=0.75,
                   scoped={10: _scoped(2.0, rr), 12: _scoped(2.0, rr)})
    assert r["quantile"] == pytest.approx(180) and r["central"] == pytest.approx(110)
    assert r["safety_stock"] == pytest.approx(70) and "melange_delais_non_controle" in r["reasons"]


# --------------------------------------------------------------------------------------------- historique
def test_history_flags_z1_reprise_censorship():
    """Z1 : 56 derniers jours observés et nuls. Reprise : 60 jours nuls puis une vente il y a 3 jours.
    Censure : 30 jours de rupture sur 364 (334 observés) → 30 / 364 ≈ 8,2 %."""
    t = pd.Timestamp(T0)
    d = pd.date_range(end=t - pd.Timedelta(days=1), periods=364)
    z = PR.history_flags(d, [5] * 308 + [0] * 56, ["observed"] * 364, t)
    assert z["z1"] and not z["reprise"]
    y = [5] * 301 + [0] * 60 + [4, 0, 0]
    rp = PR.history_flags(d, y, ["observed" if v else "explicit_zero" for v in y], t)
    assert rp["reprise"] and not rp["z1"]
    st = ["stockout"] * 30 + ["observed"] * 334
    c = PR.history_flags(d, [None] * 30 + [5] * 334, st, t)
    assert c["censored_share"] == pytest.approx(30 / 364) and c["censored_days"] == 30
    unk = PR.history_flags(d, [5] * 308 + [0] * 55 + [None], ["observed"] * 363 + ["unknown"], t)
    assert not unk["z1"]                                     # un jour inconnu dans la fenêtre : jamais Z1


# --------------------------------------------------------------------------------------------- éligibilité
def _projection(**kw):
    s = kw.pop("snapshots", snaps([("S1", "P1", "final", "20", "2026-12-09", "2026-12-09"),
                                   ("S1", "P1", "disponible", "18", "2026-12-09", "2026-12-09")]))
    days = pd.date_range(T0, periods=12)
    k = kw.pop("calendars", cal([("ouverture", "S1", str(d.date()), "ouvert") for d in days]))
    pr = P.project(T0, 12, cons([3] * 12), ORG, snapshots=s, calendars=k, intraday=P.RECEIPTS_FIRST,
                   max_age_days=TH.freshness_days, **kw)
    return pr, pr.series.iloc[0].to_dict()


def _good(**over):
    pr, row = _projection(**over.pop("proj", {}))
    per = PR.protection_period(T0, review=PR.PERIODIC, review_days=7, lead_days=5, lead_unit=PR.CALENDAR_DAYS,
                               delivery_calendar={pd.Timestamp("2026-12-22"): "ouvert"})
    prot = over.pop("protection", None) or PR.protect("S1/P1", period=per, central={12: 36.0}, central_kind=PR.MEAN,
                                                      level=0.95, scoped={12: _scoped(1.4)})
    kw = dict(projection_row=row, projection_pins=pr.pins, protection=prot,
              history={"age_days": 700, "observed_days": 700, "censored_share": 0.0, "z1": False, "reprise": False},
              profile_classes={"historique": "etabli", "demande": "regulier", "saisonnalite_annuelle": "non_detectee",
                               "tendance": "sans_tendance_nette"},
              open_orders_known=True, horizon_evaluated=28)
    kw.update(over)
    return E.qualify("S1/P1", **kw)


def test_level_a_only_when_every_condition_holds():
    d = _good()
    assert d.level == E.A and d.reasons == [] and d.primary is None


def test_c_reasons_take_priority_over_everything():
    """Z1 avec un relevé ancien et un horizon non évalué : C, motif principal Z1 ; tous les motifs publiés."""
    d = _good(history={"age_days": 700, "censored_share": 0.0, "z1": True, "reprise": False}, horizon_evaluated=7)
    assert d.level == E.C and d.primary == "z1_revue_humaine"
    assert {"z1_revue_humaine", "horizon_non_evalue"} <= {r["code"] for r in d.reasons}
    assert all(r["action"] for r in d.reasons if r["level"] == E.C)
    for hist, code in (({"age_days": 700, "censored_share": 0.0, "reprise": True}, "reprise_apres_absence"),
                       ({"age_days": 700, "censored_share": 0.12}, "censure_excessive")):
        assert _good(history=hist).level == E.C and _good(history=hist).primary == code


@pytest.mark.parametrize("over,level,code", [
    ({"history": {"age_days": 700, "censored_share": 0.03}}, E.B, "censure_partielle"),
    ({"history": {"age_days": 120, "censored_share": 0.0}}, E.B, "historique_court_ML45"),
    ({"profile_classes": {"historique": "insuffisant"}}, E.C, "historique_insuffisant"),
    ({"profile_classes": {"historique": "etabli", "saisonnalite_annuelle": "presente", "tendance": "hausse"}},
     E.B, "saisonnier_tendance_ML46"),
    ({"profile_classes": {"historique": "etabli", "demande": "sporadique_volumineux"}}, E.B,
     "profil_intermittent_REEL_BIAIS"),
    ({"open_orders_known": False}, E.B, "commandes_ouvertes_non_renseignees"),
    ({"horizon_evaluated": 7}, E.B, "horizon_non_evalue"),
    ({"horizon_evaluated": None}, E.B, "horizon_non_evalue"),
    ({"protection": None}, E.C, "quantile_non_qualifie"),
])
def test_reason_rules(over, level, code):
    if "protection" in over and over["protection"] is None:
        over = dict(over, protection={"reasons": [], "operational": False, "durations": {"12": 1.0}})
    d = _good(**over)
    assert d.level == level and code in {r["code"] for r in d.reasons}


def test_intermittent_without_own_calibration_is_c():
    prot = PR.protect("S1/P1", period={"durations": {12: 1.0}, "reasons": []}, central={12: 36.0},
                      central_kind=PR.MEAN, level=0.95, scoped={12: _scoped(1.4, scope=PR.SCOPE_GLOBAL)})
    prot["reasons"] = ["etalonnage_commun_seulement"]
    prot["scope"] = PR.SCOPE_GLOBAL
    d = _good(protection=prot, profile_classes={"historique": "etabli", "demande": "intermittent"})
    assert d.level == E.C and d.primary == "profil_intermittent_non_qualifie"


def test_projection_reasons_feed_eligibility():
    """Relevé « physique » (moment supposé), relevé de 3 jours, calendrier inconnu, stock inconnu, unité."""
    _, row = _projection(snapshots=snaps([("S1", "P1", "physique", "20", "2026-12-09", "2026-12-09")]))
    assert "heure_releve_supposee" in {r["code"] for r in _good(projection_row=row).reasons}
    _, old = _projection(snapshots=snaps([("S1", "P1", "final", "20", "2026-12-06", "2026-12-06")]))
    d = _good(projection_row=old)
    assert d.level == E.B and "releve_trop_ancien" in {r["code"] for r in d.reasons}
    _, nocal = _projection(calendars=None)
    assert "calendrier_ouverture_inconnu" in {r["code"] for r in _good(projection_row=nocal).reasons}
    _, unknown = _projection(snapshots=snaps([("S2", "P9", "final", "1", "2026-12-09", "2026-12-09")]))
    assert _good(projection_row=unknown).level == E.C
    assert _good(projection_row=None).primary == "stock_inconnu"
    bad_unit = {"status": P.NOT_NUMERIC, "reasons": ["unite_incompatible"], "assumptions": []}
    assert _good(projection_row=bad_unit).level == E.C


def test_declared_stock_is_b_and_never_becomes_a_by_itself():
    """Stock déclaré (hypothèse) : B. Le même calcul avec un relevé connu : A, et une autre empreinte."""
    pr, row = _projection(snapshots=snaps([("S9", "P9", "final", "1", "2026-12-09", "2026-12-09")]),
                          declared_stock={("S1", "P1"): 20.0})
    row = pr.series[(pr.series["store_id"] == "S1")].iloc[0].to_dict()
    b = _good(projection_row=row, projection_pins=pr.pins)
    assert b.level == E.B and "hypothese_stock_declaree" in {r["code"] for r in b.reasons}
    a = _good()
    assert a.level == E.A and a.digest != b.digest


def test_unknown_reason_code_is_never_ignored():
    row = dict(_projection()[1])
    row["reasons"] = list(row["reasons"]) + ["motif_futur_inconnu"]
    d = _good(projection_row=row)
    assert d.level == E.B and "motif_futur_inconnu" in {r["code"] for r in d.reasons}


def test_audit_digest_binds_data_forecast_parameters_and_hypotheses():
    """Mêmes entrées → même empreinte. Changer le stock déclaré, la version de prévision, le niveau, le seuil ou
    le stock relevé change l'empreinte. Correction L02 : les paramètres et le contenu entrent dans `pins`."""
    s = snaps([("S9", "P9", "final", "1", "2026-12-09", "2026-12-09")])
    p10 = P.project(T0, 3, cons([1, 1, 1]), ORG, snapshots=s, intraday=P.RECEIPTS_FIRST,
                    declared_stock={("S1", "P1"): 10})
    p20 = P.project(T0, 3, cons([1, 1, 1]), ORG, snapshots=s, intraday=P.RECEIPTS_FIRST,
                    declared_stock={("S1", "P1"): 20})
    assert p10.pins["digest"] != p20.pins["digest"]
    v2 = P.project(T0, 3, cons([1, 1, 1], version="run-2"), ORG, snapshots=s, intraday=P.RECEIPTS_FIRST,
                   declared_stock={("S1", "P1"): 10})
    assert v2.pins["digest"] != p10.pins["digest"]
    s2 = snaps([("S9", "P9", "final", "2", "2026-12-09", "2026-12-09")])
    q = P.project(T0, 3, cons([1, 1, 1]), ORG, snapshots=s2, intraday=P.RECEIPTS_FIRST,
                  declared_stock={("S1", "P1"): 10})
    assert q.pins["digest"] != p10.pins["digest"]
    same = P.project(T0, 3, cons([1, 1, 1]), ORG, snapshots=s, intraday=P.RECEIPTS_FIRST,
                     declared_stock={("S1", "P1"): 10})
    assert same.pins["digest"] == p10.pins["digest"]
    base = _good()
    assert _good().digest == base.digest
    assert _good(thresholds=PR.Thresholds(freshness_days=2)).digest != base.digest
    per = PR.protection_period(T0, review=PR.PERIODIC, review_days=7, lead_days=5, lead_unit=PR.CALENDAR_DAYS)
    p99 = PR.protect("S1/P1", period=per, central={12: 36.0}, central_kind=PR.MEAN, level=0.99,
                     scoped={12: _scoped(1.4)})
    assert _good(protection=p99).digest != base.digest


# --------------------------------------------------------------------------------------------- bout en bout
def _synthetic(seed, n_series=6, weeks=120, mu=8.0, rho=0.0):
    """Ventes Poisson de moyenne mu × choc hebdomadaire commun aux 7 jours (corrélation entre jours si rho > 0) ;
    prévision à chaque origine hebdomadaire = moyenne des 28 jours précédents (passé seulement)."""
    rng = np.random.default_rng(seed)
    rows = []
    start = pd.Timestamp("2024-01-01")
    for s in range(n_series):
        n = 7 * weeks
        shock = np.repeat(np.exp(rho * rng.standard_normal(weeks) - rho ** 2 / 2), 7)
        y = rng.poisson(mu * shock).astype(float)
        for o in range(28, n - 14, 7):
            f = y[o - 28:o].mean()
            for h in range(1, 15):
                rows.append({"series_key": f"s{s}", "origin": start + pd.Timedelta(days=o - 1), "h": h,
                             "y_true": y[o - 1 + h], "y_pred": f})
    return pd.DataFrame(rows)


def test_end_to_end_reproducible_and_leak_free():
    """Graine de développement 50512 : deux exécutions identiques ; ajouter des observations après t ne change rien."""
    p = _synthetic(50512)
    t = pd.Timestamp("2026-03-01")
    groups = {f"s{i}": "regulier" for i in range(6)}

    def go(df):
        w = PR.disjoint(PR.windows(df, 12), 12)
        tb = PR.calibrate(w, 0.9, t, groups=groups, calibration_end="2025-06-01")
        return tb, PR.control(tb, w, t, groups=groups)
    a, b = go(p), go(p)
    assert a[0]["digest"] == b[0]["digest"] and a[1]["digest"] == b[1]["digest"]
    future = p.copy()
    future.loc[future["origin"] + pd.to_timedelta(future["h"], unit="D") >= t, "y_true"] *= 50
    c = go(future)
    assert c[0]["digest"] == a[0]["digest"] and c[1]["digest"] == a[1]["digest"]
    scope, tb, ct, why = PR.select_scope("s0", "regulier", a[0], a[1])
    assert scope in (PR.SCOPE_SERIES, PR.SCOPE_GROUP, PR.SCOPE_GLOBAL, None)


# --------------------------------------------------------------------------------------------- durcissement D-M05-28
def _group_case(ctrl_ratios_by_series):
    """Étalonnage : 6 séries, rapports 0,02 … 1,00 répartis (100 fenêtres → rapport 90 % = 0,92). Contrôle : les
    rapports donnés par série."""
    keys = [f"s{i}" for i in range(6)]
    r = [round(0.01 * i, 2) for i in range(1, 101)]
    groups = {k: "g" for k in keys}
    tb = PR.calibrate(ratio_windows(r, series=keys), 0.9, "2026-01-01", groups=groups, calibration_end="2026-01-01")
    rows = []
    for k, rr in ctrl_ratios_by_series.items():
        for i, x in enumerate(rr):
            o = pd.Timestamp("2026-01-01") + pd.Timedelta(days=7 * i)
            rows.append({"series_key": k, "origin": o, "y_cum": 10.0 * x, "p_cum": 10.0,
                         "last_day": o + pd.Timedelta(days=3)})
    w = pd.DataFrame(rows)
    return tb, PR.control(tb, w, "2027-12-01", groups=groups)


def test_homogeneous_group_passes_heterogeneous_group_is_refused():
    """Rapport étalonné 0,91 (100 rapports 0,01 … 1,00, rang ⌈101 × 0,9⌉ = 91). Seuil par série : τ − 10 points
    = 80 %. Attendu binomial par série (n = 10, τ = 0,9) : P(X ≤ 7) = 0,0702 ; pour 6 séries 0,421, écart-type
    √(6 × 0,0702 × 0,9298) = 0,626, limite 0,421 + 2 × 0,626 = 1,673.
    - Homogène : chaque série 9/10 (0,5 × 9, 1,5 × 1) → 90 %, aucune série sous 80 % → qualifié.
    - Juste en moyenne : 3 séries 10/10, 3 séries 8/10 → 90 %, aucune série SOUS 80 % → qualifié.
    - Hétérogène : 3 séries 10/10, 3 séries 7/10 → 85 % (dans la tolérance ±5), mais 3 séries sous 80 % > 1,673
      → `etalonnage_heterogene`, aucune quantité."""
    tb, ct = _group_case({f"s{i}": [0.5] * 9 + [1.5] for i in range(6)})
    assert tb["groups"]["g"]["ratio_quantile"] == pytest.approx(0.91)
    g = ct["groups"]["g"]
    assert g["coverage"] == pytest.approx(0.9) and g["verdict"] == PR.QUALIFIED and not g["heterogeneous"]
    m = _group_case({**{f"s{i}": [0.5] * 10 for i in range(3)},
                     **{f"s{i}": [0.5] * 8 + [1.5] * 2 for i in range(3, 6)}})[1]["groups"]["g"]
    assert m["coverage"] == pytest.approx(0.9) and m["series_below_gap"] == 0 and m["verdict"] == PR.QUALIFIED
    het = {**{f"s{i}": [0.5] * 10 for i in range(3)}, **{f"s{i}": [0.5] * 7 + [1.5] * 3 for i in range(3, 6)}}
    tb2, ct2 = _group_case(het)
    h = ct2["groups"]["g"]
    assert PR._binom_cdf(7, 10, 0.9) == pytest.approx(0.0702, abs=1e-4)
    assert h["coverage"] == pytest.approx(0.85) and h["series_below_gap"] == 3
    assert h["series_below_gap_expected"] == pytest.approx(0.4211, abs=1e-4)
    assert h["series_below_gap_limit"] == pytest.approx(1.6727, abs=1e-4)
    assert h["verdict"] == PR.HETEROGENEOUS and h["heterogeneous"]
    expected = (None, None, None, ["etalonnage_heterogene", "quantile_non_qualifie"])
    assert PR.select_scope("s0", "g", tb2, ct2) == expected


def test_one_undercovered_series_within_binomial_noise_is_tolerated():
    """5 séries 10/10 et 1 série 4/10 : moyenne 90 %, 1 série sous 80 % ≤ limite 1,673 → qualifié (une série isolée
    reste dans le bruit attendu ; elle est publiée, `series_below_gap` = 1)."""
    g = _group_case({**{f"s{i}": [0.5] * 10 for i in range(5)}, "s5": [0.5] * 4 + [1.5] * 6})[1]["groups"]["g"]
    assert g["coverage"] == pytest.approx(0.9) and g["series_below_gap"] == 1 and g["verdict"] == PR.QUALIFIED


def test_unmeasurable_own_table_adds_no_reason():
    """Table propre de la série non mesurable au contrôle (trop peu de fenêtres), profil qualifié : portée profil,
    aucun motif (une absence de mesure n'est pas un constat)."""
    tables = {"series": {"s0": {"ratio_quantile": 1.2}}, "groups": {"g": {"ratio_quantile": 1.3}},
              "global": {"ratio_quantile": 1.4}}
    ctrl = {"series": {"s0": {"verdict": PR.NOT_MEASURABLE}}, "groups": {"g": {"verdict": PR.QUALIFIED}},
            "global": {"verdict": PR.QUALIFIED}}
    scope, tb, _, why = PR.select_scope("s0", "g", tables, ctrl)
    assert scope == PR.SCOPE_GROUP and tb["ratio_quantile"] == 1.3 and why == []
    ctrl["series"]["s0"]["verdict"] = PR.INSUFFICIENT
    assert PR.select_scope("s0", "g", tables, ctrl)[3] == ["couverture_insuffisante"]
