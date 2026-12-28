"""M05-L06 : groupes homogènes (M1), scénario sur stock minimal déclaré (Z1), péremption préparatoire.

Valeurs attendues calculées à la main dans les docstrings. Données synthétiques, graine de développement 50562.
"""
import json

import numpy as np
import pandas as pd
import pytest

from src.inventory import eligibility as E
from src.inventory import grouping as GR
from src.inventory import perishability as PE
from src.inventory import scenarios as SC

T0 = pd.Timestamp("2026-12-10")


# ------------------------------------------------------------------------------------------ groupes M1
def test_demand_type_by_hand_and_censored_days_ignored():
    """10 jours observés, ventes 3 et 5 : ADI = 10/2 = 5 > 1,32 ; CV² = var(3, 5)/4² = 1/16 ≤ 0,49 → intermittent.
    Ajouter des jours en rupture ou fermés ne change rien (ils ne sont pas des jours de demande observée)."""
    y = [0, 0, 3, 0, 0, 0, 5, 0, 0, 0]
    st = ["explicit_zero" if v == 0 else "observed" for v in y]
    kind, info = GR.demand_type(y, st)
    assert kind == "intermittent" and info["adi"] == 5.0 and info["cv2"] == pytest.approx(1 / 16)
    kind2, info2 = GR.demand_type(y + [9, np.nan], st + ["stockout", "closed"])
    assert (kind2, info2) == (kind, info)
    assert GR.demand_type([0, 0], ["explicit_zero"] * 2)[0] == "sans_vente"
    assert GR.demand_type([4, 4, 4], ["observed"] * 3)[0] == "lisse"


def _windows(keys, n, start="2024-01-01", step=7, seed=50562):
    rng = np.random.default_rng(seed)
    rows = []
    for k in keys:
        for i in range(n):
            o = pd.Timestamp(start) + pd.Timedelta(days=step * i)
            rows.append({"series_key": k, "origin": o, "last_day": o + pd.Timedelta(days=5),
                         "y_cum": float(rng.poisson(50)), "p_cum": 50.0})
    return pd.DataFrame(rows)


def test_dispersion_class_and_undetermined_below_ten_windows():
    """Rapports Poisson(50)/50 : CV ≈ √50/50 ≈ 0,14 < 0,2. Moins de 10 fenêtres : indéterminée."""
    w = _windows(["a"], 40)
    assert GR.dispersion_class(w)[0] == "<0,2"
    assert GR.dispersion_class(w.iloc[:9])[0] == "indeterminee"


def test_groups_read_calibration_only_and_ignore_order_and_names():
    """Changer les ventes et les fenêtres postérieures à la fin de l'étalonnage ne change aucun groupe ; mélanger les
    lignes non plus ; renommer les séries (aucune étiquette de générateur n'est lue) ne change pas les groupes."""
    end = pd.Timestamp("2025-01-01")
    dates = pd.date_range("2024-01-01", "2025-06-30")
    rng = np.random.default_rng(50562)
    hist = {k: (dates, rng.poisson(10, len(dates)).astype(float), ["observed"] * len(dates)) for k in ("s1", "s2")}
    w = _windows(["s1", "s2"], 70)
    g = GR.homogeneous_groups(hist, w, end)
    after = dates >= end
    hist2 = {k: (d, np.where(after, 0.0, y), s) for k, (d, y, s) in hist.items()}
    w2 = w.copy()
    w2.loc[w2["last_day"] >= end, "y_cum"] = 999.0
    assert GR.homogeneous_groups(hist2, w2.sample(frac=1, random_state=1), end) == g
    renamed = GR.homogeneous_groups({"regulier#00": hist["s1"]},
                                    w[w["series_key"] == "s1"].assign(series_key="regulier#00"), end)
    assert renamed["regulier#00"]["group"] == g["s1"]["group"]
    assert GR.mapping(g) == {k: v["group"] for k, v in g.items()}
    json.dumps(g, allow_nan=False)


# ------------------------------------------------------------------------------------------ scénario Z1
def _decision(codes, level):
    reasons = [E._reason(c) for c in codes]
    return E.Decision("S|P1", level, codes[0] if codes else None, reasons, [], "d" * 64, {})


Z1 = _decision(["z1_revue_humaine"], E.C)
ROW = {"inventory_position": 2.0}


def test_z1_stays_c_and_declared_minimum_gives_a_b_scenario_without_forecast():
    """Z1 : qualification C inchangée. Minimum déclaré 5, position 2 → scénario B, quantité 3, jamais commandable,
    aucune prévision lue ; la note Z1 est publiée."""
    s = SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", minimum=5, unit="u", declared_by="responsable",
                            declared_at="2026-12-09")
    assert (s["qualification_level"], s["scenario_level"], s["usage"]) == (E.C, E.B, SC.SIMULATION)
    assert s["quantity"] == 3.0 and not s["orderable"] and not s["forecast_used"]
    assert SC.Z1_NOTE in s["notes"]
    assert SC.declared_minimum(Z1, {"inventory_position": 9.0}, t=T0, series_unit="u", minimum=5,
                               unit="u")["quantity"] == 0.0


@pytest.mark.parametrize("kw, code", [
    ({}, "aucune_declaration"),
    ({"minimum": 5, "unit": "kg"}, "unite_incompatible"),
    ({"minimum": 5, "unit": "u", "declared_at": "2026-12-11"}, "declaration_posterieure"),
])
def test_without_valid_declaration_no_quantity(kw, code):
    s = SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", **kw)
    assert s["scenario_level"] == E.C and s["usage"] == SC.HUMAN_REVIEW and s["quantity"] is None
    assert s["reasons"] == [code] and not s["orderable"]


def test_unknown_position_zero_minimum_and_invalid_values():
    s = SC.declared_minimum(Z1, {"inventory_position": float("nan")}, t=T0, series_unit="u", minimum=5, unit="u")
    assert s["scenario_level"] == E.C and s["reasons"] == ["position_inconnue"]
    s = SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", minimum=0, unit="u")
    assert s["quantity"] == 0.0 and SC.MESSAGES["arret_declare"] in s["notes"]
    for bad in (-1, float("inf")):
        with pytest.raises(ValueError):
            SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", minimum=bad, unit="u")


def test_scenario_never_improves_qualification_and_is_reproducible():
    a = SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", minimum=5, unit="u")
    assert a == SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", minimum=5, unit="u")
    assert a["digest"] != SC.declared_minimum(Z1, ROW, t=T0, series_unit="u", minimum=6, unit="u")["digest"]
    b = SC.declared_minimum(_decision([], E.A), ROW, t=T0, series_unit="u", minimum=5, unit="u")
    assert b["qualification_level"] == E.A and b["scenario_level"] == E.B and not b["orderable"]
    json.dumps(a, allow_nan=False)


# ------------------------------------------------------------------------------------------ péremption
CONS = {d: 2.0 for d in pd.date_range("2027-01-01", periods=10)}


def test_expiry_by_hand():
    """Consommation 2/j dès le 01/01. Lot existant 3 u expirant le 02/01 ; commande 10 u le 03/01, durée de vie 4 j
    (expire le 06/01). 01/01 : 2 pris (reste 1) ; 02/01 : 1 pris, expire 0. 03/01 → 06/01 : 4 × 2 = 8 du nouveau lot,
    2 expirent. Lot existant de 5 : 2 + 2 consommés, 1 expire."""
    r = PE.expiry_check(t="2027-01-01", consumption=CONS, lots=[{"quantity": 3, "expiry_date": "2027-01-02"}],
                        order_quantity=10, arrival="2027-01-03", shelf_life_days=4)
    assert r["status"] == PE.VERIFIED and r["new_lot_expiry"] == "2027-01-06"
    assert (r["new_lot_consumable_before_expiry"], r["new_lot_at_risk"], r["existing_units_at_risk"]) == (8, 2, 0)
    r = PE.expiry_check(t="2027-01-01", consumption=CONS, lots=[{"quantity": 5, "expiry_date": "2027-01-02"}],
                        order_quantity=10, arrival="2027-01-03", shelf_life_days=4)
    assert r["existing_units_at_risk"] == 1.0


@pytest.mark.parametrize("kw, missing", [
    ({"shelf_life_days": None}, "duree_de_vie"),
    ({"lots": None}, "dates_expiration_lots"),
    ({"lots": [{"quantity": 3, "expiry_date": None}]}, "dates_expiration_lots"),
    ({"shelf_life_days": 30}, "prevision_jusqu_a_expiration"),
])
def test_missing_information_is_never_called_safe(kw, missing):
    args = dict(t="2027-01-01", consumption=CONS, lots=[], order_quantity=10, arrival="2027-01-03",
                shelf_life_days=4)
    args.update(kw)
    r = PE.expiry_check(**args)
    assert r["status"] == PE.NOT_VERIFIABLE and missing in r["missing"] and r["new_lot_at_risk"] is None


# ------------------------------------------------------------------------------------------ R1b : changement de régime
from src.inventory import protection as PR  # noqa: E402
from tests.module05.test_m05_l03_protection import _good, _scoped  # noqa: E402

D400 = pd.date_range(end=T0 - pd.Timedelta(days=1), periods=400)


def _flags(y, t=T0, dates=D400, status=None):
    st = status or ["observed" if v else "explicit_zero" for v in y]
    return PR.history_flags(dates, y, st, t)


def test_regime_change_detects_level_shifts_and_ignores_stable_and_lumpy_series():
    """Graine 50562. Poisson(10) stable : pas d'alerte. Ventes rares et groupées (3 % × 40) : pas d'alerte (la
    dispersion propre de la série est lue, pas un bruit de Poisson). Niveau doublé ou divisé par 2,5 depuis 42 jours :
    alerte."""
    rng = np.random.default_rng(50562)
    assert _flags(rng.poisson(10, 400))["regime_change"] is False
    assert _flags((rng.random(400) < 0.03) * 40.0)["regime_change"] is False
    assert _flags(np.r_[rng.poisson(10, 358), rng.poisson(20, 42)])["regime_change"] is True
    assert _flags(np.r_[rng.poisson(20, 358), rng.poisson(8, 42)])["regime_change"] is True


def test_regime_change_uses_the_past_only_and_needs_enough_history():
    """Les ventes ≥ t ne changent rien ; 100 jours d'historique : non évaluable (None, aucune alerte) ; jours en
    rupture exclus (jamais lus comme des ventes nulles)."""
    rng = np.random.default_rng(50562)
    y = rng.poisson(10, 400).astype(float)
    d = pd.date_range(end=T0 + pd.Timedelta(days=29), periods=430)
    future = np.r_[y, np.full(30, 500.0)]
    assert _flags(future, dates=d)["regime_change"] == _flags(y)["regime_change"] is False
    assert _flags(y[-100:], dates=D400[-100:])["regime_change"] is None
    st = ["observed"] * 372 + ["stockout"] * 28
    assert _flags(np.r_[y[:372], np.zeros(28)], status=st)["regime_change"] is None


def test_regime_change_degrades_a_to_b_never_c_never_a():
    d = _good(history={"age_days": 700, "observed_days": 700, "censored_share": 0.0, "z1": False, "reprise": False,
                       "regime_change": True})
    assert d.level == E.B and d.primary == "changement_de_regime_recent"
    assert _good(history={"age_days": 700, "observed_days": 700, "censored_share": 0.0, "z1": False,
                          "reprise": False, "regime_change": None}).level == E.A


# ------------------------------------------------------------------------------------------ G1 : contrôle du mélange
PER2 = {"durations": {10: 0.5, 12: 0.5}, "reasons": [], "review": PR.PERIODIC, "lead_source": PR.LEAD_MEASURED,
        "decision_date": "2026-12-10"}
RR = [0.5, 1.0, 1.5, 2.0]


def _cases(n_cov, n, *, series=6, origin="2026-01-05", last="2026-01-20"):
    """n commandes du bloc de contrôle, quantile 100, n_cov consommations ≤ 100 (90), les autres 120."""
    return pd.DataFrame({"series_key": [f"s{i % series}" for i in range(n)], "origin": pd.Timestamp(origin),
                         "last_day": pd.Timestamp(last), "y_cum": [90.0] * n_cov + [120.0] * (n - n_cov),
                         "q": 100.0})


def _mix(mc):
    return PR.protect("k", period=PER2, central={10: 100.0, 12: 120.0}, central_kind=PR.MEAN, level=0.90,
                      scoped={10: _scoped(2.0, RR), 12: _scoped(2.0, RR)}, mixture_control=mc)


def test_mixture_control_qualified_removes_the_b_reason_only_when_valid():
    """60 commandes, 54 couvertes : 90 % à τ = 90 % (n_min 50) → qualifié : le motif « mélange non contrôlé » est
    retiré et le contrôle publié. Le quantile du mélange est inchangé."""
    mc = PR.control_mixture(_cases(54, 60), 0.90, T0, calibration_end="2026-01-01")
    assert mc["verdict"] in (PR.QUALIFIED, PR.QUALIFIED_DISCRETE) and mc["n"] == 60 and mc["coverage"] == 0.9
    r = _mix(mc)
    assert "melange_delais_non_controle" not in r["reasons"] and r["mixture_control"]["n"] == 60
    assert r["quantile"] == _mix(None)["quantile"]
    assert "melange_delais_non_controle" in _mix(None)["reasons"]


@pytest.mark.parametrize("cases, level, why", [
    (_cases(45, 60), 0.90, "couverture 75 % : insuffisante"),
    (_cases(40, 40), 0.90, "40 < n_min 50 : non mesurable"),
    (_cases(54, 60), 0.95, "autre niveau que celui de la protection"),
    (_cases(54, 60, last="2026-12-10"), 0.90, "durées réalisées non terminées avant t : rien à contrôler"),
    (_cases(54, 60, origin="2025-12-01"), 0.90, "origines antérieures à la fin de l'étalonnage : ignorées"),
])
def test_mixture_control_never_removes_the_reason_without_evidence(cases, level, why):
    mc = PR.control_mixture(cases, level, T0, calibration_end="2026-01-01")
    assert "melange_delais_non_controle" in _mix(mc)["reasons"], why


def test_mixture_control_must_end_before_the_decision():
    mc = PR.control_mixture(_cases(54, 60), 0.90, T0, calibration_end="2026-01-01")
    late = dict(PER2, decision_date="2026-06-01")
    r = PR.protect("k", period=late, central={10: 100.0, 12: 120.0}, central_kind=PR.MEAN, level=0.90,
                   scoped={10: _scoped(2.0, RR), 12: _scoped(2.0, RR)}, mixture_control=mc)
    assert "melange_delais_non_controle" in r["reasons"]
    nodate = {k: v for k, v in PER2.items() if k != "decision_date"}
    r = PR.protect("k", period=nodate, central={10: 100.0, 12: 120.0}, central_kind=PR.MEAN, level=0.90,
                   scoped={10: _scoped(2.0, RR), 12: _scoped(2.0, RR)}, mixture_control=mc)
    assert "melange_delais_non_controle" in r["reasons"]
