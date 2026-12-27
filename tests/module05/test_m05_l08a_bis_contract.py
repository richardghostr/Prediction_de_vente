"""M05-L08-A-BIS (STK-20) : contrat M04 → M05 (`src.inventory.forecast_contract`). Un cas par règle ; aucune
compatibilité supposée en silence."""
import dataclasses

import pandas as pd
import pytest

from src.inventory import eligibility as E
from src.inventory import forecast_contract as FC

T = pd.Timestamp("2027-02-01")
STATUS = {7: "évalué", 14: "évalué", 28: "évalué", 90: "non évalué"}


def _bundle(**kw):
    fc = pd.DataFrame({"series_key": "S1|P1", "date": pd.date_range(T, periods=42), "h": range(1, 43),
                       "y_pred": 3.0})
    base = dict(organization_id="org-a", workspace="ws-a", run_id="r1", dataset_version_id="dsv-1",
                issued_at=T - pd.Timedelta(hours=1), origin=T - pd.Timedelta(days=1), evaluated_horizon=42,
                horizon_status=STATUS, units={"S1|P1": "u"}, currency="EUR", calendar_digest="cal-1",
                target="ventes_observees", provenance=FC.EMITTED, methods={"S1|P1": FC.MODEL_METHOD},
                intervals=False, forecasts=fc)
    base.update(kw)
    return FC.ForecastBundle(**base)


def _ctx(**kw):
    base = dict(organization_id="org-a", workspace="ws-a", series_key="S1|P1", t=T, protection_days=14,
                series_unit="u", dataset_version_id="dsv-1", calendar_digest="cal-1", active_run_id="r1")
    base.update(kw)
    return FC.DecisionContext(**base)


def test_nominal_consommable_sans_incertitude_fabriquee():
    r = FC.check(_bundle(), _ctx())
    assert r["level"] == E.A and r["reasons"] == []
    assert "intervalles_m04_absents" in r["informations"] and "cible_ventes_observees" in r["informations"]
    f = FC.frame_for(_bundle(), _ctx(), 14)
    assert f is not None and len(f) == 14 and f.index[0] == T


@pytest.mark.parametrize("bundle_kw,ctx_kw,code,level", [
    ({"dataset_version_id": "dsv-0"}, {}, "version_donnees_differente", E.B),
    ({"origin": T - pd.Timedelta(days=4), "issued_at": T - pd.Timedelta(days=3)}, {}, "prevision_perimee", E.B),
    ({"run_id": "r0"}, {}, "modele_non_aligne", E.C),
    ({}, {"protection_days": 60}, "horizon_non_evalue", E.B),
    ({}, {"protection_days": 35}, "horizon_non_qualifie", E.B),      # couvert seulement par la tranche 90 non évaluée
    ({"units": {"S1|P1": None}}, {}, "unite_prevision_inconnue", E.C),
    ({}, {"series_unit": None}, "unite_prevision_inconnue", E.C),
    ({"units": {"S1|P1": "kg"}}, {}, "unite_prevision_incompatible", E.C),
    ({"calendar_digest": "cal-0"}, {}, "calendrier_modifie_depuis_entrainement", E.B),
    ({"issued_at": T + pd.Timedelta(hours=8)}, {}, "prevision_emise_apres_decision", E.C),
    ({"provenance": FC.SIMULATED}, {}, "prevision_historique_simulee", E.C),
    ({"organization_id": "org-b"}, {}, "prevision_autre_organisation", E.C),
    ({"methods": {"S1|P1": FC.ABSTAIN}}, {}, "prevision_indisponible", E.C),
    ({"methods": {"S1|P1": "historique_serie"}}, {}, "prevision_repli_m04", E.B),
    ({"currency": None}, {"monetary": True}, "devise_inconnue", E.B),
])
def test_chaque_regle_du_contrat(bundle_kw, ctx_kw, code, level):
    r = FC.check(_bundle(**bundle_kw), _ctx(**ctx_kw))
    assert code in r["reasons"] and r["level"] == level
    if level == E.C:
        assert FC.frame_for(_bundle(**bundle_kw), _ctx(**ctx_kw), 14) is None


def test_horizon_commercial_90_jours_n_est_pas_une_preuve():
    """Une prévision commerciale à 90 jours dont la tranche 90 n'est pas évaluée ne qualifie pas 35 jours."""
    r = FC.check(_bundle(evaluated_horizon=90), _ctx(protection_days=35))
    assert r["horizon"]["statut"] == "non évalué" and "horizon_non_qualifie" in r["reasons"]


def test_z1_et_intervalles_sont_des_informations():
    r = FC.check(_bundle(methods={"S1|P1": FC.Z1_METHOD}, intervals=True), _ctx())
    assert r["level"] == E.A and {"z1_m04", "intervalles_m04_non_consommes"} <= set(r["informations"])


def test_tous_les_motifs_sont_au_catalogue():
    for kw in ({"run_id": "x", "provenance": "x", "units": {}, "dataset_version_id": None},):
        r = FC.check(_bundle(**kw), _ctx())
        assert all(c in E.CATALOG for c in r["reasons"])
    assert all(i in E.INFO for i in ("intervalles_m04_absents", "intervalles_m04_non_consommes",
                                     "cible_ventes_observees", "z1_m04"))
    assert dataclasses.is_dataclass(FC.ForecastBundle)
