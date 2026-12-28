"""M05-L10-B — Promotions annoncées et décisions de stock (situations P0 à P9).

Règle (D-M05-90) : la prévision M05 est émise sans plan (scénario M04 `sans_plan`, celui de l'étalonnage) ; une
promotion annoncée, connue à la date de décision, qui touche la période de protection, n'est jamais « prise en
compte » : elle est publiée et une décision A est déclassée en B (`promotion_non_prise_en_compte`). Aucun coefficient,
aucune promotion déduite d'un pic, aucune information postérieure à la décision. Valeurs attendues écrites ici.
"""
from __future__ import annotations

import pandas as pd
import pytest

from tests.module05.test_m05_l09_api import computed, env, stocked  # noqa: F401  (fixtures partagées)

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

T = pd.Timestamp("2025-03-10")            # date de décision (lundi)
BEFORE, AFTER = "2025-03-01T09:00:00", "2025-03-12T09:00:00"


def _entry(level="A", durations=(10,), proposal=24.0):
    return {"store_id": "M1", "product_id": "LAIT", "level": level, "level_text": "x",
            "situation": "proposition_calculee", "situation_text": "x", "executable": level == "A",
            "executable_quantity": proposal if level == "A" else None,
            "quantities": {"proposal": proposal}, "protection": {"durations": list(durations)},
            "projection": {"status": "observed"},
            "reasons": [] if level == "A" else [{"code": "quantile_non_qualifie", "level": "C", "text": "x"}],
            "primary_reason": None}


def _promos(*rows):
    from src.inventory import recommend as R
    df = pd.DataFrame([{"promotion_id": r[0], "store_id": r[1], "product_id": r[2], "start_date": pd.Timestamp(r[3]),
                        "end_date": pd.Timestamp(r[4]), "status": r[5], "description": None,
                        "known_at": pd.Timestamp(r[6]), "effective_date": pd.Timestamp(r[6]).normalize(),
                        "organization_id": "o", "_seq": i} for i, r in enumerate(rows)])
    return R._known(df, "promotion", T)


def _apply(promos=None, cal=None, model="weekday_mean", **kw):
    from src.inventory import recommend as R
    return R._with_promotions(_entry(**kw), promos, cal, T, model)


def _codes(e):
    return [r["code"] for r in e["reasons"]]


def test_p0_no_promotion_declared_keeps_the_decision():
    e = _apply(None)
    assert e["level"] == "A" and e["promotions"]["declared"] == [] and e["promotions"]["taken_into_account"] is None
    assert e["promotions"]["forecast_scenario"] == "sans_plan" and e["promotions"]["plan_used"] is False


def test_p1_known_promotion_in_protection_period_downgrades_a_to_b():
    e = _apply(_promos(("P1", "M1", "LAIT", "2025-03-14", "2025-03-16", "prevue", BEFORE)))
    assert e["level"] == "B" and e["downgraded_from"] == "A" and not e["executable"]
    assert _codes(e)[0] == "promotion_non_prise_en_compte" and e["primary_reason"]["level"] == "B"
    p = e["promotions"]["declared"][0]
    assert (p["start_date"], p["end_date"], p["active"], p["scope"]) == ("2025-03-14", "2025-03-16", True, "ce magasin")
    assert p["known_at"].startswith("2025-03-01") and e["promotions"]["taken_into_account"] is False
    assert e["promotions"]["simulated_effect"] is None                 # aucun coefficient inventé
    assert e["situation"] == "quantite_conditionnelle"


def test_p2_promotion_known_after_the_decision_is_invisible():
    e = _apply(_promos(("P2", "M1", "LAIT", "2025-03-14", "2025-03-16", "prevue", AFTER)))
    assert e["level"] == "A" and e["promotions"]["declared"] == []


def test_p2b_promotion_announced_on_the_decision_day_is_published_not_read():
    """Recette L10-F : une annonce du jour de décision (après t = début du jour) n'est pas lue par le calcul (niveau
    inchangé, rien d'estimé) mais elle est publiée avec sa date de connaissance : elle ne disparaît pas en silence."""
    from src.inventory import recommend as R
    raw = pd.DataFrame([{"promotion_id": "P2B", "store_id": "", "product_id": "LAIT",
                         "start_date": pd.Timestamp("2025-03-10"), "end_date": pd.Timestamp("2025-03-12"),
                         "status": "prevue", "description": None, "known_at": pd.Timestamp("2025-03-10T07:00:00"),
                         "effective_date": pd.Timestamp("2025-03-10"), "organization_id": "o", "_seq": 0}])
    known, late = R._known(raw, "promotion", T), R._announced_after(raw, T)
    e = R._with_promotions(_entry(), known, None, T, "weekday_mean", late=late)
    assert e["level"] == "A" and e["promotions"]["declared"] == []
    lst = e["promotions"]["announced_after_decision"]
    assert [x["promotion_id"] for x in lst] == ["P2B"] and lst[0]["known_at"].startswith("2025-03-10T07")
    assert "ne la lit pas" in e["promotions"]["after_decision_note"]
    assert _apply(None)["promotions"]["announced_after_decision"] == []
    assert _apply(None)["promotions"]["after_decision_note"] is None


def test_p3_latest_known_version_wins_both_ways():
    moved_in = _promos(("P3", "M1", "LAIT", "2025-05-01", "2025-05-03", "prevue", "2025-02-01T09:00:00"),
                       ("P3", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE))
    assert _apply(moved_in)["level"] == "B"
    moved_out = _promos(("P3", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", "2025-02-01T09:00:00"),
                        ("P3", "M1", "LAIT", "2025-05-01", "2025-05-03", "prevue", BEFORE))
    e = _apply(moved_out)
    assert e["level"] == "A" and e["promotions"]["declared"] == []
    # modification connue APRÈS la décision : la version connue à t s'applique (passé jamais réécrit)
    late = _promos(("P3", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE),
                   ("P3", "M1", "LAIT", "2025-05-01", "2025-05-03", "prevue", AFTER))
    assert _apply(late)["level"] == "B"


def test_p4_cancelled_promotion_has_no_effect_but_stays_visible():
    e = _apply(_promos(("P4", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", "2025-02-01T09:00:00"),
                       ("P4", "M1", "LAIT", "2025-03-12", "2025-03-13", "annulee", BEFORE)))
    assert e["level"] == "A" and "promotion_non_prise_en_compte" not in _codes(e)
    assert e["promotions"]["declared"][0]["status"] == "annulee" and not e["promotions"]["declared"][0]["active"]


def test_p5_an_unannounced_spike_is_never_deduced_as_a_promotion():
    import inspect

    from src.inventory import recommend as R
    assert _apply(None)["level"] == "A"
    src = inspect.getsource(R._with_promotions)
    assert "on_promo" not in src and "sales" not in src                # aucune lecture des ventes


def test_p6_model_reading_or_not_the_plan_never_restores_a():
    ets = _apply(_promos(("P6", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE)), model="ets")
    gbm = _apply(_promos(("P6", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE)), model="lightgbm")
    assert ets["promotions"]["model_reads_promotions"] is False and gbm["promotions"]["model_reads_promotions"] is True
    assert ets["level"] == gbm["level"] == "B"                          # compatible ≠ A (plan non transmis)
    # la table statique concorde avec la déclaration de chaque modèle M04 (D-M04-59)
    import src.models.baselines  # noqa: F401
    import src.models.global_gbm  # noqa: F401
    from src.inventory.recommend import READS_PLANNED
    from src.models.base import Forecaster

    def subclasses(c):
        for s in c.__subclasses__():
            yield s
            yield from subclasses(s)
    checked = {k.name: k.uses_planned_variables for k in subclasses(Forecaster)
               if k.name in READS_PLANNED and isinstance(k.uses_planned_variables, bool)}
    assert {"naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm"} <= set(checked)
    assert all(READS_PLANNED[n] is v for n, v in checked.items()), checked


def test_p7_other_product_or_store_has_no_effect_but_all_stores_applies():
    other = _promos(("P7", "M2", "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE),
                    ("P7b", "M1", "BEURRE", "2025-03-12", "2025-03-13", "prevue", BEFORE))
    assert _apply(other)["level"] == "A"
    every = _promos(("P7c", None, "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE))
    e = _apply(every)
    assert e["level"] == "B" and e["promotions"]["declared"][0]["scope"] == "tous les magasins"


def test_p8_overlap_with_a_closure_is_flagged():
    cal = pd.DataFrame([{"kind": "ouverture", "store_id": "M1", "day_status": "ferme",
                         "effective_date": pd.Timestamp("2025-03-13")}])
    e = _apply(_promos(("P8", "M1", "LAIT", "2025-03-12", "2025-03-14", "prevue", BEFORE)), cal=cal)
    assert e["level"] == "B" and e["promotions"]["declared"][0]["overlaps_closure"] is True


def test_p9_several_promotions_are_all_listed_with_a_single_reason():
    e = _apply(_promos(("A", "M1", "LAIT", "2025-03-11", "2025-03-12", "prevue", BEFORE),
                       ("B", "M1", "LAIT", "2025-03-15", "2025-03-17", "prevue", BEFORE),
                       ("C", "M1", "LAIT", "2025-04-20", "2025-04-22", "prevue", BEFORE)))   # hors période
    assert [p["promotion_id"] for p in e["promotions"]["declared"]] == ["A", "B"]
    assert _codes(e).count("promotion_non_prise_en_compte") == 1


def test_b_or_c_keeps_its_level_and_gets_the_reason():
    e = _apply(_promos(("X", "M1", "LAIT", "2025-03-12", "2025-03-13", "prevue", BEFORE)), level="C")
    assert e["level"] == "C" and _codes(e)[-1] == "promotion_non_prise_en_compte"


# ------------------------------------------------------------------------------------------------ API
def test_promotion_import_and_plan_change_invalidates_the_set(computed, monkeypatch):  # noqa: F811
    from src.inventory import recommend as R
    from tests.module05.test_m05_l09_api import LAST, _import
    monkeypatch.setattr(R, "_today", lambda: (LAST + pd.Timedelta(days=1)).date())
    c, sid = computed["client"], computed["sid"]
    assert c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}).status_code == 200
    d = (LAST + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    bad = _import(c, sid, "promotion", [{"effective_date": "2024-07-01", "promotion_id": "X", "product_id": "007",
                                         "start_date": d, "end_date": "2024-01-01", "status": "prevue"}])
    assert bad.json().get("accepted", 0) == 0                          # fin avant début : rejetée
    ok = _import(c, sid, "promotion", [{"effective_date": "2024-07-01", "promotion_id": "ETE", "store_id": "M1",
                                        "product_id": "007", "start_date": d, "end_date": d, "status": "prevue"}],
                 known_at=LAST.strftime("%Y-%m-%dT10:00:00"))
    assert ok.status_code == 200 and ok.json()["accepted"] == 1, ok.text
    st = c.get(f"/api/spaces/{sid}/inventory/summary").json()["recommendations"]["stale"]
    assert st["stale"] and "plan promotionnel modifié" in st["changes"]
    assert "nouvelles données de stock" not in st["changes"]
    head = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}).json()
    doc = R.load(__import__("src.workspace.store", fromlist=["get_workspace"]).get_workspace(sid).path, head["set_id"])
    rec = next(r for r in doc["recommendations"] if (r["store_id"], r["product_id"]) == ("M1", "007"))
    assert rec["promotions"]["declared"][0]["promotion_id"] == "ETE"
    assert "promotion_non_prise_en_compte" in [x["code"] for x in rec["reasons"]]
    other = next(r for r in doc["recommendations"] if (r["store_id"], r["product_id"]) == ("M2", "007"))
    assert other["promotions"]["declared"] == []                       # P7 : autre magasin
