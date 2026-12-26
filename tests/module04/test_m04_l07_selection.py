"""M04-L07 : moteur de sélection explicable (ML-03), couverture, routage par profil / série, simulation imbriquée.

Données synthétiques en mémoire, graine fixe."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
import pytest

from src.forecasting import selection as sel

POL = sel.Policy(complexity_order=("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "ensemble"))
ORIG = pd.date_range("2026-01-05", periods=6, freq="7D")


def _st(**kw):
    return {k: {"weekly_WAPE": v, "MAE": 1.0, "coverage": 1.0} for k, v in kw.items()}


# --------------------------------------------------------------------------- validité et départage (ML-03)
def test_perfect_candidate_wins_and_only_exact_ties_are_equivalent():
    d = sel.decide(_st(naive=0.3, ets=0.0, lightgbm=0.0001), POL)
    assert d["selected"] == "ets" and d["best_score_model"] == "ets" and d["equivalent"] == ["ets"]


def test_perfect_reference_is_kept_without_division():
    p = sel.Policy(reference="seasonal_naive", reference_margin=0.25)
    d = sel.decide(_st(naive=0.0, seasonal_naive=0.0), p)
    assert d["selected"] == "seasonal_naive" and "n'est pas défini" in d["reason"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, None, "0.1", True])
def test_invalid_scores_never_ranked(bad):
    d = sel.decide(_st(naive=bad, seasonal_naive=0.5, lightgbm=0.4), POL)
    assert d["best_score_model"] == "lightgbm"
    assert "naive" in d["excluded"] and "naive" not in [r["model"] for r in d["ranking"]]
    assert "nan" not in json.dumps(d).lower().replace("nan)", "")      # aucune valeur NaN publiée


def test_all_primary_undefined_uses_absolute_metric():
    st = {"naive": {"weekly_WAPE": None, "MAE": 0.2, "coverage": 1.0},
          "ets": {"weekly_WAPE": float("nan"), "MAE": 0.1, "coverage": 1.0}}
    d = sel.decide(st, POL)
    assert d["status"] == "evalue" and d["metric"] == "MAE" and d["metric_fallback_used"]
    assert d["selected"] == "ets" and "repli" in d["reason"]


def test_all_scores_undefined_is_explicit_not_arbitrary():
    st = {n: {"weekly_WAPE": float("nan"), "MAE": None, "coverage": 1.0} for n in ("lightgbm", "ets", "naive")}
    d = sel.decide(st, POL)
    assert d["status"] == "non_evalue" and d["best_score_model"] is None
    assert d["selected"] == "naive" and "(nan)" not in d["reason"] and "non évaluée" in d["reason"]
    assert d["ranking"] == []


def test_ties_follow_complexity_then_name_whatever_the_input_order():
    scores = {"lightgbm": 0.2, "ets": 0.2, "zeta": 0.2, "alpha": 0.2}
    outs = {sel.decide({k: {"weekly_WAPE": scores[k], "coverage": 1.0} for k in perm}, POL)["selected"]
            for perm in itertools.permutations(scores)}
    assert outs == {"ets"}
    d = sel.decide({k: {"weekly_WAPE": 0.2, "coverage": 1.0} for k in ("zeta", "alpha")}, POL)
    assert d["selected"] == "alpha"


def test_tolerance_prefers_simpler_and_reference_margin_is_optional():
    assert sel.decide(_st(ets=0.1005, lightgbm=0.1), POL)["selected"] == "ets"
    assert sel.decide(_st(ets=0.11, lightgbm=0.1), POL)["selected"] == "lightgbm"
    p = sel.Policy(reference="lightgbm", reference_margin=0.25)
    d = sel.decide(_st(ets=0.08, lightgbm=0.1), p)
    assert d["selected"] == "lightgbm" and "insuffisant" in d["reason"]
    assert sel.decide(_st(ets=0.08, lightgbm=0.1), POL)["selected"] == "ets"        # aucune préférence par défaut


def test_reference_that_is_not_ranked_disables_the_reference_rule():
    p = sel.Policy(reference="lightgbm", reference_margin=0.25)
    d = sel.decide({"ets": {"weekly_WAPE": 0.1, "coverage": 1.0},
                    "lightgbm": {"weekly_WAPE": float("nan"), "MAE": float("nan"), "coverage": 1.0}}, p)
    assert d["selected"] == "ets" and "règle de référence inactive" in d["reason"]


# --------------------------------------------------------------------------- couverture et abstentions
def _frame(model_err, truth, abstain=(), method="modele"):
    rows = []
    for (o, k, h), y in truth.items():
        f = np.nan if (o, k, h) in abstain else y * (1 + model_err)
        rows.append({"origin": o, "series_key": k, "h": h, "y_true": y, "y_pred": f,
                     "fallback_method": "abstention" if (o, k, h) in abstain else method})
    return pd.DataFrame(rows)


def _truth(series=("A", "B", "C", "D"), origins=ORIG[:2], h=7, level=None):
    rng = np.random.default_rng(0)
    return {(o, k, i): float(level if level is not None else rng.poisson(10) + 1)
            for o in origins for k in series for i in range(1, h + 1)}


def test_candidate_cannot_win_by_abstaining_on_hard_cases():
    t = _truth()
    hard = {key for key in t if key[1] in ("C", "D")}           # moitié des lignes
    preds = {"ets": _frame(0.10, t), "lightgbm": _frame(0.0, t, abstain=hard)}
    d = sel.select(preds, POL)
    assert d["selected"] == "ets" and "lightgbm" in d["excluded"] and "couverture" in d["excluded"]["lightgbm"]
    assert d["coverage_detail"]["lightgbm"]["abstentions"] == len(hard)
    assert d["common_rows"] == len(t)              # la population n'est pas réduite par le non-admissible


def test_partial_abstention_within_a_series_is_counted():
    t = _truth(series=("A",), origins=ORIG[:1])
    part = {(ORIG[0], "A", h) for h in (5, 6, 7)}
    c = sel.coverage(_frame(0.0, t, abstain=part))
    assert c["partial_series_origins"] == 1 and c["abstentions"] == 3 and c["predicted"] == 4


def test_fallback_rows_are_counted():
    t = _truth(series=("A",), origins=ORIG[:1])
    c = sel.coverage(_frame(0.0, t, method="historique_serie"))
    assert c["fallback_rows"] == 7 and c["methods"] == {"historique_serie": 7}


def test_all_zero_truth_selects_on_absolute_error():
    t = _truth(level=0.0)
    preds = {"naive": _frame(0.0, t), "ets": _frame(0.0, t)}
    preds["naive"]["y_pred"] = 0.5
    preds["ets"]["y_pred"] = 0.0
    d = sel.select(preds, POL)
    assert d["metric"] == "MAE" and d["selected"] == "ets" and d["metrics"]["ets"]["weekly_WAPE"] is None


# --------------------------------------------------------------------------- routage
def _two_profile_world(origins=ORIG):
    """Séries « reg » : lightgbm exact, ets 20 % ; séries « int » : ets exact, lightgbm 50 %."""
    t = _truth(series=("R1", "R2", "R3", "R4", "I1", "I2", "I3", "I4"), origins=origins)
    p = {}
    for m, err in (("ets", {"R": 0.2, "I": 0.0}), ("lightgbm", {"R": 0.0, "I": 0.5})):
        rows = [{"origin": o, "series_key": k, "h": h, "y_true": y, "y_pred": y * (1 + err[k[0]]),
                 "fallback_method": "modele"} for (o, k, h), y in t.items()]
        p[m] = pd.DataFrame(rows)
    cl = pd.DataFrame([(o, k, "regulier" if k[0] == "R" else "intermittent")
                       for o in origins for k in ("R1", "R2", "R3", "R4", "I1", "I2", "I3", "I4")],
                      columns=["origin", "series_key", "classe"])
    return p, cl


def test_profile_routing_learns_one_model_per_class():
    p, cl = _two_profile_world()
    doc = sel.learn_routing(p, cl, POL, sel.PROFILE)
    assert doc["profiles"]["regulier"]["model"] == "lightgbm"
    assert doc["profiles"]["intermittent"]["model"] == "ets"
    assert sel.route(doc, "X9", "intermittent")[0] == "ets"                # nouvelle série : son profil
    assert sel.route(doc, "X9", "aucune_vente_observee")[1] == sel.GLOBAL   # classe inconnue : global, motivé


def test_small_profile_falls_back_to_global_with_reason():
    p, cl = _two_profile_world()
    cl.loc[cl["series_key"] == "I1", "classe"] = "indetermine"             # historique court : 1 série
    doc = sel.learn_routing(p, cl, POL, sel.PROFILE)
    g = doc["profiles"]["indetermine"]
    assert g["level"] == sel.GLOBAL and "effectif insuffisant" in g["reason"]


def test_routing_follows_the_profile_at_each_origin():
    p, cl = _two_profile_world()
    doc = sel.learn_routing(p, cl, POL, sel.PROFILE)
    later = cl[cl["origin"] == ORIG[-1]].copy()
    later.loc[later["series_key"] == "R1", "classe"] = "intermittent"     # changement de profil
    r = sel.apply_routing(doc, {m: x[x["origin"] == ORIG[-1]] for m, x in p.items()}, later)
    assert set(r.loc[r["series_key"] == "R1", "route_model"]) == {"ets"}
    assert set(r.loc[r["series_key"] == "R2", "route_model"]) == {"lightgbm"}


def test_series_routing_needs_enough_origins():
    p, cl = _two_profile_world(ORIG[:2])
    doc = sel.learn_routing(p, cl, sel.Policy(min_series_origins=3), sel.SERIES)
    assert doc["series"] == {}
    p, cl = _two_profile_world(ORIG[:3])
    doc = sel.learn_routing(p, cl, sel.Policy(min_series_origins=3), sel.SERIES)
    assert doc["series"]["I1"]["model"] == "ets" and doc["series"]["R1"]["model"] == "lightgbm"


def test_routing_serialization_is_reproducible_and_sealed():
    p, cl = _two_profile_world()
    a = sel.learn_routing(p, cl, POL, sel.SERIES)
    b = sel.learn_routing({k: v.sample(frac=1, random_state=3) for k, v in p.items()}, cl.iloc[::-1], POL, sel.SERIES)
    assert a["fingerprint"] == b["fingerprint"] and sel.verify(a)
    back = json.loads(json.dumps(a, sort_keys=True))
    assert sel.verify(back)
    back["profiles"]["regulier"]["model"] = "naive"
    assert not sel.verify(back)


def test_nested_simulation_learns_only_from_closed_past_origins():
    p, cl = _two_profile_world()
    sim = sel.nested(p, cl, POL, sel.PROFILE, horizon=7, min_learning_origins=2)
    evaluated = sorted({d["origin"] for d in sim.decisions})
    assert evaluated == [str(o.date()) for o in ORIG[2:]]                       # 2 origines d'apprentissage minimum
    assert [d["learning_origins"] for d in sim.decisions] == [2, 3, 4, 5]
    # la vérité de l'origine évaluée ne change aucune décision prise pour elle (aucune fuite)
    q = {m: x.copy() for m, x in p.items()}
    for x in q.values():
        x.loc[x["origin"] == ORIG[2], "y_true"] *= 50
    sim2 = sel.nested(q, cl, POL, sel.PROFILE, horizon=7, min_learning_origins=2)
    assert sim2.decisions[0]["fingerprint"] == sim.decisions[0]["fingerprint"]


def test_nested_horizon_purge():
    p, cl = _two_profile_world()
    sim = sel.nested(p, cl, POL, sel.GLOBAL, horizon=14, min_learning_origins=1)
    # avec h = 14 et un pas de 7 jours, l'origine précédente n'est pas encore close
    assert sim.decisions[0]["origin"] == str(ORIG[2].date()) and sim.decisions[0]["learning_origins"] == 1


# --------------------------------------------------------------------------- repli entre magasins, isolation
def test_cross_store_fallback_reads_only_the_given_space():
    """Le repli « même produit » ne lit que l'historique passé en argument (un espace = une organisation) :
    aucun état global, un autre espace qui porte les mêmes codes ne change rien. Les unités sont homogènes par
    produit dans un espace (contrat M03, erreur bloquante `unit_mixed`, test_m03_contract)."""
    from src.forecasting import fallback as fb
    d = pd.date_range("2026-01-01", periods=30)
    a = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": 4.0})
    b = pd.DataFrame({"date": d, "store_id": "S1", "product_id": "P1", "quantity": 400.0})   # autre organisation
    fut = pd.DataFrame({"date": pd.date_range("2026-01-31", periods=3), "store_id": "S2", "product_id": "P1"})
    rows = np.ones(3, bool)
    p1, _ = fb.resolve(a, fut, rows, ["store_id", "product_id"], "date", "quantity", "x")
    fb.resolve(b, fut, rows, ["store_id", "product_id"], "date", "quantity", "x")
    p2, t2 = fb.resolve(a, fut, rows, ["store_id", "product_id"], "date", "quantity", "x")
    assert p1.tolist() == p2.tolist() == [4.0, 4.0, 4.0]
    assert set(t2["fallback_method"]) == {fb.SAME_PRODUCT}


# --------------------------------------------------------------------------- raccordement à l'entraînement
def test_train_select_model_keeps_legacy_keys():
    from types import SimpleNamespace
    from src.models.train import select_model
    cfg = SimpleNamespace(selection_metric="weekly_WAPE", selection_tolerance=0.01, selection_relative=True,
                          complexity_order=["naive", "ets", "lightgbm"], selection_reference=None,
                          selection_reference_margin=0.0)
    res = {"naive": {"overall": {"weekly_WAPE": 0.3}, "coverage": {"rows_with_truth": 10, "abstentions": 0}},
           "ets": {"overall": {"weekly_WAPE": 0.1}, "coverage": {"rows_with_truth": 10, "abstentions": 0}},
           "lightgbm": {"overall": {"weekly_WAPE": 0.05}, "coverage": {"rows_with_truth": 10, "abstentions": 6}}}
    s = select_model(res, cfg)
    assert {"metric", "tolerance", "relative", "scores", "reference", "reference_margin", "best_score_model",
            "selected", "reason"} <= set(s)
    assert s["selected"] == "ets" and "lightgbm" in s["excluded"]         # couverture 40 % : non admissible


# --------------------------------------------------------------------------- règle par défaut re-décidée (ML-01, ML-12)
def test_default_rule_has_no_preferred_model_and_is_requalified_on_development():
    from pathlib import Path
    import yaml
    from src.evaluation.protocol import SETTINGS_PROVENANCE
    shipped = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml")
                             .read_text(encoding="utf-8"))["selection"]
    assert shipped["reference"] is None and shipped["reference_margin"] == 0.0
    assert shipped["relative_tolerance"] == 0.01 and shipped["metric"] == "weekly_WAPE"
    m = SETTINGS_PROVENANCE["selection.reference_margin"]
    assert "validation de développement" in m["provenance"] and "test" not in m["provenance"] and m["history"]


def test_old_reference_rule_follows_new_default_but_user_rule_is_kept():
    import copy
    from src.workspace import config_migrations as cm
    old = copy.deepcopy(cm.current_defaults())
    old["selection"].update(reference="lightgbm", reference_margin=0.25)
    assert cm.capture_overrides(old) == {}                       # ancienne valeur par défaut : rien de choisi
    mine = copy.deepcopy(cm.current_defaults())
    mine["selection"].update(reference="ets", reference_margin=0.4)
    assert cm.capture_overrides(mine) == {"selection": {"reference": "ets", "reference_margin": 0.4}}


def test_models_declare_whether_they_read_planned_variables():
    """Simulation d'un plan : seuls les modèles qui lisent les variables planifiées peuvent en montrer l'effet."""
    from src.features.build import FeatureSpec
    from src.models.ensemble import EnsembleForecaster
    from src.models.registry import MODEL_CLASSES
    spec = FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], 7, [7], [7, 28],
                       False, "FR", ["price"])
    uses = {n: MODEL_CLASSES[n](spec, {}).uses_planned_variables for n in ("naive", "seasonal_naive",
                                                                           "weekday_mean", "ets", "lightgbm")}
    assert uses == {"naive": False, "seasonal_naive": False, "weekday_mean": False, "ets": False, "lightgbm": True}
    stat = EnsembleForecaster(spec, {}, members={"ets": MODEL_CLASSES["ets"](spec, {})})
    mixed = EnsembleForecaster(spec, {}, members={"ets": MODEL_CLASSES["ets"](spec, {}),
                                                  "lightgbm": MODEL_CLASSES["lightgbm"](spec, {})})
    assert stat.uses_planned_variables is False and mixed.uses_planned_variables is True
