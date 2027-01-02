"""M06-L07 : lectures de présentation de l'univers Prévoir (`src/serve/forecast_view.py`).

Parité : sur le même run, les mêmes données et le même horizon, la vue d'ensemble et la fiche exposent EXACTEMENT
les valeurs des services existants (`base_forecast`, `forecast_table`, `series_detail`) ; aucun entraînement n'est
lancé ; un horizon calculé n'est pas déclaré évalué ; aucune fourchette d'agrégat n'est inventée pour un magasin ;
un prix saisi dans un plan est déclaré non utilisé.
"""
import json

import numpy as np
import pytest


@pytest.fixture
def svc(trained_run):
    from src.serve import service
    service.invalidate()
    return service


def test_overview_matches_existing_services(svc):
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    for H in (7, 14, 28):
        o = fv.overview(ctx, H)
        json.dumps(o, allow_nan=False)
        per, info, _ = svc.base_forecast(ctx, H)
        tab = svc.forecast_table(ctx, H)
        tot = sum(u["forecast"] for u in o["kpis"]["by_unit"])
        # les services publient leurs nombres arrondis à 3 décimales (`service._f`) : tolérance = cet arrondi
        assert tot == pytest.approx(float(per["pred"].sum()), abs=5e-4 * len(o["kpis"]["by_unit"]))
        assert tot == pytest.approx(sum(r["forecast"] for r in tab["rows"]), abs=5e-4 * (len(tab["rows"]) + 1))
        assert o["kpis"]["series"]["forecast"] == len(tab["rows"]) == per["series_key"].nunique()
        assert o["context"]["start"] == tab["start"] and o["context"]["horizon"] == H
        assert o["context"]["evaluated_horizon"] == tab["evaluated_horizon"] == info["evaluated_horizon"]
        # graphique : mêmes points que le total de la Synthèse (même fonction, mêmes séries)
        ch = next(iter(o["charts"].values()))
        days = {d: y for d, y, *_ in ch["forecast"]}
        assert sum(days.values()) == pytest.approx(tot, abs=5e-4 * (len(days) + 1))
        assert all(r["methods"] for r in tab["rows"])                     # méthode publiée par série


def test_horizon_states_come_from_the_run_and_are_never_extended(svc):
    from src.inference.predict import horizon_qualification
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    _, run = svc.get_run(ctx)
    states = {s["days"]: s for s in fv.horizon_states(run)}
    Hev = int(run["spec"]["horizon"])
    for hz in (7, 14, 28, 56):
        q = horizon_qualification(run, hz)
        if q is not None and int(q["horizon"]) == hz:
            assert states[hz]["status"] == q["status"]
        elif hz > Hev:
            assert states[hz]["status"] == "non évalué"                    # jamais « évalué » par extension
            if q is not None and q.get("motif"):                           # mesure couvrante citée comme telle
                assert f"mesure à {q['horizon']} jours" in states[hz]["motif"]
    assert states[90]["served"] is False and states[90]["status"] == "non servi"


def test_store_scope_never_reuses_enterprise_band(svc):
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    D = ctx.cfg.data
    if len(D.series_cols) < 2:
        pytest.skip("espace mono-magasin")
    store = str(svc.history(ctx)[D.series_cols[0]].astype(str).iloc[0])
    o = fv.overview(ctx, 7, store)
    assert o["context"]["store"] == store
    for ch in o["charts"].values():
        assert all(lo is None and hi is None for _, _, lo, hi in ch["forecast"])
        assert "entreprise" in ch["band_motif"]
    per, _, _ = svc.base_forecast(ctx, 7)
    mine = per[per[D.series_cols[0]].astype(str) == store]
    assert sum(u["forecast"] for u in o["kpis"]["by_unit"]) == pytest.approx(float(mine["pred"].sum()), abs=1e-3)
    with pytest.raises(KeyError):
        fv.overview(ctx, 7, "MAGASIN-INEXISTANT")


def test_card_matches_series_detail_and_starts_no_training(svc, monkeypatch):
    from src.serve import forecast_view as fv
    import src.models.train as train
    monkeypatch.setattr(train, "run_training", lambda *a, **k: pytest.fail("entraînement lancé par une lecture"))
    ctx = svc.get_ctx("demo")
    tab = svc.forecast_table(ctx, 14)
    r = tab["rows"][0]
    card = fv.series_card(ctx, r["store"], r["product"], 14)
    json.dumps(card, allow_nan=False)
    ref = svc.series_detail(ctx, r["store"], r["product"], 14)
    assert [d["y"] for d in card["detail"]["forecast"]] == [d["y"] for d in ref["forecast"]]
    assert [(d["lo"], d["hi"]) for d in card["detail"]["forecast"]] == [(d["lo"], d["hi"]) for d in ref["forecast"]]
    assert sum(d["y"] for d in card["detail"]["forecast"]) == pytest.approx(r["forecast"], abs=5e-4 * 15)
    assert all(d["method"] for d in card["detail"]["forecast"])
    assert card["abstained"] is False and card["absence_motif"] is None
    q = card["quality"]
    assert q["observed"] + q["stockout"] <= q["rows"] and q["rows"] + q["missing_days"] == 56
    assert "commander" in card["not_an_order"]
    assert card["horizons"] == fv.horizon_states(svc.get_run(ctx)[1])    # mêmes statuts que la page
    with pytest.raises(KeyError):
        fv.series_card(ctx, "X", "INCONNU", 7)


def test_plan_capabilities_follow_the_model_and_ignore_plan_prices(svc):
    from src.features.build import FeatureSpec
    from src.forecasting.availability import carried_columns
    from src.models.registry import uses_known_future
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    run_dir, run = svc.get_run(ctx)
    cap = fv.plan_capabilities(ctx, run_dir, run)
    assert cap["model_reads_plan"] == bool(uses_known_future(svc._model(run_dir, run)))
    assert cap["price_in_plan_used"] is False
    if "price" in carried_columns(FeatureSpec(**run["spec"])):
        assert "prix" in cap["price_note"]
    assert cap["promotions_learnable"] == ("on_promo" in svc.plannable(ctx))
    assert cap["promotions_used"] == (bool(cap["model_reads_plan"]) and "on_promo" in cap["planned_columns"]
                                      and cap["promotions_learnable"])
    # catalogue : dérivé du registre (source unique), aucun modèle ne lit le prix d'un plan
    from src.models.registry import COVARIATE_MODELS, MODEL_CLASSES
    cat = {m["model"]: m for m in cap["catalog"]}
    assert set(cat) == set(MODEL_CLASSES)
    for name, m in cat.items():
        assert m["reads_plan_price"] is False
        assert m["reads_promotions"] == ("si_membre" if name == "ensemble" else name in COVARIATE_MODELS)


def test_issued_lists_journal_metadata_only(svc):
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    out = fv.issued(ctx)
    assert set(out) >= {"issues", "total", "unreadable"}
    for x in out["issues"]:
        assert set(x) <= {"issue_id", "issued_at", "origin", "horizon", "scenario", "dataset_version_id", "model"}


def test_review_groups_have_declared_order_and_no_risk_score(svc):
    from src.serve import forecast_view as fv
    o = fv.overview(svc.get_ctx("demo"), 7)
    for g in o["review"]["groups"]:
        assert g["id"] in {"abstention", "repli", "z1", "evolution", "promotion"}
        assert g["order"] in {"code", "variation_relative"}
        assert not any("risk" in k or "score" in k for it in g["items"] for k in it)
        if g["id"] == "evolution":
            assert all(abs(it["delta_pct"]) >= fv.CHANGE_DISPLAY for it in g["items"])
            v = [abs(it["delta_pct"]) for it in g["items"]]
            assert v == sorted(v, reverse=True)
    assert np.isfinite(o["kpis"]["series"]["forecast"])


def test_previous_period_counts_known_days_and_never_compares_an_incomplete_window(svc):
    """M06-L08 (D-M06-81) : un jour inconnu de la période précédente n'est jamais compté pour 0 ; sans période
    complète, aucune évolution comparable n'est publiée (l'écart arithmétique est donné à part)."""
    from src.serve import forecast_view as fv
    ctx = svc.get_ctx("demo")
    cfg = ctx.cfg
    D = cfg.data
    h = svc.history(ctx)
    last = h[D.date_col].max()
    for H in (7, 28):
        tab = svc.forecast_table(ctx, H)
        w = h[(h[D.date_col] >= last - np.timedelta64(H - 1, "D")) & (h[D.date_col] <= last)]
        obs = w.groupby(svc._key(w, cfg))[D.target].count()
        for r in tab["rows"]:
            assert r["previous_days"] == int(obs.get(r["key"], 0)) <= H
            if r["previous_days"] < H:
                assert r["delta_pct"] is None
            else:
                assert r["delta_pct_available"] is None
        o = fv.overview(ctx, H)
        for u in o["kpis"]["by_unit"]:
            pdays = u["previous_days"]
            assert pdays["expected"] == u["series"] * H and 0 <= pdays["observed"] <= pdays["expected"]
            assert (u["delta_pct"] is None) or pdays["complete"]
        rev = next((g for g in o["review"]["groups"] if g["id"] == "evolution"), None)
        if rev:
            assert all(it["delta_pct"] is not None for it in rev["items"])
