"""Phase 2 de bout en bout : artefacts du run, vérification au test, API et ancien run complété."""
import shutil

import pytest

from src.models.registry import load_json


@pytest.fixture(scope="module")
def client(trained_run, authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def test_run_has_profiles_and_quantiles_verified_on_test(cfg, trained_run):
    q = load_json(trained_run / "quantiles.json")
    # M04-L02 : étalonnage sur le bloc d'étalonnage seul ; niveau sans assez de cas = abstention motivée
    assert q["source"].startswith("validation — bloc d'étalonnage") and q["day"]
    assert all((not q.get(lvl)) == (lvl in q["abstention"]) for lvl in ("day", "week"))
    d = load_json(trained_run / "demand.json")
    run = load_json(trained_run / "run.json")
    assert set(d["series"]) <= set(run["series"]) and d["summary"]
    a = load_json(cfg.reports_dir / trained_run.name / "metrics_test.json")["analysis"]
    for lvl in [x for x in ("day", "week") if q.get(x)]:
        for lv in ("0.1", "0.5", "0.9", "0.95"):
            c = a["quantile_coverage"][lvl][lv]["coverage"]
            assert 0 <= c <= 1
    assert a["quantile_coverage"]["day"]["0.95"]["coverage"] >= a["quantile_coverage"]["day"]["0.1"]["coverage"]
    assert a["by_profile"] and a["store_total"]["WAPE"] >= 0
    assert all("weekly_WAPE" in r for r in a["by_series"])


def test_api_abstains_from_stock_without_weekly_calibration(client, trained_run):
    """Petit jeu (4 séries, 3 origines d'étalonnage) : pas de quantiles hebdomadaires → stock non conseillé."""
    q = load_json(trained_run / "quantiles.json")
    if q.get("week"):
        pytest.skip("quantiles hebdomadaires étalonnés sur ce jeu : abstention non exercée")
    rows = client.get("/api/spaces/demo/forecasts?horizon=7").json()["rows"]
    assert rows and all(r["stock_90"] is None for r in rows)


@pytest.fixture
def week_tables(trained_run, monkeypatch):
    """Exerce le chemin « stock conseillé » de l'API avec une table hebdomadaire injectée (test seulement :
    ajustée sur toutes les prévisions de validation du jeu de test, jamais publiée par le moteur)."""
    import pandas as pd
    from src.models import uncertainty
    from src.serve import service
    vp = pd.read_csv(trained_run / "validation_predictions.csv", parse_dates=["date", "origin"])
    run = load_json(trained_run / "run.json")
    tables = uncertainty.fit_tables(vp[vp["model"] == run["selected"]], source="validation")
    assert tables["week"], "jeu de test trop petit même pour la table injectée"
    real = service.extras
    monkeypatch.setattr(service, "extras", lambda ctx: {**real(ctx), "quantiles": tables})
    service.invalidate()
    yield tables
    service.invalidate()


def test_api_exposes_profiles_stock_and_weekly_reliability(client, week_tables):
    rows = client.get("/api/spaces/demo/forecasts?horizon=7").json()["rows"]
    assert rows and all(r["profile"] for r in rows)
    assert all(r["stock_90"] is not None and r["stock_90"] >= 0 for r in rows)
    assert all("reliability_week" in r and "read_weekly" in r for r in rows)
    r0 = rows[0]
    store, product = r0["store"], r0["product"]
    sd = client.get(f"/api/spaces/demo/series?store={store}&product={product}&horizon=7").json()
    assert sd["profile"] == r0["profile"]
    assert sd["week"]["q95"] >= sd["week"]["q90"] >= sd["week"]["q50"] >= 0
    assert all(f["lo"] <= f["hi"] for f in sd["forecast"])
    dash = client.get("/api/spaces/demo/dashboard?horizon=7").json()
    assert dash["profiles"] and dash["store_total"]["WAPE"] >= 0
    perf = client.get("/api/spaces/demo/performance").json()
    assert perf["test_analysis"]["quantile_coverage"] and perf["quantiles"]["source"].startswith("validation")
    csv = client.get("/api/spaces/demo/forecasts.csv?horizon=7")
    assert csv.status_code == 404


def _flat(d, pre=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flat(v, f"{pre}/{k}"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(_flat(v, f"{pre}/{i}"))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[pre] = float(d)
    return out


def test_enrich_old_run_without_retraining(cfg, trained_run):
    """Un run d'avant la phase 2 (sans quantiles ni profils) est complété à partir de ses fichiers."""
    from src.evaluation.report import enrich_run
    q_before = load_json(trained_run / "quantiles.json")
    model_mtime = (trained_run / "model_production.pkl").stat().st_mtime_ns
    bak = trained_run.parent / "_bak"
    bak.mkdir(exist_ok=True)
    for f in ("quantiles.json", "demand.json"):
        shutil.move(str(trained_run / f), str(bak / f))
    try:
        enrich_run(cfg, trained_run.name)
        # même étalonnage (aux arrondis près de l'écriture CSV des prévisions de validation)
        assert _flat(load_json(trained_run / "quantiles.json")) == pytest.approx(_flat(q_before), rel=1e-9)
        assert (trained_run / "demand.json").exists()
        assert (trained_run / "model_production.pkl").stat().st_mtime_ns == model_mtime
    finally:
        shutil.rmtree(bak, ignore_errors=True)
