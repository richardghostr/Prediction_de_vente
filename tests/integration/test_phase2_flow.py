"""Phase 2 de bout en bout : artefacts du run, vérification au test, API et ancien run complété."""
import shutil

import pytest
from fastapi.testclient import TestClient

from src.models.registry import load_json


@pytest.fixture(scope="module")
def client(trained_run):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return TestClient(app)


def test_run_has_profiles_and_quantiles_verified_on_test(cfg, trained_run):
    q = load_json(trained_run / "quantiles.json")
    assert q["source"] == "validation" and q["day"] and q["week"]
    d = load_json(trained_run / "demand.json")
    run = load_json(trained_run / "run.json")
    assert set(d["series"]) <= set(run["series"]) and d["summary"]
    a = load_json(cfg.reports_dir / trained_run.name / "metrics_test.json")["analysis"]
    for lvl in ("day", "week"):
        for lv in ("0.1", "0.5", "0.9", "0.95"):
            c = a["quantile_coverage"][lvl][lv]["coverage"]
            assert 0 <= c <= 1
    assert a["quantile_coverage"]["day"]["0.95"]["coverage"] >= a["quantile_coverage"]["day"]["0.1"]["coverage"]
    assert a["by_profile"] and a["store_total"]["WAPE"] >= 0
    assert all("weekly_WAPE" in r for r in a["by_series"])


def test_api_exposes_profiles_stock_and_weekly_reliability(client):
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
    assert perf["test_analysis"]["quantile_coverage"] and perf["quantiles"]["source"] == "validation"
    csv = client.get("/api/spaces/demo/forecasts.csv?horizon=7").text
    assert "bas_80" in csv and "haut_80" in csv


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
