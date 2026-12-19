"""Phase 1 de bout en bout : ensemble dans le pipeline (validation → test → production → prévision),
import avec un pays quelconque, lignes « non produits », mise à niveau d'une ancienne configuration."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.inference.predict import forecast
from src.models.registry import load_json, load_model


@pytest.fixture(scope="module")
def client(trained_run, authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def test_ensemble_through_full_pipeline(tmp_path, panel_factory):
    from conftest import write_config, write_dataset
    from src.config import load_config
    from src.data.load import import_sources
    from src.evaluation.report import evaluate_test
    from src.models.train import fit_production, run_training

    write_dataset(tmp_path, panel_factory())
    path = write_config(
        tmp_path,
        selection={"metric": "WAPE", "tolerance": 0.0,
                   "complexity_order": ["weekday_mean", "ets", "lightgbm", "ensemble"]},
        models={"weekday_mean": {"weeks": 2}, "ets": {"fit_window_days": 120},
                "lightgbm": {"params": {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 7,
                                        "min_child_samples": 10}},
                "ensemble": {"members": ["weekday_mean", "ets", "lightgbm"]}})
    cfg = load_config(path)
    import_sources(cfg)
    run_dir = run_training(cfg)
    run = load_json(run_dir / "run.json")
    assert run["candidates"] == ["weekday_mean", "ets", "lightgbm", "ensemble"]

    # validation : l'ensemble est exactement la moyenne de ses membres, ligne à ligne
    v = pd.read_csv(run_dir / "validation_predictions.csv")
    w = v.pivot_table(index=["origin", "series_key", "h"], columns="model", values="y_pred")
    assert np.allclose(w["ensemble"], w[["weekday_mean", "ets", "lightgbm"]].mean(axis=1))

    evaluate_test(cfg, run_dir.name)
    t = pd.read_csv(cfg.reports_dir / run_dir.name / "test_predictions.csv")
    wt = t.pivot_table(index=["origin", "series_key", "h"], columns="model", values="y_pred")
    assert np.allclose(wt["ensemble"], wt[["weekday_mean", "ets", "lightgbm"]].mean(axis=1))

    fit_production(cfg, run_dir.name)
    ens = load_model(run_dir / "candidates" / "ensemble.pkl")
    assert set(ens.members) == {"weekday_mean", "ets", "lightgbm"}
    hist = pd.concat(pd.read_csv(cfg.data.source_path(s), dtype={"store_id": str, "product_id": str})
                     for s in ("train", "validation", "test"))
    res = forecast(hist, 7, cfg=cfg, model=ens, run=run)
    assert len(res.per_series) == 7 * hist.groupby(["store_id", "product_id"]).ngroups
    assert (res.per_series["quantity_pred"] >= 0).all()


def test_import_any_country_non_products_and_config_upgrade(client):
    from src.workspace.ingest import upgrade_config
    from src.workspace.store import get_workspace

    days = pd.date_range("2023-01-02", periods=200)
    rng = np.random.default_rng(3)
    rows = [{"Date": d.strftime("%Y-%m-%d"), "Article": a, "Qte": int(rng.poisson(lam)), "Prix": 2.5}
            for d in days for a, lam in [("10001", 8), ("10002", 5), ("10003", 3), ("10004", 6), ("POST", 1)]]
    csv = pd.DataFrame(rows).to_csv(index=False).encode()
    sid = client.post("/api/spaces", json={"name": "Grossiste UK"}).json()["id"]
    assert "GB" in client.get("/api/holidays/countries").json()["countries"]
    u = client.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes.csv", csv, "text/csv")}).json()
    bad = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                         "holidays": "ZZ"})
    assert bad.status_code == 422
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                         "holidays": "GB"})
    assert imp.status_code == 200, imp.text
    ws = get_workspace(sid)
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert raw["features"]["holiday_country"] == "GB" and raw["data"]["carried_forward"] == ["price"]
    q = client.get(f"/api/spaces/{sid}/quality").json()
    # clé de série (donnée, réutilisée pour les exclusions) : magasin implicite réservé `__single__` (D01, M03-L04)
    assert q["non_products"] == ["__single__ / POST"]

    # espace d'une version antérieure : candidats et prix reporté mis à niveau avant l'entraînement
    raw["data"].pop("carried_forward")
    raw.pop("config_revision", None)              # M03-L07 : un espace antérieur n'a pas de révision
    # valeur par défaut d'une version antérieure (3c7ce55) : mise à niveau. M03-L07 (ING-06) : une valeur qui
    # n'a jamais été un défaut est un choix de l'utilisateur, conservé (test_m03_l07_*).
    raw["selection"]["complexity_order"] = ["naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "xgboost"]
    ws.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert upgrade_config(ws) is True and upgrade_config(ws) is False
    new = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    assert new["data"]["carried_forward"] == ["price"] and "ensemble" in new["selection"]["complexity_order"]
    assert new["data"]["excluded_series"] == raw["data"]["excluded_series"]
