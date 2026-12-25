"""Pipeline complet sur données synthétiques : validation → test → production → prévision."""

import json
import shutil

import numpy as np
import pandas as pd
import pytest
import yaml

from src.inference.predict import forecast
from src.models.registry import load_json
from src.models.train import fit_production, run_training


def test_run_artifacts(trained_run, cfg):
    for f in ["run.json", "config.yaml", "data_quality.json", "validation_metrics.json", "selection.json",
              "validation_predictions.csv", "model_production.pkl"]:
        assert (trained_run / f).exists(), f
    run = load_json(trained_run / "run.json")
    assert run["stage"] == "production" and run["test_evaluated"]
    assert set(run["candidates"]) == set(cfg.candidates)
    assert all((trained_run / "candidates" / f"{m}.pkl").exists() for m in run["candidates"])
    report = cfg.reports_dir / run["run_id"]
    assert (report / "evaluation.md").exists() and len(list((report / "figures").glob("*.png"))) == 5


def test_run_publishes_measured_horizon_qualification(trained_run):
    """M04-L08 (ML-04, D-M04-66) : chaque horizon 7/14/28/90 est mesuré sur la validation ou déclaré
    « non évalué » avec un motif ; jamais déduit de l'horizon d'entraînement."""
    run = load_json(trained_run / "run.json")
    q = run["horizons"]
    assert set(q) == {"7", "14", "28", "90"}
    v0, v1 = (pd.Timestamp(x) for x in run["periods"]["validation"])
    for h, e in q.items():
        assert e["status"] in ("évalué", "non évalué")
        if e["status"] == "non évalué":
            assert e["motif"]
        complete = [o for o in run["validation_origins"] if pd.Timestamp(o) + pd.Timedelta(days=int(h)) <= v1]
        if len(complete) < 3:
            assert e["status"] == "non évalué" and "origine" in e["motif"]
        else:
            assert e["origins"] == len(complete)
            assert [b["band"] for b in e["bands"]][-1] == {"7": "J1-7", "14": "J8-14", "28": "J15-28",
                                                           "90": "J29-90"}[h]
    json.dumps(q, allow_nan=False)


def test_validation_never_touches_test_period(trained_run):
    preds = pd.read_csv(trained_run / "validation_predictions.csv", parse_dates=["date"])
    assert preds["date"].min() == pd.Timestamp("2023-09-01")
    assert preds["date"].max() == pd.Timestamp("2023-10-31")
    run = load_json(trained_run / "run.json")
    assert "test" not in run["periods"]


def test_all_models_evaluated_on_identical_rows(trained_run):
    preds = pd.read_csv(trained_run / "validation_predictions.csv")
    keys = preds.groupby("model").apply(lambda g: tuple(sorted(zip(g.series_key, g.date, g.origin))),
                                        include_groups=False)
    assert keys.nunique() == 1


def test_models_beat_naive_on_synthetic_signal(trained_run, cfg):
    """Le signal synthétique est hebdomadaire + promo : un modèle correct doit battre le naïf."""
    test = load_json(cfg.reports_dir / trained_run.name / "metrics_test.json")["results"]
    assert test["seasonal_naive"]["overall"]["WAPE"] < test["naive"]["overall"]["WAPE"]
    assert test["lightgbm"]["overall"]["WAPE"] < test["naive"]["overall"]["WAPE"]


def test_quarantined_series_absent_from_metrics(trained_run):
    val = load_json(trained_run / "validation_metrics.json")
    keys = {r["series_key"] for r in val["naive"]["by_series"]}
    assert "S2 / P2" not in keys and "S1 / P1" in keys


def test_production_requires_test_evaluation(cfg, trained_run):
    run_dir = run_training(cfg, models=["naive", "seasonal_naive"])
    with pytest.raises(RuntimeError, match="test"):
        fit_production(cfg, run_dir.name)


def test_training_is_reproducible(cfg, trained_run):
    again = run_training(cfg, models=["lightgbm", "xgboost", "ets"])
    a = load_json(trained_run / "validation_metrics.json")
    b = load_json(again / "validation_metrics.json")
    for m in ["lightgbm", "xgboost", "ets"]:
        assert a[m]["overall"] == b[m]["overall"], m


# --- inférence ------------------------------------------------------------------
@pytest.fixture(scope="module")
def history(panel):
    return panel[["date", "store_id", "product_id", "quantity", "price", "on_promo"]]


def test_forecast_shape_and_values(trained_run, cfg, history):
    res = forecast(history, 7, cfg=cfg, run_id=trained_run.name)
    n_series = history.groupby(["store_id", "product_id"]).ngroups
    assert len(res.per_series) == 7 * n_series and len(res.total) == 7
    assert (res.per_series["quantity_pred"] >= 0).all() and res.per_series["quantity_pred"].notna().all()
    assert res.per_series["date"].min() == pd.Timestamp("2024-01-01")
    assert np.allclose(res.per_series["revenue_pred"], res.per_series["quantity_pred"] * res.per_series["price"])
    assert res.model_info["run_id"] == trained_run.name
    assert any("Aucun plan futur" in w for w in res.warnings)


def test_forecast_beyond_horizon_is_recursive_and_flagged(trained_run, cfg, history):
    res = forecast(history, 20, cfg=cfg, run_id=trained_run.name)
    assert res.per_series["h"].max() == 20 and res.per_series["quantity_pred"].notna().all()
    # M04-L08 : la stratégie annoncée est celle du modèle (récursive pour un modèle à décalages, directe sinon)
    from src.inference.predict import load_forecaster
    model = load_forecaster(cfg, trained_run.name)[0]
    expected = "récursive" if getattr(model, "recursive_beyond_horizon", False) else "directe"
    assert expected in res.model_info["strategy"]
    assert any(expected in w and "J+7" in w for w in res.warnings)


def test_forecast_uses_future_plan(trained_run, cfg, history):
    s = history[(history.store_id == "S1") & (history.product_id == "P1")]
    fut = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=7), "store_id": "S1", "product_id": "P1",
                        "price": 7.5, "on_promo": 1.0})
    res = forecast(s, 7, future=fut, cfg=cfg, run_id=trained_run.name)
    # M04-L02 (D-M04-21) : promotion planifiée lue ; prix reporté (dernier connu), jamais pris du plan
    last_price = s.dropna(subset=["price"]).sort_values("date")["price"].iloc[-1]
    assert (res.per_series["price"] == last_price).all() and (res.per_series["on_promo"] == 1).all()
    assert not any("plan futur" in w.lower() for w in res.warnings)


def test_forecast_rejects_bad_input(trained_run, cfg, history):
    from src.data.load import DataValidationError
    with pytest.raises(DataValidationError):
        forecast(history.drop(columns="price"), 7, cfg=cfg)
    with pytest.raises(ValueError):
        forecast(history, 0, cfg=cfg)


def test_forecast_warns_on_unknown_and_short_series(trained_run, cfg):
    h = pd.DataFrame({"date": pd.date_range("2023-12-01", periods=10), "store_id": "S77", "product_id": "P1",
                      "quantity": 5.0, "price": 10.0, "on_promo": 0.0})
    res = forecast(h, 7, cfg=cfg)
    assert any("absentes de l'entraînement" in w for w in res.warnings)
    assert any("Historique <" in w for w in res.warnings)


def test_periodic_cycle_pipeline_generates_report_and_forecast(fresh_env):
    """Régression du rapport quand la baseline saisonnière prédit parfaitement la série."""
    from src.data.load import import_sources, load_sales
    from src.inference.predict import forecast
    from src.models.registry import get_run
    from src.pipeline import run_pipeline

    cfg = fresh_env
    pattern = np.array([12.0, 16.0, 20.0, 24.0, 30.0, 27.0, 18.0])
    for split in ("train", "validation", "test"):
        original_path = cfg.data.original_dir / cfg.data.files[split]
        existing = pd.read_csv(original_path, parse_dates=[cfg.data.date_col])
        dates = existing[cfg.data.date_col].drop_duplicates().sort_values()
        periodic = pd.DataFrame({
            cfg.data.date_col: dates.to_numpy(),
            "store_id": "PERIODIC",
            "product_id": "SKU-1",
            cfg.data.target: pattern[dates.dt.dayofweek.to_numpy()],
            "price": 10.0,
            "on_promo": 0.0,
        })
        periodic.to_csv(original_path, index=False, date_format="%Y-%m-%d")
    import_sources(cfg, force=True)

    run_id = run_pipeline(cfg)
    run_dir = get_run(cfg, run_id)
    report_dir = cfg.reports_dir / run_id
    expected = [
        run_dir / "model_production.pkl",
        report_dir / "evaluation.md",
        report_dir / "metrics_test.json",
        report_dir / "test_predictions.csv",
        report_dir / "figures" / "test_total.png",
        report_dir / "figures" / "wape_val_vs_test.png",
        report_dir / "figures" / "wape_by_horizon.png",
        report_dir / "figures" / "test_by_series.png",
        report_dir / "figures" / "residuals.png",
    ]
    assert all(path.is_file() for path in expected)

    def reject_nonstandard_constant(value):
        raise ValueError(f"non-standard JSON constant: {value}")

    metrics = json.loads(
        (report_dir / "metrics_test.json").read_text(encoding="utf-8"),
        parse_constant=reject_nonstandard_constant,
    )
    assert run_dir.joinpath("run.json").is_file()
    from src.models.registry import load_json
    run = load_json(run_dir / "run.json")
    assert run["stage"] == "production" and run["test_evaluated"]
    assert metrics["selected"] == "seasonal_naive"
    baseline = metrics["results"]["seasonal_naive"]["overall"]
    assert baseline["WAPE"] == 0 and baseline["actual_volume"] > 0
    markdown = (report_dir / "evaluation.md").read_text(encoding="utf-8")
    assert "référence naïve saisonnière est parfaite" in markdown
    assert "gain relatif n'est pas défini" in markdown

    sales = load_sales(cfg)
    history = sales.df[[cfg.data.date_col, *cfg.data.series_cols, cfg.data.target, "price", "on_promo"]]
    prediction = forecast(history, 7, cfg=cfg, run_id=run_id)
    assert not prediction.per_series.empty
    assert prediction.per_series["quantity_pred"].notna().all()
    assert prediction.per_series["quantity_pred"].to_numpy().min() >= 0


def test_pipeline_resumes_after_validation(fresh_env, monkeypatch):
    """Un job interrompu après la validation reprend au test, sans refaire la sélection.
    Limite aussi la figure par série à 1 panneau (sur un vrai catalogue il y en aurait des milliers)."""
    from src.evaluation import report
    from src.pipeline import run_pipeline
    cfg = fresh_env
    monkeypatch.setattr(report, "MAX_SERIES_PANELS", 1)
    run_dir = run_training(cfg, models=["naive", "seasonal_naive"])
    selection = (run_dir / "selection.json").read_bytes()
    steps = []
    assert run_pipeline(cfg, progress=steps.append, resume=run_dir.name) == run_dir.name
    assert not any(s.startswith("validation") for s in steps)
    assert (run_dir / "selection.json").read_bytes() == selection
    assert (run_dir / "model_production.pkl").exists()


def test_pipeline_refuses_to_resume_unvalidated_run(fresh_env):
    from src.pipeline import run_pipeline
    run_dir = run_training(fresh_env, models=["naive"])
    (run_dir / "selection.json").unlink()
    with pytest.raises(RuntimeError, match="validation"):
        run_pipeline(fresh_env, resume=run_dir.name)


def test_legacy_workspace_models_and_forecasts_survive_migration_and_move(
    trained_run, cfg, panel, tmp_path, monkeypatch,
):
    from src.config import load_config
    from src.data.load import load_sales
    from src.inference.predict import load_forecaster
    from src.workspace.migrate_paths import migrate_workspace
    from src.workspace.store import Workspace

    old_root = tmp_path / "old-install" / "workspaces"
    workspace_path = old_root / "richard"
    workspace_path.mkdir(parents=True)
    (workspace_path / "workspace.json").write_text(
        '{"slug":"richard","name":"Synthetic Richard"}', encoding="utf-8"
    )
    for directory in ("data/original", "data/sources", "runs", "reports", "jobs"):
        (workspace_path / directory).mkdir(parents=True, exist_ok=True)
    shutil.copytree(cfg.data.original_dir, workspace_path / "data/original", dirs_exist_ok=True)
    shutil.copytree(cfg.data.sources_dir, workspace_path / "data/sources", dirs_exist_ok=True)

    raw = yaml.safe_load(cfg.source_file.read_text(encoding="utf-8"))
    old_path = r"C:\Users\legacy\Prediction_de_vente\workspaces\richard"
    raw["data"]["original_dir"] = old_path + r"\data\original"
    raw["data"]["sources_dir"] = old_path + r"\data\sources"
    raw["paths"]["runs_dir"] = old_path + r"\runs"
    raw["paths"]["reports_dir"] = old_path + r"\reports"
    workspace = Workspace("richard", workspace_path)
    workspace.config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    monkeypatch.setenv("WORKSPACES_DIR", str(old_root))
    assert migrate_workspace(workspace, apply=True)["status"] == "migrated"

    run_dir = workspace_path / "runs" / trained_run.name
    shutil.copytree(trained_run, run_dir)
    historical_config = run_dir / "config.yaml"
    original_run_config = yaml.safe_dump(raw, allow_unicode=True).encode("utf-8")
    historical_config.write_bytes(original_run_config)
    shutil.copytree(cfg.reports_dir / trained_run.name,
                    workspace_path / "reports" / trained_run.name, dirs_exist_ok=True)
    manifest_before = (workspace_path / "data/sources" / "checksums.json").read_bytes()

    new_root = tmp_path / "new-install" / "workspaces"
    new_root.parent.mkdir(parents=True)
    shutil.move(str(old_root), new_root)
    moved_workspace = new_root / "richard"
    monkeypatch.setenv("WORKSPACES_DIR", str(new_root))

    moved_cfg = load_config(moved_workspace / "pipeline.yaml")
    moved_historical_config = moved_workspace / "runs" / trained_run.name / "config.yaml"
    historical_cfg = load_config(moved_historical_config)
    assert moved_cfg.data.sources_dir == moved_workspace / "data/sources"
    assert historical_cfg.data.original_dir == moved_workspace / "data/original"
    assert moved_historical_config.read_bytes() == original_run_config
    assert (moved_workspace / "data/sources" / "checksums.json").read_bytes() == manifest_before

    model, run, model_path = load_forecaster(moved_cfg, trained_run.name)
    assert model_path == moved_workspace / "runs" / trained_run.name / "model_production.pkl"
    assert load_sales(moved_cfg, splits=("train", "validation")).checksums == run["data_checksums"]
    history = panel[["date", "store_id", "product_id", "quantity", "price", "on_promo"]]
    result = forecast(history, 7, cfg=moved_cfg, model=model, run=run)
    assert not result.per_series.empty and result.per_series["quantity_pred"].notna().all()
    historical_predictions = pd.read_csv(
        moved_workspace / "reports" / trained_run.name / "test_predictions.csv"
    )
    assert not historical_predictions.empty
