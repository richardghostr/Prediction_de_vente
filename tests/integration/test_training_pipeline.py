"""End-to-end training: `python -m src.models.train` on synthetic data."""
import json
import math

from src.models import train


def test_training_produces_versioned_artifacts(trained_dirs):
    artifacts = trained_dirs["artifacts"]

    # Training must never delete existing files
    assert (artifacts / "keep_me.txt").exists()

    for prefix in ("lgbm", "xgb"):
        models = sorted(artifacts.glob(f"{prefix}_*_test.pkl"))
        assert models, f"no {prefix} model produced"
        cfg_path = models[-1].with_name(models[-1].stem + "_config.json")
        assert cfg_path.exists(), "config must sit next to the model with a fixed name"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

        assert cfg["model_file"] == models[-1].name
        assert cfg["horizon"] == 7
        assert all(lag >= cfg["horizon"] for lag in cfg["lags"]), "lags shorter than the horizon leak"
        assert cfg["target_transform"] == "log1p"
        assert cfg["feature_names"] and "value" not in cfg["feature_names"]
        assert "quantity" not in cfg["feature_names"], "quantity leaks the target (value = qty * price)"
        assert "store_id" in cfg["encoders"] and "store_id_target" in cfg["encoders"]
        assert math.isfinite(cfg["metrics"]["MAE_test"])
        assert cfg["periods"]["valid"][0] > cfg["periods"]["train"][1]
        assert cfg["periods"]["test"][0] > cfg["periods"]["valid"][1]

        metrics_files = sorted(trained_dirs["metrics"].glob(f"{prefix}_metrics_*_test.json"))
        assert metrics_files


def test_trained_model_beats_naive_baseline(trained_dirs):
    cfg_path = sorted(trained_dirs["artifacts"].glob("lgbm_*_config.json"))[-1]
    metrics = json.loads(cfg_path.read_text(encoding="utf-8"))["metrics"]
    # Synthetic data has a strong, learnable structure: the model must do
    # clearly better than repeating the value observed `horizon` days earlier.
    assert metrics["MAE_test"] < metrics["MAE_baseline"]


def test_if_missing_skips_training(trained_dirs):
    before = sorted(p.name for p in trained_dirs["artifacts"].iterdir())
    code = train.main([
        "--data", str(trained_dirs["data"]), "--out", str(trained_dirs["artifacts"]),
        "--metrics-dir", str(trained_dirs["metrics"]), "--if-missing",
    ])
    assert code == 0
    assert sorted(p.name for p in trained_dirs["artifacts"].iterdir()) == before


def test_unknown_model_is_rejected(tmp_path):
    assert train.main(["--models", "prophet", "--out", str(tmp_path)]) == 2
