"""Configuration, import des sources, empreintes, validation du schéma, calendrier."""
import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import load_config
from src.data.load import (DataValidationError, complete_calendar, load_sales, validate_frame,
                           verify_checksums)
from src.data.quality import quality_report


def _edit_config(path, fn):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    fn(raw)
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_lag_shorter_than_horizon_is_rejected(fresh_env):
    path = _edit_config(fresh_env.source_file, lambda r: r["features"].update(lags=[1, 7]))
    with pytest.raises(ValueError, match="Lags"):
        load_config(path)


def test_model_without_config_is_rejected(fresh_env):
    path = _edit_config(fresh_env.source_file, lambda r: r["models"].pop("ets"))
    with pytest.raises(ValueError, match="ets"):
        load_config(path)


def test_originals_are_copied_not_modified(fresh_env):
    for split in ("train", "validation", "test"):
        orig = fresh_env.data.original_dir / f"{split}.csv"
        assert orig.read_bytes() == fresh_env.data.source_path(split).read_bytes()


def test_modified_source_is_detected(fresh_env):
    path = fresh_env.data.source_path("validation")
    path.write_text(path.read_text() + "2023-10-31,S9,P9,1,10,0\n")
    with pytest.raises(DataValidationError, match="Empreinte"):
        verify_checksums(fresh_env)


def test_splits_are_chronological_and_disjoint(cfg):
    data = load_sales(cfg, drop_excluded=False)
    b = data.boundaries
    assert b["train"][1] < b["validation"][0] and b["validation"][1] < b["test"][0]
    assert not data.df.duplicated(["store_id", "product_id", "date"]).any()


def test_training_load_excludes_test(cfg):
    data = load_sales(cfg, splits=("train", "validation"))
    assert set(data.df["split"]) == {"train", "validation"}
    assert data.df["date"].max() == pd.Timestamp("2023-10-31")


def test_quarantined_series_dropped(cfg):
    data = load_sales(cfg)
    assert not ((data.df.store_id == "S2") & (data.df.product_id == "P2")).any()
    assert data.n_excluded_rows == 365


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d.drop(columns="price"), "colonnes manquantes"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "doublon"),
    (lambda d: d.assign(quantity=[-1.0] + [1.0] * (len(d) - 1)), "négative"),
    (lambda d: d.assign(quantity=["abc"] + [1.0] * (len(d) - 1)), "non numérique"),
    (lambda d: d.assign(date=["pas une date"] + list(d.date[1:])), "illisible"),
])
def test_schema_errors_are_blocking(cfg, mutate, msg):
    df = pd.DataFrame({"date": ["2023-01-01", "2023-01-02"], "store_id": "S1", "product_id": "P1",
                       "quantity": [1.0, 2.0], "price": 10.0, "on_promo": 0.0})
    with pytest.raises(DataValidationError, match=msg):
        validate_frame(mutate(df), cfg)


def test_calendar_completion_never_invents_sales(cfg):
    df = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2023-01-04"]), "store_id": "S1",
                       "product_id": "P1", "quantity": [3.0, 5.0], "price": [10.0, 11.0], "on_promo": [1.0, 0.0]})
    out, added = complete_calendar(df, cfg)
    assert added == 2 and len(out) == 4
    assert out["quantity"].isna().sum() == 2
    assert out["price"].tolist() == [10.0, 10.0, 10.0, 11.0]
    assert out["on_promo"].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_quality_flags_corrupted_and_inactive(cfg):
    raw = load_sales(cfg, splits=("train",), drop_excluded=False).df
    q = quality_report(raw, cfg)
    assert q["corrupted"] == ["S2 / P2"]
    assert q["corrupted_not_excluded"] == []
    assert "S3 / P1" in q["inactive"]
    assert np.isfinite([s["median"] for s in q["series"]]).all()
