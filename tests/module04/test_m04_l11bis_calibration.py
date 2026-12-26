"""M04-L11-BIS (ML-45) : stratégies d'étalonnage sur historique court (`validation.calibration_strategy`).

Aucun minimum n'est abaissé : la stratégie ne change que la provenance des origines d'étalonnage, et seulement si
le bloc par défaut en a moins de deux. Les historiques longs sont inchangés par construction.
"""
import json

import pandas as pd
import pytest

from src.evaluation import protocol as proto


def _o(n):
    return list(pd.date_range("2026-01-04", periods=n, freq="7D"))


def test_min_origins_matches_uncertainty():
    from src.models import uncertainty
    assert proto.CALIBRATION_MIN_ORIGINS == uncertainty.MIN_ORIGINS


def test_default_block_strategy_is_unchanged():
    for n in (2, 3, 4, 8, 13):
        a = proto.split_origins(_o(n), 7)
        b = proto.split_origins(_o(n), 7, "bloc")
        assert a == b and a["strategy"] == "bloc"
    b4 = proto.split_origins(_o(4), 7)
    assert len(b4["selection"]) == 3 and len(b4["calibration"]) == 1          # le cas « court » (ML-45)


def test_shared_strategy_moves_two_origins_only_when_needed():
    s = proto.split_origins(_o(4), 7, "partage")
    assert len(s["selection"]) == 2 and len(s["calibration"]) == 2 and not s["purged"]
    assert max(s["selection"]) + pd.Timedelta(days=7) <= min(s["calibration"])    # jours cibles disjoints
    assert proto.split_origins(_o(3), 7, "partage") == {**proto.split_origins(_o(3), 7), "strategy": "partage"}
    for n in (8, 13):                                                          # historiques ≥ 365 jours
        assert {k: v for k, v in proto.split_origins(_o(n), 7, "partage").items() if k != "strategy"} == \
            {k: v for k, v in proto.split_origins(_o(n), 7).items() if k != "strategy"}


def test_unknown_strategy_is_refused():
    with pytest.raises(proto.ProtocolError, match="stratégie"):
        proto.split_origins(_o(4), 7, "magique")


def test_prior_origins_stay_inside_train_and_respect_history():
    p = proto.prior_origins("2026-01-01", "2026-04-14", 7)
    assert p["origins"] == [pd.Timestamp("2026-03-31"), pd.Timestamp("2026-04-07")] and not p["too_short"]
    assert all(o + pd.Timedelta(days=7) <= pd.Timestamp("2026-04-14") for o in p["origins"])
    short = proto.prior_origins("2026-03-01", "2026-04-14", 7)                # 45 jours : trop court
    assert short["origins"] == [] and len(short["too_short"]) == 2


@pytest.mark.parametrize("levels,expected", [
    ({"0.1": {"x": 1}, "0.9": {"x": 1}}, "évalué"),
    ({"0.1": {"x": 1}, "0.025": None}, "évalué partiellement"),
    ({"0.1": None}, "étalonnage non évalué"),
])
def test_calibration_status_follows_levels(levels, expected):
    from src.models.train import calibration_status
    st = calibration_status({"levels": levels, "motifs": {"0.025": "effectif insuffisant", "0.1": "1 origine"}})
    assert st.startswith(expected)


@pytest.fixture(scope="module")
def prior_run(tmp_path_factory):
    """Entraînement réel, stratégie « anterieur », minimum relevé à 4 origines pour déclencher le mécanisme sur le
    jeu de test (9 origines, bloc par défaut de 3)."""
    import yaml
    from conftest import build_env
    from src.config import load_config
    from src.models import train as train_mod
    cfg = build_env(tmp_path_factory.mktemp("l11bis"))
    raw = yaml.safe_load(cfg.source_file.read_text(encoding="utf-8"))
    raw["validation"]["calibration_strategy"] = "anterieur"
    cfg.source_file.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    cfg = load_config(cfg.source_file)
    mp = pytest.MonkeyPatch()
    mp.setattr(proto, "CALIBRATION_MIN_ORIGINS", 4)
    try:
        run_dir = train_mod.run_training(cfg, models=["naive", "weekday_mean"])
    finally:
        mp.undo()
    return cfg, run_dir


def test_prior_calibration_is_out_of_sample_and_published(prior_run):
    cfg, run_dir = prior_run
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    pr = run["protocol"]
    assert pr["calibration_strategy"] == "anterieur" and len(pr["calibration_prior_origins"]) == 2
    t_end = pd.Timestamp(pr["periods"]["train"][1])
    prior = pd.read_csv(run_dir / "calibration_prior_predictions.csv", parse_dates=["date", "origin"])
    assert set(prior["block"]) == {"etalonnage_anterieur"} and prior["date"].max() <= t_end
    assert set(prior["origin"].dt.strftime("%Y-%m-%d")) == set(pr["calibration_prior_origins"])
    assert prior["model"].nunique() == 1 and prior["model"].iloc[0] == run["selected"]
    q = json.loads((run_dir / "quantiles.json").read_text(encoding="utf-8"))
    assert "antérieure" in q["source"] and q["day"]["origins"] == len(pr["calibration_origins"]) + 2
    vp = pd.read_csv(run_dir / "validation_predictions.csv")
    assert "etalonnage_anterieur" not in set(vp["block"])                    # la sélection n'en voit rien


def test_bench_seeds_are_new_development_seeds():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "tests" / "performance"))
    import experiment_m04_l11bis as ex
    import m04_synth
    seeds = set(ex.SEEDS["A"]) | set(ex.SEEDS["B"])
    assert len(seeds) == 6 and not set(ex.SEEDS["A"]) & set(ex.SEEDS["B"])
    assert m04_synth.DEV_SEED not in seeds and not seeds & set(m04_synth.FINAL_SEEDS)
