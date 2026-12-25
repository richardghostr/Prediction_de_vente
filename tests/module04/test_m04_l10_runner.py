"""M04-L10 : runner de validation finale préparé pour L11 (`tests/validation/runner_m04_l11.py`).

Le jeu final reste scellé : refus sans autorisation (aucune génération), refus après ouverture (aucun rejeu), aucune
graine finale dans le runner. Les verdicts automatiques sont vérifiés sur des résultats fabriqués à la main.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(ROOT / "tests" / "performance"))
import m04_synth  # noqa: E402
import runner_m04_l11 as rn  # noqa: E402


def test_runner_never_contains_the_final_seeds():
    src = (ROOT / "tests" / "validation" / "runner_m04_l11.py").read_text(encoding="utf-8")
    assert "FINAL_SEEDS" not in src
    assert not [s for s in m04_synth.FINAL_SEEDS if str(s) in src]


@pytest.fixture
def no_generation(monkeypatch):
    def refuse(seed, *a, **k):
        if seed in m04_synth.FINAL_SEEDS:
            raise AssertionError("graine finale générée")
        raise AssertionError("aucune génération attendue")
    monkeypatch.setattr(m04_synth, "company", refuse)


def test_final_set_is_refused_without_authorization(no_generation, monkeypatch):
    monkeypatch.delenv(rn.AUTH_ENV, raising=False)
    with pytest.raises(rn.SealedError):
        rn.seeds_for("final", None)
    with pytest.raises(rn.SealedError):
        rn.seeds_for("final", "autorisation écrite")             # variable d'environnement absente
    monkeypatch.setenv(rn.AUTH_ENV, "1")
    with pytest.raises(rn.SealedError):
        rn.seeds_for("final", "")
    with pytest.raises(PermissionError):
        m04_synth.sealed_seeds("   ")


def test_final_set_is_never_reopened(no_generation, monkeypatch, tmp_path):
    seal = tmp_path / "l11_ouverture.json"
    seal.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rn, "SEAL", seal)
    monkeypatch.setenv(rn.AUTH_ENV, "1")
    with pytest.raises(rn.SealedError, match="déjà ouvert"):
        rn.seeds_for("final", "autorisation écrite")
    with pytest.raises(rn.SealedError):
        rn.write_seal("autorisation écrite", "sha", ["x"])
    assert seal.read_text(encoding="utf-8") == "{}"                  # jamais écrasé


def test_dev_trial_uses_development_seeds_only():
    s = rn.seeds_for("dev")
    assert s == {"long": [m04_synth.DEV_SEED], "court": [m04_synth.DEV_SEED + 1]}
    assert not set(sum(s.values(), [])) & set(m04_synth.FINAL_SEEDS)


def test_work_dir_inside_repository_is_refused():
    with pytest.raises(SystemExit):
        rn.main(["--jeu", "dev", "--work", str(ROOT / "tmp-l11"), "--out", str(ROOT / "x.json")])


# --- métriques et verdicts -----------------------------------------------------------------------------------
def _frame(n_origins=4, days=7, y=2.0, f=2.0, series=("S1 / P1", "S2 / P1")):
    import pandas as pd
    rows = [{"series_key": s, "origin": f"2026-01-{o + 1:02d}", "h": h, "y_true": y, "y_pred": f}
            for s in series for o in range(n_origins) for h in range(1, days + 1)]
    return pd.DataFrame(rows)


def test_unit_metrics_respect_minimal_counts_and_null_volume():
    ok = rn.unit_metrics(_frame(y=2.0, f=3.0))
    assert ok["weekly_WAPE"] == pytest.approx(0.5) and ok["bias_pct"] == pytest.approx(0.5) and ok["motif"] is None
    few = rn.unit_metrics(_frame(n_origins=3))
    assert few["weekly_WAPE"] is None and "effectif insuffisant" in few["motif"]
    zero = rn.unit_metrics(_frame(y=0.0, f=1.0))
    assert zero["WAPE"] is None and zero["motif"] == "volume_nul"               # jamais de division par epsilon


def test_common_population_requires_truth_and_prediction_for_every_engine():
    import numpy as np
    a, b = _frame(), _frame()
    b.loc[0, "y_pred"] = np.nan                                               # abstention d'un moteur
    keys = rn.common_rows({"a": a, "b": b})
    assert len(keys) == len(a) - 1


def _seed(m04=0.10, l00=0.12, wm=0.13, bias=0.01, prof_m04=0.20, prof_best=0.20, cov=(0.80, 0.96), m7=0.10,
          abstain_95=False, scenario="sans_plan", rss=400.0, secs=100.0):
    import numpy as np
    rng = np.random.default_rng(0)
    y = rng.poisson(5, 300).astype(float)
    q = {"0.1": y - 1, "0.9": y + 1, "0.5": y.copy(), "0.025": y - 2, "0.975": y + 2}
    n80 = int(round((1 - cov[0]) * len(y)))
    q["0.9"][:n80] = y[:n80] - 0.5                                            # couverture 80 % fabriquée
    n95 = int(round((1 - cov[1]) * len(y)))
    q["0.975"][:n95] = y[:n95] - 0.5
    m = {"y": y.tolist(), **{k: v.tolist() for k, v in q.items()}}
    if abstain_95:
        m.pop("0.025")
        m.pop("0.975")
    eng = lambda w, b=bias: {"weekly_WAPE": w, "bias_pct": b, "motif": None}  # noqa: E731
    return {"status": "mesuré",
            "engines": {"m04": eng(m04), "l00": eng(l00), "weekday_mean": eng(wm)},
            "profiles": {"stable": {"m04": eng(prof_m04), "naive": eng(prof_best + 0.1),
                                    "seasonal_naive": eng(prof_best), "weekday_mean": eng(prof_best + 0.2)},
                         "toujours_nul": {"m04": {"weekly_WAPE": None, "bias_pct": None, "motif": "volume_nul"},
                                          "share_positive_forecasts": 0.1}},
            "fallback_profiles": {"stable": False, "toujours_nul": False},
            "interval_rows": {"levels": [], "rows": len(y), "m04": m,
                              "l00": {"0.1": (y - 3).tolist(), "0.5": (y + 1).tolist(), "0.9": (y + 3).tolist()}},
            "stability": {"m04_seed42": m04, "m04_seed7": m7},
            "resources": {42: {"train_s": secs, "test_s": 10.0, "peak_rss_mib": rss},
                          7: {"train_s": secs, "test_s": 10.0, "peak_rss_mib": rss}},
            "scenario": {"run_protocol": scenario, "metrics_test": scenario},
            "horizon_motifs_ok": True, "horizons": {}}


def _status(crit, key, company=None):
    v = crit[key]
    return v["by_company"][company]["status"] if company else v["status"]


def test_criteria_all_satisfied_on_a_clean_synthetic_case():
    crit = rn.criteria({"long": [_seed(), _seed()], "court": [_seed()]}, "sha:1:success")
    json.dumps(crit, allow_nan=False)
    for k in ("1_non_regression", "2_par_profil", "3_biais", "4_horizons", "5_intervalles", "6_stabilite",
              "7_ressources", "8_scenario", "9_non_regression_suite"):
        assert crit[k]["status"] == "satisfait", (k, crit[k])
    assert crit["2_par_profil"]["by_company"]["long"]["profiles"]["toujours_nul"]["status"] == "inapplicable"


@pytest.mark.parametrize("kw,key", [
    (dict(m04=0.13, l00=0.12), "1_non_regression"),                        # pire que L00
    (dict(prof_m04=0.22, prof_best=0.20), "2_par_profil"),                 # > 1,05 × meilleure baseline
    (dict(bias=0.06), "3_biais"),
    (dict(cov=(0.90, 0.96)), "5_intervalles"),                             # 80 % hors [75, 85]
    (dict(cov=(0.80, 0.85)), "5_intervalles"),                             # 95 % central < 90 %
    (dict(abstain_95=True), "5_intervalles"),                              # abstention : non satisfait
    (dict(m7=0.12), "6_stabilite"),                                        # écart 20 %
    (dict(secs=600.0), "7_ressources"),                                    # > 2 × 254,3 s
    (dict(rss=1100.0), "7_ressources"),
    (dict(scenario="oracle"), "8_scenario"),
])
def test_each_frozen_threshold_fails_when_crossed(kw, key):
    crit = rn.criteria({"long": [_seed(**kw)], "court": [_seed()]}, "sha:1:success")
    assert crit[key]["status"] == "non satisfait", crit[key]


def test_unverifiable_seed_makes_the_company_criterion_unverifiable():
    bad = _seed()
    bad["engines"]["m04"]["weekly_WAPE"] = None                            # effectif insuffisant sur une graine
    crit = rn.criteria({"long": [_seed(), bad], "court": [_seed()]}, None)
    assert _status(crit, "1_non_regression", "long") == "non vérifiable"
    assert crit["1_non_regression"]["status"] == "non vérifiable"
    assert crit["9_non_regression_suite"]["status"] == "non vérifiable"     # preuve CI absente


def test_fallback_on_baseline_satisfies_profile_criterion():
    s = _seed(prof_m04=0.30, prof_best=0.20)
    s["fallback_profiles"]["stable"] = True                                # baseline retenue sur la validation
    crit = rn.criteria({"long": [s], "court": [_seed()]}, None)
    assert crit["2_par_profil"]["by_company"]["long"]["profiles"]["stable"]["status"] == "satisfait"


def test_reference_time_is_read_from_the_frozen_l00_benchmark():
    assert rn.reference_seconds_l00() == pytest.approx(254.3, abs=0.1)


def test_peak_rss_is_really_measured_on_this_platform():
    """Essai L10 : sous Windows, la mesure échouait en silence (critère 7 « non vérifiable »)."""
    v = rn._peak_rss_mib()
    assert v is not None and v > 1.0
