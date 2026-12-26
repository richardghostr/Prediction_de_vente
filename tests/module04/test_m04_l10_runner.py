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
    res = {"peak_rss_mib": rss, "peak_rss_tree_mib": rss}
    proof = {"status": "évalué", "ok": True, "motif": None}
    return {"status": "mesuré",
            "engines": {"m04": eng(m04), "l00": eng(l00), "weekday_mean": eng(wm)},
            "coverage": {"extra_abstentions_vs_l00": 0,
                         "coverage": {"m04": {"admissible": 300, "predicted": 300, "coverage": 1.0}}},
            "profiles": {"stable": {"m04": eng(prof_m04), "naive": eng(prof_best + 0.1),
                                    "seasonal_naive": eng(prof_best), "weekday_mean": eng(prof_best + 0.2),
                                    "extra_abstentions_vs_l00": 0},
                         "toujours_nul": {"m04": {"weekly_WAPE": None, "bias_pct": None, "motif": "volume_nul"},
                                          "share_positive_forecasts": 0.1, "extra_abstentions_vs_l00": 0}},
            "selected_baseline": None,
            "interval_rows": {"levels": [], "rows": len(y), "m04": m,
                              "l00": {"0.1": (y - 3).tolist(), "0.5": (y + 1).tolist(), "0.9": (y + 3).tolist()}},
            "stability": {"m04_seed42": m04, "m04_seed7": m7},
            "resources": {42: {"train_s": secs, "test_s": 10.0, **res}, 7: {"train_s": secs, "test_s": 10.0, **res},
                          "l00": {"train_s": 120.0, "test_s": 5.0, **res}},
            "scenario": {"run_protocol": scenario, "metrics_test": scenario},
            "horizon_motifs_ok": True, "horizons": {42: {"7": proof}, 7: {"7": proof}}}


CI_OK, SHA = "abcdef1:51844237520:success", "abcdef1234567890"


def _status(crit, key, company=None):
    v = crit[key]
    return v["by_company"][company]["status"] if company else v["status"]


def test_criteria_all_satisfied_on_a_clean_synthetic_case():
    crit = rn.criteria({"long": [_seed(), _seed()], "court": [_seed()]}, CI_OK, SHA)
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
    crit = rn.criteria({"long": [_seed(**kw)], "court": [_seed()]}, CI_OK, SHA)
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
    s["selected_baseline"] = "seasonal_naive"           # retenue sur la validation ET meilleure baseline du profil
    crit = rn.criteria({"long": [s], "court": [_seed()]}, None)
    p = crit["2_par_profil"]["by_company"]["long"]["profiles"]["stable"]
    assert p["status"] == "satisfait" and p["fallback"] and p["best_baseline"] == "seasonal_naive"


# --- arbitrages L11 (25/12/2026) -------------------------------------------------------------------------------
def test_arbitration_c_global_baseline_is_not_an_automatic_fallback_for_a_profile():
    s = _seed(prof_m04=0.30, prof_best=0.20)
    s["selected_baseline"] = "naive"                    # baseline retenue globalement, pas la meilleure du profil
    p = rn.criteria({"long": [s], "court": [_seed()]}, None)["2_par_profil"]["by_company"]["long"]["profiles"]["stable"]
    assert p["status"] == "non satisfait" and not p["fallback"]
    a, b = _seed(prof_m04=0.30, prof_best=0.20), _seed(prof_m04=0.30, prof_best=0.20)
    a["selected_baseline"], b["selected_baseline"] = "seasonal_naive", None      # une graine sans repli
    p = rn.criteria({"long": [a, b], "court": [_seed()]}, None)["2_par_profil"]["by_company"]["long"]["profiles"]
    assert p["stable"]["status"] == "non satisfait"


def test_arbitration_b_extra_abstention_breaks_non_regression_and_profile():
    s = _seed()                                         # M04 meilleur que L00 sur la population commune…
    s["coverage"]["extra_abstentions_vs_l00"] = 3       # … mais s'abstient sur 3 lignes prévues par L00
    s["profiles"]["stable"]["extra_abstentions_vs_l00"] = 3
    crit = rn.criteria({"long": [s, _seed()], "court": [_seed()]}, CI_OK, SHA)
    c1 = crit["1_non_regression"]["by_company"]["long"]
    assert c1["status"] == "non satisfait" and "3 abstention" in c1["motif"]
    assert c1["m04"] == pytest.approx(0.10)             # erreurs inchangées : jamais de zéro ni de pénalité
    assert c1["extra_abstentions_vs_l00"] == [3, 0] and c1["coverage"][0] is not None   # couverture publiée
    assert crit["2_par_profil"]["by_company"]["long"]["profiles"]["stable"]["status"] == "non satisfait"
    assert crit["1_non_regression"]["by_company"]["court"]["status"] == "satisfait"
    s2 = _seed()
    s2["profiles"]["stable"]["extra_abstentions_vs_l00"] = 2   # incidence par profil, même avec un repli valide
    s2["selected_baseline"] = "seasonal_naive"
    p = rn.criteria({"long": [s2], "court": [_seed()]}, None)["2_par_profil"]["by_company"]["long"]["profiles"]
    assert p["stable"]["status"] == "non satisfait"
    s3 = _seed()
    del s3["coverage"]["extra_abstentions_vs_l00"]      # mesure indisponible → non vérifiable, jamais satisfait
    assert rn.criteria({"long": [s3], "court": [_seed()]}, None)["1_non_regression"]["status"] == "non vérifiable"


def test_coverage_vs_l00_counts_only_rows_predicted_by_l00():
    import numpy as np
    l00, m04, base = _frame(), _frame(), _frame()
    m04.loc[[0, 1], "y_pred"] = np.nan                  # 2 abstentions de M04 sur des lignes prévues par L00
    l00.loc[2, "y_pred"] = np.nan                       # L00 s'abstient : pas une abstention supplémentaire de M04
    m04.loc[2, "y_pred"] = np.nan
    m04 = m04.drop(index=[5])                           # ligne manquante côté M04 = abstention
    l00.loc[6, "y_true"] = np.nan                       # vérité inconnue : hors admissible
    m04.loc[6, "y_true"] = np.nan
    cv = rn.coverage_vs_l00({"m04": m04, "l00": l00, "naive": base})
    assert cv["extra_abstentions_vs_l00"] == 3
    assert {tuple(k) for k in cv["extra_keys"]} == set(rn._key(_frame().loc[[0, 1, 5]]))
    assert cv["coverage"]["m04"]["admissible"] == len(base) - 2 and cv["coverage"]["m04"]["predicted"] == len(base) - 5
    assert cv["coverage"]["naive"]["coverage"] == 1.0


def test_arbitration_g_evaluated_horizon_requires_a_computed_measure():
    band = {"status": "évalué", "n": 56, "WAPE": 0.3, "origins": 4}
    assert rn.horizon_proof({"status": "évalué", "bands": [band]})["ok"]
    assert not rn.horizon_proof({"status": "évalué", "bands": []})["ok"]                  # statut seul
    assert not rn.horizon_proof({"status": "évalué", "bands": [{**band, "WAPE": None}]})["ok"]
    assert not rn.horizon_proof({"status": "évalué", "bands": [{**band, "n": 0}]})["ok"]
    assert rn.horizon_proof({"status": "non évalué", "motif": "historique trop court"})["ok"]
    assert not rn.horizon_proof({"status": "non évalué"})["ok"]                           # sans motif
    assert not rn.horizon_proof({})["ok"]
    s = _seed()
    s["horizon_motifs_ok"] = False
    assert rn.criteria({"long": [s], "court": [_seed()]}, None)["4_horizons"]["status"] == "non satisfait"


def test_arbitration_i_ci_evidence_must_match_the_executed_sha():
    assert rn.ci_check(CI_OK, SHA)["status"] == "satisfait"
    assert rn.ci_check("1234567:1:success", SHA)["status"] == "non vérifiable"            # autre SHA
    assert rn.ci_check("abc:1:success", SHA)["status"] == "non vérifiable"                # préfixe trop court
    assert rn.ci_check("abcdef1:1:failure", SHA)["status"] == "non satisfait"
    assert rn.ci_check("abcdef1-1-success", SHA)["status"] == "non vérifiable"
    assert rn.ci_check(None, SHA)["status"] == "non vérifiable"
    assert rn.ci_check(CI_OK, None)["status"] == "non vérifiable"


def test_arbitration_e_stability_publishes_individual_gaps():
    a, b = _seed(m04=0.10, m7=0.10), _seed(m04=0.10, m7=0.104)
    c6 = rn.criteria({"long": [a, b], "court": [_seed()]}, None)["6_stabilite"]
    g = c6["by_company"]["long"]
    assert g["seed_gaps"] == [pytest.approx(0.0), pytest.approx(0.04)]
    assert g["gap"] == pytest.approx(0.002 / 0.10)                     # formule gelée sur les moyennes
    assert c6["status"] == "satisfait"


def test_arbitration_a_unfavourable_seed_is_never_excluded():
    good, bad = _seed(m04=0.10), _seed(m04=0.20)                       # moyenne 0,15 > L00 0,12
    c1 = rn.criteria({"long": [good, bad], "court": [_seed()]}, None)["1_non_regression"]["by_company"]["long"]
    assert c1["m04"] == pytest.approx(0.15) and c1["status"] == "non satisfait"
    assert c1["seeds_weekly_WAPE"]["m04"] == [0.10, 0.20]


def test_arbitration_f_tree_memory_is_used_for_resources():
    s = _seed(rss=400.0)
    s["resources"][7]["peak_rss_tree_mib"] = 1100.0                    # un processus fils au-delà de 1 Gio
    assert rn.criteria({"long": [s], "court": [_seed()]}, None)["7_ressources"]["status"] == "non satisfait"
    s = _seed()
    s["resources"][42]["peak_rss_tree_mib"] = None                     # mesure indisponible
    assert rn.criteria({"long": [s], "court": [_seed()]}, None)["7_ressources"]["status"] == "non vérifiable"


def test_tree_sampler_sees_children_and_grandchildren():
    import subprocess
    import time
    code = ("import subprocess, sys, time; "
            "p = subprocess.Popen([sys.executable, '-c', 'b = bytearray(60 * 2**20); import time; time.sleep(3)']); "
            "time.sleep(3.2); p.wait()")
    proc = subprocess.Popen([sys.executable, "-c", code])
    sampler = rn.TreeSampler(proc.pid, period=0.1).start()
    time.sleep(2.0)
    rep = sampler.stop()
    proc.wait(timeout=30)
    assert rep["samples"] > 3 and rep["processes"] >= 2, rep          # lanceur éventuel + enfant + petit-enfant
    assert rep["sum_of_peaks_mib"] >= 60, rep                          # tampon de 60 Mio du petit-enfant compté


def test_l00_reference_is_checked_against_commit_3b1f1b7(monkeypatch):
    import subprocess
    import types
    real = subprocess.run(["git", "rev-parse", "--verify", "-q", rn.L00_COMMIT + "^{commit}"], cwd=ROOT,
                          capture_output=True, text=True)
    if real.returncode == 0:                            # historique complet : vrai commit 3b1f1b7
        full = real.stdout.strip()
    else:                                               # clone superficiel (CI) : rev-parse simulé, même logique
        full = rn.L00_COMMIT + "4a3eb5e569c7eb7fceaddbdfd8eb90138"
        monkeypatch.setattr(rn.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=full + "\n"))
    assert full.startswith(rn.L00_COMMIT) and len(full) == 40
    assert rn.verify_l00_source({"commit": full, "archive_sha256": "x"})
    assert rn.verify_l00_source({"commit": full, "archive_sha256": "x"}, "x")
    assert not rn.verify_l00_source({"commit": full, "archive_sha256": "x"}, "y")
    assert not rn.verify_l00_source({"commit": "0" * 40})
    assert not rn.verify_l00_source({"commit": rn.L00_COMMIT})                    # commit abrégé refusé


def test_checkpoint_keeps_partial_evidence(tmp_path):
    s = _seed()
    out = tmp_path / "res.json"
    rn.checkpoint(tmp_path, out, {"jeu": "dev"}, {"long": [s]}, "long graine 1/5 analysée")
    full = json.loads((tmp_path / "partiel.json").read_text(encoding="utf-8"))
    light = json.loads((tmp_path / "res.partiel.json").read_text(encoding="utf-8"))
    assert full["progress"].startswith("long graine 1/5") and "PARTIEL" in full["status"]
    assert len(full["per_company_seed"]["long"][0]["interval_rows"]["m04"]["y"]) == 300
    assert "m04" not in light["per_company_seed"]["long"][0]["interval_rows"]
    assert "m04" in s["interval_rows"]                                 # l'état en mémoire n'est pas altéré


def test_reference_time_is_read_from_the_frozen_l00_benchmark():
    assert rn.reference_seconds_l00() == pytest.approx(254.3, abs=0.1)


def test_peak_rss_is_really_measured_on_this_platform():
    """Essai L10 : sous Windows, la mesure échouait en silence (critère 7 « non vérifiable »)."""
    v = rn._peak_rss_mib()
    assert v is not None and v > 1.0
