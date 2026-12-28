"""M05-L10-BIS §10 — runner L11 : règles de décision sur des résultats FICTIFS calculés à la main (limites exactes),
refus d'ouverture, sceau, reprise sans recalcul, incidents. Aucune graine finale n'est générée ni lue ici."""
from __future__ import annotations

import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(ROOT / "tests" / "performance"))
import runner_m05_l11 as R  # noqa: E402

SEEDS = list(range(1, 11))          # étiquettes fictives : aucune graine réelle n'est utilisée par les règles


def blk(sat=0.97, adm=True, a=3, complets=25, share=0.90, freq=0.01, dur=1.0):
    return {"admissibilite": {"admissible": adm}, "metriques": {
        "taux_satisfaction_quantites": {"valeur": sat}, "frequence_rupture": {"valeur": freq},
        "duree_moyenne_rupture": {"valeur": dur}}, "comptes": {"commandes_executees": {"horizon_A": a}},
        "cycles": {"complets": complets, "part_sans_rupture": share if complets else None}}


def unit(ref=None, fb=None):
    return {"configurations": {"H_F0": ref or blk(), "repli_F0": fb or blk(sat=0.96, a=0)}}


def pop(**over):
    """Dix unités conformes ; `over[i]` remplace l'unité de la graine i."""
    return {s: over.get(f"s{s}", unit()) for s in SEEDS}


# ----------------------------------------------------------------------------------- P-SIMPLIFIÉ : verdicts
def test_all_conform_confirms_reference():
    v = R.verdict_simplifie("supermarche", pop())
    assert v["verdict"] == "reference_confirmee" and v["service"]["graines_au_dessus_seuil_moins_1pt"] == 10


@pytest.mark.parametrize("n_low, expected", [(1, "reference_confirmee"), (2, "aucune_politique_recommandable")])
def test_stability_boundary_9_and_8_of_10(n_low, expected):
    # moyenne et médiane restent ≥ 0,95 ; n_low graines à 0,939 (< seuil − 1 pt = 0,94) : 9/10 passe, 8/10 échoue
    over = {f"s{s}": unit(ref=blk(sat=0.939)) for s in SEEDS[:n_low]}
    for s in SEEDS[n_low:]:
        over[f"s{s}"] = unit(ref=blk(sat=0.99))
    v = R.verdict_simplifie("supermarche", pop(**over))
    assert v["verdict"] == expected
    assert v["service"]["graines_au_dessus_seuil_moins_1pt"] == 10 - n_low


def test_exactly_threshold_minus_one_point_counts_as_stable():
    over = {f"s{s}": unit(ref=blk(sat=0.94)) for s in SEEDS[:2]}
    over.update({f"s{s}": unit(ref=blk(sat=0.99)) for s in SEEDS[2:]})
    v = R.verdict_simplifie("supermarche", pop(**over))
    assert v["verdict"] == "reference_confirmee" and v["service"]["graines_au_dessus_seuil_moins_1pt"] == 10


def test_mean_below_threshold_fails_even_if_stable():
    v = R.verdict_simplifie("supermarche", {s: unit(ref=blk(sat=0.945)) for s in SEEDS})
    assert v["verdict"] == "aucune_politique_recommandable" and "service" in v["motif"]


def test_pieces_threshold_090_and_human_review_always():
    v = R.verdict_simplifie("pieces", {s: unit(ref=blk(sat=0.905), fb=blk(sat=0.90, a=0)) for s in SEEDS})
    assert v["verdict"] == "reference_confirmee" and v["revue_humaine_obligatoire"]
    v = R.verdict_simplifie("pieces", {s: unit(ref=blk(sat=0.89)) for s in SEEDS})
    assert v["verdict"] == "aucune_politique_recommandable" and v["revue_humaine_obligatoire"]


def test_no_a_on_one_seed_is_not_recommendable():
    v = R.verdict_simplifie("supermarche", pop(s4=unit(ref=blk(a=0))))
    assert v["verdict"] == "aucune_politique_recommandable" and v["graines"] == [4]


def test_conservation_break_or_inadmissible_comparator():
    v = R.verdict_simplifie("supermarche", pop(s7=unit(ref=blk(adm=False))))
    assert v["verdict"] == "aucune_politique_recommandable" and v["graines"] == [7]
    v = R.verdict_simplifie("supermarche", pop(s2=unit(fb=blk(adm=False, a=0))))
    assert v["verdict"] == "aucune_politique_recommandable" and v["graines"] == [2]


def test_service_conform_but_cycles_insufficient():
    over = {f"s{s}": unit(ref=blk(complets=19)) for s in SEEDS[:2]}         # 8 évaluables
    v = R.verdict_simplifie("supermarche", pop(**over))
    assert v["verdict"] == "donnees_insuffisantes" and v["cycles"]["graines_evaluables"] == 8
    over = {"s1": unit(ref=blk(complets=19))}                                 # 9 évaluables : suffisant
    assert R.verdict_simplifie("supermarche", pop(**over))["verdict"] == "reference_confirmee"


def test_cycles_measured_below_085_is_negative_not_insufficient():
    v = R.verdict_simplifie("supermarche", {s: unit(ref=blk(share=0.84)) for s in SEEDS})
    assert v["verdict"] == "aucune_politique_recommandable" and "0,85" in v["motif"]
    v = R.verdict_simplifie("supermarche", {s: unit(ref=blk(share=0.85)) for s in SEEDS})
    assert v["verdict"] == "reference_confirmee"


def test_unmeasurable_satisfaction_is_never_a_success():
    over = {f"s{s}": unit(ref=blk(sat=None)) for s in SEEDS[:2]}
    v = R.verdict_simplifie("supermarche", pop(**over))
    assert v["verdict"] == "donnees_insuffisantes" and v["service"]["n"] == 8
    v = R.verdict_simplifie("supermarche", pop(s1=unit(ref=blk(sat=None))))
    assert v["verdict"] == "reference_confirmee" and v["service"]["graines_au_dessus_seuil_moins_1pt"] == 9


def test_worse_than_fallback_only_is_conditional():
    v = R.verdict_simplifie("supermarche", {s: unit(ref=blk(sat=0.96), fb=blk(sat=0.975, a=0)) for s in SEEDS})
    assert v["verdict"] == "simulation_conditionnelle_seulement"
    v = R.verdict_simplifie("supermarche", {s: unit(ref=blk(sat=0.96), fb=blk(sat=0.9699, a=0)) for s in SEEDS})
    assert v["verdict"] == "reference_confirmee"          # −0,99 point : au-dessus de la limite
    v = R.verdict_simplifie("supermarche", {s: unit(ref=blk(sat=0.96), fb=blk(sat=0.9701, a=0)) for s in SEEDS})
    assert v["verdict"] == "simulation_conditionnelle_seulement"      # −1,01 point (−1 exact : non représentable)


def test_missing_result_is_inconclusive_and_order_is_respected():
    p = pop(s5=None, s6=unit(ref=blk(adm=False)))
    v = R.verdict_simplifie("supermarche", p)
    assert v["verdict"] == "non_concluant" and v["graines_absentes"] == [5]    # R0 avant R1
    v = R.verdict_simplifie("supermarche", {s: unit() for s in SEEDS[:9]})
    assert v["verdict"] == "non_concluant"


def test_global_recommendation_and_limited_qualification():
    vs = {c: {"verdict": "reference_confirmee"} for c in R.COMPANIES}
    assert R.recommandation_globale(vs)["no_go"] == []
    assert "confirmée pour les six" in R.recommandation_globale(vs)["globale"]
    vs["ecommerce"] = {"verdict": "aucune_politique_recommandable"}
    g = R.recommandation_globale(vs)
    assert g["globale"] == "aucune recommandation globale" and g["no_go"] == ["ecommerce"]
    assert len(g["qualification_limitee"]) == 5                       # le NO GO n'invalide pas les autres


# --------------------------------------------------------------------------------------- P-RÉEL : transfert
def tunit(t2=None, t1=None, t0=None):
    return {"configurations": {"T0": t0 or blk(sat=0.96, a=0), "T1": t1 or blk(), "T2": t2 or blk()}}


def test_transfer_confirmed_rejected_not_demonstrated():
    assert R.verdict_transfert({s: tunit() for s in SEEDS})["verdict"] == "transfert_confirme"
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 3: tunit(t2=blk(sat=0.949))})
    assert v["verdict"] == "transfert_rejete" and v["graines"] == [3]                 # règle 2
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 3: tunit(t1=blk(sat=0.995), t2=blk(sat=0.974))})
    assert v["verdict"] == "transfert_rejete"                                         # veto −2,1 pts
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 3: tunit(t1=blk(sat=0.98), t2=blk(sat=0.974))})
    assert v["verdict"] == "transfert_non_demontre"                                   # −0,6 pt : règle 4
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 9: tunit(t2=blk(a=0))})
    assert v["verdict"] == "transfert_non_demontre" and v["graines"] == [9]           # règle 5
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 9: tunit(t2=blk(complets=3))})
    assert v["verdict"] == "transfert_confirme"                                       # 6 notée seulement
    assert v["par_graine"][9]["6_cycles"] == "donnees_insuffisantes"


def test_transfer_refused_chain_or_missing_unit():
    p = {s: tunit() for s in SEEDS}
    p[2] = {"configurations": {"T0": blk(), "T1": blk(), "T2": {"refus": "M04 : job en échec"}}}
    assert R.verdict_transfert(p)["verdict"] == "transfert_rejete"
    p[2] = None
    assert R.verdict_transfert(p)["verdict"] == "non_concluant"


# ------------------------------------------------------------------------------------ refus d'ouverture
HEAD = "a" * 40


def test_authorization_requires_env_date_and_sha():
    env = {R.AUTH_ENV: "1"}
    today = datetime.date.today().isoformat()
    assert R.check_authorization(f"{today} propriétaire : ouverture L11 au SHA {HEAD[:9]}", HEAD, env) == today
    for text, e in [(f"{today} {HEAD[:9]}", {}), (None, env), (f"ouverture au SHA {HEAD[:9]}", env),
                    (f"{today} ouverture au SHA bbbbbbb", env), (f"2026-13-40 {HEAD[:9]}", env),
                    (f"{(datetime.date.today() + datetime.timedelta(days=2)).isoformat()} {HEAD[:9]}", env)]:
        with pytest.raises(R.Refus):
            R.check_authorization(text, HEAD, e)


def test_ci_evidence_must_be_success_on_exact_sha():
    assert R.check_ci(f"{HEAD[:12]}:123:success", HEAD)["run_id"] == "123"
    for ev in (None, "x", f"{'b' * 12}:1:success", f"{HEAD[:12]}:1:failure", f"{HEAD[:12]}::success"):
        with pytest.raises(R.Refus):
            R.check_ci(ev, HEAD)
    with pytest.raises(R.Refus):
        R.check_ci(f"{HEAD[:12]}:1:success", HEAD, lambda rid: {"headSha": "c" * 40, "conclusion": "success"})
    assert R.check_ci(f"{HEAD[:12]}:1:success", HEAD,
                      lambda rid: {"headSha": HEAD, "conclusion": "success"})["recoupee"]


def test_tree_sha_and_frozen_protocol():
    R.check_tree(HEAD, HEAD[:8], "", "x " + R.FROZEN_MARK)
    for sha, dirty, text in [("b" * 8, "", R.FROZEN_MARK), (HEAD[:8], " M src/x.py", R.FROZEN_MARK),
                             (HEAD[:8], "", "Statut : proposé"), (None, "", R.FROZEN_MARK)]:
        with pytest.raises(R.Refus):
            R.check_tree(HEAD, sha, dirty, text)
    assert R.FROZEN_MARK not in (ROOT / R.PROTOCOL).read_text(encoding="utf-8")   # aujourd'hui : refus garanti


def test_forbidden_seeds_are_refused():
    with pytest.raises(R.Refus):
        R.check_seeds([52001], "essai")
    with pytest.raises(R.Refus):
        R.check_seeds([R.TRIAL_SEED], "ouverture")
    with pytest.raises(R.Refus):
        R.check_seeds([R.FINAL_SEEDS[0]], "essai")
    with pytest.raises(R.Refus):
        R.main(["unite", "--population", "simplifie", "--seed", "50599", "--company", "supermarche",
                "--path", "x.json"])
    R.check_seeds([R.TRIAL_SEED], "essai")


def test_second_opening_and_resume_rules(tmp_path):
    dig = {"_ensemble": "d1"}
    assert R.check_seal(tmp_path, HEAD, dig, reprise=False) is None
    with pytest.raises(R.Refus):
        R.check_seal(tmp_path, HEAD, dig, reprise=True)                         # rien à reprendre
    R.save_once(tmp_path / R.SEAL_NAME, {"ouvert_le": "2026-12-30", "sha": HEAD, "configuration": dig})
    with pytest.raises(R.Refus):
        R.check_seal(tmp_path, HEAD, dig, reprise=False)                        # deuxième ouverture
    assert R.check_seal(tmp_path, HEAD, dig, reprise=True)["sha"] == HEAD
    with pytest.raises(R.Refus):
        R.check_seal(tmp_path, "b" * 40, dig, reprise=True)                     # autre SHA
    with pytest.raises(R.Refus):
        R.check_seal(tmp_path, HEAD, {"_ensemble": "d2"}, reprise=True)         # configuration modifiée
    with pytest.raises(R.Refus):
        R.save_once(tmp_path / R.SEAL_NAME, {})                                 # jamais écrasé


def test_config_digest_covers_runner_and_protocols():
    d = R.config_digest()
    assert {R.PROTOCOL, R.RUNNER, "tests/performance/experiment_m05_l08b.py",
            "tests/performance/transfer_m05_l09.py"} <= set(d)
    assert re.fullmatch(r"[0-9a-f]{64}", d["_ensemble"])


# ---------------------------------------------------------------------- reprise sans recalcul, incidents
class Interrupted(BaseException):
    """Arrêt brutal simulé (coupure, Ctrl+C) : jamais intercepté par le runner."""


def test_interruption_resume_without_recompute_and_incident_never_relaunched(tmp_path):
    calls, stop = [], {"done": False}

    def spawn(u, path):
        calls.append(u["fichier"])
        if u["entreprise"] == "ecommerce":
            return 1                                       # incident : aucun fichier écrit
        if len(calls) == 4 and not stop["done"]:
            stop["done"] = True
            raise Interrupted                              # interruption brutale au milieu de la 4e unité
        R.save_once(path, unit())
        return 0
    seeds = [R.TRIAL_SEED]
    with pytest.raises(Interrupted):
        R.run_units(tmp_path, seeds, None, ram=lambda: 8.0, spawn=spawn)
    assert calls == ["simplifie/50586/supermarche.json", "simplifie/50586/ecommerce.json",
                     "simplifie/50586/reseau.json", "simplifie/50586/fournisseur_variable.json"]
    first = (tmp_path / "simplifie/50586/supermarche.json").stat().st_mtime_ns
    calls.clear()
    code = R.run_units(tmp_path, seeds, None, ram=lambda: 8.0, spawn=spawn)
    assert code == 0
    # repris à l'unité interrompue ; ni l'unité terminée ni l'unité en incident ne sont relancées
    assert calls == ["simplifie/50586/fournisseur_variable.json", "simplifie/50586/perissables.json",
                     "simplifie/50586/pieces.json", "reel/50586/T0_T1_T2.json"]
    assert (tmp_path / "simplifie/50586/supermarche.json").stat().st_mtime_ns == first
    v = R.analyse(tmp_path, seeds, 1)
    assert v["moteur_simplifie"]["ecommerce"]["verdict"] == "non_concluant"
    assert len(v["incidents"]) == 1


def test_resource_guard_stops_before_unit(tmp_path):
    code = R.run_units(tmp_path, [R.TRIAL_SEED], None, ram=lambda: 1.5,
                       spawn=lambda u, p: pytest.fail("aucune unité sous le seuil de RAM"))
    assert code == 2 and R.read_journal(tmp_path)[0]["evenement"] == "arret_ressources"


def test_trial_refuses_output_inside_repository():
    with pytest.raises(R.Refus):
        R.cmd_essai(ROOT / "docs" / "module_05" / "benchmark" / "l11_essai", 30)


# ---------------------------------------------------------------------------------- scellement M05 (§7.2)
def test_m05_l11_seeds_sealed():
    """Les graines finales M05 ne sont citées dans aucun fichier de code suivi, sauf le runner (qui les refuse sans
    autorisation) ; aucune graine finale M04 n'apparaît dans le runner M05."""
    pat = re.compile(r"(?<!\d)950(?:0[1-9]|10)(?!\d)")
    files = subprocess.run(["git", "ls-files", "src", "tests", "configs", "scripts"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    hits = [f for f in files if f.endswith((".py", ".yaml", ".yml", ".json", ".mjs", ".js", ".ps1"))
            and f != R.RUNNER and pat.search((ROOT / f).read_text(encoding="utf-8", errors="replace"))]
    assert hits == []
    src = (ROOT / R.RUNNER).read_text(encoding="utf-8")
    forbidden = r"(?<!\d)(?:9100[1-5]|33201|520(?:0[1-9]|1\d|20))(?!\d)"
    seal_literal = f"range({R.FINAL_SEEDS[0]}, {R.FINAL_SEEDS[-1] + 1})"      # jamais écrit en clair ici
    assert seal_literal in src and not re.search(forbidden, src)
    assert R.TRIAL_SEED not in R.FINAL_SEEDS and len(set(R.FINAL_SEEDS)) == 10
    assert not (ROOT / "docs" / "module_05" / "benchmark" / "l11" / R.SEAL_NAME).exists()


def test_rules_are_the_frozen_ones():
    """Seuils recopiés de L08-B / L09-A, jamais réglés ici (la proportion 9/10 est celle du protocole proposé)."""
    import experiment_m05_l08b as XB
    assert R.COMPANIES == XB.COMPANIES and R.MIN_CYCLES == XB.MIN_CYCLES
    assert R.CYCLE_MIN_SHARE == XB.CYCLE_MIN_SHARE and R.MIN_SEEDS == 9
    doc = (ROOT / R.PROTOCOL).read_text(encoding="utf-8")
    assert "≥ 9 graines" in doc and json.dumps(R.FINAL_SEEDS[0]) in doc
