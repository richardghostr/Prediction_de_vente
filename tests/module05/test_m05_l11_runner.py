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


def test_rule_6_is_published_apart_and_never_validates_insufficient_cycles():
    """L09-A §5 : verdict sur 1-5, règle 6 notée. L11 garde cette distinction ; une insuffisance de cycles n'est
    jamais une validation du service sur les cycles."""
    v = R.verdict_transfert({s: tunit() for s in SEEDS})
    assert v["verdict"] == "transfert_confirme" and v["service_cycles"]["statut"] == "qualifie"
    assert "DESCRIPTIVE" in v["portee"]
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 4: tunit(t2=blk(complets=19))})
    assert v["verdict"] == "transfert_confirme"
    assert v["service_cycles"]["statut"] == "insuffisamment_documente"
    assert v["service_cycles"]["graines_insuffisantes_ou_non_mesurables"] == 1
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 4: tunit(t2=blk(share=0.849))})
    assert v["verdict"] == "transfert_confirme" and v["service_cycles"]["statut"] == "non_qualifie"
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 4: tunit(t2=blk(share=0.85))})
    assert v["service_cycles"]["statut"] == "qualifie"                                # limite incluse
    v = R.verdict_transfert({**{s: tunit() for s in SEEDS}, 4: None})
    assert v["verdict"] == "non_concluant" and v["service_cycles"]["statut"] == "insuffisamment_documente"


# ------------------------------------------------------------------------------------ refus d'ouverture
HEAD = "a" * 40
TODAY = datetime.date.today().isoformat()
ENV = {R.AUTH_ENV: "1"}
F = R.FINAL_SEEDS                    # jamais écrites en clair (test de scellement)


def test_authorization_requires_env_date_and_sha():
    today = TODAY
    assert R.check_authorization(f"{today} propriétaire : ouverture L11 au SHA {HEAD[:9]}", HEAD, ENV) == today
    for text, e in [(f"{today} {HEAD[:9]}", {}), (None, ENV), (f"ouverture au SHA {HEAD[:9]}", ENV),
                    (f"{today} ouverture au SHA bbbbbbb", ENV), (f"2026-13-40 {HEAD[:9]}", ENV),
                    (f"{(datetime.date.today() + datetime.timedelta(days=2)).isoformat()} {HEAD[:9]}", ENV)]:
        with pytest.raises(R.Refus):
            R.check_authorization(text, HEAD, e)


def _run(**over):
    run = {"url": f"https://github.com/{R.REPO}/actions/runs/123", "headSha": HEAD, "workflowName": "CI",
           "status": "completed", "conclusion": "success",
           "jobs": [{"name": n, "conclusion": "success"} for n in R.REQUIRED_CHECKS[:-1]]}
    run.update(over)
    return lambda rid: run


def _checks(*extra, drop=None):
    cs = [{"name": n, "status": "completed", "conclusion": "success", "started_at": "2026-12-28T10:00:00Z"}
          for n in R.REQUIRED_CHECKS if n != drop]
    return lambda sha: cs + list(extra)


def test_ci_is_read_from_github_repo_sha_workflow_and_required_checks():
    ok = R.check_ci("123", HEAD, _run(), _checks())
    assert ok["depot"] == R.REPO and ok["sha"] == HEAD and ok["controles"] == list(R.REQUIRED_CHECKS)
    bad = [("123", HEAD, _run(url="https://github.com/autre/depot/actions/runs/123"), _checks()),
           ("123", HEAD, _run(headSha="b" * 40), _checks()),
           ("123", HEAD[:12], _run(), _checks()),
           ("123", HEAD, _run(workflowName="Autre"), _checks()),
           ("123", HEAD, _run(status="in_progress", conclusion=""), _checks()),
           ("123", HEAD, _run(conclusion="failure"), _checks()),
           ("123", HEAD, _run(jobs=[]), _checks()),
           ("123", HEAD, _run(), _checks(drop="GitGuardian Security Checks")),
           ("123", HEAD, _run(), _checks({"name": "test", "status": "completed", "conclusion": "failure",
                                          "started_at": "2026-12-28T11:00:00Z"})),
           ("abc", HEAD, _run(), _checks()), (None, HEAD, _run(), _checks())]
    for args in bad:
        with pytest.raises(R.Refus):
            R.check_ci(*args)
    # une relance réussie APRÈS un échec est acceptée (dernière exécution de chaque contrôle)
    old_fail = {"name": "test", "status": "completed", "conclusion": "failure", "started_at": "2026-12-28T09:00:00Z"}
    assert R.check_ci("123", HEAD, _run(), _checks(old_fail))["run_id"] == "123"


def test_tree_sha_and_frozen_protocol():
    R.check_tree(HEAD, HEAD, "", "x " + R.FROZEN_MARK)
    for sha, dirty, text in [("b" * 40, "", R.FROZEN_MARK), (HEAD, " M src/x.py", R.FROZEN_MARK),
                             (HEAD, "", "Statut : proposé"), (None, "", R.FROZEN_MARK),
                             (HEAD[:8], "", R.FROZEN_MARK)]:
        with pytest.raises(R.Refus):
            R.check_tree(HEAD, sha, dirty, text)
    status = [ln for ln in (ROOT / R.PROTOCOL).read_text(encoding="utf-8").splitlines() if ln.startswith("Statut :")]
    assert len(status) == 1 and (status[0].startswith(R.FROZEN_MARK) or "candidat au gel" in status[0])


def test_resources_unmeasurable_or_low_are_refused():
    assert R.check_resources(2.0, {"d": 2.0})["ram_libre_gio"] == 2.0
    for ram, disk in [(None, 50.0), (1.99, 50.0), (8.0, None), (8.0, 1.99)]:
        with pytest.raises(R.Refus):
            R.check_resources(ram, {"d": disk})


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


def test_config_digest_covers_runner_and_protocols():
    d = R.config_digest()
    assert {R.PROTOCOL, R.RUNNER, "tests/performance/experiment_m05_l08b.py",
            "tests/performance/transfer_m05_l09.py"} <= set(d)
    assert re.fullmatch(r"[0-9a-f]{64}", d["_ensemble"])


# ------------------------------------------------------------------------- campagne : doublures d'ouverture
def coherent(u):
    """Résultat d'unité fictif, valide pour le plan (aucune donnée générée)."""
    cf = ({"H_F0": blk(), "repli_F0": blk(sat=0.96, a=0)} if u["population"] == "simplifie"
          else {"T0": blk(sat=0.96, a=0), "T1": blk(), "T2": blk()})
    return {"graine": u["graine"], "entreprise": u["entreprise"], "configurations": cf}


class Interrupted(BaseException):
    """Arrêt brutal simulé (coupure, Ctrl+C) : jamais intercepté par le runner."""


class FakeDeps(R.Deps):
    def __init__(self, tmp, **kw):
        super().__init__(out=tmp / "l11", marker=tmp / "hors_depot" / "marqueur.json", env=dict(ENV))
        self.v = {"head": HEAD, "dirty": "", "proto": "x " + R.FROZEN_MARK, "digest": {"_ensemble": "d1"},
                  "history": "", "ram": 8.0, "disk": 50.0, "fail": (), "stop_after": None}
        self.v.update(kw)
        self.calls = []

    def head(self):
        return self.v["head"]

    def dirty(self):
        return self.v["dirty"]

    def protocol_text(self):
        return self.v["proto"]

    def digest(self):
        return self.v["digest"]

    def history(self):
        return self.v["history"]

    def ci(self, run_id, head):
        return {"run_id": run_id, "sha": head}

    def ram(self):
        return self.v["ram"]

    def disks(self):
        return {"d": self.v["disk"]}

    def spawn(self):
        def go(u, path):
            assert (self.out / R.SEAL_NAME).exists() and self.marker.exists()       # scellé AVANT toute unité
            assert json.loads((self.out / R.LOCK_NAME).read_text(encoding="utf-8"))["pid"] > 0
            if self.v["stop_after"] is not None and len(self.calls) == self.v["stop_after"]:
                raise Interrupted
            self.calls.append(u["fichier"])
            if u["fichier"] in self.v["fail"]:
                return 1
            R.save_once(path, coherent(u))
            return 0
        return go


def opening(d, reprise=False):
    return R.open_campaign(f"{TODAY} propriétaire : ouverture au SHA {HEAD}", HEAD, "123", reprise, d)


def test_full_campaign_seals_before_units_releases_lock_and_publishes_final_analysis(tmp_path):
    d = FakeDeps(tmp_path)
    assert opening(d) == 0 and len(d.calls) == 70
    seal = json.loads((d.out / R.SEAL_NAME).read_text(encoding="utf-8"))
    assert seal["sha"] == HEAD and len(seal["plan"]) == 70 and seal["configuration"] == {"_ensemble": "d1"}
    assert json.loads(d.marker.read_text(encoding="utf-8"))["campagne"] == seal["campagne"]
    assert not (d.out / R.LOCK_NAME).exists()
    rep = R.analyse(d.out, R.FINAL_SEEDS, 10)
    assert rep["campagne"]["etat"] == "termine"
    assert R.publish_analysis(d.out, rep).name == "analyse.json"
    with pytest.raises(R.Refus):
        R.publish_analysis(d.out, rep)                                              # définitive : écrite une fois


def test_second_campaign_refused_even_elsewhere_or_after_reset(tmp_path):
    d = FakeDeps(tmp_path)
    opening(d)
    with pytest.raises(R.Refus):
        opening(d)                                                                   # deuxième ouverture
    other = FakeDeps(tmp_path / "ailleurs")
    other.marker = d.marker
    with pytest.raises(R.Refus):
        opening(other)                                                               # autre dossier, même marqueur
    with pytest.raises(R.Refus):
        opening(FakeDeps(tmp_path / "neuf", history="abc123"))                       # sceau dans l'historique Git
    (d.out / R.SEAL_NAME).unlink()
    with pytest.raises(R.Refus):
        opening(d)                                                                   # réinitialisation : marqueur
    with pytest.raises(R.Refus):
        opening(d, reprise=True)                                                     # reprise sans sceau


def test_simultaneous_openings_or_resumes_are_refused(tmp_path):
    d = FakeDeps(tmp_path)
    d.out.mkdir(parents=True)
    R.create_exclusive(d.out / R.LOCK_NAME, {"pid": __import__("os").getpid()})      # processus vivant
    for rep in (False, True):
        with pytest.raises(R.Refus, match="déjà en cours"):
            opening(d, reprise=rep)
    assert not (d.out / R.SEAL_NAME).exists() and not d.marker.exists()
    # verrou orphelin : un seul preneur (renommage atomique), puis création exclusive
    lock = R.acquire_lock(tmp_path / "x", pid=1, alive=lambda p: False)
    with pytest.raises(R.Refus):
        R.acquire_lock(tmp_path / "x", pid=2, alive=lambda p: True)
    R.release_lock(tmp_path / "x", pid=1)
    assert not lock.exists()
    R.create_exclusive(tmp_path / "x" / R.LOCK_NAME, {"pid": 999})
    assert R.acquire_lock(tmp_path / "x", pid=3, alive=lambda p: False).exists()
    assert list((tmp_path / "x").glob(R.LOCK_NAME + ".orphelin-*"))


def test_interruption_then_resume_without_recompute_and_provisional_analysis(tmp_path):
    d = FakeDeps(tmp_path, stop_after=5)
    with pytest.raises(Interrupted):
        opening(d)
    assert len(d.calls) == 5 and not (d.out / R.LOCK_NAME).exists()
    rep = R.analyse(d.out, R.FINAL_SEEDS, 10)
    assert rep["campagne"]["etat"] == "interrompu" and rep["campagne"]["restantes"] == 65
    p = R.publish_analysis(d.out, rep)
    assert p.name == "analyse_provisoire.json" and not (d.out / "analyse.json").exists()     # rien de figé
    assert R.analyse(d.out, R.FINAL_SEEDS, 10, lock_held=True)["campagne"]["etat"] == "en_cours"
    done = {f: (d.out / f).stat().st_mtime_ns for f in d.calls}
    with pytest.raises(R.Refus):
        opening(FakeDeps(tmp_path, head="b" * 40), reprise=True)                    # changement de code
    changed = FakeDeps(tmp_path, digest={"_ensemble": "d2"})
    with pytest.raises(R.Refus):
        opening(changed, reprise=True)                                               # configuration modifiée
    d2 = FakeDeps(tmp_path)
    assert opening(d2, reprise=True) == 0
    assert len(d2.calls) == 65 and not set(d2.calls) & set(done)                    # aucun recalcul, aucun doublon
    assert all((d.out / f).stat().st_mtime_ns == t for f, t in done.items())
    assert R.analyse(d.out, R.FINAL_SEEDS, 10)["campagne"]["etat"] == "termine"


def test_incident_never_relaunched_and_campaign_non_conclusive(tmp_path):
    bad = f"simplifie/{F[2]}/ecommerce.json"
    d = FakeDeps(tmp_path, fail=(bad,))
    assert opening(d) == 1
    d2 = FakeDeps(tmp_path)
    assert opening(d2, reprise=True) == 0 and d2.calls == []
    rep = R.analyse(d.out, R.FINAL_SEEDS, 10)
    assert rep["campagne"]["etat"] == "non_concluant" and rep["campagne"]["incidents"] == [bad]
    assert rep["moteur_simplifie"]["ecommerce"]["verdict"] == "non_concluant"
    assert rep["moteur_simplifie"]["supermarche"]["verdict"] == "reference_confirmee"   # les autres continuent


def test_partial_unreadable_or_incoherent_results_are_identified_never_valid(tmp_path):
    out = tmp_path / "l11"
    us = {u["fichier"]: u for u in R.plan(R.FINAL_SEEDS)}
    a, b, c, e = (f"simplifie/{F[0]}/supermarche.json", f"simplifie/{F[0]}/reseau.json",
                  f"simplifie/{F[1]}/pieces.json", f"reel/{F[3]}/T0_T1_T2.json")
    (out / a).parent.mkdir(parents=True)
    (out / a).write_text('{"graine": ' + str(F[0]) + ', "entreprise": "super', encoding="utf-8")      # tronqué
    R.save_once(out / b, {**coherent(us[b]), "graine": F[8]})                                    # incohérent
    (out / c).parent.mkdir(parents=True)
    (out / c).with_suffix(".tmp").write_text("{}", encoding="utf-8")                              # partiel
    R.save_once(out / e, coherent(us[e]))
    assert [R.unit_status(out, us[f])[0] for f in (a, b, c, e)] == ["illisible", "incoherent", "partiel", "ok"]
    assert R.unit_status(out, us[f"reel/{F[4]}/T0_T1_T2.json"])[0] == "absent"
    todo = {u["fichier"] for u in R.pending(out, R.FINAL_SEEDS)}
    assert c in todo and a not in todo and b not in todo           # illisible / incohérent : jamais réécrits
    st = R.campaign_state(out, R.plan(R.FINAL_SEEDS), lock_held=False)
    assert st["anomalies"] == {a: "illisible", b: "incoherent", c: "partiel"} and st["etat"] == "interrompu"
    assert R.load_population(out, [F[0]], "simplifie", "supermarche") == {F[0]: None}


def test_resources_checked_before_opening_and_before_each_unit(tmp_path):
    for i, kw in enumerate(({"ram": None}, {"ram": 1.5}, {"disk": None}, {"disk": 1.0})):
        d = FakeDeps(tmp_path / str(i), **kw)
        with pytest.raises(R.Refus):
            opening(d)
        assert not (d.out / R.SEAL_NAME).exists()
    code = R.run_units(tmp_path / "r", [R.TRIAL_SEED], None, ram=lambda: None,
                       spawn=lambda u, p: pytest.fail("aucune unité sans mesure de RAM"),
                       disks=lambda: {"d": 50.0})
    assert code == 2 and "non mesurable" in R.read_journal(tmp_path / "r")[0]["motif"]


# --------------------------------------------------------------- autorisation DANS le sous-processus d'unité
def _sealed(tmp_path, ppid=4242):
    out, marker = tmp_path / "l11", tmp_path / "hors_depot" / "m.json"
    seal = {"campagne": "c1", "sha": HEAD, "configuration": {"_ensemble": "d1"}, "plan": R.plan(R.FINAL_SEEDS)}
    R.create_exclusive(out / R.SEAL_NAME, seal)
    R.create_exclusive(marker, {"campagne": "c1"})
    R.create_exclusive(out / R.LOCK_NAME, {"pid": ppid})
    base = dict(out=out, marker=marker, campaign="c1", population="simplifie", seed=F[0], company="reseau",
                days=None, path=out / "simplifie" / str(F[0]) / "reseau.json", head=HEAD, dirty="",
                digest={"_ensemble": "d1"}, ppid=ppid, env=dict(ENV))
    return out, base


def test_final_unit_runs_only_inside_its_sealed_campaign(tmp_path):
    out, base = _sealed(tmp_path)
    assert R.authorize_unit(**base)["campagne"] == "c1"
    assert R.authorize_unit(**{**base, "population": "reel", "company": "supermarche", "days": R.REAL_DAYS,
                               "path": out / "reel" / str(F[0]) / "T0_T1_T2.json"})["mode"] == "final"
    negatives = [{"campaign": None}, {"campaign": "c2"}, {"env": {}}, {"head": "b" * 40}, {"dirty": " M x"},
                 {"digest": {"_ensemble": "d2"}}, {"ppid": 1}, {"days": 30},
                 {"company": "supermarche"},                                   # fichier ≠ entreprise : hors plan
                 {"path": tmp_path / "ailleurs" / "simplifie" / str(F[0]) / "reseau.json"},
                 {"population": "reel"}, {"seed": 50599}]
    for over in negatives:
        with pytest.raises(R.Refus):
            R.authorize_unit(**{**base, **over})
    R.save_once(base["path"], {"x": 1})
    with pytest.raises(R.Refus, match="déjà terminée"):
        R.authorize_unit(**base)
    R.journal(out, evenement="incident", fichier=f"simplifie/{F[1]}/reseau.json")
    with pytest.raises(R.Refus, match="incident"):
        R.authorize_unit(**{**base, "seed": F[1], "path": out / "simplifie" / str(F[1]) / "reseau.json"})
    (out / R.SEAL_NAME).unlink()
    with pytest.raises(R.Refus, match="non scellée"):
        R.authorize_unit(**{**base, "seed": F[2], "path": out / "simplifie" / str(F[2]) / "reseau.json"})


def test_unit_command_refuses_final_seed_outside_campaign_before_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "child", lambda *a, **k: pytest.fail("génération lancée hors campagne"))
    monkeypatch.setenv(R.AUTH_ENV, "1")
    with pytest.raises(R.Refus):
        R.main(["unite", "--population", "simplifie", "--seed", str(R.FINAL_SEEDS[0]), "--company", "reseau",
                "--path", str(tmp_path / "simplifie" / str(R.FINAL_SEEDS[0]) / "reseau.json")])


def test_trial_unit_independent_of_any_campaign(tmp_path):
    _, base = _sealed(tmp_path)
    t = {**base, "seed": R.TRIAL_SEED, "campaign": None, "path": tmp_path / "essai" / "x.json", "env": {}}
    assert R.authorize_unit(**t)["mode"] == "essai"
    for over in ({"campaign": "c1"}, {"path": ROOT / "docs" / "x.json"}):
        with pytest.raises(R.Refus):
            R.authorize_unit(**{**t, **over})


def test_trial_refuses_output_inside_repository():
    with pytest.raises(R.Refus):
        R.cmd_essai(ROOT / "docs" / "module_05" / "benchmark" / "l11_essai", 30)


# ---------------------------------------------------------------------------------- scellement M05 (§7.2)
def test_m05_l11_seeds_sealed():
    """Les graines finales M05 ne sont citées dans aucun fichier de code suivi, sauf le runner (qui les refuse sans
    autorisation) ; aucune graine finale M04 n'apparaît dans le runner M05 ; aucune campagne n'est ouverte."""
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
    assert not (R.OUT / R.LOCK_NAME).exists()
    if (R.OUT / R.SEAL_NAME).exists():          # L11 ouverte une fois (28/12/2026), close non concluante (D-M05-108)
        seal = json.loads((R.OUT / R.SEAL_NAME).read_text(encoding="utf-8"))
        rep = json.loads((R.OUT / "analyse.json").read_text(encoding="utf-8"))
        assert seal["sha"] == "8c7c6f25e812297d542062d12dc7d0a9cf94a73a" and len(seal["plan"]) == 70
        assert rep["campagne"]["etat"] == "non_concluant" and rep["campagne"]["unites"] == {"absent": 70}
        assert {v["verdict"] for v in rep["moteur_simplifie"].values()} == {"non_concluant"}
        assert rep["chaine_reelle_supermarche"]["verdict"] == "non_concluant"
    assert R.OUT == ROOT / "docs" / "module_05" / "benchmark" / "l11"


def test_rules_are_the_frozen_ones():
    """Seuils recopiés de L08-B / L09-A, jamais réglés ici (la proportion 9/10 est celle du protocole)."""
    import experiment_m05_l08b as XB
    import transfer_m05_l09 as L9
    assert R.COMPANIES == XB.COMPANIES and R.MIN_CYCLES == XB.MIN_CYCLES
    assert R.CYCLE_MIN_SHARE == XB.CYCLE_MIN_SHARE and R.MIN_SEEDS == 9 and R.REAL_DAYS == L9.DAYS
    assert (R.T_SAT_MIN, R.T_VETO, R.T_D_SAT, R.T_D_FREQ, R.T_D_DUR) == (0.95, -0.02, -0.005, 0.005, 0.5)
    assert R.MIN_FREE_GIB == 2.0
    doc = (ROOT / R.PROTOCOL).read_text(encoding="utf-8")
    assert "≥ 9 graines" in doc and json.dumps(R.FINAL_SEEDS[0]) in doc
