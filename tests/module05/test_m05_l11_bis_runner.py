"""M05-L11-BIS — runner corrigé (STK-25). Tests d'INTÉGRATION avec de véritables sous-processus Python (venv
Windows avec son lanceur, interpréteur direct, Linux), sur la charge FACTICE de la répétition (étiquettes négatives,
dossiers temporaires hors dépôt) ; doublures seulement pour la CI GitHub et les ressources. Aucun générateur
scientifique n'est appelé, aucune graine réelle, réservée ou finale n'est utilisée."""
from __future__ import annotations

import datetime
import inspect
import json
import os
import re
import secrets
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(ROOT / "tests" / "performance"))
import runner_m05_l11 as R  # noqa: E402
import runner_m05_l11_bis as RB  # noqa: E402

EXE = sys.executable
BASE = getattr(sys, "_base_executable", None) or sys.executable
LAUNCHER = os.path.normcase(os.path.abspath(EXE)) != os.path.normcase(os.path.abspath(BASE))
F1 = "simplifie/-1/supermarche.json"
F2 = "simplifie/-1/ecommerce.json"


def _env(extra=None, exe=EXE):
    env = {k: v for k, v in os.environ.items() if k not in (RB.AUTH_ENV, RB.TOKEN_ENV)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if exe != EXE:                                   # interpréteur direct : paquets du venv rendus visibles
        import site
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + site.getsitepackages())
    env.update(extra or {})
    return env


def cli(*args, exe=EXE, extra=None, timeout=300):
    return subprocess.run([exe, "-X", "utf8", str(ROOT / RB.RUNNER), *map(str, args)], cwd=ROOT,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=_env(extra, exe), timeout=timeout)


def controller(*args, exe=EXE):
    return subprocess.Popen([exe, "-X", "utf8", str(ROOT / RB.RUNNER), *map(str, args)], cwd=ROOT,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=_env(None, exe))


def unit_cli(out, u, token=None, campaign="c1", path=None, days="plan", extra=None):
    """Unité lancée comme le ferait le contrôleur (entrée standard = tube ouvert jusqu'à sa fin)."""
    d = u["jours"] if days == "plan" else days
    cmd = [EXE, "-X", "utf8", str(ROOT / RB.RUNNER), "unite", "--population", u["population"], "--seed",
           str(u["graine"]), "--company", u["entreprise"], "--path", str(path or out / u["fichier"])]
    cmd += (["--campagne", campaign] if campaign else []) + (["--days", str(d)] if d else [])
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                             env=_env({**({RB.TOKEN_ENV: token} if token else {}), **(extra or {})}))
        code = p.wait(timeout=120)
        p.stdin.close()
        log.seek(0)
        return code, log.read().decode("utf-8", "replace")


def wait_for(cond, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def events(out, kind=None):
    return [e for e in RB.read_journal(out) if kind is None or e.get("evenement") == kind]


def setup_campaign(tmp_path, n=1):
    """Campagne de répétition scellée, dont le processus de test est le contrôleur (verrou + jeton)."""
    out, token = tmp_path / "camp", secrets.token_hex(16)
    seal = {"campagne": "c1", "nature": "repetition", "sha": RB._git("rev-parse", "HEAD"),
            "configuration": RB.config_digest(), "plan": RB.plan(RB.REHEARSAL_SEEDS[:n])}
    RB.create_exclusive(out / RB.SEAL_NAME, seal)
    RB.create_exclusive(RB.marker_for(out, "repetition"), {"campagne": "c1"})
    RB.acquire_lock(out, token)
    return out, token, seal


# ------------------------------------------------------------------------ STK-25 : reproduction et correction
@pytest.mark.skipif(not LAUNCHER, reason="aucun lanceur intermédiaire (interpréteur direct)")
def test_stk25_launcher_reproduced_with_the_real_venv():
    """Sous le venv Windows, le parent direct d'un sous-processus n'est pas le contrôleur : le contrôle L11
    (`os.getppid()` == détenteur du verrou) refuse donc toute unité ; le runner L11 gelé n'est pas modifié."""
    child_ppid = int(subprocess.run([EXE, "-c", "import os; print(os.getppid())"], capture_output=True,
                                    text=True, check=True).stdout)
    assert child_ppid != os.getpid()
    assert "holder != ppid" in inspect.getsource(R.authorize_unit)            # défaut archivé tel quel
    assert "ppid" not in inspect.getsource(RB.authorize_unit)


@pytest.mark.parametrize("exe", sorted({EXE, BASE}), ids=lambda e: "lanceur_venv" if e == EXE and LAUNCHER
                         else "interpreteur_direct")
def test_rehearsal_nominal_through_real_subprocesses(tmp_path, exe):
    out = tmp_path / "rep"
    r = cli("repetition", "--out", out, "--graines", 1, exe=exe)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(events(out, "unite")) == 7 and not events(out, "incident")
    assert not (out / RB.LOCK_NAME).exists() and not [p for p in (out / RB.STAGING).rglob("*") if p.is_file()]
    seal = json.loads((out / RB.SEAL_NAME).read_text(encoding="utf-8"))
    assert seal["nature"] == "repetition" and len(seal["plan"]) == 7 and "jeton" not in json.dumps(seal)
    r = cli("repetition", "--out", out, "--graines", 1, exe=exe)
    assert r.returncode != 0 and "déjà ouverte" in r.stdout + r.stderr                 # deuxième ouverture
    assert cli("repetition", "--out", out, "--reprise", exe=exe).returncode == 0       # rien à faire
    assert len(events(out, "unite")) == 7                                              # aucun recalcul
    a = cli("analyse", "--out", out, exe=exe)
    assert a.returncode == 0 and json.loads(a.stdout)["etat"] == "termine"
    r = cli("repetition", "--out", out, "--reprise", exe=exe)
    assert r.returncode != 0 and "close" in r.stdout + r.stderr                        # campagne close


# ------------------------------------------------------------------- autorisation DANS le vrai sous-processus
def test_unit_authorization_in_real_subprocess(tmp_path):
    out, token, seal = setup_campaign(tmp_path)
    u1, u2 = seal["plan"][0], seal["plan"][1]
    code, log = unit_cli(out, u1, token)
    assert code == RB.EXIT_OK, log
    assert RB.unit_status(out, u1)[0] == "ok"
    refused = [
        dict(u=u1, token=token),                                         # déjà terminée
        dict(u=u2, token=None),                                          # hors campagne : aucun jeton
        dict(u=u2, token=secrets.token_hex(16)),                         # jeton d'un autre contrôleur
        dict(u=u2, token=token, campaign="c2"),                          # autre campagne
        dict(u=u2, token=token, campaign=None),
        dict(u=u2, token=token, days=30),                                # hors plan (durée)
        dict(u=u2, token=token, path=out / "autre" / "-1" / "ecommerce.json"),          # hors plan (fichier)
        dict(u=u2, token=token, path=tmp_path / "ailleurs" / "simplifie" / "-1" / "ecommerce.json"),  # ailleurs
        dict(u={**u2, "graine": -2, "fichier": "simplifie/-2/ecommerce.json"}, token=token),           # hors plan
        dict(u={**u2, "graine": RB.FINAL_SEEDS[0]}, token=token),       # graine finale hors campagne finale
        dict(u={**u2, "graine": 50599}, token=token),                    # graine consommée
    ]
    for kw in refused:
        code, log = unit_cli(out, **kw)
        assert code == RB.EXIT_REFUS and "refus d'autorisation" in log, (kw, log)
    assert RB.unit_status(out, u2)[0] == "absent" and not (out / "autre").exists()
    RB.journal(out, evenement="incident", fichier=u2["fichier"])
    code, log = unit_cli(out, u2, token)
    assert code == RB.EXIT_REFUS and "incident" in log                                # jamais relancée
    s2 = {**seal, "configuration": {**seal["configuration"], "_ensemble": "0" * 64}}
    (out / RB.SEAL_NAME).unlink()
    RB.create_exclusive(out / RB.SEAL_NAME, s2)
    code, log = unit_cli(out, seal["plan"][2], token)
    assert code == RB.EXIT_REFUS and "configuration" in log                           # configuration modifiée
    RB.release_lock(out, token)
    code, log = unit_cli(out, seal["plan"][3], token)
    assert code == RB.EXIT_REFUS and "verrou" in log                                   # verrou perdu
    dead = subprocess.Popen([EXE, "-c", "pass"])
    dead.wait()
    RB.create_exclusive(out / RB.LOCK_NAME, {"pid": dead.pid, "jeton_sha256": RB._sha(token)})
    (out / RB.SEAL_NAME).unlink()
    RB.create_exclusive(out / RB.SEAL_NAME, seal)
    code, log = unit_cli(out, seal["plan"][3], token)
    assert code == RB.EXIT_REFUS and "arrêté" in log                                   # contrôleur mort


def test_systemic_stop_after_first_structural_refusal(tmp_path):
    """Règle d'arrêt précoce, fixée avant exécution : un refus d'autorisation d'une unité prévue lancée par le
    contrôleur arrête la campagne immédiatement (1 refus, pas 70) ; la campagne est close, jamais reprise."""
    out, token, seal = setup_campaign(tmp_path)
    (out / RB.SEAL_NAME).unlink()
    RB.create_exclusive(out / RB.SEAL_NAME, {**seal, "configuration": {"_ensemble": "0" * 64}})
    code = RB.run_units(out, seal["plan"], "c1", token, ram=lambda: 8.0, disks=lambda: {"d": 50.0})
    assert code == 4
    assert len(events(out, "incident")) == 1 and events(out, "incident")[0]["code"] == RB.EXIT_REFUS
    assert len(events(out, "arret_systemique")) == 1
    st = RB.campaign_state(out, seal["plan"], lock_held=False)
    assert st["etat"] == "non_concluant" and st["arret_systemique"] and st["restantes"] == 6
    RB.release_lock(out, token)
    with pytest.raises(RB.Refus, match="close"):
        RB.check_unique(out, RB.marker_for(out, "repetition"), True, seal["sha"],
                        {"_ensemble": "0" * 64}, lambda: "")


def test_scientific_incident_is_not_systemic_and_never_replayed(tmp_path):
    out = tmp_path / "rep"
    r = cli("repetition", "--out", out, "--graines", 1, "--incident", F2)
    assert r.returncode == 1, r.stdout + r.stderr
    assert len(events(out, "unite")) == 6 and [e["fichier"] for e in events(out, "incident")] == [F2]
    assert not events(out, "arret_systemique")                       # un incident d'unité n'arrête rien
    assert cli("repetition", "--out", out, "--reprise").returncode == 0
    assert len(events(out, "unite")) == 6 and len(events(out, "incident")) == 1     # jamais relancé
    a = cli("analyse", "--out", out)
    assert json.loads(a.stdout)["etat"] == "non_concluant"


def test_concurrent_campaign_refused(tmp_path):
    out = tmp_path / "rep"
    p = controller("repetition", "--out", out, "--graines", 1, "--duree", 1.5)
    try:
        assert wait_for(lambda: (out / RB.LOCK_NAME).exists() and (out / RB.SEAL_NAME).exists())
        for args in (("repetition", "--out", out, "--graines", 1), ("repetition", "--out", out, "--reprise")):
            r = cli(*args)
            assert r.returncode != 0 and "déjà" in r.stdout + r.stderr
    finally:
        assert p.wait(timeout=120) == 0
    assert len(events(out, "unite")) == 7 and not events(out, "incident")


def test_lock_lost_during_a_unit_publishes_nothing(tmp_path):
    out = tmp_path / "rep"
    p = controller("repetition", "--out", out, "--graines", 1, "--duree", 2)
    claim = out / RB.STAGING / (F1 + ".encours")
    assert wait_for(claim.exists)
    lk = json.loads((out / RB.LOCK_NAME).read_text(encoding="utf-8"))
    RB.write_replace(out / RB.LOCK_NAME, {**lk, "jeton_sha256": RB._sha("autre")})       # verrou usurpé
    assert p.wait(timeout=120) == 4
    assert not (out / F1).exists()
    inc = events(out, "incident")
    assert [e["fichier"] for e in inc] == [F1] and inc[0]["code"] == RB.EXIT_CONTROLLER_LOST
    assert [e["fichier"] for e in events(out, "verrou_perdu")] == [F2] and not events(out, "unite")


def test_controller_death_leaves_no_orphan_then_resume_without_recompute(tmp_path):
    out = tmp_path / "rep"
    p = controller("repetition", "--out", out, "--graines", 1, "--duree", 2)
    claim = out / RB.STAGING / (F2 + ".encours")
    assert wait_for(lambda: (out / F1).exists() and claim.exists())
    child_pid = json.loads(claim.read_text(encoding="utf-8"))["pid"]
    ctl_pid = json.loads((out / RB.LOCK_NAME).read_text(encoding="utf-8"))["pid"]
    os.kill(ctl_pid, signal.SIGTERM)                                 # coupure brutale du contrôleur réel
    p.wait(timeout=60)
    assert wait_for(lambda: not RB.pid_alive(child_pid), 30), "unité orpheline"
    assert not (out / F2).exists()                                   # rien publié après la perte du contrôleur
    plan = json.loads((out / RB.SEAL_NAME).read_text(encoding="utf-8"))["plan"]
    st = RB.campaign_state(out, plan, lock_held=False)
    assert st["etat"] == "interrompu" and st["anomalies"] == {F2: "partiel"} and st["unites"]["ok"] == 1
    a = cli("analyse", "--out", out)
    assert json.loads(a.stdout)["fichier"] == "analyse_provisoire.json" and not (out / "analyse.json").exists()
    t1 = (out / F1).stat().st_mtime_ns
    r = cli("repetition", "--out", out, "--reprise")                 # verrou orphelin écarté, reprise officielle
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / F1).stat().st_mtime_ns == t1 and [e["fichier"] for e in events(out, "unite")].count(F1) == 1
    assert len(events(out, "unite")) == 7 and list(out.glob(RB.LOCK_NAME + ".orphelin-*"))
    assert list((out / RB.STAGING).rglob("*.abandonne"))            # calcul interrompu conservé, jamais publié
    assert json.loads(cli("analyse", "--out", out).stdout)["etat"] == "termine"


def test_partial_unreadable_incoherent_or_stray_results_are_identified(tmp_path):
    out = tmp_path / "x"
    pl = RB.plan(RB.REHEARSAL_SEEDS[:1])
    us = {u["fichier"]: u for u in pl}
    a, b, c = F1, F2, "simplifie/-1/reseau.json"
    (out / a).parent.mkdir(parents=True)
    (out / a).write_text('{"graine": -1, "entreprise": "super', encoding="utf-8")
    RB.save_once(out / b, {**RB.fixture_result(us[b], {}), "graine": -2})
    (out / RB.STAGING / c).parent.mkdir(parents=True)
    (out / RB.STAGING / c).with_suffix(".tmp").write_text("{}", encoding="utf-8")
    assert [RB.unit_status(out, us[f])[0] for f in (a, b, c)] == ["illisible", "incoherent", "partiel"]
    todo = {u["fichier"] for u in RB.pending(out, pl)}
    assert c in todo and a not in todo and b not in todo
    for f, u in us.items():
        if f not in (a, b, c):
            RB.save_once(out / f, RB.fixture_result(u, {}))
    (out / RB.STAGING / c).with_suffix(".tmp").unlink()
    RB.save_once(out / c, RB.fixture_result(us[c], {}))
    RB.save_once(out / "simplifie" / "-3" / "pieces.json", {"x": 1})
    st = RB.campaign_state(out, pl, lock_held=False)
    assert st["etat"] == "non_concluant" and st["hors_plan"] == ["simplifie/-3/pieces.json"]
    assert RB.load_population(out, [-1], "simplifie", "supermarche") == {-1: None}


def test_resources_unmeasurable_or_low_stop_before_any_unit(tmp_path):
    out, token, seal = setup_campaign(tmp_path)
    for ram, disk in [(None, 50.0), (1.99, 50.0), (8.0, None), (8.0, 1.99)]:
        code = RB.run_units(out, seal["plan"], "c1", token, ram=lambda: ram, disks=lambda: {"d": disk},
                            spawn=lambda *a: pytest.fail("aucune unité sans ressources"))
        assert code == 2
    assert len(events(out, "arret_ressources")) == 4 and "non mesurable" in events(out, "arret_ressources")[0]["motif"]
    RB.release_lock(out, token)


# ----------------------------------------------------------------------------------- ouverture FINALE
HEAD = "a" * 40
TODAY = datetime.date.today().isoformat()


class FakeDeps(RB.Deps):
    def __init__(self, tmp, **kw):
        super().__init__(out=tmp / "l11_bis", marker=tmp / "hors_depot" / "m.json", env={RB.AUTH_ENV: "1"})
        self.v = {"pred": {"campagne": "l11", "etat": "non_concluant"}, "history": ""}
        self.v.update(kw)
        self.calls = []

    def head(self):
        return HEAD

    def dirty(self):
        return ""

    def protocol_text(self):
        return "x " + RB.FROZEN_MARK

    def digest(self):
        return {"_ensemble": "d1"}

    def history(self):
        return self.v["history"]

    def predecessor(self):
        if self.v["pred"] is None:
            raise RB.Refus("ouverture refusée : L11 n'est pas officiellement close.")
        return self.v["pred"]

    def ci(self, run_id, head):
        return {"run_id": run_id, "sha": head}

    def ram(self):
        return 8.0

    def disks(self):
        return {"d": 50.0}

    def spawn(self):
        def go(u, path, campaign, token):
            assert (self.out / RB.SEAL_NAME).exists() and self.marker.exists()
            assert RB.lock_problem(self.out, token) is None                  # jeton de ce contrôleur
            self.calls.append(u["fichier"])
            RB.save_once(path, RB.fixture_result(u, {}))
            return 0, ""
        return go


def opening(d, text=None, reprise=False):
    text = text or f"{TODAY} propriétaire : ouverture unique L11-BIS au SHA {HEAD}"
    return RB.open_campaign(text, HEAD, "123", reprise, d)


def test_final_opening_requires_successor_authorization_and_closed_l11(tmp_path):
    with pytest.raises(RB.Refus, match="L11-BIS"):
        opening(FakeDeps(tmp_path / "a"), text=f"{TODAY} ouverture au SHA {HEAD}")
    with pytest.raises(RB.Refus, match="close"):
        opening(FakeDeps(tmp_path / "b", pred=None))
    d = FakeDeps(tmp_path / "c")
    d.env = {}
    with pytest.raises(RB.Refus):
        opening(d)
    d = FakeDeps(tmp_path / "d")
    assert opening(d) == 0 and len(d.calls) == 70
    seal = json.loads((d.out / RB.SEAL_NAME).read_text(encoding="utf-8"))
    assert seal["nature"] == "finale" and seal["predecesseur"]["etat"] == "non_concluant"
    assert [u["graine"] for u in seal["plan"]][::7][:1] == [RB.FINAL_SEEDS[0]] and "jeton" not in json.dumps(seal)
    with pytest.raises(RB.Refus):
        opening(d)
    other = FakeDeps(tmp_path / "e")
    other.marker = d.marker
    with pytest.raises(RB.Refus):
        opening(other)
    with pytest.raises(RB.Refus):
        opening(FakeDeps(tmp_path / "f", history="abc"))


def test_real_predecessor_is_the_closed_l11():
    p = RB.predecessor_closed()
    assert p["etat"] == "non_concluant" and p["sha"] == "8c7c6f25e812297d542062d12dc7d0a9cf94a73a"


def test_final_opening_without_authorization_creates_nothing():
    before = {p.name: p.read_bytes() for p in RB.OUT.glob("*") if p.is_file()} if RB.OUT.exists() else {}
    r = cli("ouverture", "--autorisation", f"{TODAY} L11-BIS {HEAD}", "--sha-gel", HEAD, "--ci-run", "1")
    assert r.returncode != 0 and "refusée" in r.stdout + r.stderr
    after = {p.name: p.read_bytes() for p in RB.OUT.glob("*") if p.is_file()} if RB.OUT.exists() else {}
    assert after == before                                           # rien créé ni modifié


def test_final_and_rehearsal_cannot_be_mixed(tmp_path):
    for seeds in ([RB.FINAL_SEEDS[0], -1], [50586], [0], []):
        with pytest.raises(RB.Refus):
            RB.nature_of(seeds)
    with pytest.raises(RB.Refus):
        RB.check_out(tmp_path, "finale")
    with pytest.raises(RB.Refus):
        RB.check_out(ROOT / "docs" / "x", "repetition")
    with pytest.raises(RB.Refus):
        RB.cmd_repetition(ROOT / "docs" / "x", 1, False, [], 0)
    assert RB.marker_for(RB.OUT, "finale") == RB.MARKER != R.MARKER and RB.OUT != R.OUT


# ------------------------------------------------------------------------- invariance scientifique L11 / BIS
RULES = ("_val", "sat", "metric", "a_positive", "_stats", "verdict_simplifie", "transfer_rules", "service_cycles",
         "verdict_transfert", "recommandation_globale", "check_authorization", "check_ci", "check_tree",
         "check_resources", "save_once", "create_exclusive", "config_digest")
CONSTANTS = ("COMPANIES", "HUMAN_REVIEW", "REFERENCE", "FALLBACK_ONLY", "SIMPLE_CONFIGS", "REAL_COMPANY",
             "REAL_CONFIGS", "MIN_SEEDS", "MIN_CYCLES", "CYCLE_MIN_SHARE", "STABILITY_MARGIN", "VS_FALLBACK",
             "T_SAT_MIN", "T_VETO", "T_D_SAT", "T_D_FREQ", "T_D_DUR", "MIN_FREE_GIB", "MIN_FREE_DISK_GIB",
             "UNIT_TIMEOUT_S", "REAL_DAYS", "TRANSFER_SCOPE", "FROZEN_MARK", "REPO", "WORKFLOW", "REQUIRED_CHECKS")


def test_rules_identical_to_l11():
    """Règles, seuils, populations, configurations et durées : identiques au runner L11 gelé (source comparée)."""
    for name in RULES:
        assert inspect.getsource(getattr(RB, name)) == inspect.getsource(getattr(R, name)), name
    for name in CONSTANTS:
        assert getattr(RB, name) == getattr(R, name), name
    assert len(RB.FINAL_SEEDS) == len(R.FINAL_SEEDS) == 10 and not set(RB.FINAL_SEEDS) & set(R.FINAL_SEEDS)
    assert [{k: v for k, v in u.items() if k not in ("graine", "fichier")} for u in RB.plan(RB.FINAL_SEEDS)] == \
        [{k: v for k, v in u.items() if k not in ("graine", "fichier")} for u in R.plan(R.FINAL_SEEDS)]
    assert set(RB.CONFIG_FILES) - set(R.CONFIG_FILES) == {RB.PROTOCOL, RB.RUNNER}


def test_m05_l11_bis_seeds_sealed():
    """Graines finales L11-BIS citées dans le seul runner L11-BIS ; aucune graine consommée ou interdite dans le
    runner ; étiquettes de répétition négatives ; aucune campagne finale ouverte en dehors du sceau officiel."""
    pat = re.compile(r"(?<!\d)960(?:0[1-9]|10)(?!\d)")
    files = subprocess.run(["git", "ls-files", "src", "tests", "configs", "scripts"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.split()
    hits = [f for f in files if f.endswith((".py", ".yaml", ".yml", ".json", ".mjs", ".js", ".ps1"))
            and f != RB.RUNNER and pat.search((ROOT / f).read_text(encoding="utf-8", errors="replace"))]
    assert hits == []
    src = (ROOT / RB.RUNNER).read_text(encoding="utf-8")
    forbidden = r"(?<!\d)(?:9100[1-5]|33201|520(?:0[1-9]|1\d|20)|950(?:0[1-9]|10)|50599|50586)(?!\d)"
    assert not re.search(forbidden, src)
    assert all(s < 0 for s in RB.REHEARSAL_SEEDS) and len(set(RB.FINAL_SEEDS)) == 10
    assert RB.OUT == ROOT / "docs" / "module_05" / "benchmark" / "l11_bis"
    if (RB.OUT / RB.SEAL_NAME).exists():        # L11-BIS ouverte une fois, interrompue (STK-26), close (D-M05-112)
        seal = json.loads((RB.OUT / RB.SEAL_NAME).read_text(encoding="utf-8"))
        assert seal["sha"] == "049cec58ce054438d9333e2fbf3be87b437dda7d" and len(seal["plan"]) == 70
        prov = json.loads((RB.OUT / "analyse_provisoire.json").read_text(encoding="utf-8"))
        assert prov["campagne"]["etat"] == "interrompu" and prov["campagne"]["unites"]["ok"] == 60
        assert not (RB.OUT / "analyse.json").exists()
        lk = json.loads((RB.OUT / RB.LOCK_NAME).read_text(encoding="utf-8"))
        assert not RB.pid_alive(lk["pid"])                         # contrôleur arrêté, verrou orphelin conservé
    else:
        assert not (RB.OUT / RB.LOCK_NAME).exists()
    status = [ln for ln in (ROOT / RB.PROTOCOL).read_text(encoding="utf-8").splitlines()
              if ln.startswith("Statut :")]
    assert len(status) == 1
    if not status[0].startswith(RB.FROZEN_MARK):
        assert not (RB.OUT / RB.SEAL_NAME).exists()                 # jamais de sceau avant le gel
