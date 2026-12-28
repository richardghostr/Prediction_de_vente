"""M05-L11-TRANSFERT — correction de STK-26. Tests d'INTÉGRATION à vrais sous-processus (venv Windows avec son
lanceur, interpréteur direct, Linux) :

* reproduction de STK-26 avec la surveillance GELÉE de L11-BIS (Windows), puis sa disparition avec le canal dédié ;
* arrêt de l'unité ET de toute sa descendance (fin du canal, lanceur tué, délai) ;
* orchestration complète (répétition factice, perte du contrôleur, reprise, verrou) ;
* chaîne RÉELLE M03 → M04 (entraînement en sous-processus) → M05 sur la graine de MISE AU POINT de L09 (30 jours,
  hors dépôt), puis interruption pendant l'entraînement M04 imbriqué.

Aucune graine de mesure, réservée ou finale n'est utilisée ; les dossiers QA sont possédés et retirés."""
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
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "validation"))
sys.path.insert(0, str(ROOT / "tests" / "performance"))
import qa_owned  # noqa: E402
import runner_m05_l11_bis as RB  # noqa: E402
import runner_m05_l11_transfert as RT  # noqa: E402

EXE = sys.executable
BASE = getattr(sys, "_base_executable", None) or sys.executable
LAUNCHER = os.path.normcase(os.path.abspath(EXE)) != os.path.normcase(os.path.abspath(BASE))
EXES = sorted({EXE, BASE})
EXE_IDS = ["lanceur_venv" if e == EXE and LAUNCHER else "interpreteur_direct" for e in EXES]
F1, F2 = "reel/-1/T0_T1_T2.json", "reel/-2/T0_T1_T2.json"
LIMIT = 15.0          # borne d'OBSERVATION d'un blocage (≈ 300 fois la durée normale d'une création de processus)
CHAIN_PREFIX = "horizon-qa-m05-l09-transfert-"


def _env(extra=None, exe=EXE):
    env = {k: v for k, v in os.environ.items()
           if k not in (RT.AUTH_ENV, RT.TOKEN_ENV, RT.CHANNEL_ENV, RT.UNIT_MARK_ENV, RB.AUTH_ENV, RB.TOKEN_ENV)}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUTF8"] = "1"
    if exe != EXE:                                   # interpréteur direct : paquets du venv rendus visibles
        import site
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT)] + site.getsitepackages())
    env.update(extra or {})
    return env


def cli(*args, exe=EXE, extra=None, timeout=600):
    return subprocess.run([exe, "-X", "utf8", str(ROOT / RT.RUNNER), *map(str, args)], cwd=ROOT,
                          stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", env=_env(extra, exe), timeout=timeout)


def controller(*args, exe=EXE):
    return subprocess.Popen([exe, "-X", "utf8", str(ROOT / RT.RUNNER), *map(str, args)], cwd=ROOT,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=_env(None, exe))


def wait_for(cond, timeout=60.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def events(out, kind=None):
    return [e for e in RT.read_journal(out) if kind is None or e.get("evenement") == kind]


def kill_hard(pid):
    """Coupure brutale (Windows : TerminateProcess ; POSIX : SIGKILL)."""
    os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)


def setup_campaign(tmp_path, n=1, charge=None):
    """Campagne de répétition scellée, dont le processus de test est le contrôleur (verrou + jeton)."""
    out, token = tmp_path / "camp", secrets.token_hex(16)
    seal = {"campagne": "c1", "nature": "repetition", "sha": RT._git("rev-parse", "HEAD"),
            "configuration": RT.config_digest(), "plan": RT.plan(RT.REHEARSAL_SEEDS[:n]),
            "charge_factice": charge or {"type": "factice", "incident": [], "duree_s": 0}}
    RT.create_exclusive(out / RT.SEAL_NAME, seal)
    RT.create_exclusive(RT.marker_for(out, "repetition"), {"campagne": "c1"})
    RT.acquire_lock(out, token)
    return out, token, seal


# ----------------------------------------------------------------------- mécanisme : sondes à vrais processus
PROBE = textwrap.dedent('''
    import json, os, subprocess, sys, threading, time
    sys.path.insert(0, {validation!r})
    mode, limit = sys.argv[1], float(sys.argv[2])
    if mode == "bis":                                    # surveillance GELÉE de L11-BIS (lecture de stdin)
        import runner_m05_l11_bis as M
        M._watch_controller()
    else:                                                # correction : canal dédié + confinement
        import runner_m05_l11_transfert as M
        fd = M._open_channel(os.environ)
        M._contain_descendants()
        M._watch_controller(fd)
    time.sleep(0.3)
    res = {{}}
    def spawn(kind):
        kw = {{"input": b""}} if kind == "pipe" else {{}}
        t0 = time.time()
        subprocess.run([sys.executable, "-c", "pass"], **kw)
        res[kind] = round(time.time() - t0, 2)
    for kind in ("herite", "pipe"):
        t = threading.Thread(target=spawn, args=(kind,), daemon=True)
        t.start()
        t.join(limit)
        if t.is_alive():
            res[kind] = "bloque"
            break
    print(json.dumps(res), flush=True)
    if len(sys.argv) > 3:                                # descendance : enfant → petit-enfant, tous en attente
        code = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', "
                "'import time; time.sleep(300)']); print(c.pid, flush=True); time.sleep(300)")
        g = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
        print(json.dumps({{"pids": [os.getpid(), g.pid, int(g.stdout.readline())]}}), flush=True)
        time.sleep(300)
    os._exit(0)
''').format(validation=str(ROOT / "tests" / "validation"))


def _probe_file(tmp_path):
    p = tmp_path / "sonde.py"
    p.write_text(PROBE, encoding="utf-8")
    return p


def _read_json_line(f, timeout=60.0):
    """Ligne JSON suivante d'un fichier de sortie écrit par un autre processus."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        f.seek(0)
        lines = [ln for ln in f.read().decode("utf-8", "replace").splitlines() if ln.startswith("{")]
        if lines:
            return [json.loads(x) for x in lines]
        time.sleep(0.05)
    raise AssertionError("aucune sortie de la sonde")


@pytest.mark.skipif(os.name != "nt", reason="STK-26 est propre à Windows (lecture synchrone sur un tube hérité)")
def test_stk26_reproduced_with_the_frozen_l11_bis_watcher(tmp_path):
    """Surveillance GELÉE de L11-BIS : tant qu'elle attend sur l'entrée standard, la création d'un sous-processus
    héritant de cette entrée reste bloquée (cause de STK-26) ; le runner L11-BIS n'est pas modifié."""
    probe = _probe_file(tmp_path)
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen([EXE, "-X", "utf8", str(probe), "bis", str(LIMIT)], cwd=ROOT, stdin=subprocess.PIPE,
                             stdout=out, stderr=subprocess.STDOUT, env=_env())
        try:
            res = _read_json_line(out, LIMIT + 60)[0]
        finally:
            p.stdin.close()
            p.wait(timeout=60)
    assert res == {"herite": "bloque"}
    assert "sys.stdin.fileno()" in inspect.getsource(RB._watch_controller)          # défaut archivé tel quel
    assert "stdin" not in inspect.getsource(RT._watch_controller).split('"""')[2]


@pytest.mark.parametrize("exe", EXES, ids=EXE_IDS)
def test_dedicated_channel_never_blocks_nested_subprocesses(tmp_path, exe):
    probe = _probe_file(tmp_path)
    with tempfile.TemporaryFile() as out:
        p, w = RT.popen_with_channel([exe, "-X", "utf8", str(probe), "transfert", str(LIMIT)], _env(None, exe),
                                     out, subprocess.STDOUT)
        try:
            res = _read_json_line(out, LIMIT * 2 + 60)[0]
            assert p.wait(timeout=60) == 0
        finally:
            os.close(w)
    assert set(res) == {"herite", "pipe"} and all(isinstance(v, float) and v < LIMIT for v in res.values()), res


def _start_family(tmp_path, exe):
    probe = _probe_file(tmp_path)
    out = tempfile.TemporaryFile()
    p, w = RT.popen_with_channel([exe, "-X", "utf8", str(probe), "transfert", str(LIMIT), "famille"],
                                 _env(None, exe), out, subprocess.STDOUT)
    lines = []
    assert wait_for(lambda: len(lines.__setitem__(slice(None), _read_json_line(out)) or lines) >= 2, 60)
    pids = lines[1]["pids"]
    assert all(RT.pid_alive(x) for x in pids)
    return p, w, out, pids


@pytest.mark.parametrize("exe", EXES, ids=EXE_IDS)
def test_end_of_channel_stops_the_unit_and_all_its_descendants(tmp_path, exe):
    p, w, out, pids = _start_family(tmp_path, exe)
    os.close(w)                                          # contrôleur disparu / délai
    try:
        assert p.wait(timeout=30) in (RT.EXIT_CONTROLLER_LOST, -signal.SIGKILL if os.name != "nt" else None)
        assert wait_for(lambda: not any(RT.pid_alive(x) for x in pids), 30), "descendant orphelin"
    finally:
        out.close()


@pytest.mark.parametrize("exe", EXES, ids=EXE_IDS)
def test_killing_the_intermediate_process_kills_all_descendants(tmp_path, exe):
    """Le processus lancé par le contrôleur (lanceur du venv ou interpréteur) est tué comme en dernier recours du
    délai : l'interpréteur de l'unité et toute sa descendance disparaissent."""
    p, w, out, pids = _start_family(tmp_path, exe)
    try:
        RT._kill_tree(p)
        p.wait(timeout=30)
        assert wait_for(lambda: not any(RT.pid_alive(x) for x in pids), 30), "descendant orphelin"
    finally:
        os.close(w)
        out.close()


def test_unit_without_control_channel_is_refused(tmp_path):
    out, token, seal = setup_campaign(tmp_path)
    u = seal["plan"][0]
    r = subprocess.run([EXE, "-X", "utf8", str(ROOT / RT.RUNNER), "unite", "--population", "reel", "--seed", "-1",
                        "--company", u["entreprise"], "--path", str(out / u["fichier"]), "--campagne", "c1",
                        "--days", str(u["jours"])], cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True,
                       text=True, encoding="utf-8", errors="replace", env=_env({RT.TOKEN_ENV: token}), timeout=120)
    assert r.returncode == RT.EXIT_REFUS and "canal de contrôle" in r.stderr
    assert not (out / u["fichier"]).exists() and not (out / RT.STAGING).exists()
    RT.release_lock(out, token)


def test_timeout_closes_the_channel_and_publishes_nothing(tmp_path):
    out, token, seal = setup_campaign(tmp_path, charge={"type": "factice", "incident": [], "duree_s": 120})
    u = seal["plan"][0]
    claim = out / RT.STAGING / (u["fichier"] + ".encours")
    t0 = time.time()
    code, err = RT.spawn_unit(u, out / u["fichier"], "c1", token, timeout=3)
    assert code == -1 and "délai dépassé" in err and time.time() - t0 < 60
    assert not (out / u["fichier"]).exists() and claim.exists()
    assert not RT.pid_alive(json.loads(claim.read_text(encoding="utf-8"))["pid"])
    assert RT.unit_status(out, u)[0] == "partiel"
    RT.release_lock(out, token)


def test_unit_streams_are_explicit_and_separate(tmp_path):
    out, token, seal = setup_campaign(tmp_path, charge={"type": "factice", "incident": [F1], "duree_s": 0})
    code, err = RT.spawn_unit(seal["plan"][0], out / F1, "c1", token)
    assert code not in (RT.EXIT_OK, RT.EXIT_REFUS) and "[stderr]" in err and "incident volontaire" in err
    assert not (out / F1).exists()
    RT.release_lock(out, token)


# ------------------------------------------------------------------------- orchestration (charge factice)
@pytest.mark.parametrize("exe", EXES, ids=EXE_IDS)
def test_rehearsal_nominal_through_real_subprocesses(tmp_path, exe):
    out = tmp_path / "rep"
    r = cli("repetition", "--out", out, "--graines", 2, exe=exe)
    assert r.returncode == 0, r.stdout + r.stderr
    assert len(events(out, "unite")) == 2 and not events(out, "incident")
    assert not (out / RT.LOCK_NAME).exists() and not [p for p in (out / RT.STAGING).rglob("*") if p.is_file()]
    seal = json.loads((out / RT.SEAL_NAME).read_text(encoding="utf-8"))
    assert seal["nature"] == "repetition" and [u["fichier"] for u in seal["plan"]] == [F1, F2]
    assert "jeton" not in json.dumps(seal) and seal["charge_factice"]["type"] == "factice"
    r = cli("repetition", "--out", out, "--graines", 2, exe=exe)
    assert r.returncode != 0 and "déjà ouverte" in r.stdout + r.stderr
    assert cli("repetition", "--out", out, "--reprise", exe=exe).returncode == 0
    assert len(events(out, "unite")) == 2                                              # aucun recalcul
    a = cli("analyse", "--out", out, exe=exe)
    assert a.returncode == 0 and json.loads(a.stdout)["etat"] == "termine"
    r = cli("repetition", "--out", out, "--reprise", exe=exe)
    assert r.returncode != 0 and "close" in r.stdout + r.stderr


def test_concurrent_campaign_refused_and_lock_lost_publishes_nothing(tmp_path):
    out = tmp_path / "rep"
    p = controller("repetition", "--out", out, "--graines", 2, "--duree", 2)
    claim = out / RT.STAGING / (F1 + ".encours")
    assert wait_for(claim.exists)
    r = cli("repetition", "--out", out, "--reprise")
    assert r.returncode != 0 and "déjà" in r.stdout + r.stderr
    lk = json.loads((out / RT.LOCK_NAME).read_text(encoding="utf-8"))
    RT.write_replace(out / RT.LOCK_NAME, {**lk, "jeton_sha256": RT._sha("autre")})       # verrou usurpé
    assert p.wait(timeout=120) == 4
    assert not (out / F1).exists()
    inc = events(out, "incident")
    assert [e["fichier"] for e in inc] == [F1] and inc[0]["code"] == RT.EXIT_CONTROLLER_LOST
    assert [e["fichier"] for e in events(out, "verrou_perdu")] == [F2] and not events(out, "unite")


def test_controller_death_leaves_no_orphan_then_resume_without_recompute(tmp_path):
    out = tmp_path / "rep"
    p = controller("repetition", "--out", out, "--graines", 2, "--duree", 3)
    claim = out / RT.STAGING / (F2 + ".encours")
    assert wait_for(lambda: (out / F1).exists() and claim.exists())
    child_pid = json.loads(claim.read_text(encoding="utf-8"))["pid"]
    kill_hard(json.loads((out / RT.LOCK_NAME).read_text(encoding="utf-8"))["pid"])     # contrôleur réel
    p.wait(timeout=60)
    assert wait_for(lambda: not RT.pid_alive(child_pid), 30), "unité orpheline"
    assert not (out / F2).exists()
    plan = json.loads((out / RT.SEAL_NAME).read_text(encoding="utf-8"))["plan"]
    st = RT.campaign_state(out, plan, lock_held=False)
    assert st["etat"] == "interrompu" and st["anomalies"] == {F2: "partiel"} and st["unites"]["ok"] == 1
    t1 = (out / F1).stat().st_mtime_ns
    r = cli("repetition", "--out", out, "--reprise")
    assert r.returncode == 0, r.stdout + r.stderr
    assert (out / F1).stat().st_mtime_ns == t1 and [e["fichier"] for e in events(out, "unite")].count(F1) == 1
    assert list((out / RT.STAGING).rglob("*.abandonne"))
    assert json.loads(cli("analyse", "--out", out).stdout)["etat"] == "termine"


# ------------------------------------------------------- chaîne RÉELLE : M04 entraîné dans un sous-processus
def _chain_dirs():
    return {p.name for p in qa_owned.qa_base().glob(CHAIN_PREFIX + "*")}


def test_chain_rehearsal_with_real_nested_m04_training(tmp_path):
    """Contrôleur → lanceur → unité → M03 → M04 (`run_job`, entraînement en sous-processus) → M05 → publication,
    sur la graine de mise au point de L09 (30 jours) : STK-26 bloquait exactement ce chemin."""
    before = _chain_dirs()
    out = tmp_path / "chaine"
    t0 = time.time()
    r = cli("repetition", "--out", out, "--graines", 1, "--charge", "chaine")
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]
    assert time.time() - t0 < 600
    ev = events(out, "unite")
    assert [e["fichier"] for e in ev] == [F1] and not events(out, "incident")
    d = json.loads((out / F1).read_text(encoding="utf-8"))
    assert d["graine"] == -1 and d["graine_de_mise_au_point"] == RT.CHAIN_REHEARSAL_SEED
    assert d["jours"] == RT.CHAIN_REHEARSAL_DAYS and set(d["configurations"]) == set(RT.REAL_CONFIGS)
    ch = d["configurations"]["T2"]["chaine_reelle"]
    assert ch["run_id"] and ch["version_rattachee"] is True and ch["modele_actif_du_run"]
    assert ch["duree_m03_m04_s"] > 0
    assert not [p for p in (out / RT.STAGING).rglob("*") if p.is_file()] and not (out / RT.LOCK_NAME).exists()
    assert _chain_dirs() == before                                      # espace QA de la chaîne retiré
    a = json.loads(cli("analyse", "--out", out).stdout)
    assert a["etat"] == "termine"


def _m04_worker_pid(new_dirs):
    # Sondage répété par wait_for : un dossier transitoire (ex. `.import-backup/…`) peut disparaître pendant le
    # parcours ; ce passage rend alors None et le sondage suivant reprend (course observée en CI Windows 3.11).
    try:
        for name in new_dirs:
            for f in (qa_owned.qa_base() / name).rglob("*.json"):
                try:
                    st = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if isinstance(st, dict) and st.get("pid") and st.get("state") not in ("done", "failed"):
                    return int(st["pid"])
    except FileNotFoundError:
        return None
    return None


def test_controller_killed_during_nested_m04_training_leaves_nothing(tmp_path):
    before = _chain_dirs()
    out = tmp_path / "chaine"
    p = controller("repetition", "--out", out, "--graines", 1, "--charge", "chaine")
    worker = []
    try:
        assert wait_for(lambda: worker.append(_m04_worker_pid(_chain_dirs() - before)) or worker[-1], 300), \
            "entraînement M04 jamais démarré"
        wpid = worker[-1]
        assert RT.pid_alive(wpid)
        claim = out / RT.STAGING / (F1 + ".encours")
        upid = json.loads(claim.read_text(encoding="utf-8"))["pid"]
        kill_hard(json.loads((out / RT.LOCK_NAME).read_text(encoding="utf-8"))["pid"])
        p.wait(timeout=60)
        assert wait_for(lambda: not RT.pid_alive(upid), 30), "unité orpheline"
        assert wait_for(lambda: not RT.pid_alive(wpid), 30), "entraînement M04 orphelin"
        assert not (out / F1).exists() and RT.unit_status(out, {"fichier": F1})[0] == "partiel"
        plan = json.loads((out / RT.SEAL_NAME).read_text(encoding="utf-8"))["plan"]
        assert RT.campaign_state(out, plan, lock_held=False)["etat"] == "interrompu"
    finally:
        if p.poll() is None:
            p.kill()
        for name in _chain_dirs() - before:                         # espace QA abandonné par l'unité tuée
            if qa_owned.is_owned(qa_owned.qa_base() / name):
                qa_owned.remove_owned(qa_owned.qa_base() / name)


# ---------------------------------------------------------------------------------- identité de la campagne
TRANSFER_RULES = ("_val", "sat", "metric", "a_positive", "transfer_rules", "service_cycles", "verdict_transfert")
TRANSFER_CONSTANTS = ("REAL_COMPANY", "REAL_CONFIGS", "MIN_CYCLES", "CYCLE_MIN_SHARE", "T_SAT_MIN", "T_VETO",
                      "T_D_SAT", "T_D_FREQ", "T_D_DUR", "TRANSFER_SCOPE", "REAL_DAYS", "UNIT_TIMEOUT_S")


def test_transfer_rules_identical_to_l11_bis():
    for name in TRANSFER_RULES:
        assert inspect.getsource(getattr(RT, name)) == inspect.getsource(getattr(RB, name)), name
    for name in TRANSFER_CONSTANTS:
        assert getattr(RT, name) == getattr(RB, name), name
    for name in ("authorize_unit", "lock_problem", "acquire_lock", "check_unique", "check_ci", "check_tree",
                 "check_authorization", "campaign_state", "publish_analysis"):
        assert inspect.getsource(getattr(RT, name)) == inspect.getsource(getattr(RB, name)), name
    # orchestration des unités : identique, au nom du protocole cité près
    assert inspect.getsource(RT.run_units).replace("PROTOCOLE_L11_TRANSFERT", "PROTOCOLE_L11_BIS") == \
        inspect.getsource(RB.run_units)


def test_scope_is_the_real_supermarket_chain_only():
    pl = RT.plan(RT.FINAL_SEEDS)
    assert len(pl) == 10 and {u["population"] for u in pl} == {"reel"}
    assert {u["entreprise"] for u in pl} == {"supermarche"} and {u["jours"] for u in pl} == {210}
    assert not hasattr(RT, "verdict_simplifie") and not hasattr(RT, "COMPANIES")


def test_real_predecessor_is_the_exceptionally_closed_l11_bis():
    pred = RT.predecessor_closed()
    assert pred["decision"] == "D-M05-112" and pred["sha"] == "049cec58ce054438d9333e2fbf3be87b437dda7d"


def test_final_opening_without_authorization_creates_nothing():
    before = {p: p.read_bytes() for p in RT.OUT.rglob("*") if p.is_file()} if RT.OUT.exists() else {}
    r = cli("ouverture", "--autorisation", f"{datetime.date.today().isoformat()} L11-TRANSFERT", "--sha-gel",
            "0" * 40, "--ci-run", "1")
    assert r.returncode != 0 and "ouverture refusée" in r.stdout + r.stderr
    after = {p: p.read_bytes() for p in RT.OUT.rglob("*") if p.is_file()} if RT.OUT.exists() else {}
    assert after == before


def test_m05_l11_transfert_seeds_sealed():
    """Graines finales L11-TRANSFERT citées dans le SEUL runner L11-TRANSFERT (aucun littéral ici ni ailleurs) ;
    dix graines consécutives, disjointes des graines de L11, de L11-BIS et de mesure / mise au point de L09 ;
    aucune graine consommée ou interdite dans le runner ; campagne jamais ouverte."""
    import runner_m05_l11 as R
    import transfer_m05_l09 as L9
    seeds = RT.FINAL_SEEDS
    assert len(set(seeds)) == 10 and list(seeds) == list(range(seeds[0], seeds[0] + 10))
    consumed = set(R.FINAL_SEEDS) | set(RB.FINAL_SEEDS) | set(L9.MEASURE_SEEDS) | {L9.TUNING_SEED, L9.MODEL_SEED}
    assert not set(seeds) & consumed and RT.CHAIN_REHEARSAL_SEED == L9.TUNING_SEED
    lo = str(seeds[0])
    pat = re.compile(r"(?<!\d)" + lo[:3] + r"(?:0[1-9]|10)(?!\d)")
    files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "src", "tests",
                            "configs", "scripts"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    hits = [f for f in files if f.endswith((".py", ".yaml", ".yml", ".json", ".mjs", ".js", ".ps1"))
            and f != RT.RUNNER and pat.search((ROOT / f).read_text(encoding="utf-8", errors="replace"))]
    assert hits == []
    src = (ROOT / RT.RUNNER).read_text(encoding="utf-8")
    forbidden = r"(?<!\d)(?:9100[1-5]|33201|520(?:0[1-9]|1\d|20)|950(?:0[1-9]|10)|960(?:0[1-9]|10)|50599|50586)(?!\d)"
    assert not re.search(forbidden, src)
    assert all(s < 0 for s in RT.REHEARSAL_SEEDS)
    assert RT.OUT == ROOT / "docs" / "module_05" / "benchmark" / "l11_transfert"
    if (RT.OUT / RT.SEAL_NAME).exists():        # ouverte une seule fois au SHA gelé, close « termine »
        seal = json.loads((RT.OUT / RT.SEAL_NAME).read_text(encoding="utf-8"))
        assert seal["sha"] == "192518cbabb724f927bccc5f08f1e29f1f9f9f61" and seal["nature"] == "finale"
        assert [u["graine"] for u in seal["plan"]] == list(seeds) and "jeton" not in json.dumps(seal)
        a = json.loads((RT.OUT / "analyse.json").read_text(encoding="utf-8"))
        assert a["campagne"]["etat"] == "termine" and a["campagne"]["unites"] == {"ok": 10}
        assert not (RT.OUT / RT.LOCK_NAME).exists()
    else:
        assert not RT.MARKER.exists()
