"""Runner de la validation finale du module 05 (`docs/module_05/PROTOCOLE_L11.md`). Préparé en L10-BIS, durci au
précontrôle du gel ; **jamais exécuté sur les graines finales sans autorisation datée du propriétaire**.

Deux populations, jamais mélangées (§2) :
- P-SIMPLIFIÉ : six entreprises synthétiques, configurations `repli_F0` et `H_F0`, unité de L08-B
  (`experiment_m05_l08b.unit`, inchangée) ;
- P-RÉEL : supermarché, T0 / T1 / T2, unité de L09-A (`transfer_m05_l09.unit`, inchangée).

    # ouverture unique de la campagne CANONIQUE (docs/module_05/benchmark/l11), après gel et autorisation datée
    set HORIZON_M05_L11_AUTORISE=1
    python -X utf8 tests/validation/runner_m05_l11.py ouverture --autorisation "<AAAA-MM-JJ … SHA>" \
        --sha-gel <sha complet> --ci-run <identifiant du run CI> [--reprise]
    python -X utf8 tests/validation/runner_m05_l11.py analyse

    # essai technique (hors dépôt) : graine 50586, CONSOMMÉE le 28/12/2026 — un nouvel essai n'est qu'un rejeu
    python -X utf8 tests/validation/runner_m05_l11.py essai --out <dossier QA possédé>

Garanties (PROTOCOLE_L11.md §5) :
- campagne finale à un emplacement canonique unique ; sceau créé de façon exclusive avant la première unité, doublé
  d'un marqueur hors dépôt, et refus si un sceau apparaît dans l'historique Git ; verrou exclusif de campagne (deux
  ouvertures ou reprises simultanées impossibles) ;
- chaque unité finale est autorisée DANS son sous-processus, avant toute génération de données : identité de
  campagne, SHA gelé, arbre propre, empreinte de configuration, unité prévue au plan scellé (population, graine,
  entreprise, durée, fichier), résultat absent, aucun incident, verrou détenu par le processus parent ;
- unité terminée jamais recalculée ; incident jamais relancé ; résultat partiel, illisible ou incohérent identifié et
  jamais compté comme valide ; analyse définitive seulement pour une campagne close, sinon provisoire ;
- RAM mesurable et ≥ 2 Gio, disque ≥ 2 Gio ; CI vérifiée par l'API GitHub (dépôt, SHA exact, workflow, contrôles
  requis, conclusion).
Limites : ces protections empêchent les erreurs et les doubles exécutions ; elles ne protègent pas contre un
propriétaire qui modifierait volontairement son propre code ou effacerait sciemment sceau, marqueur et historique.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PERF = ROOT / "tests" / "performance"
RUNNER = "tests/validation/runner_m05_l11.py"
PROTOCOL = "docs/module_05/PROTOCOLE_L11.md"
OUT_REL = "docs/module_05/benchmark/l11"
OUT = ROOT / OUT_REL                                   # emplacement CANONIQUE de la campagne finale
SEAL_NAME, LOCK_NAME = "ouverture.json", "campagne.lock"
MARKER = (Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "Horizon-QA"
          / "m05_l11_campagne.json")                   # double du sceau, hors dépôt
AUTH_ENV = "HORIZON_M05_L11_AUTORISE"
FROZEN_MARK = "Statut : **gelé**"
REPO, WORKFLOW = "richardghostr/Prediction_de_vente", "CI"
REQUIRED_CHECKS = ("test", "windows-import-worker-versions (3.11)", "windows-import-worker-versions (3.14)",
                   "windows-qa-script", "windows-training", "GitGuardian Security Checks")

# Graines (§2). Les graines finales ne sont citées qu'ici (contrôle : test_m05_l11_seeds_sealed).
FINAL_SEEDS = tuple(range(95001, 95011))
TRIAL_SEED, TRIAL_DAYS = 50586, 30
REAL_DAYS = 210                                        # = transfer_m05_l09.DAYS (test_rules_are_the_frozen_ones)

# Paramètres repris de L08-B et L09-A, jamais modifiés ici (§3, §4).
COMPANIES = {"supermarche": 0.95, "ecommerce": 0.95, "reseau": 0.95, "fournisseur_variable": 0.95,
             "perissables": 0.95, "pieces": 0.90}
HUMAN_REVIEW = ("pieces",)
REFERENCE, FALLBACK_ONLY = "H_F0", "repli_F0"
SIMPLE_CONFIGS = (FALLBACK_ONLY, REFERENCE)
REAL_COMPANY, REAL_CONFIGS = "supermarche", ("T0", "T1", "T2")
MIN_SEEDS = 9                    # proportion de 18/20 (L08-B) à 10 graines : stabilité du seuil, graines évaluables
MIN_CYCLES = 20                  # cycles complets pour qu'une graine soit évaluable
CYCLE_MIN_SHARE = 0.85
STABILITY_MARGIN = 0.01          # seuil − 1 point
VS_FALLBACK = -0.01              # médiane Δsat(H_F0 − repli) < −1 point → simulation conditionnelle
T_SAT_MIN, T_VETO, T_D_SAT, T_D_FREQ, T_D_DUR = 0.95, -0.02, -0.005, 0.005, 0.5     # L09-A §5
MIN_FREE_GIB, MIN_FREE_DISK_GIB = 2.0, 2.0
UNIT_TIMEOUT_S = 3600

# Empreinte de configuration : tout ce qui détermine un résultat d'unité ou un verdict.
CONFIG_FILES = (PROTOCOL, RUNNER, "docs/module_05/PROTOCOLE_L08_B.md", "docs/module_05/PROTOCOLE_TRANSFERT_L09.md",
                "tests/performance/experiment_m05_l08b.py", "tests/performance/experiment_m05_l08a.py",
                "tests/performance/experiment_m05_l07.py", "tests/performance/transfer_m05_l09.py",
                "tests/performance/m05_sim_companies.py", "tests/e2e/recette_m05_l08a_bis.py")


class Refus(SystemExit):
    """Refus explicite d'ouvrir, de reprendre ou d'exécuter une unité (jamais une erreur silencieuse)."""


# ------------------------------------------------------------------------------------------------- utilitaires
def _git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout.strip()


def _dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False)


def save_once(path: Path, obj) -> None:
    """Écriture atomique ; un résultat existant n'est jamais écrasé."""
    if path.exists():
        raise Refus(f"{path.name} existe déjà : résultat conservé, aucun recalcul.")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(_dump(obj), encoding="utf-8")
    if path.exists():
        tmp.unlink()
        raise Refus(f"{path.name} apparu pendant l'écriture : résultat conservé.")
    os.replace(tmp, path)


def create_exclusive(path: Path, obj) -> None:
    """Création exclusive (O_EXCL) : deux processus ne peuvent jamais créer le même fichier."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        raise Refus(f"{path.name} existe déjà : création refusée.") from None
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(_dump(obj))
        f.flush()
        os.fsync(f.fileno())


def write_replace(path: Path, obj) -> None:
    """Écriture atomique remplaçable (analyse PROVISOIRE seulement)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_text(_dump(obj), encoding="utf-8")
    os.replace(tmp, path)


def journal(out: Path, **kw) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "journal.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": datetime.datetime.now().isoformat(timespec="seconds"), **kw},
                           ensure_ascii=False) + "\n")


def read_journal(out: Path) -> List[dict]:
    p = out / "journal.jsonl"
    if not p.exists():
        return []
    rows = []
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except ValueError:                           # ligne tronquée par une coupure : signalée, jamais ignorée
                rows.append({"evenement": "ligne_illisible"})
    return rows


def config_digest(root: Path = ROOT) -> Dict[str, str]:
    files = {f: hashlib.sha256((root / f).read_bytes()).hexdigest() for f in CONFIG_FILES}
    files["_ensemble"] = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return files


def free_gib() -> Optional[float]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.utils import memory as MEM
    a = MEM.available_bytes()
    return None if a is None else a / 2 ** 30


def free_disk_gib(path: Path) -> Optional[float]:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free / 2 ** 30
    except OSError:
        return None


def pid_alive(pid) -> bool:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.workspace.jobs import pid_alive as alive
    return alive(int(pid)) if pid else False


# ----------------------------------------------------------------------------------------- refus d'ouverture
def check_authorization(text: Optional[str], head: str, env: Optional[dict] = None) -> str:
    """Autorisation datée (AAAA-MM-JJ, date réelle) nommant le SHA exécuté, et variable d'environnement explicite."""
    env = os.environ if env is None else env
    if env.get(AUTH_ENV) != "1":
        raise Refus(f"ouverture refusée : {AUTH_ENV}=1 absente.")
    if not text:
        raise Refus("ouverture refusée : autorisation absente (--autorisation).")
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    try:
        day = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except ValueError:
        day = None
    if day is None:
        raise Refus("ouverture refusée : autorisation non datée (AAAA-MM-JJ attendu).")
    if day > datetime.date.today():
        raise Refus("ouverture refusée : autorisation datée dans le futur.")
    shas = re.findall(r"\b[0-9a-f]{7,40}\b", text)
    if not any(head.startswith(s) for s in shas):
        raise Refus(f"ouverture refusée : l'autorisation ne nomme pas le SHA exécuté ({head[:7]}).")
    return day.isoformat()


def gh_run(run_id: str) -> dict:
    r = subprocess.run(["gh", "run", "view", str(run_id), "--repo", REPO, "--json",
                        "headSha,conclusion,status,workflowName,url,jobs"], cwd=ROOT, capture_output=True,
                       text=True, check=False)
    if r.returncode != 0:
        raise Refus(f"ouverture refusée : CI {run_id} non vérifiable ({r.stderr.strip()[:200]}).")
    return json.loads(r.stdout)


def gh_checks(sha: str) -> List[dict]:
    r = subprocess.run(["gh", "api", f"repos/{REPO}/commits/{sha}/check-runs?per_page=100", "--jq",
                        ".check_runs"], cwd=ROOT, capture_output=True, text=True, check=False)
    if r.returncode != 0:
        raise Refus(f"ouverture refusée : contrôles du SHA {sha[:7]} non vérifiables ({r.stderr.strip()[:200]}).")
    return json.loads(r.stdout or "[]")


def check_ci(run_id: Optional[str], head: str, fetch_run: Callable[[str], dict] = gh_run,
             fetch_checks: Callable[[str], List[dict]] = gh_checks) -> dict:
    """Preuve lue sur GitHub, jamais déclarée : le run `run_id` du workflow « CI » du dépôt attendu, sur le SHA EXACT,
    terminé en succès, avec chacun des contrôles requis (dont GitGuardian) en succès dans sa dernière exécution."""
    if not run_id or not str(run_id).isdigit():
        raise Refus("ouverture refusée : identifiant de run CI numérique attendu (--ci-run).")
    if not re.fullmatch(r"[0-9a-f]{40}", head or ""):
        raise Refus("ouverture refusée : SHA exécuté non complet.")
    run = fetch_run(str(run_id))
    if not str(run.get("url", "")).startswith(f"https://github.com/{REPO}/actions/runs/{run_id}"):
        raise Refus(f"ouverture refusée : le run {run_id} n'appartient pas au dépôt {REPO}.")
    if run.get("headSha") != head:
        raise Refus(f"ouverture refusée : le run {run_id} porte sur un autre SHA ({str(run.get('headSha'))[:7]}).")
    if run.get("workflowName") != WORKFLOW:
        raise Refus(f"ouverture refusée : workflow « {run.get('workflowName')} » au lieu de « {WORKFLOW} ».")
    if run.get("status") != "completed" or run.get("conclusion") != "success":
        raise Refus(f"ouverture refusée : run {run_id} « {run.get('status')} / {run.get('conclusion')} ».")
    latest: Dict[str, dict] = {}
    for c in fetch_checks(head):
        n = c.get("name")
        if n not in latest or str(c.get("started_at") or "") >= str(latest[n].get("started_at") or ""):
            latest[n] = c
    bad = [n for n in REQUIRED_CHECKS if n not in latest or latest[n].get("status") != "completed"
           or latest[n].get("conclusion") != "success"]
    if bad:
        raise Refus(f"ouverture refusée : contrôles requis absents ou non réussis sur {head[:7]} : {bad}.")
    jobs = {j.get("name"): j.get("conclusion") for j in run.get("jobs") or []}
    missing = [n for n in REQUIRED_CHECKS if n != "GitGuardian Security Checks" and jobs.get(n) != "success"]
    if missing:
        raise Refus(f"ouverture refusée : jobs du run {run_id} absents ou non réussis : {missing}.")
    return {"depot": REPO, "workflow": WORKFLOW, "run_id": str(run_id), "sha": head, "conclusion": "success",
            "controles": list(REQUIRED_CHECKS)}


def check_tree(head: str, sha_gel: Optional[str], dirty: str, protocol_text: str) -> None:
    if not sha_gel or len(sha_gel) != 40 or head != sha_gel:
        raise Refus(f"ouverture refusée : SHA exécuté {head[:7]} différent du SHA de gel complet {sha_gel}.")
    if dirty:
        raise Refus("ouverture refusée : arbre de travail modifié (résultat non reproductible).")
    if FROZEN_MARK not in protocol_text:
        raise Refus("ouverture refusée : protocole non marqué « gelé ».")


def check_resources(ram: Optional[float], disks: Dict[str, Optional[float]]) -> dict:
    if ram is None:
        raise Refus("refus : RAM disponible non mesurable ; le garde-fou de 2 Gio ne peut pas être vérifié.")
    if ram < MIN_FREE_GIB:
        raise Refus(f"refus : RAM libre {ram:.2f} Gio < {MIN_FREE_GIB} Gio.")
    for where, g in disks.items():
        if g is None:
            raise Refus(f"refus : espace disque non mesurable ({where}).")
        if g < MIN_FREE_DISK_GIB:
            raise Refus(f"refus : espace disque libre {g:.2f} Gio < {MIN_FREE_DISK_GIB} Gio ({where}).")
    return {"ram_libre_gio": round(ram, 2), "disque_libre_gio": {k: round(v, 2) for k, v in disks.items()}}


def check_seeds(seeds, mode: str) -> None:
    allowed = FINAL_SEEDS if mode == "ouverture" else (TRIAL_SEED,)
    bad = [s for s in seeds if s not in allowed]
    if bad or not seeds:
        raise Refus(f"graines refusées pour « {mode} » : {bad or 'aucune'} ; seules {allowed[0]}"
                    f"{'-' + str(allowed[-1]) if len(allowed) > 1 else ''} sont admises.")


# --------------------------------------------------------------------------------------------- campagne
def plan(seeds, days_simple: Optional[int] = None, days_real: int = REAL_DAYS) -> List[dict]:
    """Plan exhaustif des unités : rien d'autre ne peut être exécuté dans la campagne."""
    out = [{"population": "simplifie", "graine": s, "entreprise": c, "jours": days_simple,
            "fichier": f"simplifie/{s}/{c}.json"} for s in seeds for c in COMPANIES]
    out += [{"population": "reel", "graine": s, "entreprise": REAL_COMPANY, "jours": days_real,
             "fichier": f"reel/{s}/T0_T1_T2.json"} for s in seeds]
    return out


def check_unique(out: Path, marker: Path, reprise: bool, head: str, digest: Dict[str, str],
                 history: Callable[[], str]) -> Optional[dict]:
    """Une seule campagne finale : sceau canonique, marqueur hors dépôt et historique Git concordants."""
    seal_p = out / SEAL_NAME
    if history():
        if not reprise:
            raise Refus("ouverture refusée : un sceau de campagne existe dans l'historique Git (aucun rejeu).")
    if not reprise:
        if seal_p.exists() or marker.exists():
            raise Refus("ouverture refusée : graines finales déjà ouvertes (sceau ou marqueur présent) ; "
                        "aucun rejeu, même dans un autre dossier.")
        return None
    if not seal_p.exists() or not marker.exists():
        raise Refus("reprise refusée : sceau canonique ou marqueur hors dépôt absent (campagne réinitialisée ?).")
    try:
        s = json.loads(seal_p.read_text(encoding="utf-8"))
        m = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refus("reprise refusée : sceau ou marqueur illisible.") from None
    if s.get("campagne") != m.get("campagne") or not s.get("campagne"):
        raise Refus("reprise refusée : le sceau et le marqueur désignent deux campagnes différentes.")
    if s.get("sha") != head:
        raise Refus("reprise refusée : SHA différent de celui de l'ouverture (résultat « non concluant »).")
    if s.get("configuration", {}).get("_ensemble") != digest["_ensemble"]:
        raise Refus("reprise refusée : configuration modifiée depuis l'ouverture.")
    return s


def acquire_lock(out: Path, pid: Optional[int] = None, alive: Callable[[int], bool] = pid_alive) -> Path:
    """Verrou exclusif de campagne. Verrou d'un processus vivant : refus. Verrou orphelin (processus mort) : écarté
    par un renommage atomique (un seul preneur), puis recréé exclusivement."""
    pid = os.getpid() if pid is None else pid
    lock = out / LOCK_NAME
    out.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            create_exclusive(lock, {"pid": pid, "depuis": datetime.datetime.now().isoformat(timespec="seconds")})
            return lock
        except Refus:
            try:
                held = json.loads(lock.read_text(encoding="utf-8")).get("pid")
            except (OSError, ValueError):
                held = None
            if held is not None and alive(int(held)):
                raise Refus(f"refus : campagne déjà en cours (processus {held}) ; aucune exécution simultanée.")
            try:
                os.replace(lock, out / f"{LOCK_NAME}.orphelin-{uuid.uuid4().hex[:8]}")
            except FileNotFoundError:
                raise Refus("refus : verrou repris par un autre processus au même instant.") from None
    raise Refus("refus : verrou de campagne non obtenu.")


def release_lock(out: Path, pid: Optional[int] = None) -> None:
    lock = out / LOCK_NAME
    try:
        if json.loads(lock.read_text(encoding="utf-8")).get("pid") == (os.getpid() if pid is None else pid):
            lock.unlink()
    except (OSError, ValueError):
        pass


def authorize_unit(*, out: Path, marker: Path, campaign: Optional[str], population: str, seed: int, company: str,
                   days: Optional[int], path: Path, head: str, dirty: str, digest: Dict[str, str], ppid: int,
                   env: Optional[dict] = None) -> dict:
    """Contrôle exécuté DANS le sous-processus d'unité, avant tout import de génération de données."""
    env = os.environ if env is None else env
    if seed == TRIAL_SEED:
        if campaign is not None:
            raise Refus("unité refusée : la graine d'essai n'appartient à aucune campagne finale.")
        rp = path.resolve()
        if rp == ROOT or ROOT in rp.parents:
            raise Refus("unité d'essai refusée : sortie dans le dépôt.")
        return {"mode": "essai"}
    if seed not in FINAL_SEEDS:
        raise Refus(f"unité refusée : graine {seed} hors protocole.")
    if env.get(AUTH_ENV) != "1":
        raise Refus(f"unité finale refusée : {AUTH_ENV}=1 absente (hors campagne autorisée).")
    if path.resolve().parent.parent.parent != out.resolve():
        raise Refus("unité finale refusée : emplacement hors campagne canonique.")
    try:
        s = json.loads((out / SEAL_NAME).read_text(encoding="utf-8"))
        m = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refus("unité finale refusée : campagne non scellée (sceau ou marqueur absent ou illisible).") from None
    if not campaign or s.get("campagne") != campaign or m.get("campagne") != campaign:
        raise Refus("unité finale refusée : identité de campagne inconnue.")
    if s.get("sha") != head or dirty:
        raise Refus("unité finale refusée : code différent du SHA scellé ou arbre modifié.")
    if s.get("configuration", {}).get("_ensemble") != digest["_ensemble"]:
        raise Refus("unité finale refusée : configuration différente de celle du sceau.")
    want = {"population": population, "graine": seed, "entreprise": company, "jours": days,
            "fichier": path.resolve().relative_to(out.resolve()).as_posix()}
    if want not in s.get("plan", []):
        raise Refus(f"unité finale refusée : unité non prévue au plan scellé ({want}).")
    if path.exists():
        raise Refus(f"unité finale refusée : {want['fichier']} déjà terminée (aucun recalcul).")
    if want["fichier"] in {e.get("fichier") for e in read_journal(out) if e.get("evenement") == "incident"}:
        raise Refus(f"unité finale refusée : {want['fichier']} en incident (jamais relancée).")
    try:
        holder = json.loads((out / LOCK_NAME).read_text(encoding="utf-8")).get("pid")
    except (OSError, ValueError):
        holder = None
    if holder != ppid:
        raise Refus("unité finale refusée : le verrou de campagne n'est pas détenu par le processus parent.")
    return {"mode": "final", "campagne": campaign}


# --------------------------------------------------------------------------------------------- unités
def unit_status(out: Path, u: dict) -> tuple:
    """(statut, données) : ok, absent, partiel (temporaire sans résultat), illisible, incoherent."""
    p = out / u["fichier"]
    if not p.exists():
        partial = list(p.parent.glob(p.stem + "*.tmp")) if p.parent.exists() else []
        return ("partiel" if partial else "absent"), None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "illisible", None
    cf = d.get("configurations") if isinstance(d, dict) else None
    need = SIMPLE_CONFIGS if u["population"] == "simplifie" else REAL_CONFIGS
    if (d.get("graine") != u["graine"] or d.get("entreprise") != u["entreprise"] or not isinstance(cf, dict)
            or any(k not in cf for k in need)):
        return "incoherent", None
    return "ok", d


def pending(out: Path, seeds, plan_units: Optional[List[dict]] = None) -> List[dict]:
    """Unités à exécuter : sans fichier (ni résultat, ni résultat illisible) et sans incident journalisé."""
    failed = {e.get("fichier") for e in read_journal(out) if e.get("evenement") == "incident"}
    return [u for u in (plan_units or plan(seeds)) if not (out / u["fichier"]).exists()
            and u["fichier"] not in failed]


def child(population: str, seed: int, company: str, days: Optional[int], path: Path) -> int:
    for p in (ROOT, PERF, ROOT / "tests" / "e2e"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if path.exists():
        raise Refus(f"{path.name} existe déjà : aucun recalcul.")
    if population == "simplifie":
        import experiment_m05_l08b as XB
        XB.unit(seed, company, list(SIMPLE_CONFIGS), days, path)
    else:
        import transfer_m05_l09 as L9
        L9.unit(seed, list(REAL_CONFIGS), None, days or L9.DAYS, path)
    return 0


def run_units(out: Path, seeds, days: Optional[int], ram: Callable[[], Optional[float]] = free_gib,
              spawn: Optional[Callable[[dict, Path], int]] = None, campaign: Optional[str] = None,
              plan_units: Optional[List[dict]] = None,
              disks: Optional[Callable[[], Dict[str, Optional[float]]]] = None) -> int:
    """0 = tout exécuté ; 1 = incident(s) ; 2 = arrêt pour ressources (reprise possible)."""
    incidents = 0
    for u in pending(out, seeds, plan_units):
        try:
            check_resources(ram(), disks() if disks else {"résultats": free_disk_gib(out)})
        except Refus as exc:
            journal(out, evenement="arret_ressources", fichier=u["fichier"], motif=str(exc))
            print(f"arrêt : {exc} ; reprise possible plus tard.", flush=True)
            return 2
        path = out / u["fichier"]
        t0 = time.time()
        if spawn is not None:
            code = spawn(u, path)
            err = ""
        else:
            jours = u.get("jours", days)
            cmd = [sys.executable, "-X", "utf8", str(ROOT / RUNNER), "unite", "--population", u["population"],
                   "--seed", str(u["graine"]), "--company", u["entreprise"], "--path", str(path)]
            cmd += ["--days", str(jours)] if jours else []
            cmd += ["--campagne", campaign] if campaign else []
            try:
                r = subprocess.run(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                   encoding="utf-8", errors="backslashreplace", timeout=UNIT_TIMEOUT_S)
                code, err = r.returncode, r.stderr[-1500:]
            except subprocess.TimeoutExpired:
                code, err = -1, f"délai dépassé ({UNIT_TIMEOUT_S} s)"
        status = unit_status(out, u)[0]
        ok = code == 0 and status == "ok"
        incidents += int(not ok)
        journal(out, evenement="unite" if ok else "incident", fichier=u["fichier"], code=code, statut=status,
                duree_s=round(time.time() - t0, 1), erreur=None if ok else err)
        print(f"{u['fichier']} : {'ok' if ok else 'INCIDENT'} ({time.time() - t0:.0f} s)", flush=True)
    return 1 if incidents else 0


# ----------------------------------------------------------------------------------------- règles (pures)
def _val(v):
    return v.get("valeur") if isinstance(v, dict) else v


def sat(b) -> Optional[float]:
    return _val(b["metriques"].get("taux_satisfaction_quantites"))


def metric(b, k) -> Optional[float]:
    return _val(b["metriques"].get(k))


def a_positive(b) -> int:
    return int(((b.get("comptes") or {}).get("commandes_executees") or {}).get("horizon_A", 0))


def _stats(xs) -> dict:
    v = [x for x in xs if x is not None]
    if not v:
        return {"n": 0, "moyenne": None, "mediane": None}
    a = np.asarray(v, float)
    return {"n": len(v), "moyenne": float(a.mean()), "mediane": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max())}


def verdict_simplifie(company: str, by_seed: Dict[int, Optional[dict]], n_expected: int = len(FINAL_SEEDS)) -> dict:
    """Ordre des règles (PROTOCOLE_L11.md §4.2) ; s'arrête à la première règle non satisfaite.

    `by_seed[s]` = résultat de l'unité (dict « configurations ») ou None si l'unité est absente (incident)."""
    thr = COMPANIES[company]
    notes: List[str] = []
    rv = company in HUMAN_REVIEW

    def done(v, motif, **kw):
        return {"entreprise": company, "verdict": v, "motif": motif, "revue_humaine_obligatoire": rv,
                "notes": notes, **kw}
    # R0 complétude : une unité absente ne vaut jamais un succès
    missing = [s for s, u in by_seed.items() if u is None]
    if len(by_seed) < n_expected or missing:
        return done("non_concluant", f"résultat absent pour {len(missing) + n_expected - len(by_seed)} graine(s)",
                    graines_absentes=missing)
    ref = {s: u["configurations"][REFERENCE] for s, u in by_seed.items()}
    fb = {s: u["configurations"][FALLBACK_ONLY] for s, u in by_seed.items()}
    # R1 intégrité et admissibilité (référence ET comparateur) : une seule violation suffit
    bad = sorted(s for s in by_seed if not (ref[s]["admissibilite"]["admissible"]
                                            and fb[s]["admissibilite"]["admissible"]))
    if bad:
        return done("aucune_politique_recommandable", "violation d'admissibilité ou d'intégrité", graines=bad)
    # R2 activité : au moins une commande A positive exécutée sur CHAQUE graine
    no_a = sorted(s for s in by_seed if a_positive(ref[s]) == 0)
    if no_a:
        return done("aucune_politique_recommandable", "aucune commande A positive exécutée", graines=no_a)
    # R3 seuil absolu de service : satisfaction non mesurable = jamais conforme ; < 9 mesurables = insuffisant
    s_vals = {s: sat(ref[s]) for s in by_seed}
    st = _stats(s_vals.values())
    stable = sum(v is not None and v >= thr - STABILITY_MARGIN for v in s_vals.values())
    service = {**st, "seuil": thr, "graines_au_dessus_seuil_moins_1pt": stable}
    if st["n"] < MIN_SEEDS:
        return done("donnees_insuffisantes", f"satisfaction mesurable sur {st['n']} graine(s) < {MIN_SEEDS}",
                    service=service)
    if not (st["moyenne"] >= thr and st["mediane"] >= thr and stable >= MIN_SEEDS):
        return done("aucune_politique_recommandable", "seuil absolu de service non atteint", service=service)
    # R4 cycles : ≥ 9 graines évaluables (≥ 20 cycles complets) ; puis moyenne ET médiane ≥ 0,85
    ev = {s: ref[s].get("cycles") or {} for s in by_seed}
    ev = {s: c for s, c in ev.items() if (c.get("complets") or 0) >= MIN_CYCLES}
    cst = _stats([c.get("part_sans_rupture") for c in ev.values()])
    cycles = {**cst, "graines_evaluables": len(ev)}
    if len(ev) < MIN_SEEDS:
        return done("donnees_insuffisantes", f"{len(ev)} graine(s) évaluable(s) pour les cycles < {MIN_SEEDS}",
                    service=service, cycles=cycles)
    if not (cst["moyenne"] >= CYCLE_MIN_SHARE and cst["mediane"] >= CYCLE_MIN_SHARE):
        return done("aucune_politique_recommandable", "part de cycles sans rupture < 0,85", service=service,
                    cycles=cycles)
    # R5 valeur ajoutée face au secours seul (apparié par graine)
    d = _stats([(sat(ref[s]) - sat(fb[s])) if sat(ref[s]) is not None and sat(fb[s]) is not None else None
                for s in by_seed])
    if d["mediane"] is None or d["mediane"] < VS_FALLBACK:
        return done("simulation_conditionnelle_seulement", "médiane Δsatisfaction face au secours seul < −1 point"
                    if d["mediane"] is not None else "comparaison au secours non mesurable", service=service,
                    cycles=cycles, face_au_secours=d)
    if rv:
        notes.append("revue humaine obligatoire (pièces intermittentes) : aucune A automatique")
    return done("reference_confirmee", "toutes les règles satisfaites", service=service, cycles=cycles,
                face_au_secours=d)


def transfer_rules(c: dict) -> dict:
    """Règles 1-6 de L09-A §5 sur UNE graine (T0, T1, T2)."""
    t0, t1, t2 = c.get("T0"), c.get("T1"), c.get("T2")
    if not (t0 and t1 and t2) or "refus" in t2:
        return {"executee": False, "refus": (t2 or {}).get("refus") if t2 else "T2 absent"}
    adm = all(x["admissibilite"]["admissible"] for x in (t0, t1, t2))
    s1, s2 = sat(t1), sat(t2)
    if s1 is None or s2 is None:
        return {"executee": True, "1_admissibilite": adm, "2_seuil": False, "3_veto": False,
                "4_non_regression": False, "5_activite": a_positive(t2) > 0, "6_cycles": "non_mesurable",
                "satisfaction_non_mesurable": True}
    ds = s2 - s1
    df = metric(t2, "frequence_rupture") - metric(t1, "frequence_rupture")
    dd = (metric(t2, "duree_moyenne_rupture") or 0.0) - (metric(t1, "duree_moyenne_rupture") or 0.0)
    cyc = t2.get("cycles") or {}
    return {"executee": True, "1_admissibilite": adm, "2_seuil": s2 >= T_SAT_MIN, "3_veto": ds >= T_VETO,
            "4_non_regression": ds >= T_D_SAT and df <= T_D_FREQ and dd <= T_D_DUR,
            "5_activite": a_positive(t2) > 0,
            "6_cycles": ("donnees_insuffisantes" if (cyc.get("complets") or 0) < MIN_CYCLES
                         else bool(cyc.get("part_sans_rupture") is not None
                                   and cyc["part_sans_rupture"] >= CYCLE_MIN_SHARE)),
            "d_sat_T2_T1": ds, "d_freq_T2_T1": df, "d_duree_T2_T1": dd}


TRANSFER_SCOPE = ("Le verdict de transfert porte sur les règles 1-5 de L09-A (transfert prédictif et opérationnel). "
                  "La règle 6 (cycles) y est DESCRIPTIVE, comme en L09-A : elle est publiée à part dans "
                  "`service_cycles` et une insuffisance de cycles ne valide jamais le service sur les cycles.")


def service_cycles(per: Dict[int, dict], n_expected: int) -> dict:
    """Règle 6 de L09-A appliquée à chaque graine, publiée séparément (aucun nouveau seuil) :
    qualifié = cycles évaluables et part ≥ 0,85 sur CHAQUE graine ; non qualifié = une graine évaluable sous 0,85 ;
    sinon insuffisamment documenté (jamais présenté comme une validation)."""
    vals = [r.get("6_cycles") for r in per.values() if r.get("executee")]
    conformes = sum(v is True for v in vals)
    sous = sum(v is False for v in vals)
    insuff = len(per) - conformes - sous
    statut = ("non_qualifie" if sous else "qualifie" if conformes == n_expected == len(per)
              else "insuffisamment_documente")
    return {"statut": statut, "graines_conformes": conformes, "graines_sous_085": sous,
            "graines_insuffisantes_ou_non_mesurables": insuff, "regle": "L09-A §5 règle 6, descriptive"}


def verdict_transfert(by_seed: Dict[int, Optional[dict]], n_expected: int = len(FINAL_SEEDS)) -> dict:
    """Règles 1-6 sur CHACUNE des graines. Rejet : 1, 2 ou 3 (ou T2 refusé par la chaîne) sur une graine.
    Confirmé : 1-5 sur toutes. Sinon non démontré. Unité absente : non concluant (jamais un succès).
    La règle 6 est publiée séparément (`service_cycles`), jamais fondue dans le verdict (TRANSFER_SCOPE)."""
    missing = [s for s, u in by_seed.items() if u is None]
    if len(by_seed) < n_expected or missing:
        return {"verdict": "non_concluant", "motif": "résultat absent ou invalide", "graines_absentes": missing,
                "portee": TRANSFER_SCOPE, "service_cycles": {"statut": "insuffisamment_documente"}}
    per = {s: transfer_rules(u["configurations"]) for s, u in by_seed.items()}
    sc = service_cycles(per, n_expected)
    rej = sorted(s for s, r in per.items() if not r["executee"]
                 or not (r["1_admissibilite"] and r["2_seuil"] and r["3_veto"]))
    if rej:
        return {"verdict": "transfert_rejete", "motif": "règle 1, 2 ou 3 (ou T2 refusé)", "graines": rej,
                "par_graine": per, "portee": TRANSFER_SCOPE, "service_cycles": sc}
    weak = sorted(s for s, r in per.items() if not (r["4_non_regression"] and r["5_activite"]))
    if weak:
        return {"verdict": "transfert_non_demontre", "motif": "règle 4 ou 5 non satisfaite", "graines": weak,
                "par_graine": per, "portee": TRANSFER_SCOPE, "service_cycles": sc}
    return {"verdict": "transfert_confirme", "motif": "règles 1-5 sur toutes les graines (transfert prédictif et "
            "opérationnel observé) ; règle 6 publiée à part", "par_graine": per, "portee": TRANSFER_SCOPE,
            "service_cycles": sc}


def recommandation_globale(verdicts: Dict[str, dict]) -> dict:
    """Aucune recommandation globale si une entreprise n'est pas confirmée ; un NO GO n'invalide pas les autres."""
    ok = sorted(c for c, v in verdicts.items() if v["verdict"] == "reference_confirmee")
    ko = sorted(c for c in verdicts if c not in ok)
    return {"globale": "aucune recommandation globale" if ko or set(verdicts) != set(COMPANIES)
            else "référence H_F0 confirmée pour les six entreprises (qualification expérimentale, synthétique)",
            "qualification_limitee": ok, "no_go": ko}


# ------------------------------------------------------------------------------------------------- analyse
def campaign_state(out: Path, plan_units: List[dict], lock_held: bool) -> dict:
    """terminé (toutes les unités valides) ; non concluant (close, mais incident / partiel / illisible /
    incohérent) ; interrompu (unités restantes, aucun processus actif) ; en cours (verrou détenu)."""
    st = {u["fichier"]: unit_status(out, u)[0] for u in plan_units}
    failed = {e.get("fichier") for e in read_journal(out) if e.get("evenement") == "incident"}
    remaining = [f for f, s in st.items() if s in ("absent", "partiel") and f not in failed]
    if lock_held:
        etat = "en_cours"
    elif remaining:
        etat = "interrompu"
    elif all(s == "ok" for s in st.values()):
        etat = "termine"
    else:
        etat = "non_concluant"
    counts: Dict[str, int] = {}
    for s in st.values():
        counts[s] = counts.get(s, 0) + 1
    return {"etat": etat, "unites": counts, "restantes": len(remaining), "incidents": sorted(failed & set(st)),
            "anomalies": {f: s for f, s in st.items() if s in ("partiel", "illisible", "incoherent")}}


def load_population(out: Path, seeds, population: str, company: str) -> Dict[int, Optional[dict]]:
    """Seuls les résultats valides (`ok`) sont lus ; tout autre statut vaut absent (jamais un succès)."""
    res = {}
    for s in seeds:
        u = {"population": population, "graine": s, "entreprise": company,
             "fichier": f"simplifie/{s}/{company}.json" if population == "simplifie" else f"reel/{s}/T0_T1_T2.json"}
        st, d = unit_status(out, u)
        res[s] = d if st == "ok" else None
    return res


def analyse(out: Path, seeds, n_expected: int, lock_held: bool = False) -> dict:
    simp = {c: verdict_simplifie(c, load_population(out, seeds, "simplifie", c), n_expected) for c in COMPANIES}
    real = verdict_transfert(load_population(out, seeds, "reel", REAL_COMPANY), n_expected)
    inc = [e for e in read_journal(out) if e.get("evenement") == "incident"]
    state = campaign_state(out, plan(seeds), lock_held)
    return {"protocole": PROTOCOL, "graines": list(seeds), "campagne": state, "moteur_simplifie": simp,
            "recommandation": recommandation_globale(simp), "chaine_reelle_supermarche": real,
            "incidents": inc, "portee": "données synthétiques ; ni validation réelle ni recommandation commerciale"}


def publish_analysis(out: Path, rep: dict, final_name: str = "analyse.json") -> Path:
    """Analyse DÉFINITIVE (écrite une fois) seulement pour une campagne close ; sinon PROVISOIRE (remplaçable)."""
    if rep["campagne"]["etat"] in ("termine", "non_concluant"):
        p = out / final_name
        save_once(p, rep)
        (out / "analyse_provisoire.json").unlink(missing_ok=True)
        return p
    rep = {**rep, "libelle": "ANALYSE PROVISOIRE : campagne " + rep["campagne"]["etat"] + ", aucune conclusion"}
    p = out / "analyse_provisoire.json"
    write_replace(p, rep)
    return p


# ------------------------------------------------------------------------------------------------ commandes
def cmd_essai(out: Path, days: int) -> int:
    out = out.resolve()
    if out == ROOT or ROOT in out.parents:
        raise Refus("essai : sortie obligatoirement HORS dépôt (dossier QA possédé).")
    check_seeds([TRIAL_SEED], "essai")
    if not (out / ".horizon-owner.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / ".horizon-owner.json").write_text(
            '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    journal(out, evenement="debut_essai", graine=TRIAL_SEED, jours=days, sha=_git("rev-parse", "HEAD"),
            configuration=config_digest()["_ensemble"])
    code = run_units(out, [TRIAL_SEED], days, plan_units=plan([TRIAL_SEED], days, days))
    rep = analyse(out, [TRIAL_SEED], 1)
    rep["libelle"] = "ESSAI TECHNIQUE : aucune conclusion, jamais comparé"
    write_replace(out / "analyse_essai.json", rep)
    journal(out, evenement="fin_essai", code=code)
    return code


class Deps:
    """Dépendances de l'ouverture (remplacées par des doublures dans les tests)."""

    def __init__(self, out: Path = OUT, marker: Path = MARKER, env: Optional[dict] = None):
        self.out, self.marker, self.env = out, marker, env

    def head(self) -> str:
        return _git("rev-parse", "HEAD")

    def dirty(self) -> str:
        return _git("status", "--porcelain", "--untracked-files=no")

    def protocol_text(self) -> str:
        return (ROOT / PROTOCOL).read_text(encoding="utf-8")

    def digest(self) -> Dict[str, str]:
        return config_digest()

    def history(self) -> str:
        return _git("log", "--all", "--format=%H", "--", f"{OUT_REL}/{SEAL_NAME}")

    def ci(self, run_id: Optional[str], head: str) -> dict:
        return check_ci(run_id, head)

    def ram(self) -> Optional[float]:
        return free_gib()

    def disks(self) -> Dict[str, Optional[float]]:
        return {"dépôt": free_disk_gib(self.out), "dossiers QA": free_disk_gib(self.marker.parent)}

    def spawn(self):
        return None


def open_campaign(autorisation: Optional[str], sha_gel: Optional[str], ci_run: Optional[str], reprise: bool,
                  deps: Deps) -> int:
    out, marker = deps.out, deps.marker
    head, digest = deps.head(), deps.digest()
    check_seeds(list(FINAL_SEEDS), "ouverture")
    check_tree(head, sha_gel, deps.dirty(), deps.protocol_text())
    day = check_authorization(autorisation, head, deps.env)
    ci = deps.ci(ci_run, head)
    res = check_resources(deps.ram(), deps.disks())
    lock = acquire_lock(out)                            # deux ouvertures ou reprises simultanées : une seule passe
    try:
        seal = check_unique(out, marker, reprise, head, digest, deps.history)
        if seal is None:                                # sceau + marqueur AVANT la première unité
            cid = uuid.uuid4().hex
            doc = {"campagne": cid, "ouvert_le": datetime.datetime.now().isoformat(timespec="seconds"),
                   "autorisation": autorisation, "date_autorisation": day, "sha": head, "ci": ci,
                   "configuration": digest, "plan": plan(FINAL_SEEDS), "ressources": res,
                   "python": sys.version.split()[0],
                   "politique": "ouverture unique ; aucun rejeu ; résultat publié tel quel"}
            create_exclusive(out / SEAL_NAME, doc)
            create_exclusive(marker, {"campagne": cid, "sha": head, "sceau": str(out / SEAL_NAME)})
            seal = doc
        journal(out, evenement="reprise" if reprise else "ouverture", sha=head, campagne=seal["campagne"])
        code = run_units(out, FINAL_SEEDS, None, ram=deps.ram, spawn=deps.spawn(), campaign=seal["campagne"],
                         plan_units=seal["plan"], disks=deps.disks)
        journal(out, evenement="fin_execution", code=code)
        return code
    finally:
        release_lock(out)
        del lock


def cmd_analyse(out: Path) -> int:
    final = (out / SEAL_NAME).exists()
    seeds = list(FINAL_SEEDS) if final else [TRIAL_SEED]
    held = False
    try:
        held = pid_alive(json.loads((out / LOCK_NAME).read_text(encoding="utf-8")).get("pid"))
    except (OSError, ValueError):
        pass
    rep = analyse(out, seeds, len(seeds), lock_held=held)
    p = publish_analysis(out, rep)
    print(json.dumps({"etat": rep["campagne"]["etat"], "fichier": p.name,
                      **{c: v["verdict"] for c, v in rep["moteur_simplifie"].items()}}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("essai")
    e.add_argument("--out", required=True)
    e.add_argument("--days", type=int, default=TRIAL_DAYS)
    o = sub.add_parser("ouverture")                     # aucun --out : emplacement canonique imposé
    o.add_argument("--autorisation")
    o.add_argument("--sha-gel")
    o.add_argument("--ci-run")
    o.add_argument("--reprise", action="store_true")
    u = sub.add_parser("unite")
    u.add_argument("--population", choices=("simplifie", "reel"), required=True)
    u.add_argument("--seed", type=int, required=True)
    u.add_argument("--company", required=True)
    u.add_argument("--days", type=int)
    u.add_argument("--path", required=True)
    u.add_argument("--campagne")
    n = sub.add_parser("analyse")
    n.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.cmd == "essai":
        return cmd_essai(Path(a.out), a.days)
    if a.cmd == "ouverture":
        return open_campaign(a.autorisation, a.sha_gel, a.ci_run, a.reprise, Deps())
    if a.cmd == "unite":
        if a.company not in COMPANIES:
            raise Refus("entreprise hors protocole.")
        authorize_unit(out=OUT, marker=MARKER, campaign=a.campagne, population=a.population, seed=a.seed,
                       company=a.company, days=a.days, path=Path(a.path), head=_git("rev-parse", "HEAD"),
                       dirty=_git("status", "--porcelain", "--untracked-files=no"), digest=config_digest(),
                       ppid=os.getppid())
        return child(a.population, a.seed, a.company, a.days, Path(a.path))
    return cmd_analyse(Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
