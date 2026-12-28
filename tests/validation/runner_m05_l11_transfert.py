"""Runner de la validation M05-L11-TRANSFERT (`docs/module_05/PROTOCOLE_L11_TRANSFERT.md`), successeur de L11-BIS
(close par clôture exceptionnelle : P-SIMPLIFIÉ publiée, P-RÉEL « non concluant — incident technique STK-26 »,
D-M05-112). Périmètre : chaîne RÉELLE du supermarché seule (T0 / T1 / T2, mêmes trajectoires exogènes par graine).
Règles de transfert IDENTIQUES à L11-BIS (test `test_transfer_rules_identical_to_l11_bis`) ; seuls changent les
graines, l'identité de la campagne et la surveillance du contrôleur (correction de STK-26).

    # ouverture unique de la campagne CANONIQUE (docs/module_05/benchmark/l11_transfert), après gel et autorisation
    set HORIZON_M05_L11_TRANSFERT_AUTORISE=1
    python -X utf8 tests/validation/runner_m05_l11_transfert.py ouverture --autorisation "<AAAA-MM-JJ … L11-TRANSFERT …
        SHA>" --sha-gel <sha complet> --ci-run <identifiant du run CI> [--reprise]
    python -X utf8 tests/validation/runner_m05_l11_transfert.py analyse

    # répétition technique, étiquettes fictives NÉGATIVES, hors dépôt. Deux charges :
    #   factice : résultat déterministe sans calcul ;
    #   chaine  : chaîne RÉELLE M03 → M04 (entraînement en sous-processus) → M05 sur la graine de mise au point de
    #             L09 (50598, 30 jours), jamais une graine de mesure : preuve d'orchestration seulement.
    python -X utf8 tests/validation/runner_m05_l11_transfert.py repetition --out <dossier QA> [--charge chaine]
    python -X utf8 tests/validation/runner_m05_l11_transfert.py analyse --out <dossier QA>

Rattachement (inchangé depuis L11-BIS) : verrou exclusif {PID du contrôleur, empreinte d'un jeton aléatoire}, jeton
transmis aux seules unités par l'environnement ; une unité n'est exécutée et ne publie que si le verrou, le jeton et
le contrôleur sont valides.

Surveillance du contrôleur (correction de STK-26) : L11-BIS lisait l'ENTRÉE STANDARD de l'unité en bloquant ; sous
Windows, une lecture synchrone en attente sur ce tube bloquait la duplication du descripteur hérité par tout
sous-processus créé ensuite (entraînement M04), d'où un blocage jusqu'au délai. Désormais :
  * l'entrée standard de l'unité est `DEVNULL` ; sa sortie et ses erreurs vont dans deux fichiers distincts ;
  * le contrôle passe par un CANAL DÉDIÉ (tube anonyme dont l'unité ne reçoit que l'extrémité de lecture, transmise
    explicitement — liste de descripteurs hérités sous Windows, `pass_fds` sous POSIX — et rendue non héritable dès
    son ouverture : aucun descendant ne la reçoit) ; fin du canal = contrôleur disparu → arrêt sans publication ;
  * la descendance de l'unité est contenue : objet Job « tuer à la fermeture » sous Windows (créé par l'unité avant
    tout sous-processus), groupe de processus propre sous POSIX ; arrêt de l'unité = arrêt de toute sa descendance.
Garanties et limites : PROTOCOLE_L11_TRANSFERT.md §5.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PERF = ROOT / "tests" / "performance"
RUNNER = "tests/validation/runner_m05_l11_transfert.py"
PROTOCOL = "docs/module_05/PROTOCOLE_L11_TRANSFERT.md"
PREDECESSOR_REL = "docs/module_05/benchmark/l11_bis"      # L11-BIS close (D-M05-112), jamais modifiée
OUT_REL = "docs/module_05/benchmark/l11_transfert"
OUT = ROOT / OUT_REL                                   # emplacement CANONIQUE de la campagne finale
SEAL_NAME, LOCK_NAME, STAGING = "ouverture.json", "campagne.lock", "_en_cours"
MARKER = (Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "Horizon-QA"
          / "m05_l11_transfert_campagne.json")         # double du sceau, hors dépôt (distinct de L11 et L11-BIS)
AUTH_ENV = "HORIZON_M05_L11_TRANSFERT_AUTORISE"
TOKEN_ENV = "HORIZON_M05_L11_TRANSFERT_JETON"
CHANNEL_ENV = "HORIZON_M05_L11_TRANSFERT_CANAL"   # descripteur (POSIX) ou handle (Windows) du canal
UNIT_MARK_ENV = "HORIZON_M05_L11_TRANSFERT_UNITE"  # marqueur non secret de la descendance d'une unité (POSIX)
SUCCESSOR_MARK = "L11-TRANSFERT"
FROZEN_MARK = "Statut : **gelé**"
REPO, WORKFLOW = "richardghostr/Prediction_de_vente", "CI"
REQUIRED_CHECKS = ("test", "windows-import-worker-versions (3.11)", "windows-import-worker-versions (3.14)",
                   "windows-qa-script", "windows-training", "GitGuardian Security Checks")

# Graines (§2). Les graines finales ne sont citées qu'ici (test_m05_l11_transfert_seeds_sealed) ; vérifiées absentes
# du dépôt et de tout l'historique Git avant le gel (aucune donnée générée).
FINAL_SEEDS = tuple(range(97001, 97011))
REHEARSAL_SEEDS = tuple(range(-1, -11, -1))            # étiquettes fictives : refusées par tout générateur numpy
REAL_DAYS = 210                                        # = transfer_m05_l09.DAYS
CHAIN_REHEARSAL_SEED, CHAIN_REHEARSAL_DAYS = 50598, 30   # = transfer_m05_l09.TUNING_SEED / TUNING_DAYS

# Paramètres repris de L09-A, identiques à L11-BIS, jamais modifiés ici (§3, §4).
REAL_COMPANY, REAL_CONFIGS = "supermarche", ("T0", "T1", "T2")
MIN_CYCLES = 20                  # cycles complets pour qu'une graine soit évaluable
CYCLE_MIN_SHARE = 0.85
T_SAT_MIN, T_VETO, T_D_SAT, T_D_FREQ, T_D_DUR = 0.95, -0.02, -0.005, 0.005, 0.5     # L09-A §5
MIN_FREE_GIB, MIN_FREE_DISK_GIB = 2.0, 2.0
UNIT_TIMEOUT_S = 3600

# Codes de sortie d'une unité. EXIT_REFUS = refus d'autorisation d'une unité PRÉVUE lancée par le contrôleur : défaut
# structurel de l'orchestrateur → arrêt systémique immédiat (jamais déclenché par un résultat scientifique).
EXIT_OK, EXIT_UNIT_ERROR, EXIT_REFUS, EXIT_CONTROLLER_LOST = 0, 1, 3, 5

# Empreinte de configuration : tout ce qui détermine un résultat d'unité ou un verdict.
CONFIG_FILES = (PROTOCOL, RUNNER, "docs/module_05/PROTOCOLE_L08_B.md", "docs/module_05/PROTOCOLE_TRANSFERT_L09.md",
                "tests/performance/experiment_m05_l08b.py", "tests/performance/experiment_m05_l08a.py",
                "tests/performance/qa_owned.py",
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


def nature_of(seeds) -> str:
    """finale = graines 97001-97010 ; repetition = étiquettes négatives ; tout autre ensemble est refusé."""
    seeds = list(seeds)
    if seeds and all(s in FINAL_SEEDS for s in seeds):
        return "finale"
    if seeds and all(s in REHEARSAL_SEEDS for s in seeds):
        return "repetition"
    raise Refus(f"graines refusées : {seeds} ; seules {FINAL_SEEDS[0]}-{FINAL_SEEDS[-1]} (finale) ou les "
                f"étiquettes fictives {REHEARSAL_SEEDS[0]} à {REHEARSAL_SEEDS[-1]} (répétition) sont admises.")


def check_out(out: Path, nature: str) -> Path:
    ro = Path(out).resolve()
    if nature == "finale" and ro != OUT.resolve():
        raise Refus("campagne finale refusée : emplacement canonique imposé (docs/module_05/benchmark/l11_transfert).")
    if nature == "repetition" and (ro == ROOT or ROOT in ro.parents):
        raise Refus("répétition refusée : sortie obligatoirement HORS dépôt (dossier QA possédé).")
    return ro


def marker_for(out: Path, nature: str) -> Path:
    return MARKER if nature == "finale" else Path(out).with_name(Path(out).name + ".marqueur.json")


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# --------------------------------------------------------------------------------------------- campagne
def plan(seeds, days_real: int = REAL_DAYS) -> List[dict]:
    """Plan exhaustif des unités (chaîne réelle du supermarché) : rien d'autre ne peut être exécuté."""
    return [{"population": "reel", "graine": s, "entreprise": REAL_COMPANY, "jours": days_real,
             "fichier": f"reel/{s}/T0_T1_T2.json"} for s in seeds]


def check_unique(out: Path, marker: Path, reprise: bool, head: str, digest: Dict[str, str],
                 history: Callable[[], str]) -> Optional[dict]:
    """Une seule campagne par emplacement : sceau, marqueur et historique Git concordants ; campagne close jamais
    reprise (analyse définitive écrite ou arrêt systémique)."""
    seal_p = out / SEAL_NAME
    if history() and not reprise:
        raise Refus("ouverture refusée : un sceau de cette campagne existe dans l'historique Git (aucun rejeu).")
    if not reprise:
        if seal_p.exists() or marker.exists():
            raise Refus("ouverture refusée : campagne déjà ouverte (sceau ou marqueur présent) ; aucun rejeu, même "
                        "dans un autre dossier.")
        return None
    if not seal_p.exists() or not marker.exists():
        raise Refus("reprise refusée : sceau ou marqueur absent (campagne réinitialisée ?).")
    try:
        s = json.loads(seal_p.read_text(encoding="utf-8"))
        m = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refus("reprise refusée : sceau ou marqueur illisible.") from None
    if s.get("campagne") != m.get("campagne") or not s.get("campagne"):
        raise Refus("reprise refusée : le sceau et le marqueur désignent deux campagnes différentes.")
    if s.get("sha") != head:
        raise Refus("reprise refusée : SHA différent de celui de l'ouverture.")
    if s.get("configuration", {}).get("_ensemble") != digest["_ensemble"]:
        raise Refus("reprise refusée : configuration modifiée depuis l'ouverture.")
    if (out / "analyse.json").exists() or any(e.get("evenement") == "arret_systemique" for e in read_journal(out)):
        raise Refus("reprise refusée : campagne close (analyse définitive ou arrêt systémique).")
    return s


def acquire_lock(out: Path, token: str, pid: Optional[int] = None, alive: Callable = None) -> Path:
    """Verrou exclusif de campagne {pid du contrôleur, empreinte du jeton}. Verrou d'un processus vivant : refus.
    Verrou orphelin (contrôleur mort) : écarté par renommage atomique (un seul preneur, conservé), puis recréé."""
    alive = alive or pid_alive
    pid = os.getpid() if pid is None else pid
    lock = out / LOCK_NAME
    out.mkdir(parents=True, exist_ok=True)
    for _ in range(2):
        try:
            create_exclusive(lock, {"pid": pid, "jeton_sha256": _sha(token),
                                    "depuis": datetime.datetime.now().isoformat(timespec="seconds")})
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


def release_lock(out: Path, token: str) -> None:
    lock = out / LOCK_NAME
    try:
        if hmac.compare_digest(str(json.loads(lock.read_text(encoding="utf-8")).get("jeton_sha256")), _sha(token)):
            lock.unlink()
    except (OSError, ValueError):
        pass


def lock_problem(out: Path, token: Optional[str], alive: Callable = None) -> Optional[str]:
    """None si le verrou existe, correspond au jeton présenté et appartient à un contrôleur vivant."""
    alive = alive or pid_alive
    try:
        lk = json.loads((out / LOCK_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "verrou de campagne absent ou illisible"
    if not token or not hmac.compare_digest(str(lk.get("jeton_sha256")), _sha(token)):
        return "jeton absent ou différent de celui du verrou (unité non rattachée au contrôleur actif)"
    if not alive(lk.get("pid")):
        return "contrôleur de campagne arrêté"
    return None


def authorize_unit(*, out: Path, campaign: Optional[str], population: str, seed: int, company: str,
                   days: Optional[int], path: Path, head: str, dirty: str, digest: Dict[str, str],
                   token: Optional[str], env: Optional[dict] = None, alive: Callable = None) -> dict:
    """Contrôle exécuté DANS le sous-processus d'unité, avant toute génération de données."""
    env = os.environ if env is None else env
    nature = nature_of([seed])
    ro = check_out(out, nature)
    if nature == "finale" and env.get(AUTH_ENV) != "1":
        raise Refus(f"unité finale refusée : {AUTH_ENV}=1 absente (hors campagne autorisée).")
    if path.resolve().parent.parent.parent != ro:
        raise Refus("unité refusée : résultat demandé hors de l'emplacement de la campagne.")
    try:
        s = json.loads((ro / SEAL_NAME).read_text(encoding="utf-8"))
        m = json.loads(marker_for(ro, nature).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refus("unité refusée : campagne non scellée (sceau ou marqueur absent ou illisible).") from None
    if s.get("nature") != nature:
        raise Refus("unité refusée : nature de la campagne différente (finale / répétition).")
    if not campaign or s.get("campagne") != campaign or m.get("campagne") != campaign:
        raise Refus("unité refusée : identité de campagne inconnue.")
    problem = lock_problem(ro, token, alive)
    if problem:
        raise Refus(f"unité refusée : {problem}.")
    if s.get("sha") != head or (nature == "finale" and dirty):
        raise Refus("unité refusée : code différent du SHA scellé ou arbre modifié.")
    if s.get("configuration", {}).get("_ensemble") != digest["_ensemble"]:
        raise Refus("unité refusée : configuration différente de celle du sceau.")
    want = {"population": population, "graine": seed, "entreprise": company, "jours": days,
            "fichier": path.resolve().relative_to(ro).as_posix()}
    if want not in s.get("plan", []):
        raise Refus(f"unité refusée : unité non prévue au plan scellé ({want}).")
    if path.exists():
        raise Refus(f"unité refusée : {want['fichier']} déjà terminée (aucun recalcul).")
    if want["fichier"] in {e.get("fichier") for e in read_journal(ro) if e.get("evenement") == "incident"}:
        raise Refus(f"unité refusée : {want['fichier']} en incident (jamais relancée).")
    return {"mode": nature, "campagne": campaign, "sceau": s}


# --------------------------------------------------------------------------------------------- unités
def content_status(p: Path, u: dict) -> tuple:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "illisible", None
    cf = d.get("configurations") if isinstance(d, dict) else None
    need = REAL_CONFIGS
    if (d.get("graine") != u["graine"] or d.get("entreprise") != u["entreprise"] or not isinstance(cf, dict)
            or any(k not in cf for k in need)):
        return "incoherent", None
    return "ok", d


def staging_files(out: Path, u: dict) -> List[Path]:
    st = out / STAGING / u["fichier"]
    return [p for p in st.parent.glob(st.stem + "*") if not p.name.endswith(".abandonne")] if st.parent.exists() \
        else []


def unit_status(out: Path, u: dict) -> tuple:
    """(statut, données) : ok, absent, partiel (calcul commencé, non publié), illisible, incoherent."""
    p = out / u["fichier"]
    if not p.exists():
        return ("partiel" if staging_files(out, u) else "absent"), None
    return content_status(p, u)


def pending(out: Path, plan_units: List[dict]) -> List[dict]:
    """Unités à exécuter : aucun résultat publié et aucun incident journalisé."""
    failed = {e.get("fichier") for e in read_journal(out) if e.get("evenement") == "incident"}
    return [u for u in plan_units if not (out / u["fichier"]).exists() and u["fichier"] not in failed]


def _open_channel(env) -> int:
    """Ouvre l'extrémité de lecture du canal de contrôle transmise par le contrôleur et la rend NON héritable :
    aucun descendant de l'unité (entraînement M04 compris) ne la reçoit. Canal absent ou invalide : refus."""
    raw = env.get(CHANNEL_ENV)
    try:
        if os.name == "nt":
            import msvcrt
            fd = msvcrt.open_osfhandle(int(raw), os.O_RDONLY)
        else:
            fd = int(raw)
            os.fstat(fd)
        os.set_inheritable(fd, False)
    except (TypeError, ValueError, OSError):
        raise Refus("unité refusée : canal de contrôle absent ou invalide (unité non lancée par le contrôleur).")
    return fd


def _kill_job_on_close() -> None:
    """Windows : place l'unité dans un objet Job « tuer à la fermeture » AVANT tout sous-processus. Quand l'unité
    se termine (normalement, par `os._exit`, ou tuée avec son lanceur), le système ferme le Job et tue toute la
    descendance. Échec = refus (jamais de surveillance dégradée en silence)."""
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    job = k32.CreateJobObjectW(None, None)
    info = Extended()
    info.BasicLimitInformation.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (job and k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
            and k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(k32.GetCurrentProcess()))):
        raise Refus(f"unité refusée : confinement de la descendance impossible (erreur {ctypes.get_last_error()}).")
    globals()["_JOB_HANDLE"] = job                          # gardé ouvert jusqu'à la fin du processus


def _contain_descendants() -> None:
    if os.name == "nt":
        _kill_job_on_close()
    elif os.getpgrp() != os.getpid():                        # POSIX : le contrôleur lance l'unité en session propre
        raise Refus("unité refusée : l'unité n'est pas chef de son groupe de processus.")


def marked_processes(marker: str) -> List[int]:
    """POSIX (/proc) : processus portant le marqueur d'unité dans leur environnement HÉRITÉ. Couvre les descendants
    qui ouvrent leur propre session (worker d'entraînement M04 : `start_new_session`) ou changent de parent."""
    if not marker or not Path("/proc").is_dir():
        return []
    needle = f"{UNIT_MARK_ENV}={marker}".encode()
    found = []
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                if needle in (d / "environ").read_bytes().split(b"\0"):
                    found.append(int(d.name))
            except OSError:
                pass
    return found


def kill_marked(marker: str, exclude=()) -> None:
    import signal
    for pid in marked_processes(marker):
        if pid not in exclude:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


def _stop_with_descendants(code: int) -> None:
    if os.name != "nt":
        import signal
        kill_marked(os.environ.get(UNIT_MARK_ENV, ""), exclude={os.getpid()})
        try:
            os.killpg(os.getpgrp(), signal.SIGKILL)          # l'unité et son groupe
        except OSError:
            pass
    os._exit(code)                                           # Windows : fermeture du Job → descendance tuée


def _watch_controller(fd: int) -> None:
    """Lecture bloquante du SEUL canal dédié (jamais l'entrée standard, que les sous-processus héritent) : fin de
    fichier = contrôleur disparu (ou délai) → arrêt immédiat de l'unité et de sa descendance, rien n'est publié."""
    def watch():
        try:
            while os.read(fd, 65536):
                pass
        except OSError:
            pass
        _stop_with_descendants(EXIT_CONTROLLER_LOST)
    threading.Thread(target=watch, daemon=True).start()


def fixture_result(u: dict, seal: dict) -> dict:
    """Charge FACTICE de la répétition : résultat déterministe minimal, sans générateur ni modèle."""
    fx = seal.get("charge_factice") or {}
    if u["fichier"] in fx.get("incident", []):
        raise RuntimeError("incident volontaire de la charge factice (répétition)")
    time.sleep(float(fx.get("duree_s", 0)))
    b = {"admissibilite": {"admissible": True}, "metriques": {
        "taux_satisfaction_quantites": {"valeur": 0.97}, "frequence_rupture": {"valeur": 0.01},
        "duree_moyenne_rupture": {"valeur": 1.0}}, "comptes": {"commandes_executees": {"horizon_A": 3}},
        "cycles": {"complets": 25, "part_sans_rupture": 0.9}}
    cf = REAL_CONFIGS
    return {"graine": u["graine"], "entreprise": u["entreprise"], "nature": "repetition",
            "libelle": "CHARGE FACTICE : aucune valeur scientifique", "configurations": {c: b for c in cf}}


def compute(mode: str, u: dict, seal: dict, staged: Path) -> None:
    charge = (seal.get("charge_factice") or {}).get("type", "factice")
    if mode == "repetition" and charge == "factice":
        staged.parent.mkdir(parents=True, exist_ok=True)
        tmp = staged.with_suffix(".tmp")
        tmp.write_text(_dump(fixture_result(u, seal)), encoding="utf-8")
        os.replace(tmp, staged)
        return
    for p in (ROOT, PERF, ROOT / "tests" / "e2e"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import transfer_m05_l09 as L9
    if mode == "finale":
        L9.unit(u["graine"], list(REAL_CONFIGS), None, u["jours"] or L9.DAYS, staged)
        return
    # répétition « chaine » : vraie chaîne M03 → M04 → M05 sur la graine de MISE AU POINT, jamais une graine de mesure
    assert (L9.TUNING_SEED, L9.TUNING_DAYS) == (CHAIN_REHEARSAL_SEED, CHAIN_REHEARSAL_DAYS)
    fx = seal.get("charge_factice") or {}
    if u["fichier"] in fx.get("incident", []):
        raise RuntimeError("incident volontaire de la répétition (avant tout calcul)")
    raw = staged.with_name(staged.name + ".chaine.json")
    L9.unit(CHAIN_REHEARSAL_SEED, list(REAL_CONFIGS), None, CHAIN_REHEARSAL_DAYS, raw)
    d = json.loads(raw.read_text(encoding="utf-8"))
    d.update({"graine": u["graine"], "graine_de_mise_au_point": CHAIN_REHEARSAL_SEED, "nature": "repetition",
              "libelle": "RÉPÉTITION : chaîne réelle sur la graine de mise au point, aucune valeur scientifique"})
    tmp = staged.with_suffix(".tmp")
    tmp.write_text(_dump(d), encoding="utf-8")
    os.replace(tmp, staged)
    raw.unlink()


def run_unit_process(*, population: str, seed: int, company: str, days: Optional[int], path: Path,
                     campaign: Optional[str], env: Optional[dict] = None) -> int:
    """Corps du sous-processus d'unité : autorisation, calcul en zone de travail, revérification, publication."""
    env = os.environ if env is None else env
    path = Path(path)
    out = path.resolve().parent.parent.parent
    token = env.get(TOKEN_ENV)
    try:
        fd = _open_channel(env)
        _contain_descendants()
        info = authorize_unit(out=out, campaign=campaign, population=population, seed=seed, company=company,
                              days=days, path=path, head=_git("rev-parse", "HEAD"),
                              dirty=_git("status", "--porcelain", "--untracked-files=no"), digest=config_digest(),
                              token=token, env=env)
    except Refus as exc:
        print(f"refus d'autorisation : {exc}", file=sys.stderr, flush=True)
        return EXIT_REFUS
    _watch_controller(fd)
    u = {"population": population, "graine": seed, "entreprise": company, "jours": days,
         "fichier": path.resolve().relative_to(out).as_posix()}
    staged = out / STAGING / u["fichier"]
    for old in staging_files(out, u):                    # calcul interrompu antérieur : conservé, jamais publié
        os.replace(old, old.with_name(old.name + f".{uuid.uuid4().hex[:6]}.abandonne"))
    create_exclusive(staged.with_name(staged.name + ".encours"),
                     {"pid": os.getpid(), "depuis": datetime.datetime.now().isoformat(timespec="seconds")})
    compute(info["mode"], u, info["sceau"], staged)
    problem = lock_problem(out, token)
    if problem:
        print(f"publication refusée : {problem} ; résultat non publié.", file=sys.stderr, flush=True)
        return EXIT_CONTROLLER_LOST
    st, _ = content_status(staged, u)
    if st != "ok":
        print(f"publication refusée : résultat {st}.", file=sys.stderr, flush=True)
        return EXIT_UNIT_ERROR
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, path)                            # publication atomique, jamais d'écrasement
    except FileExistsError:
        print("publication refusée : résultat déjà présent.", file=sys.stderr, flush=True)
        return EXIT_UNIT_ERROR
    staged.unlink()
    staged.with_name(staged.name + ".encours").unlink()
    return EXIT_OK


def _tail(f) -> str:
    f.seek(0)
    return f.read()[-1500:].decode("utf-8", "backslashreplace")


def _kill_tree(p: subprocess.Popen) -> None:
    """Dernier recours : POSIX = tout le groupe de l'unité ; Windows = le lanceur (son Job tue l'interpréteur de
    base, dont la fin ferme le Job de l'unité et tue sa descendance)."""
    if os.name != "nt":
        import signal
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            pass
    else:
        p.kill()


def popen_with_channel(cmd: List[str], env: dict, stdout, stderr) -> Tuple[subprocess.Popen, int]:
    """Lance `cmd` avec stdin = DEVNULL, sorties explicites et un canal de contrôle DÉDIÉ dont l'enfant ne reçoit
    que l'extrémité de lecture (aucun autre descripteur hérité). Renvoie (processus, extrémité d'écriture) : fermer
    l'écriture — ou la disparition du contrôleur — signale la fin à l'enfant."""
    r, w = os.pipe()                                     # non héritables par défaut (PEP 446)
    kw: dict = {}
    if os.name == "nt":
        import msvcrt
        h = msvcrt.get_osfhandle(r)
        os.set_handle_inheritable(h, True)               # transmis par la SEULE liste explicite ci-dessous
        kw["startupinfo"] = subprocess.STARTUPINFO(lpAttributeList={"handle_list": [h]})
        channel = str(h)
    else:
        kw.update(pass_fds=(r,), start_new_session=True)
        channel = str(r)
    try:
        p = subprocess.Popen(cmd, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                             env={**env, CHANNEL_ENV: channel}, close_fds=True, **kw)
    except BaseException:
        os.close(w)
        raise
    finally:
        os.close(r)
    return p, w


def spawn_unit(u: dict, path: Path, campaign: str, token: str, timeout: float = None) -> Tuple[int, str]:
    """Lance une unité : stdin = DEVNULL, stdout et stderr dans deux fichiers, contrôle par un canal DÉDIÉ dont
    l'unité ne reçoit que la lecture ; fermer l'écriture (délai, fin du contrôleur) arrête l'unité et sa descendance."""
    timeout = UNIT_TIMEOUT_S if timeout is None else timeout
    cmd = [sys.executable, "-X", "utf8", str(ROOT / RUNNER), "unite", "--population", u["population"],
           "--seed", str(u["graine"]), "--company", u["entreprise"], "--path", str(path), "--campagne", campaign]
    cmd += ["--days", str(u["jours"])] if u.get("jours") else []
    mark = uuid.uuid4().hex                              # marqueur d'unité, non secret (POSIX : descendance)
    with tempfile.TemporaryFile() as fout, tempfile.TemporaryFile() as ferr:
        p, w = popen_with_channel(cmd, {**os.environ, TOKEN_ENV: token, UNIT_MARK_ENV: mark}, fout, ferr)
        err = ""
        try:
            try:
                code = p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.close(w)                              # l'unité voit la fin du canal et s'arrête sans publier
                w = None
                try:
                    p.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    _kill_tree(p)
                    p.wait()
                code, err = -1, f"délai dépassé ({timeout:.0f} s). "
        finally:
            if w is not None:
                os.close(w)
            if os.name != "nt":                          # aucun descendant ne survit à son unité
                _kill_tree(p)
                kill_marked(mark)
        out_t, err_t = _tail(fout), _tail(ferr)
    return code, err + (f"[stderr] {err_t}" if err_t.strip() else "") + (f" [stdout] {out_t}" if out_t.strip()
                                                                         else "")


def run_units(out: Path, plan_units: List[dict], campaign: str, token: str,
              ram: Callable[[], Optional[float]] = free_gib,
              disks: Optional[Callable[[], Dict[str, Optional[float]]]] = None,
              spawn: Optional[Callable[[dict, Path, str, str], Tuple[int, str]]] = None) -> int:
    """0 = tout exécuté ; 1 = incident(s) ; 2 = arrêt pour ressources ; 4 = arrêt systémique ou verrou perdu."""
    spawn = spawn or spawn_unit
    incidents = 0
    for u in pending(out, plan_units):
        problem = lock_problem(out, token)
        if problem:
            journal(out, evenement="verrou_perdu", fichier=u["fichier"], motif=problem)
            return 4
        try:
            check_resources(ram(), disks() if disks else {"résultats": free_disk_gib(out)})
        except Refus as exc:
            journal(out, evenement="arret_ressources", fichier=u["fichier"], motif=str(exc))
            print(f"arrêt : {exc} ; reprise possible plus tard.", flush=True)
            return 2
        path = out / u["fichier"]
        t0 = time.time()
        code, err = spawn(u, path, campaign, token)
        status = unit_status(out, u)[0]
        ok = code == EXIT_OK and status == "ok"
        incidents += int(not ok)
        journal(out, evenement="unite" if ok else "incident", fichier=u["fichier"], code=code, statut=status,
                duree_s=round(time.time() - t0, 1), erreur=None if ok else err)
        print(f"{u['fichier']} : {'ok' if ok else 'INCIDENT'} ({time.time() - t0:.0f} s)", flush=True)
        if code == EXIT_REFUS:
            journal(out, evenement="arret_systemique", fichier=u["fichier"],
                    motif="refus d'autorisation d'une unité prévue lancée par le contrôleur : défaut structurel de "
                          "l'orchestrateur (règle d'arrêt précoce, PROTOCOLE_L11_TRANSFERT.md §5)")
            print("ARRÊT SYSTÉMIQUE : orchestrateur défaillant, aucune autre unité lancée.", flush=True)
            return 4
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


# ------------------------------------------------------------------------------------------------- analyse
def stray_results(out: Path, plan_units: List[dict]) -> List[str]:
    """Résultats présents hors du plan scellé (jamais produits par le runner) : anomalies."""
    planned = {u["fichier"] for u in plan_units}
    found = [p.relative_to(out).as_posix() for d in ("simplifie", "reel") if (out / d).exists()
             for p in (out / d).rglob("*.json")]
    return sorted(f for f in found if f not in planned)


def campaign_state(out: Path, plan_units: List[dict], lock_held: bool) -> dict:
    """en_cours (verrou détenu) ; interrompu (unités restantes, reprise possible) ; termine (toutes les unités
    valides) ; non_concluant (close avec incident, anomalie, résultat hors plan ou arrêt systémique)."""
    st = {u["fichier"]: unit_status(out, u)[0] for u in plan_units}
    events = read_journal(out)
    failed = {e.get("fichier") for e in events if e.get("evenement") == "incident"}
    systemic = any(e.get("evenement") == "arret_systemique" for e in events)
    stray = stray_results(out, plan_units)
    remaining = [f for f, s in st.items() if s in ("absent", "partiel") and f not in failed]
    if lock_held:
        etat = "en_cours"
    elif systemic:
        etat = "non_concluant"
    elif remaining:
        etat = "interrompu"
    elif all(s == "ok" for s in st.values()) and not stray and not failed:
        etat = "termine"
    else:
        etat = "non_concluant"
    counts: Dict[str, int] = {}
    for s in st.values():
        counts[s] = counts.get(s, 0) + 1
    return {"etat": etat, "unites": counts, "restantes": len(remaining), "incidents": sorted(failed & set(st)),
            "anomalies": {f: s for f, s in st.items() if s in ("partiel", "illisible", "incoherent")},
            "hors_plan": stray, "arret_systemique": systemic}


def load_population(out: Path, seeds, population: str, company: str) -> Dict[int, Optional[dict]]:
    """Seuls les résultats valides (`ok`) sont lus ; tout autre statut vaut absent (jamais un succès)."""
    res = {}
    for s in seeds:
        u = {"population": population, "graine": s, "entreprise": company,
             "fichier": f"reel/{s}/T0_T1_T2.json"}
        st, d = unit_status(out, u)
        res[s] = d if st == "ok" else None
    return res


def analyse(out: Path, plan_units: List[dict], lock_held: bool = False) -> dict:
    seeds = list(dict.fromkeys(u["graine"] for u in plan_units))
    real = verdict_transfert(load_population(out, seeds, "reel", REAL_COMPANY), len(seeds))
    inc = [e for e in read_journal(out) if e.get("evenement") == "incident"]
    state = campaign_state(out, plan_units, lock_held)
    return {"protocole": PROTOCOL, "graines": seeds, "campagne": state, "chaine_reelle_supermarche": real,
            "incidents": inc, "independance": "population indépendante de P-SIMPLIFIÉ L11-BIS (autres graines, "
            "autre campagne) : aucun résultat de L11-BIS n'est lu ni combiné",
            "portee": "données synthétiques ; ni validation réelle ni recommandation commerciale"}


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
def predecessor_closed(root: Path = ROOT) -> dict:
    """L11-TRANSFERT ne s'ouvre qu'après la clôture exceptionnelle de L11-BIS (D-M05-112) : sceau présent, état
    mécanique « interrompu » conservé, contrôleur arrêté, rapport de clôture et décision publiés."""
    d = root / PREDECESSOR_REL
    try:
        s = json.loads((d / SEAL_NAME).read_text(encoding="utf-8"))
        a = json.loads((d / "analyse_provisoire.json").read_text(encoding="utf-8"))
        lk = json.loads((d / LOCK_NAME).read_text(encoding="utf-8")) if (d / LOCK_NAME).exists() else {}
        dec = (root / "docs/module_05/DECISIONS_ARCHITECTURE.md").read_text(encoding="utf-8")
        rapport = (root / "docs/module_05/RAPPORT_L11_BIS.md").read_text(encoding="utf-8")
    except (OSError, ValueError):
        raise Refus("ouverture refusée : L11-BIS n'est pas officiellement close (sceau, analyse, décision ou rapport "
                    "absent).") from None
    if (a.get("campagne", {}).get("etat") != "interrompu" or (lk and pid_alive(lk.get("pid")))
            or "D-M05-112" not in dec or "STK-26" not in rapport):
        raise Refus("ouverture refusée : L11-BIS n'est pas close par la clôture exceptionnelle D-M05-112.")
    return {"campagne": s.get("campagne"), "sha": s.get("sha"), "etat": "interrompu (clôture exceptionnelle)",
            "decision": "D-M05-112", "graines_consommees": "L11-BIS (jamais réutilisées)"}


class Deps:
    """Dépendances de l'ouverture finale (remplacées par des doublures dans les tests)."""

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

    def predecessor(self) -> dict:
        return predecessor_closed()

    def ci(self, run_id: Optional[str], head: str) -> dict:
        return check_ci(run_id, head)

    def ram(self) -> Optional[float]:
        return free_gib()

    def disks(self) -> Dict[str, Optional[float]]:
        return {"dépôt": free_disk_gib(self.out), "dossiers QA": free_disk_gib(self.marker.parent)}

    def spawn(self):
        return None


def run_campaign(out: Path, marker: Path, nature: str, seeds, reprise: bool, head: str, digest: Dict[str, str],
                 history: Callable[[], str], meta: dict, ram, disks, spawn=None, days_real: int = REAL_DAYS) -> int:
    """Chemin d'orchestration UNIQUE (finale et répétition) : verrou, unicité, sceau + marqueur avant toute unité,
    exécution, libération du verrou."""
    token = secrets.token_hex(32)
    acquire_lock(out, token)                            # deux ouvertures ou reprises simultanées : une seule passe
    try:
        seal = check_unique(out, marker, reprise, head, digest, history)
        if seal is None:
            cid = uuid.uuid4().hex
            seal = {"campagne": cid, "nature": nature, "ouvert_le": datetime.datetime.now().isoformat(
                timespec="seconds"), "sha": head, "configuration": digest, "plan": plan(seeds, days_real=days_real),
                "python": sys.version.split()[0], "politique": "ouverture unique ; aucun rejeu ; publié tel quel",
                **meta}
            create_exclusive(out / SEAL_NAME, seal)
            create_exclusive(marker, {"campagne": cid, "nature": nature, "sha": head})
        journal(out, evenement="reprise" if reprise else "ouverture", sha=head, campagne=seal["campagne"],
                nature=nature)
        code = run_units(out, seal["plan"], seal["campagne"], token, ram=ram, disks=disks, spawn=spawn)
        journal(out, evenement="fin_execution", code=code)
        return code
    finally:
        release_lock(out, token)


def open_campaign(autorisation: Optional[str], sha_gel: Optional[str], ci_run: Optional[str], reprise: bool,
                  deps: Deps) -> int:
    head, digest = deps.head(), deps.digest()
    check_tree(head, sha_gel, deps.dirty(), deps.protocol_text())
    day = check_authorization(autorisation, head, deps.env)
    if SUCCESSOR_MARK not in (autorisation or ""):
        raise Refus(f"ouverture refusée : l'autorisation ne nomme pas « {SUCCESSOR_MARK} » (successeur de L11-BIS).")
    pred = deps.predecessor()
    ci = deps.ci(ci_run, head)
    res = check_resources(deps.ram(), deps.disks())
    meta = {"autorisation": autorisation, "date_autorisation": day, "ci": ci, "ressources": res,
            "predecesseur": pred}
    return run_campaign(deps.out, deps.marker, "finale", FINAL_SEEDS, reprise, head, digest, deps.history, meta,
                        deps.ram, deps.disks, deps.spawn())


def cmd_repetition(out: Path, n: int, reprise: bool, incident: List[str], duree: float,
                   charge: str = "factice") -> int:
    """Répétition technique : même chemin que la campagne finale ; charge factice ou chaîne réelle sur la graine
    de mise au point ; aucune graine de mesure."""
    if not 1 <= n <= len(REHEARSAL_SEEDS):
        raise Refus("répétition : 1 à 10 étiquettes fictives.")
    out = check_out(out, "repetition")
    if not (out / ".horizon-owner.json").exists():
        out.mkdir(parents=True, exist_ok=True)
        (out / ".horizon-owner.json").write_text(
            '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    seeds = REHEARSAL_SEEDS[:n]
    nature_of(seeds)
    if charge not in ("factice", "chaine"):
        raise Refus("répétition : charge « factice » ou « chaine ».")
    meta = {"libelle": f"RÉPÉTITION TECHNIQUE : charge {charge}, aucune valeur scientifique",
            "charge_factice": {"type": charge, "incident": list(incident or []), "duree_s": float(duree),
                               **({"graine_de_mise_au_point": CHAIN_REHEARSAL_SEED,
                                   "jours": CHAIN_REHEARSAL_DAYS} if charge == "chaine" else {})},
            "arbre_propre": not _git("status", "--porcelain", "--untracked-files=no")}
    check_resources(free_gib(), {"résultats": free_disk_gib(out)})
    return run_campaign(out, marker_for(out, "repetition"), "repetition", seeds, reprise, _git("rev-parse", "HEAD"),
                        config_digest(), lambda: "", meta, free_gib, None,
                        days_real=CHAIN_REHEARSAL_DAYS if charge == "chaine" else REAL_DAYS)


def cmd_analyse(out: Path) -> int:
    try:
        seal = json.loads((out / SEAL_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refus("analyse refusée : aucune campagne scellée à cet emplacement.") from None
    held = False
    try:
        held = pid_alive(json.loads((out / LOCK_NAME).read_text(encoding="utf-8")).get("pid"))
    except (OSError, ValueError):
        pass
    rep = analyse(out, seal["plan"], lock_held=held)
    rep["nature"] = seal.get("nature")
    if seal.get("nature") == "repetition":
        rep["libelle"] = "RÉPÉTITION TECHNIQUE : charge factice, aucune conclusion scientifique"
    p = publish_analysis(out, rep)
    print(json.dumps({"etat": rep["campagne"]["etat"], "fichier": p.name,
                      "transfert": rep["chaine_reelle_supermarche"]["verdict"]}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ouverture")                     # aucun --out : emplacement canonique imposé
    o.add_argument("--autorisation")
    o.add_argument("--sha-gel")
    o.add_argument("--ci-run")
    o.add_argument("--reprise", action="store_true")
    r = sub.add_parser("repetition")
    r.add_argument("--out", required=True)
    r.add_argument("--graines", type=int, default=len(REHEARSAL_SEEDS))
    r.add_argument("--reprise", action="store_true")
    r.add_argument("--incident", action="append", default=[])
    r.add_argument("--duree", type=float, default=0.0)
    r.add_argument("--charge", choices=("factice", "chaine"), default="factice")
    u = sub.add_parser("unite")
    u.add_argument("--population", choices=("reel",), required=True)
    u.add_argument("--seed", type=int, required=True)
    u.add_argument("--company", required=True)
    u.add_argument("--days", type=int)
    u.add_argument("--path", required=True)
    u.add_argument("--campagne")
    n = sub.add_parser("analyse")
    n.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    if a.cmd == "ouverture":
        return open_campaign(a.autorisation, a.sha_gel, a.ci_run, a.reprise, Deps())
    if a.cmd == "repetition":
        return cmd_repetition(Path(a.out), a.graines, a.reprise, a.incident, a.duree, a.charge)
    if a.cmd == "unite":
        if a.company != REAL_COMPANY:
            print("refus d'autorisation : entreprise hors protocole.", file=sys.stderr)
            return EXIT_REFUS
        code = run_unit_process(population=a.population, seed=a.seed, company=a.company, days=a.days,
                                path=Path(a.path), campaign=a.campagne)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)          # Windows : fin du Job → descendance tuée ; POSIX : le contrôleur tue le groupe
    return cmd_analyse(Path(a.out))


if __name__ == "__main__":
    sys.exit(main())
