"""Banc de performance de l'espace Approvisionner (M06-L05 §14).

Pour chaque palier (100, 1 000 références) : préparation et calcul RÉELS par `benchmark_inventory_l10.py` (chaîne
M03 → M04 → M05, graine 20261229, temps « moteur » = durée du calcul des recommandations), compte administrateur
jetable et rattachement de l'espace à son organisation, serveur uvicorn isolé (port dédié, dossier QA possédé), puis
mesures dans le navigateur par `perf_m06_l05.mjs` (temps affichés, requêtes, TTFB, octets, mémoire après 100 fiches).
Palier de consultation (10 000 par défaut) : la LISTE est servie par une fixture du navigateur, construite à partir des
lignes réelles du palier 1 000 ; aucun calcul à 10 000, temps serveur exclus et déclarés comme tels.

Une seule tâche lourde à la fois : un palier par processus, garde-fou de mémoire libre, serveur arrêté par son PID et
dossier supprimé par son marqueur d'appartenance à la fin de chaque palier. Aucun mot de passe n'est écrit hors du
dossier QA possédé ni dans le rapport.

    python -X utf8 tests/performance/perf_m06_l05.py [--paliers 100,1000] [--consultation 10000] [--port 8071] [--save f.json]
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
MIN_FREE_GIB = 1.5
TODAY = "2025-08-23"        # jour de décision du banc L10 : 2024-01-01 + 600 jours
OUT = ROOT / "docs" / "module_06" / "captures" / "l05" / "perf_l05.json"


def setup(work: Path, slug: str, org: str) -> dict:
    """Administrateur jetable (dossier QA seulement) et rattachement de l'espace à l'organisation du banc."""
    os.environ["WORKSPACES_DIR"] = str(work / "workspaces")
    os.environ["HORIZON_SECURITY_DB"] = str(work / "security.sqlite")
    from src.security import auth
    email, password = "perf-l05@qa.invalid", secrets.token_urlsafe(18)
    uid = auth.create_initial_platform_admin(email, "Banc L05", password)
    auth.add_membership(uid, org, "org_admin")
    auth.create_workspace_binding(slug, org, uid)
    creds = work / "creds.json"
    creds.write_text(json.dumps({"a": {"email": email, "password": password}}), encoding="utf-8")
    return {"creds": str(creds)}


def _server_env(work: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("HORIZON_")}
    env.update(WORKSPACES_DIR=str(work / "workspaces"), HORIZON_SECURITY_DB=str(work / "security.sqlite"),
               HORIZON_TODAY=TODAY, HORIZON_WARMUP="0", HORIZON_ENV="development", HORIZON_COOKIE_SECURE="0",
               HORIZON_ALLOWED_HOSTS="127.0.0.1,localhost", HORIZON_MAX_WORKERS="1", HORIZON_NUMERIC_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    return env


def _wait_port(port: int, timeout: float = 90) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.5)
    return False


def _rss_mib(pid: int) -> float | None:
    try:
        import psutil  # présent dans le venv de travail ; facultatif
        return round(psutil.Process(pid).memory_info().rss / 2 ** 20, 1)
    except Exception:
        return None


def run_palier(n: int, port: int, consult: int, out_dir: Path) -> dict:
    import qa_owned
    from src.utils.memory import available_bytes
    free = (available_bytes() or 0) / 2 ** 30
    if free < MIN_FREE_GIB:
        return {"palier": n, "refus": f"mémoire libre {free:.2f} Gio < {MIN_FREE_GIB} Gio"}
    bench = [sys.executable, "-X", "utf8", str(HERE / "benchmark_inventory_l10.py")]
    work = qa_owned.owned_dir(f"horizon-qa-m06-l05-perf-{n}-")
    server = log = None
    res: dict = {"palier": n}
    try:
        p = subprocess.run(bench + ["prepare", str(n), str(work)], cwd=ROOT, capture_output=True, text=True,
                           encoding="utf-8")
        if p.returncode:
            return {**res, "erreur_preparation": p.stderr[-1500:]}
        prep = json.loads(p.stdout.strip().splitlines()[-1])
        c = subprocess.run(bench + ["compute", str(work), prep["slug"], prep["org"]], cwd=ROOT, capture_output=True,
                           text=True, encoding="utf-8")
        if c.returncode:
            return {**res, "erreur_calcul": c.stderr[-1500:]}
        comp = json.loads(c.stdout.strip().splitlines()[-1])
        comp.pop("_fp", None)
        res.update(references=prep["references"], entrainement_s=prep["entrainement_s"],
                   moteur={k: comp.get(k) for k in ("calcul_s", "pic_memoire_mib", "etapes_s", "niveaux")})
        s = subprocess.run([sys.executable, "-X", "utf8", __file__, "setup", str(work), prep["slug"], prep["org"]],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
        if s.returncode:
            return {**res, "erreur_comptes": s.stderr[-1500:]}
        creds = json.loads(s.stdout.strip().splitlines()[-1])["creds"]
        log = open(work / "server.log", "w", encoding="utf-8")
        server = subprocess.Popen([sys.executable, "-X", "utf8", "-m", "uvicorn", "src.serve.api:app", "--host",
                                   "127.0.0.1", "--port", str(port)], cwd=ROOT, env=_server_env(work),
                                  stdout=log, stderr=subprocess.STDOUT)
        if not _wait_port(port):
            return {**res, "erreur_serveur": "le serveur isolé ne répond pas"}
        nav = []
        for label, extra in (("reel", []), *([("consultation", ["--synthetique", str(consult)])] if consult else [])):
            rep = out_dir / f"perf_{n}_{label}.json"
            b = subprocess.run(["node", str(HERE / "perf_m06_l05.mjs"), str(port), creds, prep["slug"], str(rep),
                                *extra], cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
            doc = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else {"erreur": b.stderr[-1500:]}
            doc["mode"] = "réel (serveur isolé)" if label == "reel" else f"fixture de liste ({consult} réf.)"
            nav.append(doc)
        res["navigateur"] = nav
        res["serveur_rss_mio"] = _rss_mib(server.pid)
        return res
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(10)
        if log is not None:
            log.close()
        qa_owned.remove_owned(work)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", nargs="?", default="run")
    ap.add_argument("arg", nargs="*")
    ap.add_argument("--paliers", default="100,1000")
    ap.add_argument("--consultation", type=int, default=10000, help="palier de consultation sur le plus grand palier")
    ap.add_argument("--port", type=int, default=8071)
    ap.add_argument("--save", default=str(OUT))
    a = ap.parse_args()
    if a.cmd == "setup":
        print(json.dumps(setup(Path(a.arg[0]), a.arg[1], a.arg[2])))
        return
    paliers = [int(x) for x in a.paliers.split(",")]
    out = Path(a.save)
    out.parent.mkdir(parents=True, exist_ok=True)
    results = []
    for n in paliers:
        r = run_palier(n, a.port, a.consultation if n == max(paliers) else 0, out.parent)
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "navigateur"}, ensure_ascii=False), flush=True)
    out.write_text(json.dumps({"banc": "perf_m06_l05", "graine": 20261229, "jour_de_decision": TODAY,
                               "paliers": results}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
