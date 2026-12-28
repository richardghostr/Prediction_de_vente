"""Équivalence et performance avant / après des optimisations STK-23 (M05-L10-BIS §4), à protocole identique.

Pour chaque palier : un espace préparé par `benchmark_inventory_l10.py prepare` (graine du banc 20261229, données
synthétiques, aucune graine réservée), puis trois calculs dans trois processus, sur le MÊME espace :

1. `reference` : code L10 livré (`--ref`, arbre de travail détaché au SHA de référence) ;
2. `optimise_sans_cache` : code courant, cache de reconstitution supprimé avant le calcul ;
3. `optimise_cache` : code courant, cache enregistré par le calcul 2 (second calcul compatible).

Avant chaque calcul, les jeux publiés sont supprimés (dossier QA possédé seulement) : chaque document comparé est
réellement recalculé, jamais relu. Le document publié COMPLET est comparé à celui de la référence (niveaux,
quantités, projections, calendriers, avertissements, motifs, contraintes, décisions, unités, coûts, indicateurs,
empreintes), hors champs de mesure du calcul (`computed_at`, `duration_s`, `etapes_s`, `computed_by`) et hors champ
nouveau `cache_reconstitution`. Toute autre différence est listée (chemin, valeurs). Mesure technique, jamais une
évaluation scientifique.

    python -X utf8 tests/performance/equivalence_m05_l10bis.py --ref <arbre L10> --paliers 100,500,1000 \\
        [--reuse 1000=<dossier préparé>] [--save f.json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
VOLATILE = {"computed_at", "duration_s", "etapes_s", "computed_by", "cache_reconstitution"}
MIN_FREE_GIB = 1.5

RUNNER = r'''
import ctypes, json, os, shutil, sys, time
from ctypes import wintypes
from pathlib import Path
root, work, slug, org, out, drop_cache = sys.argv[1:7]
sys.path.insert(0, root)
os.environ["WORKSPACES_DIR"] = str(Path(work) / "workspaces")
os.environ["HORIZON_SECURITY_DB"] = str(Path(work) / "security.sqlite")
os.environ["HORIZON_ENV"] = "development"
os.environ["HORIZON_ENFORCE_TRAINING_CONTEXT"] = "0"
marker = json.loads((Path(work) / ".horizon-owner.json").read_text(encoding="utf-8"))
assert marker == {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}, "dossier non possédé"
from src.inventory import recommend as R
from src.workspace.store import get_workspace
ws = get_workspace(slug)
for f in (Path(ws.path) / R.DIR).glob("rec-*.json"):
    f.unlink()
if drop_cache == "1" and (Path(ws.path) / "inventory" / "cache").exists():
    shutil.rmtree(Path(ws.path) / "inventory" / "cache")
t = time.perf_counter()
head = R.compute(ws, organization_id=org, actor="equivalence")
dur = round(time.perf_counter() - t, 2)
class PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t), ("a", ctypes.c_size_t), ("b", ctypes.c_size_t),
                ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]
pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
k32 = ctypes.windll.kernel32; k32.GetCurrentProcess.restype = wintypes.HANDLE
get = ctypes.windll.psapi.GetProcessMemoryInfo
get.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
get(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
doc = R.load(ws.path, head["set_id"])
Path(out).write_text(json.dumps({"calcul_s": dur, "pic_memoire_mib": round(pmc.PeakWorkingSetSize / 2 ** 20, 1),
                                 "pic_prive_mib": round(pmc.PeakPagefileUsage / 2 ** 20, 1),
                                 "etapes_s": head.get("etapes_s"), "cache": head.get("cache_reconstitution"),
                                 "doc": doc}, ensure_ascii=False, sort_keys=True), encoding="utf-8")
'''


def diff(a, b, path="", out=None, limit=40):
    """Différences entre deux documents JSON (chemin, valeur de référence, valeur optimisée)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if not path and k in VOLATILE:
                continue
            if k not in a or k not in b:
                out.append({"chemin": f"{path}/{k}", "reference": a.get(k, "<absent>"),
                            "optimise": b.get(k, "<absent>")})
            else:
                diff(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"chemin": path, "reference": f"{len(a)} éléments", "optimise": f"{len(b)} éléments"})
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b and not (isinstance(a, float) and isinstance(b, float) and a != a and b != b):
        out.append({"chemin": path, "reference": a, "optimise": b})
    return out


def run(root: Path, work: Path, slug: str, org: str, out: Path, drop_cache: bool) -> dict:
    p = subprocess.run([sys.executable, "-X", "utf8", "-c", RUNNER, str(root), str(work), slug, org, str(out),
                        "1" if drop_cache else "0"], cwd=root, capture_output=True, text=True, encoding="utf-8")
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    return json.loads(out.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--paliers", default="100,500,1000")
    ap.add_argument("--reuse", action="append", default=[], help="palier=dossier préparé (possédé) à réutiliser")
    ap.add_argument("--save")
    a = ap.parse_args()
    import qa_owned
    from src.utils.memory import available_bytes
    reuse = {int(x.split("=", 1)[0]): Path(x.split("=", 1)[1]) for x in a.reuse}
    results = []
    for spec in a.paliers.split(","):
        n = int(spec)
        free = (available_bytes() or 0) / 2 ** 30
        if free < MIN_FREE_GIB:
            results.append({"palier": n, "refus": f"mémoire libre {free:.2f} Gio < {MIN_FREE_GIB} Gio"})
            continue
        work = reuse.get(n)
        own = work is None
        if own:
            work = qa_owned.owned_dir(f"horizon-qa-m05-l10bis-eq-{n}-")
        if not qa_owned.is_owned(work):
            raise SystemExit(f"{work} : dossier non possédé")
        try:
            prep_file = work / "prep.json"
            if not prep_file.exists():
                bench = ROOT / "tests" / "performance" / "benchmark_inventory_l10.py"
                p = subprocess.run([sys.executable, "-X", "utf8", str(bench), "prepare", str(n), str(work)],
                                   cwd=ROOT, capture_output=True, text=True,
                                   encoding="utf-8")
                if p.returncode:
                    raise RuntimeError(p.stderr[-2000:])
                prep_file.write_text(p.stdout.strip().splitlines()[-1], encoding="utf-8")
            prep = json.loads(prep_file.read_text(encoding="utf-8").strip().splitlines()[-1])
            res = {}
            for name, root, drop in (("reference", Path(a.ref), True), ("optimise_sans_cache", ROOT, True),
                                     ("optimise_cache", ROOT, False)):
                res[name] = run(root, work, prep["slug"], prep["org"], work / f"eq-{name}.json", drop)
            ref = res["reference"]["doc"]
            row = {"palier": n, "references": len(ref["recommendations"]),
                   "niveaux": {lv: sum(r["level"] == lv for r in ref["recommendations"]) for lv in "ABC"}}
            for name in ("reference", "optimise_sans_cache", "optimise_cache"):
                r = res[name]
                row[name] = {k: r[k] for k in ("calcul_s", "pic_memoire_mib", "pic_prive_mib", "etapes_s")}
                row[name]["cache"] = r.get("cache") or (r["doc"].get("cache_reconstitution"))
                if name != "reference":
                    d = diff(ref, r["doc"])
                    row[name]["differences"] = len(d)
                    row[name]["exemples"] = d[:10]
                    row[name]["identique"] = not d
            results.append(row)
            brief = {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "etapes_s"})
                     for k, v in row.items()}
            print(json.dumps(brief, ensure_ascii=False, default=str))
        finally:
            if own:
                qa_owned.remove_owned(work)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        Path(a.save).write_text(json.dumps({"banc": "equivalence_m05_l10bis", "graine": 20261229, "paliers": results},
                                           ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
