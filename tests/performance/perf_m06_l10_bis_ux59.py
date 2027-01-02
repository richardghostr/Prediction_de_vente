"""M06-L10-BIS (lot H, UX-59) : décomposition du coût de première ouverture des analyses à 10 000 références.

Même jeu synthétique que `perf_m06_l06.py` (graine 20261229, aucune graine scientifique), écrit comme une version
publiée (`sales_daily.csv.gz`). Phases mesurées séparément, dans un processus neuf par palier :
  - décompression gzip ; lecture CSV typée (`A.read_table`) ; préparation (`A._prepare`) ;
  - profil cProfile de la préparation (20 fonctions les plus coûteuses) ;
  - première analyse (cache d'agrégats vide) ; pic de mémoire de travail.
Aucun espace, serveur ni version M03 n'est écrit ni modifié.

    python -X utf8 tests/performance/perf_m06_l10_bis_ux59.py [--paliers 1000,10000] [--reps 3] [--save f.json]
"""
import argparse
import cProfile
import datetime as dt
import gzip
import io
import json
import pstats
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MIN_FREE = {1000: 0.8, 10000: 1.4}


def one(n_refs: int, reps: int) -> dict:
    from src.analytics import sales as A
    from tests.performance.perf_m06_l06 import frame, peak_rss
    df, labels, days = frame(n_refs)
    gz = gzip.compress(df.to_csv(index=False).encode("utf-8"), compresslevel=6)
    rows = len(df)
    del df
    rec = {"references": n_refs, "rows": rows, "days": days, "gz_mio": round(len(gz) / 2 ** 20, 2), "reps": reps}
    phases = {"gunzip": [], "read_table": [], "prepare": [], "total": [], "analyse_froid": []}
    for _ in range(reps):
        t0 = time.perf_counter()
        raw = gzip.decompress(gz)
        t1 = time.perf_counter()
        tab = A.read_table(raw)
        t2 = time.perf_counter()
        D = A._prepare(("bench", "dsv", "m"), "dsv", tab, labels, {"stats": {"target": "quantity_sold"}})
        t3 = time.perf_counter()
        A.invalidate()
        A.load = lambda ws, D=D: D
        A.analyze(None)
        t4 = time.perf_counter()
        for k, v in zip(phases, (t1 - t0, t2 - t1, t3 - t2, t3 - t0, t4 - t3)):
            phases[k].append(round(v * 1000))
        del raw, tab, D
    rec["phases_ms"] = {k: {"valeurs": v, "mediane": statistics.median(v)} for k, v in phases.items()}
    tab = A.read_table(gzip.decompress(gz))
    prof = cProfile.Profile()
    prof.enable()
    A._prepare(("bench", "dsv", "m"), "dsv", tab, labels, {"stats": {"target": "quantity_sold"}})
    prof.disable()
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(20)
    rec["profil_prepare"] = [ln for ln in s.getvalue().splitlines() if ln.strip()][-24:]
    rec["pic_memoire_mio"] = round(peak_rss() / 2 ** 20)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paliers", default="1000,10000")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--un", type=int)
    ap.add_argument("--save")
    a = ap.parse_args()
    if a.un:
        print(json.dumps(one(a.un, a.reps), ensure_ascii=False))
        return
    from tests.performance.perf_m06_l06 import free_gib
    out = {"date": dt.datetime.now().isoformat(timespec="seconds"), "paliers": []}
    for n in (int(x) for x in a.paliers.split(",")):
        free = free_gib()
        if free < MIN_FREE.get(n, 1.0):
            out["paliers"].append({"references": n, "refus": f"RAM libre {free:.2f} Gio < {MIN_FREE.get(n, 1.0)} Gio"})
            print(f"palier {n} refusé : RAM libre {free:.2f} Gio", flush=True)
            continue
        p = subprocess.run([sys.executable, "-X", "utf8", __file__, "--un", str(n), "--reps", str(a.reps)],
                           capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT))
        if p.returncode != 0:
            out["paliers"].append({"references": n, "erreur": p.stderr[-800:]})
            print(p.stderr[-800:], flush=True)
            continue
        rec = json.loads(p.stdout.strip().splitlines()[-1])
        out["paliers"].append(rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "profil_prepare"}, ensure_ascii=False), flush=True)
        print("\n".join(rec["profil_prepare"]), flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
