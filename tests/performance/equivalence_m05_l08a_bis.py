"""M05-L08-A-BIS §5 : optimisation du simulateur vérifiée à l'identique (graine de mise au point 50588 seulement).

Chaque cas (entreprise × décideur) est simulé deux fois dans le même processus : avec les implémentations de
référence (`_days` par filtre booléen, `_declared_calendar` sans mémoire, recopiées ci-dessous telles qu'avant
l'optimisation) puis avec le code courant. Comparés à l'identique : jours (stocks, réceptions, ventes, pertes),
lignes de commande, décisions et quantités, conservation, état terminal, journal de la chaîne (niveaux A/B/C,
motifs, exécutabilité). Temps (sans instrumentation) et pic de mémoire du processus publiés. Aucun état partagé
entre cas : un décideur neuf
par exécution.

    python -X utf8 tests/performance/equivalence_m05_l08a_bis.py [--days 56] [--companies a,b] [--save]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tests" / "performance"), str(ROOT)]

import experiment_m05_l08a as X  # noqa: E402
from src.inventory import sim_deciders as SD  # noqa: E402
from src.inventory import simulate as S  # noqa: E402
from src.inventory.policies import base as BS  # noqa: E402

SEED = 50588                                   # mise au point (PROTOCOLE_L08_A_BIS §1)
OUT = ROOT / "docs" / "module_05" / "benchmark" / "l08a_bis" / "equivalence_optimisation.json"


def ref_days(x):
    d = x.projection.days if x.projection is not None else None
    if d is None or d.empty:
        return pd.DataFrame()
    return d[(d["store_id"] == x.store_id) & (d["product_id"] == x.product_id)].sort_values("date")


def ref_calendar(view, kind, store):
    out = {}
    for k, st_, sup, day, status, known in sorted(view.calendar_rows(), key=lambda r: r[5]):
        if k == kind and st_ == store:
            out[view.start + pd.Timedelta(days=int(day))] = status
    return out


def once(company, name, days, reference):
    saved = (BS._days, SD._declared_calendar)
    if reference:
        BS._days, SD._declared_calendar = ref_days, ref_calendar
    try:
        env = X.environment(company, SEED, days, set())
        dec = X.make(env, name)
        t0 = time.perf_counter()
        res = S.run(env, dec, eval_start=days // 2)
        dt = time.perf_counter() - t0
    finally:
        BS._days, SD._declared_calendar = saved
    log = json.dumps(getattr(dec, "log", []), default=str, sort_keys=True)
    return res, log, dt


def same(a, b, log_a, log_b):
    diffs = []
    for f in ("days", "lines", "decisions"):
        try:
            pd.testing.assert_frame_equal(getattr(a, f), getattr(b, f), check_exact=True)
        except AssertionError as e:
            diffs.append(f"{f}: {str(e)[:200]}")
    for f in ("conservation", "terminal", "meta"):
        ja = json.dumps(getattr(a, f), default=str, sort_keys=True)
        if ja != json.dumps(getattr(b, f), default=str, sort_keys=True):
            diffs.append(f)
    if log_a != log_b:
        diffs.append("journal_chaine")
    return diffs


def peak_mib():
    """Pic de mémoire du processus (Windows : PeakWorkingSetSize ; Linux : ru_maxrss), sans dépendance."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        c = PMC()
        c.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE            # pseudo-handle 64 bits (jamais tronqué)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return None
        return round(c.PeakWorkingSetSize / 2 ** 20, 1)
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except ImportError:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=56)
    ap.add_argument("--companies", default="ecommerce,supermarche,perissables")
    ap.add_argument("--decider", default="H_F0")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    rows = []
    for company in a.companies.split(","):
        r0, l0, t0 = once(company, a.decider, a.days, True)
        r1, l1, t1 = once(company, a.decider, a.days, False)
        d = same(r0, r1, l0, l1)
        rows.append({"company": company, "decider": a.decider, "days": a.days, "identical": not d, "differences": d,
                     "seconds_reference": round(t0, 1), "seconds_optimised": round(t1, 1),
                     "decisions": int(len(r1.decisions)), "chain_entries": len(json.loads(l1))})
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    out = {"seed": SEED, "protocol": "docs/module_05/PROTOCOLE_L08_A_BIS.md §5", "rows": rows,
           "all_identical": all(r["identical"] for r in rows), "process_peak_mib": peak_mib()}
    if a.save:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        tmp.replace(OUT)
    print("identique" if out["all_identical"] else "DIFFÉRENCES")


if __name__ == "__main__":
    main()
