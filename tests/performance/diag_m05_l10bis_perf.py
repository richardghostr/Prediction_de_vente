"""Diagnostic STK-23 (M05-L10-BIS §1) : coût de chaque étape du calcul des recommandations, sur un espace préparé
par `benchmark_inventory_l10.py prepare` (données synthétiques, graine du banc 20261229).

Pour chaque étape publiée par `recommend.compute` (`etapes_s`), relève via l'API Windows (sans dépendance) :
- durée murale et temps CPU du processus ;
- mémoire physique résidente (working set) à la fin de l'étape et pic atteint jusque-là ;
- mémoire privée engagée (pagefile usage) : distingue la mémoire conservée de la mémoire temporaire libérée ;
- octets lus / écrits sur disque (GetProcessIoCounters).
Le calcul ne lance aucun sous-processus (vérifié : un seul PID) ; la taille des sources (fichiers de l'espace, panel en
mémoire) est publiée à part. Diagnostic technique, jamais une évaluation scientifique.

    python -X utf8 tests/performance/diag_m05_l10bis_perf.py <dossier> <slug> <org> [--out f.json]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


class _IO(ctypes.Structure):
    _fields_ = [(n, ctypes.c_ulonglong)
                for n in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]


def sample() -> dict:
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    h = k32.GetCurrentProcess()
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    get(h, ctypes.byref(pmc), pmc.cb)
    io = _IO()
    k32.GetProcessIoCounters.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    k32.GetProcessIoCounters(h, ctypes.byref(io))
    mib = 2 ** 20
    return {"ws_mib": round(pmc.WorkingSetSize / mib, 1), "pic_ws_mib": round(pmc.PeakWorkingSetSize / mib, 1),
            "prive_mib": round(pmc.PagefileUsage / mib, 1), "pic_prive_mib": round(pmc.PeakPagefileUsage / mib, 1),
            "lu_mib": round(io.ReadBytes / mib, 1), "ecrit_mib": round(io.WriteBytes / mib, 1),
            "cpu_s": round(time.process_time(), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("slug")
    ap.add_argument("org")
    ap.add_argument("--out")
    ap.add_argument("--fresh", action="store_true", help="supprime d'abord les jeux publiés (dossier QA possédé) : "
                    "les décisions comparées sont réellement recalculées, jamais relues")
    a = ap.parse_args()
    from benchmark_inventory_l10 import _env, fingerprint
    _env(Path(a.work))
    import pandas as pd  # noqa: F401  (import compté avant la première mesure)
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    ws = get_workspace(a.slug)
    if a.fresh:
        import qa_owned
        if not qa_owned.is_owned(Path(a.work)):
            raise SystemExit("--fresh : dossier non possédé, rien n'est supprimé")
        for f in (Path(ws.path) / R.DIR).glob("rec-*.json"):
            f.unlink()
    src_bytes = sum(f.stat().st_size for f in Path(ws.path).rglob("*") if f.is_file())
    trace, t0 = [], time.perf_counter()
    before = sample()

    def progress(step, part):
        trace.append({"etape": step, "t_s": round(time.perf_counter() - t0, 2), **sample()})
    head = R.compute(ws, organization_id=a.org, actor="diag", progress=progress)
    doc = R.load(ws.path, head["set_id"])
    fp = fingerprint(doc)
    out = {"debut": before, "etapes": trace, "etapes_s": head.get("etapes_s"), "calcul_s": round(
        time.perf_counter() - t0, 2), "pid": os.getpid(), "octets_espace_avant": src_bytes,
        "niveaux": fp["levels"], "decision_sha256": fp["decision_sha256"],
        "reconstitution": head.get("reconstitution")}
    print(json.dumps(out, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps({**out, "_fp": fp}, ensure_ascii=False, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    main()
