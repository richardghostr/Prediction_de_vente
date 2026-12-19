"""Benchmark du lecteur L02 : profilage complet puis relecture par lots, par paliers.

Usage : python -X utf8 tests/performance/benchmark_reader.py [--narrow] [paliers…]   (défaut : 1000 10000 100000)

`--narrow` : 4 colonnes au lieu de 6 (10⁶ lignes × 6 colonnes dépassent la limite M02 de 5·10⁶ cellules,
refus attendu et vérifié).

Chaque palier tourne dans un processus enfant (mesures mémoire propres au palier) et n'est lancé que si la
mémoire physique libre dépasse 0,75 Gio + une estimation du besoin du palier (protection de la machine
locale, D11). Fichier synthétique : CSV Windows-1252, séparateur « ; », décimales « , », dates JJ/MM/AAAA,
codes à zéros initiaux, libellés accentués. Il est écrit dans un dossier temporaire propre au palier,
supprimé à la fin.

Mesures : taille du fichier ; temps et débit de `scan_csv` (encodage vérifié sur tout le fichier, dialecte,
profil, tableau complet) et de `iter_batches` (empreinte vérifiée + relecture par lots de 50 000) ;
nombre de lots et de lignes lues ; pic de mémoire privée et pic de RSS du processus (Windows :
GetProcessMemoryInfo) ; somme des quantités relues comparée à l'oracle du générateur.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_contract import free_bytes  # noqa: E402

BATCH = 50_000


def process_memory() -> dict:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        if not kernel32.K32GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            raise OSError(ctypes.get_last_error())
        mib = 1024 ** 2
        return {"rss_mib": round(pmc.WorkingSetSize / mib, 1), "peak_rss_mib": round(pmc.PeakWorkingSetSize / mib, 1),
                "private_mib": round(pmc.PrivateUsage / mib, 1),
                "peak_private_mib": round(pmc.PeakPagefileUsage / mib, 1)}
    except (AttributeError, OSError):
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        return {"peak_rss_mib": round(peak, 1)}


def write_file(path: Path, n: int, seed: int = 0, narrow: bool = False) -> int:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=730).strftime("%d/%m/%Y").to_numpy()
    qty = rng.integers(0, 40, n)
    price = rng.integers(50, 500_000, n) / 100
    frame = pd.DataFrame({
        "Date": dates[np.arange(n) % len(dates)],
        "Magasin": [f"S{i:03d}" for i in rng.integers(0, 50, n)],
        "Code article": [f"{i:06d}" for i in rng.integers(0, 2000, n)],
        "Libellé": np.where(rng.integers(0, 2, n) == 0, "Café moulu été", "Thé vert"),
        "Quantité": qty,
        "Prix": [f"{p:,.2f}".replace(",", " ").replace(".", ",") for p in price],
    })
    if narrow:                      # 4 colonnes : 10⁶ lignes restent sous la limite M02 de 5·10⁶ cellules
        frame = frame.drop(columns=["Magasin", "Libellé"])
    frame.to_csv(path, sep=";", index=False, encoding="cp1252")
    return int(qty.sum())


def child(path: Path, n: int, expected: int) -> dict:
    """Mesure seule : le fichier a été écrit par un autre processus (pic mémoire = lecture uniquement)."""
    from src.ingestion import numbers, reader
    size = path.stat().st_size
    before = process_memory()
    t0 = time.perf_counter()
    profile, frame = reader.scan_csv(path, batch_rows=BATCH, budget={"rows": 0, "cells": 0})
    scan_s = time.perf_counter() - t0
    assert len(frame) == n and profile.rows == n
    after_scan = process_memory()
    del frame
    t0 = time.perf_counter()
    rows = batches = 0
    total = 0.0
    for batch in reader.iter_batches(path, profile, batch_rows=BATCH):
        batches += 1
        rows += len(batch)
        total += float(numbers.to_float_series(batch["Quantité"]).sum())
    replay_s = time.perf_counter() - t0
    after = process_memory()
    prix = next(c for c in profile.columns if c["name"] == "Prix")["number"]["convention"]
    return {"rows": n, "columns": len(profile.columns), "file_mib": round(size / 1024 ** 2, 2),
            "encoding": profile.encoding["label"], "scan_s": round(scan_s, 3), "scan_rows_per_s": int(n / scan_s),
            "scan_mib_per_s": round(size / 1024 ** 2 / scan_s, 2), "replay_s": round(replay_s, 3),
            "replay_rows_per_s": int(n / replay_s), "batches": batches, "rows_read": rows,
            "quantity_ok": total == expected, "price_convention": prix,
            "memory_before": before, "memory_after_scan": after_scan, "memory_after_replay": after}


def main(argv: list) -> None:
    if argv[:1] == ["--gen"]:
        print(write_file(Path(argv[1]), int(argv[2]), narrow=argv[3:4] == ["narrow"]))
        return
    if argv[:1] == ["--child"]:
        print(json.dumps(child(Path(argv[1]), int(argv[2]), int(argv[3]))))
        return
    narrow = "--narrow" in argv
    argv = [a for a in argv if a != "--narrow"]
    tiers = [int(x) for x in argv] or [1000, 10_000, 100_000]
    for n in tiers:
        need = 0.75 * 1024 ** 3 + n * 900          # ~0,9 Kio par ligne au pic (tableau objet + profil)
        free = free_bytes()
        if free < need:
            print(json.dumps({"rows": n, "skipped": f"mémoire libre {free // 1024 ** 2} Mio < {int(need) // 1024 ** 2} Mio"}))
            continue
        work = Path(tempfile.mkdtemp(prefix="pdv_tests_bench_reader_"))
        try:
            path = work / "ventes.csv"
            run = [sys.executable, "-X", "utf8", __file__]
            gen = subprocess.run(run + ["--gen", str(path), str(n)] + (["narrow"] if narrow else []),
                                 capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT), timeout=1800)
            expected = int(gen.stdout.strip())
            out = subprocess.run(run + ["--child", str(path), str(n), str(expected)], capture_output=True,
                                 text=True, encoding="utf-8", cwd=str(ROOT), timeout=1800)
            print(out.stdout.strip() or json.dumps({"rows": n, "error": out.stderr.strip()[-600:]}), flush=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main(sys.argv[1:])
