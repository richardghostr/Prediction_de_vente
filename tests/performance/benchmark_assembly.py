"""Benchmark de l'assemblage multi-fichiers M03-L05 : lecture, plan, cardinalités, conservation.

Usage : python -X utf8 tests/performance/benchmark_assembly.py [paliers…]   (défaut : 1000 10000 100000 500000)

Chaque palier tourne dans un processus séparé (pic de mémoire de travail propre au palier) et n'est lancé
que si la mémoire physique libre dépasse 0,75 Gio + une estimation du besoin (protection de la machine
locale, D11). Données synthétiques générées en mémoire : deux exports de ventes (un par magasin, colonnes
magasin, code article à zéros initiaux, quantité, prix), un catalogue d'articles et un fichier de prix
avec dates de validité. Mesures : temps de lecture (read_tables), temps d'assemblage (assemble, rapport de
conservation compris), pic de mémoire de travail du processus (Windows : PeakWorkingSetSize).
Résultat : tests/performance/results/assembly.json (avec --save).
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_contract import free_bytes  # noqa: E402

BYTES_PER_ROW = 2500          # estimation prudente (lecture + table canonique + provenance + jointures)


def peak_rss() -> int:
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        get = ctypes.windll.psapi.GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        get(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return int(pmc.PeakWorkingSetSize)
    except (AttributeError, OSError):
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def files(n: int, seed: int = 0) -> dict:
    """n lignes de ventes réparties en deux fichiers (un par magasin), sans recouvrement de clé."""
    rng = np.random.default_rng(seed)
    n_days = 365 if n >= 7300 else max(10, n // 4)
    n_products = max(1, round(n / (2 * n_days)))
    days = pd.date_range("2024-01-01", periods=n_days).strftime("%Y-%m-%d").to_numpy()
    out = {}
    total = 0
    for s, store in enumerate(["M01", "M02"]):
        k = n_products * n_days
        prod = np.repeat(np.arange(n_products), n_days)
        df = pd.DataFrame({"Date": np.tile(days, n_products), "Magasin": store,
                           "Code article": pd.Series(prod).map(lambda i: f"{i:06d}").to_numpy(dtype=object),
                           "Quantité": rng.poisson(3, k), "Prix": np.round(1 + (prod % 50) * 0.37, 2)})
        total += int(df["Quantité"].sum())
        buf = io.StringIO()
        df.to_csv(buf, sep=";", index=False)
        out[f"ventes_{store}.csv"] = buf.getvalue().encode("utf-8")
    codes = [f"{i:06d}" for i in range(n_products)]
    out["articles.csv"] = pd.DataFrame({"Code article": codes, "Libellé": [f"Article {c}" for c in codes]}) \
        .to_csv(sep=";", index=False).encode("utf-8")
    out["prix.csv"] = pd.DataFrame({"Code article": codes, "Date début": "2024-01-01", "Date fin": "2024-12-31",
                                    "Prix catalogue": np.round(1 + (np.arange(n_products) % 50) * 0.4, 2)}) \
        .to_csv(sep=";", index=False).encode("utf-8")
    return {"files": out, "rows": 2 * n_products * n_days, "quantity": total}


def one(n: int) -> dict:
    from src.workspace import assemble as asm
    data = files(n)
    t0 = time.perf_counter()
    tables, _ = asm.read_tables(list(data["files"].items()))
    t_read = time.perf_counter() - t0
    t0 = time.perf_counter()
    df, report = asm.assemble(tables)
    t_asm = time.perf_counter() - t0
    summary = (report.get("conservation") or {}).get("summary") or {}
    q_out = sum(float(v.get("sum") or 0) for v in (summary.get("quantity_out") or {}).values())
    return {"rows": data["rows"], "input_mib": round(sum(map(len, data["files"].values())) / 2**20, 1),
            "read_s": round(t_read, 3), "assemble_s": round(t_asm, 3), "rows_out": len(df),
            "quantity_conserved": q_out == data["quantity"], "conservation_complete":
            bool((report.get("conservation") or {}).get("complete")),
            "conflicts": len(report.get("conflicts") or []), "peak_working_set_mib": round(peak_rss() / 2**20, 1)}


def main(tiers, save: bool) -> None:
    results = []
    for n in tiers:
        free = free_bytes()
        if free < (3 << 28) + n * BYTES_PER_ROW:
            results.append({"rows": n, "skipped": f"mémoire libre {free / 2**30:.2f} Gio insuffisante"})
            continue
        proc = subprocess.run([sys.executable, "-X", "utf8", __file__, "--one", str(n)], capture_output=True,
                              text=True, encoding="utf-8", cwd=ROOT)
        if proc.returncode:
            results.append({"rows": n, "error": proc.stderr.strip().splitlines()[-1:]})
            continue
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        res["free_gib_before"] = round(free / 2**30, 2)
        results.append(res)
        print(json.dumps(res), flush=True)
    doc = {"python": sys.version.split()[0], "pandas": pd.__version__, "results": results}
    print(json.dumps(doc, indent=1))
    if save:
        (ROOT / "tests" / "performance" / "results" / "assembly.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--one"]:
        print(json.dumps(one(int(args[1]))))
    else:
        save = "--save" in args
        tiers = [int(x) for x in args if x != "--save"]
        main(tiers or [1_000, 10_000, 100_000, 500_000], save)
