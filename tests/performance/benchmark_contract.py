"""Benchmark du contrat L01 : validation vectorisée et empreinte canonique par paliers.

Usage : python -X utf8 tests/performance/benchmark_contract.py [paliers…]   (défaut : 100000 300000 1000000)

Données synthétiques générées en mémoire. Chaque palier n'est lancé que si la mémoire physique libre
dépasse 0,75 Gio + une estimation du besoin du palier (protection de la machine locale, D11).
Mesures : temps (perf_counter) et pic d'allocation Python/NumPy (tracemalloc).
"""
from __future__ import annotations

import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.ingestion.contract import DatasetMetadata  # noqa: E402
from src.ingestion.ids import canonical_fingerprint  # noqa: E402
from src.ingestion.validation import validate_frame  # noqa: E402


def free_bytes() -> int:
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return int(st.ullAvailPhys)
    except (AttributeError, OSError):
        import os
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")


def frame(n: int, seed: int = 0) -> pd.DataFrame:
    """Grille (série × jour) sans doublon de clé : n_series séries de 365 jours."""
    rng = np.random.default_rng(seed)
    n_days = 365
    n_series = max(1, n // n_days)
    n = n_series * n_days
    series = np.repeat(np.arange(n_series), n_days)
    sold = rng.poisson(3, n).astype(float)
    ret = np.minimum(rng.integers(0, 2, n), sold).astype(float)
    dates = np.tile(pd.date_range("2023-01-01", periods=n_days).to_numpy(), n_series)
    return pd.DataFrame({
        "date": dates, "entity_id": pd.Series(series % 20).map(lambda i: f"S{i:02d}").to_numpy(dtype=object),
        "product_id": pd.Series(series).map(lambda i: f"{i:07d}").to_numpy(dtype=object),
        "observation_status": np.where((sold == 0) & (ret == 0), "explicit_zero", "observed").astype(object),
        "quantity_sold": sold, "quantity_returned": ret, "quantity_net": sold - ret,
        "unit_price": np.round(rng.uniform(1, 20, n), 2), "on_promo": rng.random(n) < 0.1,
    })


def measure(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return out, dt, peak


def main(tiers):
    meta = DatasetMetadata("org-bench", "ws-bench", currency="EUR", unit_of_measure="unit")
    results = []
    for n in tiers:
        need = n * 500                      # ~500 octets/ligne mesurés (données + pic de l'empreinte)
        free = free_bytes()
        if free < (3 << 28) + need:            # 0,75 Gio toujours laissés libres
            results.append({"rows": n, "skipped": f"mémoire libre {free / 2**30:.2f} Gio insuffisante"})
            continue
        df = frame(n)
        data_mb = df.memory_usage(deep=True).sum() / 2**20
        report, t_val, p_val = measure(lambda d=df: validate_frame(d, meta))
        _, t_fp, p_fp = measure(lambda d=df: canonical_fingerprint(d))
        results.append({"rows": len(df), "data_mib": round(data_mb, 1), "validate_s": round(t_val, 3),
                        "validate_peak_mib": round(p_val / 2**20, 1), "fingerprint_s": round(t_fp, 3),
                        "fingerprint_peak_mib": round(p_fp / 2**20, 1), "valid": report.ok,
                        "free_gib_before": round(free / 2**30, 2)})
        del df
    print(json.dumps({"python": sys.version.split()[0], "pandas": pd.__version__, "results": results}, indent=1))


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [100_000, 300_000, 1_000_000])
