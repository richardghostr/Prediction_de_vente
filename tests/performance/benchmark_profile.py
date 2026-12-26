"""Benchmark du profilage des séries M04-L03 (`src/forecasting/profile.py`).

Usage : python -X utf8 tests/performance/benchmark_profile.py [séries…] [--save]
        (défaut : 100 500 2000 5000 séries × 730 jours)

Entreprise synthétique M04 (`m04_synth.company`, graine de développement, dix profils en parts égales), ruptures
de stock censurées comme en L01. Un palier par processus ; un palier n'est lancé que si la mémoire physique libre
dépasse 0,75 Gio + une estimation prudente du besoin, sinon il est rapporté « non mesuré ». Mesures : génération
(hors profilage), profilage à l'origine de fin de validation, sérialisation JSON stricte, pic de mémoire physique du
processus (RSS de crête du système, pas tracemalloc), taille du document. Aucun seuil universel : les chiffres
décrivent cette machine.
Résultat : docs/module_04/benchmark/profile_l03.json (avec --save).
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_assembly import peak_rss  # noqa: E402
from benchmark_contract import free_bytes  # noqa: E402

DAYS = 730
BYTES_PER_ROW = 800           # ~2 × le coût marginal mesuré (~400 o/ligne entre 100 et 500 séries)
OUT = ROOT / "docs" / "module_04" / "benchmark" / "profile_l03.json"


def one(n_series: int) -> dict:
    import numpy as np
    import m04_synth
    from src.forecasting.profile import profile_panel
    per = max(1, n_series // len(m04_synth.PROFILES))
    t0 = time.perf_counter()
    raw, _ = m04_synth.company(m04_synth.DEV_SEED, days=DAYS, series_per_profile=per)
    sp = m04_synth.splits(raw)
    df = raw.drop(columns="stock")
    out = raw["stock"].to_numpy() <= 0
    df["day_status"] = np.where(out, "stockout", np.where(df["quantity"].to_numpy() > 0, "observed", "explicit_zero"))
    df.loc[out, "quantity"] = np.nan
    del raw
    t1 = time.perf_counter()
    doc = profile_panel(df, "date", ["store_id", "product_id"], "quantity", sp["validation"][1])
    t2 = time.perf_counter()
    text = json.dumps(doc, ensure_ascii=False, allow_nan=False)
    t3 = time.perf_counter()
    return {"series": doc["n_series"], "rows": int(len(df)), "days": DAYS, "status": "mesuré",
            "generate_s": round(t1 - t0, 3), "profile_s": round(t2 - t1, 3), "serialize_s": round(t3 - t2, 3),
            "profile_ms_per_series": round(1000 * (t2 - t1) / max(1, doc["n_series"]), 3),
            "peak_rss_mib": round(peak_rss() / 2**20, 1), "document_kib": round(len(text.encode()) / 1024, 1)}


def main(tiers, save: bool) -> None:
    results = []
    for n in tiers:
        free = free_bytes()
        need = n * DAYS * BYTES_PER_ROW
        if free < 0.75 * 2**30 + need:
            results.append({"series": n, "status": "non mesuré", "motif": "mémoire libre insuffisante",
                            "free_gib": round(free / 2**30, 2), "need_gib": round(need / 2**30, 2)})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        proc = subprocess.run([sys.executable, "-X", "utf8", __file__, "--one", str(n)], capture_output=True,
                              text=True, encoding="utf-8", cwd=ROOT)
        if proc.returncode:
            results.append({"series": n, "status": "échec", "error": proc.stderr.strip().splitlines()[-3:]})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        res["free_gib_before"] = round(free / 2**30, 2)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    import numpy as np
    import pandas as pd
    doc = {"lot": "M04-L03", "python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
           "platform": platform.platform(), "seed": "DEV_SEED (m04_synth)", "results": results,
           "note": "Mesures de cette machine ; aucun seuil universel de performance n'en est déduit."}
    print(json.dumps(doc, indent=1, ensure_ascii=False))
    if save:
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(OUT)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--one"]:
        import logging
        logging.disable(logging.INFO)
        print(json.dumps(one(int(args[1])), ensure_ascii=False))
    else:
        save = "--save" in args
        tiers = [int(x) for x in args if x != "--save"]
        main(tiers or [100, 500, 2000, 5000], save)
