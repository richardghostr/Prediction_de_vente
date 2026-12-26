"""Benchmark de la construction des caractéristiques du modèle global (M04-L04).

Usage : python -X utf8 tests/performance/benchmark_features.py [--label nom] [--horizons 7,14] [séries…] [--save]
        (défaut : 100 500 2000 séries × 730 jours, horizon 7)

Entreprise synthétique M04 (`m04_synth.company`, graine de développement), ruptures censurées comme en L01. Mesure la
construction du jeu d'apprentissage complet de `GlobalGBMForecaster.fit` (panneau, puis toutes les origines au pas
retenu par `fit`), SANS apprentissage LightGBM : nombre de lignes et de colonnes, durée, pic de mémoire physique du
processus (RSS de crête du système). Un palier par processus ; un palier n'est lancé que si la mémoire libre dépasse
0,75 Gio + une estimation prudente du besoin, sinon « non mesuré ». Aucun seuil universel.
Résultat : docs/module_04/benchmark/features_l04.json (avec --save : ajout ou remplacement du libellé).
"""
from __future__ import annotations

import json
import math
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
OUT = ROOT / "docs" / "module_04" / "benchmark" / "features_l04.json"


def one(n_series: int, h: int) -> dict:
    import numpy as np
    import m04_synth
    from src.features.build import FeatureSpec
    from src.models import global_gbm as g
    per = max(1, n_series // len(m04_synth.PROFILES))
    raw, _ = m04_synth.company(m04_synth.DEV_SEED, days=DAYS, series_per_profile=per)
    df = raw.drop(columns="stock")
    df.loc[raw["stock"].to_numpy() <= 0, "quantity"] = np.nan
    del raw
    spec = FeatureSpec("date", ["store_id", "product_id"], "quantity", ["price", "on_promo"], h, [7, 14], [7, 28],
                       False, "FR", ["price"])
    m = g.GlobalGBMForecaster(spec, {"n_jobs": 1})
    t0 = time.perf_counter()
    keys, store_of, product_of = m._ids(df)
    m.stores = {v: i for i, v in enumerate(sorted(set(store_of.values())))}
    m.products = {v: i for i, v in enumerate(sorted(set(product_of.values())))}
    P = g._Panel(df, spec, keys, df["date"].max(), store_of, product_of)
    t1 = time.perf_counter()
    end = len(P.dates) - 1
    warm = min(120, max(28, end // 3))
    step = m._origin_step(end, warm, len(keys)) if hasattr(m, "_origin_step") else int(
        min(7, max(1, math.ceil(max(1, end - h + 1 - warm) * len(keys) * h / g.MAX_ROWS))))
    X, y = m._design(P, list(range(warm, end - h + 1, step)), end)
    t2 = time.perf_counter()
    return {"series": len(keys), "input_rows": int(len(df)), "horizon": h, "status": "mesuré",
            "feature_rows": int(len(X)), "feature_columns": int(X.shape[1]), "origin_step": step,
            "panel_s": round(t1 - t0, 3), "design_s": round(t2 - t1, 3),
            "us_per_feature_row": round(1e6 * (t2 - t1) / max(1, len(X)), 3),
            "matrix_mib": round(X.memory_usage(deep=True).sum() / 2**20, 1),
            "peak_rss_mib": round(peak_rss() / 2**20, 1)}


def main(label: str, tiers, horizons, save: bool) -> None:
    results = []
    for h in horizons:
        for n in tiers:
            free = free_bytes()
            need = n * DAYS * 900 + min(2_500_000, n * DAYS * h // 7) * 60 * 4 * 3
            if free < 0.75 * 2**30 + need:
                results.append({"series": n, "horizon": h, "status": "non mesuré", "motif": "mémoire libre insuffisante",
                                "free_gib": round(free / 2**30, 2), "need_gib": round(need / 2**30, 2)})
                print(json.dumps(results[-1], ensure_ascii=False), flush=True)
                continue
            proc = subprocess.run([sys.executable, "-X", "utf8", __file__, "--one", str(n), str(h)],
                                  capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
            if proc.returncode:
                results.append({"series": n, "horizon": h, "status": "échec",
                                "error": proc.stderr.strip().splitlines()[-3:]})
            else:
                results.append({**json.loads(proc.stdout.strip().splitlines()[-1]),
                                "free_gib_before": round(free / 2**30, 2)})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    if save:
        import numpy as np
        import pandas as pd
        doc = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {
            "lot": "M04-L04", "note": "Mesures de cette machine ; aucun seuil universel de performance.", "runs": {}}
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=ROOT).stdout.strip()
        doc["runs"][label] = {"commit": commit, "python": sys.version.split()[0], "pandas": pd.__version__,
                              "numpy": np.__version__, "platform": platform.platform(), "results": results}
        tmp = OUT.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(OUT)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--one"]:
        import logging
        logging.disable(logging.INFO)
        print(json.dumps(one(int(args[1]), int(args[2])), ensure_ascii=False))
    else:
        save = "--save" in args
        label, horizons, tiers, i = "courant", [7], [], 0
        while i < len(args):
            if args[i] == "--label":
                label, i = args[i + 1], i + 2
            elif args[i] == "--horizons":
                horizons, i = [int(x) for x in args[i + 1].split(",")], i + 2
            elif args[i] == "--save":
                i += 1
            else:
                tiers.append(int(args[i]))
                i += 1
        main(label, tiers or [100, 500, 2000], horizons, save)
