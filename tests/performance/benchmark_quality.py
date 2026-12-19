"""Benchmark du moteur qualité M03-L04 (`ingest.normalize`) par paliers.

Usage : python -X utf8 tests/performance/benchmark_quality.py [paliers…] [--out fichier.json]
        (défaut : 1000 10000 100000 500000 1000000)

Données 100 % synthétiques générées en mémoire, sous la forme que produit le lecteur (texte) : séries de
365 jours, ~5 % de jours absents, un second ticket 3 jours sur 10, une ligne négative (retour) sur 50, des ventes identiques légitimes,
prix avec virgule décimale, promotion « oui »/« non ». Chaque palier n'est lancé que si la mémoire physique
libre dépasse 0,75 Gio + une estimation du besoin du palier (protection de la machine locale, D11).
Mesures : temps (perf_counter), pic d'allocation Python/NumPy (tracemalloc), lignes par seconde.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark_contract import free_bytes  # noqa: E402
from src.workspace import ingest as ing  # noqa: E402

BYTES_PER_ROW = 1300          # ~1 000 mesurés au palier 100 000 (pic tracemalloc / lignes) + 30 % de marge
MAPPING = {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte",
           "price": "prix", "on_promo": "promo"}


def raw_frame(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_days = 365
    n_series = max(1, -(-n // int(n_days * 0.95 * 1.3)) + 1)   # par excès : on coupe ensuite à n lignes
    days = pd.date_range("2023-01-01", periods=n_days).strftime("%Y-%m-%d").to_numpy()
    series = np.repeat(np.arange(n_series), n_days)
    date = np.tile(days, n_series)
    keep = rng.random(series.size) >= 0.05
    keep[::n_days] = True                                       # première vente de chaque série présente
    series, date = series[keep], date[keep]
    extra = rng.random(series.size) < 0.3                        # un second ticket certains jours (lignes)
    series = np.concatenate([series, series[extra]])
    date = np.concatenate([date, date[extra]])
    m = series.size
    q = rng.poisson(4, m) + 1
    q[rng.random(m) < 0.02] = -1                                # retours
    price = np.round(rng.uniform(1, 20, m), 2)
    df = pd.DataFrame({
        "date": date,
        "magasin": pd.Series(series % 20).map(lambda i: f"M{i:02d}").to_numpy(dtype=object),
        "produit": pd.Series(series).map(lambda i: f"{i:06d}").to_numpy(dtype=object),
        "qte": q.astype(str).astype(object),
        "prix": pd.Series(price).map(lambda x: f"{x:.2f}".replace(".", ",")).to_numpy(dtype=object),
        "promo": np.where(rng.random(m) < 0.1, "oui", "non").astype(object),
    })
    # lignes rangées par série puis par jour (comme un export), coupées à exactement n
    return df.sort_values(["produit", "date"], kind="stable").head(n).reset_index(drop=True)


def measure(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return out, dt, peak


def main(tiers, out_path=None):
    results = []
    for n in tiers:
        need, free = n * BYTES_PER_ROW, free_bytes()
        if free < 0.75 * 2 ** 30 + need:
            results.append({"rows": n, "skipped": True, "reason": f"mémoire libre {free / 2 ** 30:.2f} Gio "
                            f"< 0,75 Gio + besoin estimé {need / 2 ** 30:.2f} Gio"})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        raw = raw_frame(n)
        (df, rep), dt, peak = measure(lambda r=raw: ing.normalize(
            r, MAPPING, number_conventions={"prix": "comma"}, require_decisions=False))
        c = rep["data_quality"]["counts"]
        assert c["accepted"] + c["quarantined"] + c["excluded"] == c["received"] == len(raw)
        results.append({"rows": len(raw), "series": int(rep["stats"]["n_series"]), "rows_out": len(df),
                        "seconds": round(dt, 3), "rows_per_second": int(len(raw) / dt) if dt else None,
                        "peak_mib": round(peak / 2 ** 20, 1), "bytes_per_row": int(peak / len(raw)),
                        "anomalies": sorted({a["rule_id"] for a in rep["data_quality"]["anomalies"]})})
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
        del raw, df, rep
    doc = {"benchmark": "quality_normalize", "python": sys.version.split()[0], "pandas": pd.__version__,
           "results": results}
    if out_path:
        Path(out_path).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


if __name__ == "__main__":
    args = sys.argv[1:]
    out = None
    if "--out" in args:
        i = args.index("--out")
        out = args[i + 1]
        args = args[:i] + args[i + 2:]
    main([int(a) for a in args] or [1000, 10000, 100000, 500000, 1000000], out)
