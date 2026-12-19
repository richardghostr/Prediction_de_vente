"""Benchmark des imports incrémentaux M03-L07 : delta, ajout, correction, réimport identique.

Usage : python -X utf8 tests/performance/benchmark_incremental.py [paliers…] [--save]
        (défaut : 1000 10000 100000 500000)

Chaque palier tourne dans un processus séparé, dans une racine d'espaces temporaire effacée ensuite, et
n'est lancé que si la mémoire physique libre dépasse 0,75 Gio + une estimation du besoin (protection de la
machine locale) ; sinon il est rapporté « non mesuré ». Données synthétiques : n lignes (jour × série) sur
365 jours, quantités de Poisson. Séquence mesurée :
1. import initial des 300 premiers jours ;
2. delta seul (comparaison clé par clé + résumé) entre la version active et les 65 jours suivants ;
3. ajout des 65 jours suivants (publication complète) ;
4. correction explicite d'un magasin sur 31 jours ;
5. réimport identique de l'historique complet corrigé (aucune version : `unchanged`).
Mesures : durées, pic de mémoire physique du processus (RSS de crête du système, PAS tracemalloc), besoin
temporaire maximal déclaré par la publication, disque par version (gzip) et total.
Résultat : tests/performance/results/incremental.json (avec --save).
"""
from __future__ import annotations

import json
import os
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

from benchmark_assembly import peak_rss  # noqa: E402
from benchmark_contract import free_bytes  # noqa: E402

BYTES_PER_ROW = 3500          # estimation prudente (delta : deux tables + fusion externe)
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}
N_DAYS, BASE_DAYS = 365, 300


def frame(n: int) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n_series = max(1, round(n / N_DAYS))
    days = pd.date_range("2023-01-01", periods=N_DAYS).strftime("%Y-%m-%d").to_numpy()
    series = np.arange(n_series)
    return pd.DataFrame({"Date": np.tile(days, n_series),
                         "Magasin": np.repeat([f"M{i % 20:02d}" for i in series], N_DAYS),
                         "Article": np.repeat([f"A{i:05d}" for i in series], N_DAYS),
                         "Qte": rng.poisson(3, N_DAYS * n_series).astype(str)})


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def one(n: int) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="horizon-bench-l07-"))
    os.environ["WORKSPACES_DIR"] = str(tmp / "workspaces")
    try:
        from src.ingestion import delta as dmod
        from src.workspace import ingest as ingest_module
        from src.workspace import versions
        from src.workspace.ingest import ingest
        from src.workspace.store import create_workspace
        ws = create_workspace("Bench L07")
        staged = []
        real_ensure = versions.ensure_space
        versions.ensure_space = lambda path, needed, **kw: (staged.append(int(needed)),
                                                            real_ensure(path, needed, **kw))[1]
        full = frame(n)
        cut = pd.Timestamp("2023-01-01") + pd.Timedelta(days=BASE_DAYS)
        dates = pd.to_datetime(full["Date"])
        base, nxt = full[dates < cut], full[dates >= cut]
        store = full["Magasin"].iloc[0]
        fix_mask = (full["Magasin"] == store) & dates.between("2023-08-01", "2023-08-31")
        fix = full[fix_mask].assign(Qte=lambda d: (d["Qte"].astype(int) + 1).astype(str))

        def run(df, name, **kw):
            data = df.to_csv(index=False).encode("utf-8")
            t0 = time.perf_counter()
            r = ingest(ws, df, MAPPING, upload_name=name, upload_bytes=data, missing_days="zero",
                       holidays="none", **kw)
            return r, time.perf_counter() - t0

        r1, t_initial = run(base, "base.csv")
        # delta seul : comparaison clé par clé + résumé lisible (sans publication)
        _, parent, _ = ingest_module._active_table(ws)
        deposit = ingest_module.normalize(nxt, MAPPING, "zero")[0]
        t0 = time.perf_counter()
        dl = dmod.compare(parent, deposit)
        dmod.summary(dl)
        t_delta = time.perf_counter() - t0
        del parent, deposit, dl
        r2, t_append = run(nxt, "suite.csv")
        scope = {"start": "2023-08-01", "end": "2023-08-31", "stores": [store]}
        r3, t_correction = run(fix, "correction.csv", mode="correction", correction=scope, confirm=True)
        corrected = full.copy()
        corrected.loc[fix_mask, "Qte"] = fix["Qte"]
        r4, t_identical = run(corrected.sample(frac=1, random_state=1), "complet.csv")
        per_version = {v: round(_size(ws.path / "datasets" / v) / 2**20, 2) for v in versions.version_ids(ws.path)}
        return {"rows": len(full), "series": int(full.groupby(["Magasin", "Article"]).ngroups),
                "initial_rows": len(base), "append_rows": len(nxt), "correction_rows": len(fix),
                "initial_s": round(t_initial, 2), "delta_only_s": round(t_delta, 2),
                "append_s": round(t_append, 2), "correction_s": round(t_correction, 2),
                "identical_reimport_s": round(t_identical, 2),
                "outcomes": [r1["outcome"], r2.get("mode"), r3.get("mode"), r4["outcome"]],
                "versions": len(per_version), "version_mib": sorted(per_version.values()),
                "datasets_total_mib": round(_size(ws.path / "datasets") / 2**20, 2),
                "raw_mib": round(_size(ws.path / "raw") / 2**20, 2),
                "views_mib": round(sum(_size(ws.path / d) for d in ("data/original", "data/sources")) / 2**20, 2),
                "max_staged_mib": round(max(staged) / 2**20, 2) if staged else None,
                "peak_rss_mib": round(peak_rss() / 2**20, 1)}
    finally:
        from src.workspace.publish import _rmtree
        _rmtree(tmp)


def main(tiers, save: bool) -> None:
    results = []
    for n in tiers:
        free = free_bytes()
        if free < (3 << 28) + n * BYTES_PER_ROW:
            results.append({"rows": n, "status": "non mesuré",
                            "reason": f"mémoire libre {free / 2**30:.2f} Gio insuffisante"})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        proc = subprocess.run([sys.executable, "-X", "utf8", __file__, "--one", str(n)], capture_output=True,
                              text=True, encoding="utf-8", cwd=ROOT)
        if proc.returncode:
            results.append({"rows": n, "status": "échec", "error": proc.stderr.strip().splitlines()[-3:]})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        res["free_gib_before"] = round(free / 2**30, 2)
        results.append(res)
        print(json.dumps(res), flush=True)
    doc = {"python": sys.version.split()[0], "pandas": pd.__version__, "results": results}
    print(json.dumps(doc, indent=1, ensure_ascii=False))
    if save:
        (ROOT / "tests" / "performance" / "results" / "incremental.json").write_text(
            json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--one"]:
        import logging
        logging.disable(logging.INFO)
        print(json.dumps(one(int(args[1]))))
    else:
        save = "--save" in args
        tiers = [int(x) for x in args if x != "--save"]
        main(tiers or [1_000, 10_000, 100_000, 500_000], save)
