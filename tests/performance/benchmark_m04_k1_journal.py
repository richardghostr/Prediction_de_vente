"""Banc K1 (protocole de la consolidation complémentaire §2) : taille du journal avant et après archivage.

Journal synthétique d'un an : 52 émissions hebdomadaires (une par version publiée), 90 jours × N séries, prévision
et intervalles renseignés (pire cas de taille). Mesures : octets libres et archivés, taux de compression, temps
d'écriture, d'archivage, de lecture complète (`scan` + `load_rows`) avant et après, RSS de pointe.

    python -X utf8 tests/performance/benchmark_m04_k1_journal.py --work %TEMP%/horizon-qa-k1 --save f.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OWNER = '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}'
SEED = 32701


def _rss_mib():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except Exception:                       # psutil absent : mesure non disponible, publiée comme telle
        return None


def _bytes(d: Path, pattern: str) -> int:
    return sum(p.stat().st_size for p in d.glob(pattern) if p.is_file())


def _read_all(run_dir: Path) -> float:
    from src.evaluation import journal
    t = time.perf_counter()
    metas, bad = journal.scan(run_dir)
    n = sum(len(journal.load_rows(run_dir, m)) for m in metas)
    assert bad == 0 and n > 0
    return time.perf_counter() - t


def main(argv=None) -> int:
    from src.evaluation import journal
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--series", type=int, default=1000)
    ap.add_argument("--weeks", type=int, default=52)
    ap.add_argument("--save")
    a = ap.parse_args(argv)
    work = Path(a.work).resolve()
    if work.is_relative_to(ROOT):
        ap.error("--work doit être hors du dépôt")
    work.mkdir(parents=True, exist_ok=True)
    (work / ".horizon-owner.json").write_text(OWNER, encoding="utf-8")
    run_dir = work / f"run_{a.series}"
    if journal.journal_dir(run_dir).exists():
        ap.error(f"{run_dir} existe déjà : choisir un autre --work")
    rng = np.random.default_rng(SEED)
    series = [(f"S{i % 20:02d}", f"P{i:04d}") for i in range(a.series)]
    level = rng.gamma(2.0, 4.0, a.series)
    t0 = time.perf_counter()
    first = pd.Timestamp("2025-01-05")
    for w in range(a.weeks):
        o = first + pd.Timedelta(weeks=w)
        days = pd.date_range(o + pd.Timedelta(days=1), periods=90)
        n = len(days) * a.series
        pred = np.repeat(level, len(days)) * rng.uniform(0.7, 1.3, n)
        per = pd.DataFrame({"date": np.tile(days, a.series), "store_id": np.repeat([s for s, _ in series], len(days)),
                            "product_id": np.repeat([p for _, p in series], len(days)),
                            "h": np.tile(np.arange(1, 91), a.series), "pred": pred,
                            "unit": "pièce", "fallback_method": "modele"})
        q = {0.5: pred * 0.97, 0.1: pred * 0.55, 0.9: pred * 1.5, 0.025: pred * 0.3, 0.975: pred * 1.9}
        journal.record(run_dir, per, run={"run_id": "bench", "selected": "lightgbm"},
                       info={"origin": str(o.date())}, date_col="date", series_cols=["store_id", "product_id"],
                       horizon=90, dataset_version_id=f"v{w:02d}", dataset_status="publiée", quantiles=q)
    write_s = time.perf_counter() - t0
    d = journal.journal_dir(run_dir)
    loose_before = _bytes(d, "*.csv") + _bytes(d, "*.json")
    read_before = _read_all(run_dir)
    t = time.perf_counter()
    res = journal.archive(run_dir, str((first + pd.Timedelta(weeks=a.weeks)).date()), execute=True)
    archive_s = time.perf_counter() - t
    read_after = _read_all(run_dir)
    archived = _bytes(journal.archive_dir(run_dir), "*.zip")
    out = {"protocol": "docs/module_04/PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md §2", "seed": SEED,
           "series": a.series, "weeks": a.weeks, "rows_per_issue": 90 * a.series, "issues": res["issues"],
           "archives": len(res["archives"]), "bytes_loose_before": loose_before,
           "bytes_loose_after": _bytes(d, "*.csv") + _bytes(d, "*.json"), "bytes_archived": archived,
           "compression_ratio": round(loose_before / archived, 2) if archived else None,
           "bytes_per_row_loose": round(loose_before / (res["issues"] * 90 * a.series), 1),
           "bytes_per_row_archived": round(archived / (res["issues"] * 90 * a.series), 1),
           "write_s": round(write_s, 1), "archive_s": round(archive_s, 1),
           "read_all_before_s": round(read_before, 1), "read_all_after_s": round(read_after, 1),
           "rss_mib_end": (lambda r: None if r is None else round(r))(_rss_mib()),
           "python": sys.version.split()[0], "cpu_count": os.cpu_count()}
    txt = json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False, default=str)
    print(txt)
    if a.save:
        tmp = Path(a.save).with_name(Path(a.save).name + ".tmp")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, a.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
