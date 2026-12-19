"""M03-L08-E — étude des formats de stockage d'une version de données (mesures reproductibles).

Formats comparés sur la table normalisée de l'entreprise synthétique E :
  - `csv_gz`        : format actuel (`sales_daily.csv.gz`, CSV déterministe, gzip niveau 6, mtime 0) ;
  - `csv_gz_month`  : même contenu partitionné par mois (`AAAA-MM.csv.gz`) ;
  - `parquet`       : seulement si `pyarrow` est DÉJÀ installé (aucune installation par ce script) ;
  - `duckdb`        : seulement si `duckdb` est DÉJÀ installé.
Un format dont la bibliothèque manque est rapporté « non mesuré », jamais estimé.

Chaque opération (écriture, lecture complète, lecture d'un mois, lecture d'une série) tourne dans un processus
enfant neuf : pic RSS du processus (PeakWorkingSetSize / VmHWM) et RSS après préparation, donc le surcoût propre
à l'opération ; durée murale ; taille sur disque. La lecture complète vérifie l'empreinte canonique exacte
(`canonical-v2`) : un format qui ne restitue pas les identifiants texte (« 007 ») ou les entiers exacts échoue.

Usage :
  python -X utf8 tests/performance/benchmark_storage.py --rows 100000 500000 --repeat 3 --save storage_l08
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

FORMATS = ("csv_gz", "csv_gz_month", "parquet", "duckdb")
OPERATIONS = ("write", "read_full", "read_month", "read_series")
COLUMNS = ["date", "store_id", "product_id", "quantity", "day_status"]


def table(rows: int):
    import benchmark_ingestion as bi
    n_series, n_days = bi.shape("csv", rows)
    raw = bi._frame(n_series, n_days)
    df = raw.rename(columns={"store": "store_id", "sku": "product_id", "qty": "quantity"})
    df["day_status"] = "observed"
    return df[COLUMNS]


def available(fmt: str) -> bool:
    module = {"parquet": "pyarrow", "duckdb": "duckdb"}.get(fmt)
    if module is None:
        return True
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def _gzip(data: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=6) as gz:
        gz.write(data)
    return buf.getvalue()


def write(fmt: str, df, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if fmt == "csv_gz":                                # comme versions.write_version (octets en mémoire)
        (target / "sales_daily.csv.gz").write_bytes(_gzip(df.to_csv(index=False).encode("utf-8")))
    elif fmt == "csv_gz_month":
        month = df["date"].str[:7]
        for key, part in df.groupby(month, sort=True):
            (target / f"{key}.csv.gz").write_bytes(_gzip(part.to_csv(index=False).encode("utf-8")))
    elif fmt == "parquet":
        df.to_parquet(target / "sales.parquet", index=False, compression="zstd")
    elif fmt == "duckdb":
        import duckdb
        con = duckdb.connect(str(target / "sales.duckdb"))
        con.register("df", df)
        con.execute("CREATE TABLE sales AS SELECT * FROM df")
        con.close()


def read(fmt: str, target: Path, *, month: str = "", series: tuple = ()):
    import pandas as pd
    dtypes = {"date": str, "store_id": str, "product_id": str, "quantity": "int64", "day_status": str}
    if fmt == "csv_gz":
        df = pd.read_csv(target / "sales_daily.csv.gz", dtype=dtypes, keep_default_na=False)
    elif fmt == "csv_gz_month":
        files = [target / f"{month}.csv.gz"] if month else sorted(target.glob("*.csv.gz"))
        df = pd.concat([pd.read_csv(f, dtype=dtypes, keep_default_na=False) for f in files], ignore_index=True)
    elif fmt == "parquet":
        filters = [("date", ">=", f"{month}-01"), ("date", "<=", f"{month}-31")] if month else None
        df = pd.read_parquet(target / "sales.parquet", filters=filters)
    else:
        import duckdb
        con = duckdb.connect(str(target / "sales.duckdb"), read_only=True)
        where = f"WHERE substr(date, 1, 7) = '{month}'" if month else ""
        df = con.execute(f"SELECT * FROM sales {where}").df()
        con.close()
    if month and fmt == "csv_gz":
        df = df[df["date"].str.startswith(month)]
    if series:
        df = df[df["store_id"].eq(series[0]) & df["product_id"].eq(series[1])]
    return df


def tree_bytes(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def inner(fmt: str, op: str, rows: int, target: Path) -> Dict[str, Any]:
    import benchmark_ingestion as bi
    from src.ingestion.ids import canonical_fingerprint
    df = table(rows)
    reference = canonical_fingerprint(df) if op == "read_full" else None
    month = df["date"].iloc[len(df) // 2][:7]
    series = (df["store_id"].iloc[0], df["product_id"].iloc[0])
    if op != "write":
        write(fmt, df, target)
    del df
    before = bi.self_memory()
    t0 = time.perf_counter()
    if op == "write":
        df = table(rows)
        before = bi.self_memory()
        t0 = time.perf_counter()
        write(fmt, df, target)
        out = {"stored_bytes": tree_bytes(target), "files": sum(1 for _ in target.rglob("*") if _.is_file())}
    elif op == "read_full":
        got = read(fmt, target)
        out = {"rows": int(len(got)), "fingerprint_identical": canonical_fingerprint(got[COLUMNS]) == reference}
    elif op == "read_month":
        out = {"rows": int(len(read(fmt, target, month=month)))}
    else:
        out = {"rows": int(len(read(fmt, target, series=series)))}
    seconds = time.perf_counter() - t0
    after = bi.self_memory()
    return {"format": fmt, "operation": op, "rows_table": rows, "seconds": round(seconds, 3),
            "rss_before_mib": round(before["rss"] / 2**20, 1), "peak_rss_mib": round(after["peak_rss"] / 2**20, 1),
            "added_peak_mib": round(max(0, after["peak_rss"] - before["rss"]) / 2**20, 1), **out}


def child(fmt: str, op: str, rows: int) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="horizon-storage-l08-") as tmp:
        proc = subprocess.run([sys.executable, "-X", "utf8", __file__, "--inner", fmt, op, str(rows), tmp],
                              capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=ROOT)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode or not lines:
        return {"format": fmt, "operation": op, "rows_table": rows, "status": "échec",
                "error": (proc.stderr or proc.stdout).strip().splitlines()[-4:]}
    return {"status": "mesuré", **json.loads(lines[-1])}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, nargs="+", default=[100_000])
    p.add_argument("--formats", nargs="+", default=list(FORMATS))
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--save", default="")
    p.add_argument("--inner", nargs=4, metavar=("FORMAT", "OP", "ROWS", "DIR"))
    a = p.parse_args()
    if a.inner:
        fmt, op, rows, target = a.inner
        print(json.dumps(inner(fmt, op, int(rows), Path(target))))
        return
    import benchmark_ingestion as bi
    results: List[Dict[str, Any]] = []
    for rows in a.rows:
        for fmt in a.formats:
            if not available(fmt):
                results.append({"format": fmt, "rows_table": rows, "status": "non mesuré",
                                "reason": f"bibliothèque absente du venv ({fmt}) : non installée (L08-E)"})
                print(json.dumps(results[-1], ensure_ascii=False), flush=True)
                continue
            for op in OPERATIONS:
                runs = [child(fmt, op, rows) for _ in range(a.repeat)]
                ok = [r for r in runs if r["status"] == "mesuré"]
                row = dict(ok[-1] if ok else runs[-1])
                if ok:
                    row["seconds_median"] = round(statistics.median(r["seconds"] for r in ok), 3)
                    row["seconds_worst"] = max(r["seconds"] for r in ok)
                    row["added_peak_mib_worst"] = max(r["added_peak_mib"] for r in ok)
                    row["repeat"] = len(ok)
                results.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    if a.save:
        out = HERE / "results" / f"{a.save}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({"sha": bi.git_sha(), "machine": bi.machine(), "results": results},
                                  ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    shutil.disk_usage(ROOT)                  # échoue tôt si le volume est inaccessible
    main()
