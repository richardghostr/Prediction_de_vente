"""Benchmark du versionnement M03-L06 : stockage brut, empreintes, compression, publication, restauration.

Usage : python -X utf8 tests/performance/benchmark_versioning.py [paliers…] [--save]
        (défaut : 1000 10000 100000 500000)

Chaque palier tourne dans un processus séparé, dans une racine d'espaces temporaire effacée ensuite, et
n'est lancé que si la mémoire physique libre dépasse 0,75 Gio + une estimation du besoin (protection de la
machine locale). Données synthétiques : n lignes (date × magasin × article, quantités de Poisson).
Mesures, pour deux imports successifs, un retour arrière vers le premier puis un réimport identique :
* stockage brut (copie immuable adressée par contenu, SHA-256 compris) ;
* empreinte canonique exacte (canonical-v2) de la table normalisée ;
* compression gzip de la table normalisée ;
* publication complète d'un import (normalisation, qualité, version, transaction) ;
* retour arrière (vérification complète des empreintes + reconstruction des vues) ;
* tailles : fichier déposé, brut conservé, version (gzip), vues de travail ; pic de mémoire de travail.
Résultat : tests/performance/results/versioning.json (avec --save).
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

BYTES_PER_ROW = 3000          # estimation prudente (lecture, normalisation, qualité, sérialisations)
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}


def frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_days = 365 if n >= 7300 else max(60, n // 4)
    n_series = max(1, round(n / n_days))
    days = pd.date_range("2023-01-01", periods=n_days).strftime("%Y-%m-%d").to_numpy()
    series = np.arange(n_series)
    return pd.DataFrame({"Date": np.tile(days, n_series),
                         "Magasin": np.repeat([f"M{i % 20:02d}" for i in series], n_days),
                         "Article": np.repeat([f"A{i:05d}" for i in series], n_days),
                         "Qte": rng.poisson(3, n_days * n_series).astype(str)})


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def one(n: int) -> dict:
    tmp = Path(tempfile.mkdtemp(prefix="horizon-bench-l06-"))
    os.environ["WORKSPACES_DIR"] = str(tmp / "workspaces")
    try:
        from src.ingestion.ids import canonical_fingerprint
        from src.workspace import dataset_ops, versions
        from src.workspace.ingest import ingest
        from src.workspace.publish import _rmtree
        from src.workspace.store import create_workspace
        ws = create_workspace("Bench L06")
        staged = []                                      # besoin temporaire déclaré à chaque publication
        real_ensure = versions.ensure_space
        versions.ensure_space = lambda path, needed, **kw: (staged.append(int(needed)), real_ensure(path, needed, **kw))[1]
        first, second = frame(n, 1), frame(n, 2)
        upload = first.to_csv(index=False).encode("utf-8")
        stage = tmp / "stage"
        stage.mkdir()
        t0 = time.perf_counter()
        versions.stage_blob(ws.path, stage, upload)
        t_raw = time.perf_counter() - t0
        normalized = first.rename(columns={"Date": "date", "Magasin": "store_id", "Article": "product_id",
                                           "Qte": "quantity"}).assign(quantity=lambda d: d["quantity"].astype(int))
        t0 = time.perf_counter()
        canonical_fingerprint(normalized)
        t_fp = time.perf_counter() - t0
        body = normalized.to_csv(index=False).encode("utf-8")
        t0 = time.perf_counter()
        packed = versions.gzip_bytes(body)
        t_gz = time.perf_counter() - t0
        _rmtree(stage)          # blobs en lecture seule (immuables)
        t0 = time.perf_counter()
        v1 = ingest(ws, first, MAPPING, upload_name="ventes.csv", upload_bytes=upload, missing_days="zero",
                    holidays="none")["dataset_version_id"]
        t_pub1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        ingest(ws, second, MAPPING, upload_name="ventes.csv", upload_bytes=second.to_csv(index=False).encode(),
               missing_days="zero", holidays="none")
        t_pub2 = time.perf_counter() - t0
        t0 = time.perf_counter()
        dataset_ops.activate(ws, v1, actor="bench")
        t_restore = time.perf_counter() - t0
        version_bytes = _size(ws.path / "datasets" / v1)
        views = sum(_size(ws.path / d) for d in ("data/original", "data/sources"))
        datasets_two = _size(ws.path / "datasets")
        raw_two = _size(ws.path / "raw")
        # Réimport des mêmes octets avec les mêmes choix : version et blob réutilisés (déduplication).
        t0 = time.perf_counter()
        again = ingest(ws, first, MAPPING, upload_name="ventes-copie.csv", upload_bytes=upload, missing_days="zero",
                       holidays="none")
        t_again = time.perf_counter() - t0
        dedup_saved = (len(upload) + version_bytes) - ((_size(ws.path / "raw") - raw_two)
                                                       + (_size(ws.path / "datasets") - datasets_two))
        return {"rows": len(first), "upload_mib": round(len(upload) / 2**20, 2),
                "store_raw_s": round(t_raw, 3), "fingerprint_s": round(t_fp, 3), "gzip_s": round(t_gz, 3),
                "gzip_ratio": round(len(packed) / max(1, len(body)), 3),
                "publish_first_s": round(t_pub1, 2), "publish_second_s": round(t_pub2, 2),
                "restore_s": round(t_restore, 2),
                "raw_mib": round(_size(ws.path / "raw") / 2**20, 2),
                "version_mib": round(version_bytes / 2**20, 2), "views_mib": round(views / 2**20, 2),
                "versions": len(versions.version_ids(ws.path)),
                "datasets_two_versions_mib": round(datasets_two / 2**20, 2),
                "reimport_reused_version": bool(again.get("version_reused")) and again["dataset_version_id"] == v1,
                "reimport_s": round(t_again, 2), "dedup_saved_mib": round(dedup_saved / 2**20, 2),
                "max_staged_mib": round(max(staged) / 2**20, 2) if staged else None,
                "view_consistent": versions.lineage(ws.path)["view_consistent"],
                "peak_working_set_mib": round(peak_rss() / 2**20, 1)}
    finally:
        from src.workspace.publish import _rmtree
        _rmtree(tmp)


def main(tiers, save: bool) -> None:
    results = []
    for n in tiers:
        free = free_bytes()
        if free < (3 << 28) + n * BYTES_PER_ROW:
            results.append({"rows": n, "skipped": f"mémoire libre {free / 2**30:.2f} Gio insuffisante"})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        proc = subprocess.run([sys.executable, "-X", "utf8", __file__, "--one", str(n)], capture_output=True,
                              text=True, encoding="utf-8", cwd=ROOT)
        if proc.returncode:
            results.append({"rows": n, "error": proc.stderr.strip().splitlines()[-3:]})
            print(json.dumps(results[-1], ensure_ascii=False), flush=True)
            continue
        res = json.loads(proc.stdout.strip().splitlines()[-1])
        res["free_gib_before"] = round(free / 2**30, 2)
        results.append(res)
        print(json.dumps(res), flush=True)
    doc = {"python": sys.version.split()[0], "pandas": pd.__version__, "results": results}
    print(json.dumps(doc, indent=1, ensure_ascii=False))
    if save:
        (ROOT / "tests" / "performance" / "results" / "versioning.json").write_text(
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
