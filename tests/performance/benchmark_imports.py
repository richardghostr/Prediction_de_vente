"""Reproducible synthetic import benchmark; Linux only (uses RLIMIT_AS/RUSAGE_SELF).

Acceptance criteria are fixed before measurement: each seven-column input must finish within
300 s, stay below the configured 2 GiB address-space/RSS ceiling and 768 MiB temporary
extraction budget; concurrent heavy imports are serialized (one accepted, one rejected), and
the API event loop health route stays responsive (covered by test_import_limits). The parser
still materializes complete DataFrames; this measures a bounded worker, not end-to-end streaming.
Run: .venv/bin/python tests/performance/benchmark_imports.py --rows 100000
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, timedelta
import importlib.util
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
import shutil


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASELINE_REF = "6e7acdf"
MEMORY_LIMIT = 2 * 1024 ** 3
MAX_IMPORT_CELLS = 5_000_000
MAX_UPLOAD_BYTES = 256 * 1024 ** 2
MAX_UNZIPPED_BYTES = 512 * 1024 ** 2
MAX_TEMP_BYTES = 768 * 1024 ** 2
CPU_LIMIT_SECONDS = 300


class _TrackedTemporaryDirectory:
    peak_bytes = 0

    def __init__(self, *args, **kwargs):
        import tempfile as tempfile_module
        self.directory = tempfile_module._original_temporary_directory(*args, **kwargs)

    def __enter__(self):
        self.path = self.directory.__enter__()
        return self.path

    def __exit__(self, *args):
        root = Path(self.path)
        size = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.exists() else 0
        type(self).peak_bytes = max(type(self).peak_bytes, size)
        return self.directory.__exit__(*args)


def _load_assembler(baseline_file: Path | None):
    if baseline_file is None:
        from src.workspace import assemble
        return assemble
    name = "src.workspace.assemble_benchmark_baseline"
    spec = importlib.util.spec_from_file_location(name, baseline_file)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load baseline assembler")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _worker(kind: str, path: Path, baseline_file: Path | None) -> dict:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
    resource.setrlimit(resource.RLIMIT_CPU, (CPU_LIMIT_SECONDS, CPU_LIMIT_SECONDS))
    import tempfile as tempfile_module
    tempfile_module._original_temporary_directory = tempfile_module.TemporaryDirectory
    tempfile_module.TemporaryDirectory = _TrackedTemporaryDirectory
    assembler = _load_assembler(baseline_file)
    label = {"csv": "sales.csv", "zip": "sales.zip", "xlsx": "sales.xlsx"}[kind]
    started = time.perf_counter()
    tables, notes = assembler.read_tables([(label, path)])
    output, report = assembler.assemble(tables)
    elapsed = time.perf_counter() - started
    max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if kind == "zip":
        with zipfile.ZipFile(path) as archive:
            expanded_bytes = sum(info.file_size for info in archive.infolist() if not info.is_dir())
    elif kind == "xlsx":
        with zipfile.ZipFile(path) as archive:
            expanded_bytes = sum(info.file_size for info in archive.infolist() if not info.is_dir())
    else:
        expanded_bytes = path.stat().st_size
    return {
        "kind": kind,
        "rows": int(len(output)),
        "columns": int(len(output.columns)),
        "compressed_bytes": path.stat().st_size,
        "expanded_bytes": expanded_bytes,
        "elapsed_seconds": round(elapsed, 3),
        "peak_rss_bytes": max_rss,
        "peak_temp_bytes": _TrackedTemporaryDirectory.peak_bytes,
        "tables": len(tables),
        "notes": len(notes),
    }


def _run_child(kind: str, path: Path, baseline_file: Path | None) -> dict:
    args = [sys.executable, str(Path(__file__).resolve()), "--worker", kind, "--path", str(path)]
    if baseline_file is not None:
        args.extend(["--baseline-file", str(baseline_file)])
    result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=CPU_LIMIT_SECONDS + 30)
    if result.returncode:
        raise RuntimeError(f"{kind} child failed ({result.returncode}): {result.stderr[-1000:]}")
    return json.loads(result.stdout)


def _generate(directory: Path, rows: int) -> dict[str, Path]:
    csv_path = directory / "sales.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "store_id", "product_id", "quantity", "price", "on_promo", "stock"])
        for index in range(rows):
            day = date(2024, 1, 1) + timedelta(days=index % 365)
            writer.writerow([day.isoformat(), 
                             f"S{index % 4}", f"P{index % 1000}", index % 40 + 1, "1.50", "0", "30"])

    zip_path = directory / "sales.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(csv_path, "sales.csv")

    xlsx_path = directory / "sales.xlsx"
    from openpyxl import Workbook
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Ventes")
    sheet.append(["date", "store_id", "product_id", "quantity", "price", "on_promo", "stock"])
    for index in range(rows):
        day = date(2024, 1, 1) + timedelta(days=index % 365)
        sheet.append([day.isoformat(), 
                      f"S{index % 4}", f"P{index % 1000}", index % 40 + 1, 1.5, 0, 30])
    workbook.save(xlsx_path)
    return {"csv": csv_path, "zip": zip_path, "xlsx": xlsx_path}


def _concurrency_check(workspaces: Path, source: Path) -> dict:
    from src.workspace.import_limits import ImportSlotBusy, run_import_worker

    pending = workspaces / "upload" / "_pending"
    pending.mkdir(parents=True, exist_ok=True)
    ids = [uuid.uuid4().hex, uuid.uuid4().hex]
    for upload_id in ids:
        bundle = pending / upload_id
        originals = bundle / "originaux"
        originals.mkdir(parents=True)
        filename = "000000_sales.csv"
        shutil.copyfile(source, originals / filename)
        (bundle / "sources.json").write_text(
            json.dumps([{"name": "sales.csv", "stored": filename}]), encoding="utf-8"
        )
    barrier = threading.Barrier(2)

    def assemble(upload_id: str) -> str:
        barrier.wait(timeout=10)
        try:
            run_import_worker("assemble", {"pending_dir": str(pending), "upload_id": upload_id})
            return "accepted"
        except ImportSlotBusy:
            return "rejected"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(assemble, ids))
    return {"accepted": outcomes.count("accepted"), "rejected": outcomes.count("rejected"),
            "outcomes": outcomes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--worker", choices=("csv", "zip", "xlsx"))
    parser.add_argument("--path", type=Path)
    parser.add_argument("--baseline-file", type=Path)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(_worker(args.worker, args.path, args.baseline_file), separators=(",", ":")))
        return
    if os.name == "nt":
        raise SystemExit("This benchmark uses Linux resource.getrusage and RLIMIT_AS")
    if args.rows < 1 or args.rows > 500_000:
        raise SystemExit("--rows must be between 1 and 500000")

    with tempfile.TemporaryDirectory(prefix="horizon-benchmark-") as temporary:
        directory = Path(temporary)
        inputs = _generate(directory, args.rows)
        baseline_file = directory / "assemble-baseline.py"
        baseline_source = subprocess.check_output(
            ["git", "show", f"{BASELINE_REF}:src/workspace/assemble.py"], cwd=ROOT, text=True,
        )
        baseline_file.write_text(baseline_source, encoding="utf-8")
        measurements = []
        for kind, path in inputs.items():
            measurements.append({
                "baseline": _run_child(kind, path, baseline_file),
                "isolated_bounded": _run_child(kind, path, None),
            })
        previous_workspaces = os.environ.get("WORKSPACES_DIR")
        benchmark_workspaces = directory / "benchmark-workspaces"
        os.environ["WORKSPACES_DIR"] = str(benchmark_workspaces)
        try:
            concurrency = _concurrency_check(benchmark_workspaces, inputs["csv"])
        finally:
            if previous_workspaces is None:
                os.environ.pop("WORKSPACES_DIR", None)
            else:
                os.environ["WORKSPACES_DIR"] = previous_workspaces
        accepted = all(
            result["rows"] == args.rows
            and result["columns"] == 7
            and result["peak_rss_bytes"] <= MEMORY_LIMIT
            and result["elapsed_seconds"] <= CPU_LIMIT_SECONDS
            and result["compressed_bytes"] <= MAX_UPLOAD_BYTES
            and result["expanded_bytes"] <= MAX_UNZIPPED_BYTES
            and result["peak_temp_bytes"] <= MAX_TEMP_BYTES
            for comparison in measurements
            for result in comparison.values()
        )
        accepted = accepted and args.rows * 7 <= MAX_IMPORT_CELLS
        accepted = accepted and concurrency["accepted"] == 1 and concurrency["rejected"] == 1
        report = {
            "criteria": {
                "rows_per_input": args.rows,
                "columns": 7,
                "max_address_space_and_rss_bytes": MEMORY_LIMIT,
                "max_wall_seconds": CPU_LIMIT_SECONDS,
                "max_extracted_temp_bytes": MAX_TEMP_BYTES,
                "max_import_cells": MAX_IMPORT_CELLS,
                "max_upload_bytes": MAX_UPLOAD_BYTES,
                "max_unzipped_bytes": MAX_UNZIPPED_BYTES,
                "concurrency": "one active heavy import per host volume",
            },
            "baseline_ref": BASELINE_REF,
            "environment": {
                "platform": platform.platform(),
                "python": sys.version.split()[0],
                "logical_cpus": os.cpu_count(),
            },
            "measurements": measurements,
            "concurrency_check": concurrency,
            "acceptance_passed": accepted,
            "scope_note": (
                "Linux synthetic parser/assembler process only; full DataFrames remain materialized. "
                "RSS excludes the API parent and cgroup totals. API responsiveness is separately "
                "asserted in tests/unit/test_import_limits.py; Docker/container usage is not measured."
            ),
        }
        print(json.dumps(report, indent=2))
        if not accepted:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
