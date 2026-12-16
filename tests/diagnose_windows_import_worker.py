"""Lightweight, data-free diagnostic for the real Windows import worker launcher."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))


def main() -> int:
    if os.name != "nt":
        print(json.dumps({"status": "blocked", "reason": "native Windows is required"}))
        return 2

    from src.workspace.import_limits import ImportWorkerFailure, run_import_worker

    version = ".".join(str(part) for part in sys.version_info[:3])
    is_venv = sys.prefix != sys.base_prefix
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="horizon-worker-diagnostic-") as temporary:
        workspaces = Path(temporary) / "workspaces"
        os.environ["WORKSPACES_DIR"] = str(workspaces)
        stderr_capture: list[bytes] = []
        try:
            result = run_import_worker("probe", {}, _diagnostic_stderr=stderr_capture)
            status = "passed" if result.get("platform") == "windows" else "failed"
            reason = None
        except ImportWorkerFailure as exc:
            status = "failed"
            reason = f"ImportWorkerFailure status={exc.status_code}"
        except Exception as exc:
            status = "failed"
            reason = type(exc).__name__
        leftovers = list((workspaces / ".horizon-import-temp").glob("worker-*"))

    payload = {
        "status": status,
        "python_version": version,
        "python_is_venv": is_venv,
        "python_executable": sys.executable,
        "python_base_executable": getattr(sys, "_base_executable", sys.executable),
        "python_executable_exists": Path(sys.executable).is_file(),
        "platform": sys.platform,
        "worker_platform": result.get("platform") if status == "passed" else None,
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "temporary_roots_cleaned": not leftovers,
        "failure": reason,
    }
    if status == "failed" and stderr_capture:
        from run_pytest_redacted import redact_output

        stderr_preview = redact_output(stderr_capture[0].decode("utf-8", errors="replace")).strip()
        if stderr_preview:
            payload["stderr_preview"] = stderr_preview[:2048]
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0 if status == "passed" and not leftovers else 1


if __name__ == "__main__":
    raise SystemExit(main())
