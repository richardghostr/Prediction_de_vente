"""Run pytest with sanitized terminal output and machine-readable per-test results."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import re
import sys


_SECRET_FIELD = re.compile(
    r"(?i)((?:[\"']?)(?:password|passwd|secret|token|access[_-]?token|refresh[_-]?token|"
    r"csrf(?:[_-]?token)?|authorization|cookie|set-cookie|api[_-]?key|github[_-]?token|"
    r"gh[_-]?token)(?:[\"']?)\s*[:=]\s*)([\"'])(.*?)(\2)"
)
_UNQUOTED_SECRET_FIELD = re.compile(
    r"(?i)((?:cookie|set-cookie|authorization|x-csrf-token|csrf(?:[_-]?token)?|"
    r"password|passwd|secret|access[_-]?token|refresh[_-]?token|api[_-]?key|github[_-]?token)"
    r"\s*[:=]\s*)([^\r\n,}]+)"
)
_BEARER = re.compile(r"(?i)\b(Bearer\s+)[A-Za-z0-9._~+/-]+=*")
_GITHUB_TOKEN = re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b")
_AWS_ACCESS_KEY = re.compile(r"\bAKIA[0-9A-Z]{16}\b")
_URL_CREDENTIALS = re.compile(r"(?i)(https?://[^:/\s]+:)([^@/\s]+)(@)")
_JWT = re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")


def redact_output(text: str) -> str:
    text = _SECRET_FIELD.sub(r"\1\2[REDACTED]\4", text)
    text = _UNQUOTED_SECRET_FIELD.sub(r"\1[REDACTED]", text)
    text = _BEARER.sub(r"\1[REDACTED]", text)
    text = _GITHUB_TOKEN.sub("[REDACTED_GITHUB_TOKEN]", text)
    text = _AWS_ACCESS_KEY.sub("[REDACTED_AWS_ACCESS_KEY]", text)
    text = _URL_CREDENTIALS.sub(r"\1[REDACTED]\3", text)
    return _JWT.sub("[REDACTED_JWT]", text)


class PerTestReport:
    def __init__(self) -> None:
        self.cases: dict[str, dict[str, object]] = {}
        self.skipped: set[str] = set()

    def pytest_runtest_logreport(self, report) -> None:
        nodeid = redact_output(str(report.nodeid))
        result = self.cases.setdefault(
            nodeid,
            {
                "id": nodeid,
                "objective": "Execute the pytest case and its assertions",
                "command": f"python tests/run_pytest_redacted.py {nodeid}",
                "duration_seconds": 0.0,
                "expected": "Setup, test, and teardown pass",
                "actual": "pending",
                "exit_code": None,
                "evidence": "",
                "status": "NON EXÉCUTÉ",
            },
        )
        result["duration_seconds"] = float(result["duration_seconds"]) + float(report.duration)
        if report.outcome == "failed":
            result.update(actual=f"{report.when} failed", exit_code=1, status="ÉCHEC")
            result["evidence"] = redact_output(str(getattr(report, "longreprtext", report.longrepr)))
        elif report.outcome == "skipped" and result["status"] != "ÉCHEC":
            self.skipped.add(nodeid)
            result.update(actual=f"{report.when} skipped", status="NON EXÉCUTÉ")
            result["evidence"] = redact_output(str(getattr(report, "longreprtext", report.longrepr)))
        elif report.outcome == "passed" and nodeid not in self.skipped and result["status"] == "NON EXÉCUTÉ":
            result.update(actual="passed", exit_code=0, status="VALIDÉ", evidence="pytest reported pass")


def main() -> int:
    try:
        import pytest
    except ImportError as exc:
        sys.stderr.write("pytest is not installed in this interpreter.\n")
        return 2

    plugin = PerTestReport()
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        exit_code = int(pytest.main(sys.argv[1:], plugins=[plugin]))

    out = redact_output(stdout.getvalue())
    err = redact_output(stderr.getvalue())
    if out:
        sys.stdout.write(out)
    if err:
        sys.stderr.write(err)

    report_path = os.environ.get("HORIZON_PYTEST_CASE_REPORT")
    if report_path:
        destination = Path(report_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        cases = list(plugin.cases.values())
        payload = {
            "exit_code": exit_code,
            "count": len(cases),
            "results": cases,
        }
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
