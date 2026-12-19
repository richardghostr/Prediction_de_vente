"""Statut global de la recette Docker (`tests/validate-training-docker.sh`, bloc `write_reports`).

Un contrôle délégué à une autre CI du même SHA (seul PYTEST-01) ne rend pas la recette partielle, mais il reste
affiché « DÉLÉGUÉ », jamais « VALIDÉ ». Un contrôle non exécuté, manquant ou délégué sans y être autorisé garde
le statut PARTIEL ; un échec reste un échec.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "validate-training-docker.sh"
EXPECTED = ["GIT-01", "COMPOSE-01", "IMAGE-01", "CONTAINER-01", "CONTAINER-02-app", "CONTAINER-02-training-worker", "API-01", "API-02", "RUNTIME-01",
            "DOCKER-UID-app", "DOCKER-UID-training-worker", "PYTEST-01", "DOCKER-RESTART", "SQLITE-01", "TEMP-01",
            "CLEANUP-01"]


def _report_code() -> str:
    text = SCRIPT.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = re.search(r"write_reports\(\) \{\n.*?<<'PY'\n(.*?)\nPY\n", text, re.S)
    assert match, "bloc write_reports introuvable"
    return match.group(1)


def _record(test_id, code, status):
    return {"id": test_id, "objective": "o", "command": "c", "duration_seconds": 0, "expected": "e",
            "actual": "a", "exit_code": 0, "evidence": "v", "status": status, "status_code": code}


def _run(tmp_path, records, failure="0"):
    rec = tmp_path / "results.ndjson"
    rec.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    out = subprocess.run([sys.executable, "-c", _report_code(), str(rec), str(tmp_path), "qa", "p", "t", "sha",
                          "3.11", "1", failure, "0"], capture_output=True, text=True, encoding="utf-8", check=True)
    return out.stdout.strip(), json.loads((tmp_path / "rapport.json").read_text(encoding="utf-8")), \
        (tmp_path / "rapport.md").read_text(encoding="utf-8")


def _all_pass(**override):
    return [_record(i, *override.get(i, ("PASS", "VALIDÉ"))) for i in EXPECTED]


def test_delegated_pytest_keeps_docker_verdict_but_is_never_shown_as_validated(tmp_path):
    code, report, md = _run(tmp_path, _all_pass(**{"PYTEST-01": ("DELEGATED", "DÉLÉGUÉ")}))
    assert code == "PASS"
    assert report["delegated"] == {"PYTEST-01": "job `test` de .github/workflows/ci.yml (suite complète, même SHA)"}
    assert "délégués : PYTEST-01" in report["status"]
    pytest_row = next(r for r in report["results"] if r["id"] == "PYTEST-01")
    assert pytest_row["status"] == "DÉLÉGUÉ"
    assert "Délégué : `PYTEST-01`" in md


@pytest.mark.parametrize("override, expected", [
    ({"PYTEST-01": ("NOT_RUN", "NON EXÉCUTÉ")}, "PARTIAL"),
    ({"SQLITE-01": ("DELEGATED", "DÉLÉGUÉ")}, "PARTIAL"),
    ({"API-02": ("FAIL", "ÉCHEC"), "PYTEST-01": ("DELEGATED", "DÉLÉGUÉ")}, "FAIL"),
])
def test_real_gaps_and_failures_are_not_hidden(tmp_path, override, expected):
    code, report, _ = _run(tmp_path, _all_pass(**override))
    assert code == expected
    assert "delegated" not in report["status"]


def test_missing_expected_control_is_partial(tmp_path):
    records = [r for r in _all_pass(**{"PYTEST-01": ("DELEGATED", "DÉLÉGUÉ")}) if r["id"] != "SQLITE-01"]
    code, report, _ = _run(tmp_path, records)
    assert code == "PARTIAL"
    assert next(r for r in report["results"] if r["id"] == "SQLITE-01")["status_code"] == "NOT_RUN"


def test_health_checks_are_expected_per_service(tmp_path):
    # Les contrôles de santé sont enregistrés par service : un identifiant générique « CONTAINER-02 » ne doit pas
    # être ajouté comme non atteint (cause réelle du PARTIEL des runs 50469284185 et 50495863062).
    code, report, _ = _run(tmp_path, _all_pass(**{"PYTEST-01": ("DELEGATED", "DÉLÉGUÉ")}))
    assert code == "PASS" and "CONTAINER-02" not in {r["id"] for r in report["results"]}
    records = [r for r in _all_pass() if r["id"] != "CONTAINER-02-training-worker"]
    assert _run(tmp_path, records)[0] == "PARTIAL"


def test_unauthorised_delegation_is_requalified_not_run(tmp_path):
    _, report, _ = _run(tmp_path, _all_pass(**{"TEMP-01": ("DELEGATED", "DÉLÉGUÉ")}))
    assert next(r for r in report["results"] if r["id"] == "TEMP-01")["status"] == "NON EXÉCUTÉ"
    assert report["delegated"] == {}


def test_script_failure_flag_still_wins(tmp_path):
    code, _, _ = _run(tmp_path, _all_pass(**{"PYTEST-01": ("DELEGATED", "DÉLÉGUÉ")}), failure="1")
    assert code == "FAIL"
