import runpy
from pathlib import Path
from types import SimpleNamespace


REPORTER = runpy.run_path(str(Path(__file__).resolve().parents[1] / "run_pytest_redacted.py"))
REDACTOR = REPORTER["redact_output"]


def test_redacts_password_cookie_csrf_and_tokens_from_tracebacks():
    output = (
        "security_account = {'password': 'qa-password', 'email': 'qa@example.invalid'}\n"
        "Cookie: horizon_csrf=csrf-value\n"
        "Authorization: Bearer abc.def.ghi\n"
        "token=ghp_abcdefghijklmnopqrstuvwxyz1234567890\n"
        "url=https://qa-user:secret-value@example.invalid/path\n"
        "session=eyJabcdefghijk.eyJabcdefghijk.eyJabcdefghijk\n"
    )

    sanitized = REDACTOR(output)

    assert "qa-password" not in sanitized
    assert "csrf-value" not in sanitized
    assert "abc.def.ghi" not in sanitized
    assert "ghp_abcdefghijklmnopqrstuvwxyz1234567890" not in sanitized
    assert "secret-value" not in sanitized
    assert "eyJabcdefghijk" not in sanitized
    assert sanitized.count("[REDACTED]") >= 3


def test_skip_status_survives_successful_teardown_report():
    plugin = REPORTER["PerTestReport"]()
    setup = SimpleNamespace(
        nodeid="tests/test_platform.py::test_linux_only",
        duration=0.01,
        outcome="skipped",
        when="setup",
        longrepr="requires Linux",
        longreprtext="requires Linux",
    )
    teardown = SimpleNamespace(
        nodeid=setup.nodeid,
        duration=0.0,
        outcome="passed",
        when="teardown",
        longrepr=None,
        longreprtext="",
    )

    plugin.pytest_runtest_logreport(setup)
    plugin.pytest_runtest_logreport(teardown)
    result = plugin.cases[setup.nodeid]

    assert result["status"] == "NON EXÉCUTÉ"
    assert result["actual"] == "setup skipped"


def test_failed_case_evidence_and_test_id_are_redacted():
    plugin = REPORTER["PerTestReport"]()
    token = "ghp_abcdefghijklmnopqrstuvwxyz1234567890"
    report = SimpleNamespace(
        nodeid=f"tests/test_auth.py::test_auth[{token}]",
        duration=0.25,
        outcome="failed",
        when="call",
        longrepr="password='synthetic-password'",
        longreprtext=(
            "password='synthetic-password' Cookie: session=synthetic-cookie "
            "Authorization: Bearer synthetic-bearer "
            f"token={token} https://qa-user:synthetic-url-password@example.invalid "
            "eyJabcdefghijk.eyJabcdefghijk.eyJabcdefghijk"
        ),
    )

    plugin.pytest_runtest_logreport(report)
    result = next(iter(plugin.cases.values()))

    for secret in (
        token,
        "synthetic-password",
        "synthetic-cookie",
        "synthetic-bearer",
        "synthetic-url-password",
        "eyJabcdefghijk",
    ):
        assert secret not in result["id"]
        assert secret not in result["evidence"]
    assert result["status"] == "ÉCHEC"
    assert result["duration_seconds"] == 0.25
