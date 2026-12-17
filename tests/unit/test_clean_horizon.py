"""scripts/maintenance/clean-horizon.ps1 : preuve d'appartenance obligatoire, sinon conservation.

Tout est confiné dans tmp_path : dépôt Git synthétique, faux %TEMP%, faux HORIZON_HOME. Le script reçoit
ces racines en paramètres et ne touche jamais au vrai répertoire temporaire ni au vrai dépôt.
"""
import getpass
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "win32" or shutil.which("powershell") is None,
                                reason="script PowerShell Windows")

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "maintenance" / "clean-horizon.ps1"
MARKER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "pytest-session"}


def _write(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _marker(directory: Path, **overrides) -> None:
    _write(directory / ".horizon-owner.json", json.dumps({**MARKER, **overrides}))


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def _junction(link: Path, target: Path) -> None:
    link.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


@pytest.fixture
def sandbox(tmp_path):
    repo, temp, home, outside = (tmp_path / name for name in ("repo", "temp", "home", "outside"))
    precious = _write(outside / "precieux.txt", "ne pas supprimer")
    _git(tmp_path, "init", "-q", str(repo))
    _write(repo / "src" / "app.py", "print(1)")

    items = {
        # Dépôt : caches Horizon légitimes (dont src/data, qui est du code et non des données).
        "repo_cache": _write(repo / "src" / "pkg" / "__pycache__" / "a.pyc").parent,
        "repo_cache_src_data": _write(repo / "src" / "data" / "__pycache__" / "b.pyc").parent,
        "repo_pytest_cache": _write(repo / ".pytest_cache" / "v" / "cache" / "nodeids").parents[2],
        # Dépôt : protégés.
        "repo_data_cache": _write(repo / "data" / "__pycache__" / "c.pyc").parent,
        "repo_tracked": _write(repo / "src" / "tracked" / "__pycache__" / "t.pyc").parent,
        "repo_env": _write(repo / "src" / "envdir" / "__pycache__" / ".env", "SECRET=1").parent,
        "repo_junction": repo / "src" / "junc" / "__pycache__",
        # Temporaires externes.
        "tmp_owned": temp / "pdv_tests_owned",
        "tmp_qa_owned": temp / "horizon-qa-owned",
        "tmp_no_marker": temp / "pdv_tests_nomarker",
        "tmp_foreign_marker": temp / "pdv_tests_foreign",
        "tmp_sqlite": temp / "pdv_tests_sqlite",
        "tmp_env": temp / "pdv_tests_env",
        "tmp_junction": temp / "pdv_tests_junction",
        "tmp_locked": temp / "pdv_tests_locked",
        "pytest_shared": _write(temp / f"pytest-of-{getpass.getuser()}" / "pytest-7" / "autre_projet" / "f.txt")
        .parents[2],
        "foreign_project_cache": _write(temp / "autre_projet" / "__pycache__" / "z.pyc").parent,
    }
    _git(repo, "add", "src/app.py")
    _git(repo, "add", "-f", "src/tracked/__pycache__/t.pyc")
    _junction(items["repo_junction"] / "lien", outside)

    _write(items["tmp_owned"] / "pipeline.yaml")
    _write(items["tmp_owned"] / "original" / "train.csv")
    _marker(items["tmp_owned"])
    _write(items["tmp_qa_owned"] / "rapport.txt")
    _marker(items["tmp_qa_owned"], kind="qa-run")
    # Ressemble à Horizon (mêmes noms de fichiers) mais sans preuve : conservé.
    _write(items["tmp_no_marker"] / "pipeline.yaml")
    _write(items["tmp_no_marker"] / "original" / "train.csv")
    _write(items["tmp_foreign_marker"] / "pipeline.yaml")
    _marker(items["tmp_foreign_marker"], owner="autre-outil")
    _write(items["tmp_sqlite"] / "workspaces" / "base.sqlite")
    _marker(items["tmp_sqlite"])
    _write(items["tmp_env"] / ".env", "TOKEN=1")
    _marker(items["tmp_env"])
    _marker(items["tmp_junction"])
    _junction(items["tmp_junction"] / "original" / "lien", outside)
    _marker(items["tmp_locked"])
    locked = _write(items["tmp_locked"] / "verrou" / "f.txt").parent
    user = os.environ.get("USERNAME") or getpass.getuser()
    subprocess.run(["icacls", str(locked), "/deny", f"{user}:(OI)(CI)(RD)"], check=True, capture_output=True)
    try:
        yield {"repo": repo, "temp": temp, "home": home, "precious": precious, "items": items}
    finally:
        subprocess.run(["icacls", str(locked), "/remove:d", user], capture_output=True)


@pytest.fixture(params=["powershell", "pwsh"])
def shell(request):
    """Windows PowerShell 5.1 toujours ; PowerShell 7 quand il est installé (runners GitHub Windows)."""
    if shutil.which(request.param) is None:
        pytest.skip(f"{request.param} non installé")
    return request.param


def _run(sandbox, mode: str, shell: str = "powershell") -> tuple[subprocess.CompletedProcess, str]:
    env = dict(os.environ, HORIZON_HOME=str(sandbox["home"]), HORIZON_VENV=str(sandbox["home"] / "absent-venv"))
    result = subprocess.run(
        [shell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "-Mode", mode,
         "-RepoRoot", str(sandbox["repo"]), "-TempRoot", str(sandbox["temp"])],
        capture_output=True, env=env, timeout=180)
    logs = sorted((sandbox["home"] / "logs").glob(f"clean-{mode.lower()}-*.log"))
    assert result.returncode == 0, result.stdout.decode(errors="replace") + result.stderr.decode(errors="replace")
    assert logs, "journal absent"
    return result, logs[-1].read_text(encoding="utf-8-sig")


def _decision(log: str, path: Path) -> str:
    lines = [line for line in log.splitlines() if line.startswith(tuple("0123456789")) and "INVENTAIRE" in line
             and line.rstrip().endswith(str(path))]
    assert len(lines) == 1, f"{path} : {lines}"
    return lines[0].split(" | ")[2]


DELETABLE = ("repo_cache", "repo_cache_src_data", "repo_pytest_cache", "tmp_owned", "tmp_qa_owned")
KEPT_WITH_REASON = {
    "repo_tracked": "suivi par Git",
    "repo_env": ".env",
    "repo_junction": "lien ou une jonction",
    "tmp_no_marker": "aucune preuve",
    "tmp_foreign_marker": "autre propriétaire",
    "tmp_sqlite": "SQLite",
    "tmp_env": ".env",
    "tmp_junction": "lien ou une jonction",
    "tmp_locked": "inspection impossible",
}
NEVER_CANDIDATES = ("repo_data_cache", "pytest_shared", "foreign_project_cache")


def _assert_everything_present(sandbox) -> None:
    for name, path in sandbox["items"].items():
        assert path.exists(), name
    assert sandbox["precious"].read_text(encoding="utf-8") == "ne pas supprimer"


def test_inventory_classifies_and_deletes_nothing(sandbox, shell):
    _, log = _run(sandbox, "Inventory", shell)
    items = sandbox["items"]
    for name in DELETABLE:
        assert _decision(log, items[name]) == "supprimable", name
    for name, reason in KEPT_WITH_REASON.items():
        decision = _decision(log, items[name])
        assert decision.startswith("CONSERVÉ") and reason in decision, (name, decision)
    inventory = [line for line in log.splitlines() if "INVENTAIRE" in line]
    for name in NEVER_CANDIDATES:
        assert not any(str(items[name]) in line for line in inventory), name
    assert f"Jamais candidat : {items['pytest_shared']}" in log
    _assert_everything_present(sandbox)


def test_dry_run_only_logs_the_simulation(sandbox, shell):
    _, log = _run(sandbox, "DryRun", shell)
    for name in DELETABLE:
        assert f"SIMULATION suppression {sandbox['items'][name]}" in log, name
    assert "SUPPRIMÉ" not in log
    _assert_everything_present(sandbox)


def test_execute_deletes_only_proven_horizon_artifacts(sandbox, shell):
    _, log = _run(sandbox, "Execute", shell)
    items = sandbox["items"]
    for name in DELETABLE:
        assert not items[name].exists(), name
        assert f"SUPPRIMÉ {items[name]}" in log, name
    for name in (*KEPT_WITH_REASON, *NEVER_CANDIDATES):
        assert items[name].exists(), name
    # Le contenu derrière les jonctions n'a jamais été parcouru ni supprimé.
    assert sandbox["precious"].read_text(encoding="utf-8") == "ne pas supprimer"
    assert (sandbox["repo"] / "src" / "tracked" / "__pycache__" / "t.pyc").exists()
    assert (sandbox["repo"] / "src" / "app.py").exists()


def test_symbolic_link_inside_owned_directory_is_refused(sandbox):
    target = sandbox["precious"].parent
    candidate = sandbox["temp"] / "pdv_tests_symlink"
    _marker(candidate)
    try:
        os.symlink(target, candidate / "lien", target_is_directory=True)
    except OSError:
        pytest.skip("création de lien symbolique non autorisée sur ce poste (mode développeur désactivé)")
    _, log = _run(sandbox, "Execute")
    assert "lien ou une jonction" in _decision(log, candidate)
    assert candidate.exists() and sandbox["precious"].exists()


def test_test_session_directory_carries_the_owner_marker():
    marker = Path(os.environ["PDV_TESTS_TMP"]) / ".horizon-owner.json"
    assert json.loads(marker.read_text(encoding="utf-8")) == MARKER
