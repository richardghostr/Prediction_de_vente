import asyncio
from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import threading
import time

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from starlette.datastructures import UploadFile
from starlette.concurrency import run_in_threadpool

from src.workspace import import_limits


def test_upload_size_error_reports_limit_and_actual_size(monkeypatch):
    from src.serve import web

    monkeypatch.setattr(web, "MAX_UPLOAD", 1024 ** 2)
    error = web._upload_size_error(2 * 1024 ** 2)
    assert error.status_code == 413
    assert "limite autorisée de 1 Mio" in error.detail
    assert "2 Mio reçus" in error.detail
    assert "les données précédentes ne sont pas modifiées" in error.detail


def test_unexpected_worker_exit_is_not_reported_as_confirmed_memory_exhaustion(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    runner_name = "_run_windows_worker" if os.name == "nt" else "_run_posix_worker"
    monkeypatch.setattr(import_limits, runner_name, lambda *args, **kwargs: (b"", 23))

    with pytest.raises(import_limits.ImportWorkerFailure) as error:
        import_limits.run_import_worker("probe", {})

    assert error.value.status_code == 422
    assert "resource-limit termination could not be confirmed" in error.value.detail
    assert not list((tmp_path / ".horizon-import-temp").glob("worker-*"))


def test_worker_stderr_capture_is_limited_to_native_windows_probe():
    operation = "import" if os.name == "nt" else "probe"
    with pytest.raises(ValueError, match="restricted to the native Windows probe"):
        import_limits.run_import_worker(operation, {}, _diagnostic_stderr=[])


def test_import_slot_rejects_a_second_local_operation(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    with import_limits.import_slot():
        with pytest.raises(import_limits.ImportSlotBusy):
            with import_limits.import_slot():
                raise AssertionError("the second import must not enter")


def test_import_slot_is_shared_across_processes(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    code = (
        "from src.workspace.import_limits import ImportSlotBusy, import_slot\n"
        "import sys\n"
        "try:\n"
        "    with import_slot():\n"
        "        sys.exit(1)\n"
        "except ImportSlotBusy:\n"
        "    sys.exit(0)\n"
    )
    project_root = Path(__file__).resolve().parents[2]
    with import_limits.import_slot():
        result = subprocess.run([sys.executable, "-c", code], cwd=project_root,
                                capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr


def test_inherited_child_keeps_the_host_slot_after_parent_releases(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("Windows Job Objects terminate the child when the parent closes the job")
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    project_root = Path(__file__).resolve().parents[2]
    with import_limits.import_slot() as lock_fd:
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(1)"],
            cwd=project_root,
            pass_fds=(lock_fd,),
        )
    try:
        with pytest.raises(import_limits.ImportSlotBusy):
            with import_limits.import_slot():
                raise AssertionError("the child must retain the global import slot")
    finally:
        assert child.wait(timeout=5) == 0


def test_worker_temporary_root_is_removed_after_exit(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    result = import_limits.run_import_worker("probe", {})
    assert Path(result["temp_root"]).name.startswith("worker-")
    assert not Path(result["temp_root"]).exists()


def test_next_import_removes_orphaned_temp_staging(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    orphaned = tmp_path / ".horizon-import-temp" / "worker-orphaned"
    orphaned.mkdir(parents=True)
    (orphaned / "partial.csv").write_text("partial", encoding="utf-8")
    import_limits.run_import_worker("probe", {})
    assert not orphaned.exists()


def test_worker_memory_limit_rejects_an_oversized_allocation(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setattr(import_limits, "IMPORT_MEMORY_BYTES", 512 * import_limits.MIB)
    with pytest.raises(import_limits.ImportWorkerFailure):
        import_limits.run_import_worker("probe", {"allocate_bytes": 768 * import_limits.MIB})


def test_worker_request_limit_rejects_oversized_json_before_spawn(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setattr(import_limits, "IMPORT_REQUEST_MAX_BYTES", 32)
    with pytest.raises(import_limits.ImportWorkerFailure) as error:
        import_limits.run_import_worker("probe", {"value": "x" * 128})
    assert error.value.status_code == 413
    assert not list((tmp_path / ".horizon-import-temp").glob("worker-*"))
    with import_limits.import_slot():
        pass


def test_worker_stdout_limit_terminates_reader(monkeypatch):
    monkeypatch.setattr(import_limits, "IMPORT_RESULT_MAX_BYTES", 8)
    terminated = threading.Event()
    reader, output, errors, exceeded = import_limits._start_bounded_reader(
        io.BytesIO(b"x" * 9), terminated.set,
    )
    reader.join(timeout=2)
    assert not reader.is_alive()
    assert exceeded.is_set() and terminated.is_set()
    assert output == {} and errors == []


def test_worker_stderr_summary_is_bounded_and_never_echoes_child_text():
    secret = b"password=private-value"
    summary = import_limits._summarize_worker_stderr(
        b"Traceback (most recent call last):\\nImportError\\n" + secret,
    )
    assert "traceback" in summary
    assert "import_error" in summary
    assert "bytes_captured=" in summary
    assert "private-value" not in summary
    assert "password=" not in summary


def test_linux_child_has_kernel_enforced_address_space_and_cpu_limits(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("Windows applies the memory cap through a Job Object, not RLIMIT_AS")
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    previous = import_limits.IMPORT_MEMORY_BYTES
    monkeypatch.setattr(import_limits, "IMPORT_MEMORY_BYTES", 512 * import_limits.MIB)
    try:
        result = import_limits.run_import_worker("probe", {})
    finally:
        monkeypatch.setattr(import_limits, "IMPORT_MEMORY_BYTES", previous)
    assert result["address_space_soft"] == 512 * import_limits.MIB
    assert result["address_space_hard"] == 512 * import_limits.MIB
    assert result["cpu_soft"] == import_limits.IMPORT_TIMEOUT_SECONDS + 5


def test_timeout_kills_the_child_and_releases_the_slot(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setattr(import_limits, "IMPORT_TIMEOUT_SECONDS", 1)
    with pytest.raises(import_limits.ImportWorkerTimeout):
        import_limits.run_import_worker("probe", {"sleep_seconds": 3})
    monkeypatch.setattr(import_limits, "IMPORT_TIMEOUT_SECONDS", 10)
    assert import_limits.run_import_worker("probe", {})


def test_linux_parent_crash_kills_worker_and_releases_the_slot(monkeypatch, tmp_path):
    if not sys.platform.startswith("linux"):
        pytest.skip("Linux parent-death signal is used for crash cleanup")
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    project_root = Path(__file__).resolve().parents[2]
    code = "from src.workspace.import_limits import run_import_worker; run_import_worker('probe', {'sleep_seconds': 5})"
    parent = subprocess.Popen([sys.executable, "-c", code], cwd=project_root, env=os.environ.copy())
    child_pid = None
    try:
        children_file = Path(f"/proc/{parent.pid}/task/{parent.pid}/children")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and parent.poll() is None:
            try:
                children = children_file.read_text(encoding="ascii").split()
            except FileNotFoundError:
                children = []
            if children:
                child_pid = int(children[0])
                break
            time.sleep(0.05)
        assert child_pid is not None, "the supervising process did not spawn an import worker"

        parent.kill()
        parent.wait(timeout=5)
        child_stat = Path(f"/proc/{child_pid}/stat")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                state = child_stat.read_text(encoding="ascii").split(")", 1)[1].split()[0]
            except FileNotFoundError:
                break
            if state == "Z":
                break
            time.sleep(0.05)
        else:
            raise AssertionError("the orphaned import worker remained active after parent death")
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=5)

    with import_limits.import_slot():
        pass
    import_limits.run_import_worker("probe", {})
    assert not list((tmp_path / ".horizon-import-temp").glob("worker-*"))


def test_cancelled_upload_removes_partial_staging(monkeypatch, tmp_path):
    from src.serve import web

    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    monkeypatch.setattr(web.auth, "enforce_storage_quota", lambda organization_id, size: None)

    class InterruptedUpload(UploadFile):
        reads = 0

        async def read(self, size=-1):
            self.reads += 1
            if self.reads == 1:
                return b"partial"
            raise asyncio.CancelledError

    upload = InterruptedUpload(filename="sales.csv", file=io.BytesIO(), size=7)

    class Form:
        def getlist(self, key):
            return [upload] if key == "file" else []

    class Request:
        headers = {}
        state = SimpleNamespace(organization_id="synthetic-org")

        async def form(self, **kwargs):
            return Form()

    workspace = SimpleNamespace(path=tmp_path / "workspace")
    with import_limits.import_slot() as lock_fd:
        with pytest.raises(asyncio.CancelledError):
            asyncio.run(web._receive_upload("synthetic-space", Request(), workspace, lock_fd))
    pending = workspace.path / "upload" / "_pending"
    assert pending.is_dir()
    assert list(pending.iterdir()) == []


def test_import_work_does_not_block_an_api_health_route(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    app = FastAPI()
    import_started = threading.Event()
    release_import = threading.Event()

    def controlled_import(_operation, _payload):
        with import_limits.import_slot():
            import_started.set()
            if not release_import.wait(timeout=5):
                raise TimeoutError("test import was not released")
            return {"status": "ok"}

    monkeypatch.setattr(import_limits, "run_import_worker", controlled_import)

    @app.post("/import")
    async def import_endpoint():
        return await run_in_threadpool(import_limits.run_import_worker, "probe", {})

    @app.get("/health/live")
    def health():
        return {"status": "ok"}

    client = TestClient(app)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(client.post, "/import")
        assert import_started.wait(timeout=5), "import worker did not start"
        try:
            started = time.monotonic()
            response = client.get("/health/live")
            elapsed = time.monotonic() - started
        finally:
            release_import.set()
        assert response.status_code == 200
        assert elapsed < 0.5
        assert pending.result(timeout=5).status_code == 200
