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
    assert result["cpu_soft"] == import_limits.IMPORT_TIMEOUT_SECONDS


def test_timeout_kills_the_child_and_releases_the_slot(monkeypatch, tmp_path):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path))
    monkeypatch.setattr(import_limits, "IMPORT_TIMEOUT_SECONDS", 1)
    with pytest.raises(import_limits.ImportWorkerTimeout):
        import_limits.run_import_worker("probe", {"sleep_seconds": 3})
    monkeypatch.setattr(import_limits, "IMPORT_TIMEOUT_SECONDS", 10)
    assert import_limits.run_import_worker("probe", {})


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
