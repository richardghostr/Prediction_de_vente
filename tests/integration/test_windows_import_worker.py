"""Native Windows integration tests for the protected import subprocess."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import time
import zipfile

import pytest
from openpyxl import Workbook

from src.workspace import import_limits


pytestmark = pytest.mark.skipif(os.name != "nt", reason="requires native Windows Job Objects")


def _sales_csv() -> bytes:
    rows = ["date,store_id,product_id,quantity,price"]
    for day in range(1, 8):
        rows.append(f"2024-01-{day:02d},store-a,sku-a,{day + 2},1.25")
        rows.append(f"2024-01-{day:02d},store-a,sku-b,{day + 4},2.50")
    return ("\n".join(rows) + "\n").encode("utf-8")


def _sales_xlsx() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["date", "store_id", "product_id", "quantity", "price"])
    for day in range(1, 8):
        sheet.append([f"2024-01-{day:02d}", "store-a", "sku-a", day + 2, 1.25])
        sheet.append([f"2024-01-{day:02d}", "store-a", "sku-b", day + 4, 2.50])
    buffer = io.BytesIO()
    workbook.save(buffer)
    workbook.close()
    return buffer.getvalue()


def _run_format_import(tmp_path: Path, monkeypatch, name: str, content: bytes, index: int) -> None:
    workspace_root = tmp_path / "workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(workspace_root))
    pending_root = tmp_path / "upload" / "_pending"
    upload_id = f"{index:032x}"
    bundle = pending_root / upload_id
    source_dir = bundle / "originaux"
    source_dir.mkdir(parents=True)
    stored_name = f"source-{index}{Path(name).suffix}"
    (source_dir / stored_name).write_bytes(content)
    (bundle / "sources.json").write_text(
        json.dumps([{"name": name, "stored": stored_name}]), encoding="utf-8",
    )

    result = import_limits.run_import_worker(
        "assemble", {"pending_dir": str(pending_root), "upload_id": upload_id},
    )

    assert result["rows"] == 14
    assert result["assembly"] is not None
    assert (pending_root / f"{upload_id}__assemblage.csv").is_file()
    temp_root = workspace_root / ".horizon-import-temp"
    assert not list(temp_root.glob("worker-*"))


def test_real_csv_xlsx_and_zip_imports_run_under_windows_job_limits(tmp_path, monkeypatch):
    sales = _sales_csv()
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("exports/sales.csv", sales)

    _run_format_import(tmp_path, monkeypatch, "sales.csv", sales, 1)
    _run_format_import(tmp_path, monkeypatch, "sales.xlsx", _sales_xlsx(), 2)
    _run_format_import(tmp_path, monkeypatch, "sales.zip", zipped.getvalue(), 3)


def test_windows_job_assignment_failure_fails_closed_and_closes_handles(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessHandleCount.restype = wintypes.BOOL
    handle_count = wintypes.DWORD()
    assert kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), ctypes.byref(handle_count))
    baseline = handle_count.value

    class FunctionProxy:
        def __init__(self, owner, name):
            self.owner = owner
            self.function = getattr(kernel, name)
            self.name = name

        @property
        def argtypes(self):
            return self.function.argtypes

        @argtypes.setter
        def argtypes(self, value):
            self.function.argtypes = value

        @property
        def restype(self):
            return self.function.restype

        @restype.setter
        def restype(self, value):
            self.function.restype = value

        def __call__(self, *args):
            if self.name == "UpdateProcThreadAttribute" and args[2] == 0x0002000D:
                pointer = args[3]
                self.owner.job_handle_pointer = pointer.value if isinstance(pointer, ctypes.c_void_p) else pointer
            if self.name == "CreateProcessW":
                self.owner.create_process_attempted = True
                handles = ctypes.cast(
                    self.owner.job_handle_pointer, ctypes.POINTER(wintypes.HANDLE),
                )
                handles[0] = ctypes.c_void_p(-1).value
            return self.function(*args)

    class KernelProxy:
        def __init__(self):
            self.job_handle_pointer = None
            self.create_process_attempted = False
            self.functions = {}

        def __getattr__(self, name):
            if name not in self.functions:
                self.functions[name] = FunctionProxy(self, name)
            return self.functions[name]

    proxy = KernelProxy()
    monkeypatch.setattr(ctypes, "WinDLL", lambda *_args, **_kwargs: proxy)
    request = tmp_path / "request.json"
    request.write_text('{"operation":"probe","payload":{}}\\n', encoding="utf-8")

    with pytest.raises(import_limits.ImportWorkerUnavailable, match="memory job"):
        import_limits._windows_start_worker(request, tmp_path, os.environ.copy(), import_limits.GIB)

    assert proxy.create_process_attempted
    assert proxy.job_handle_pointer is not None
    assert kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), ctypes.byref(handle_count))
    assert handle_count.value == baseline


def test_windows_job_handle_closes_after_each_worker(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessHandleCount.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetProcessHandleCount.restype = wintypes.BOOL

    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    import_limits.run_import_worker("probe", {})
    count = wintypes.DWORD()
    assert kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), ctypes.byref(count))
    baseline = count.value
    for _ in range(3):
        assert import_limits.run_import_worker("probe", {})["platform"] == "windows"
    assert kernel.GetProcessHandleCount(kernel.GetCurrentProcess(), ctypes.byref(count))
    assert count.value <= baseline + 1


def test_windows_job_kills_worker_if_supervising_parent_crashes(tmp_path):
    import ctypes
    from ctypes import wintypes

    project_root = Path(__file__).resolve().parents[2]
    pid_file = tmp_path / "worker.pid"
    supervisor_code = textwrap.dedent(
        """
        import json, os, sys, time
        from pathlib import Path
        from src.workspace.import_limits import _windows_start_worker, _write_bounded_request
        root = Path(sys.argv[1])
        request = root / "worker-request.json"
        _write_bounded_request(request, {"operation": "probe", "payload": {"sleep_seconds": 5}})
        env = os.environ.copy()
        env.update({
            "TEMP": str(root), "TMP": str(root), "TMPDIR": str(root),
            "HORIZON_WORKER_LIMIT_MEMORY_BYTES": str(1024 ** 3),
            "HORIZON_WORKER_LIMIT_TIMEOUT_SECONDS": "30",
            "HORIZON_WORKER_REQUEST_MAX_BYTES": str(1024 * 1024),
            "HORIZON_WORKER_RESULT_MAX_BYTES": str(1024 * 1024),
            "HORIZON_WORKER_PARENT_PID": str(os.getpid()),
        })
        worker = _windows_start_worker(request, Path.cwd(), env, 1024 ** 3)
        Path(sys.argv[2]).write_text(str(worker["pid"]), encoding="ascii")
        time.sleep(30)
        """
    )
    supervisor = subprocess.Popen(
        [sys.executable, "-c", supervisor_code, str(tmp_path), str(pid_file)],
        cwd=project_root,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    worker_handle = None
    try:
        worker_pid = None
        deadline = time.monotonic() + 15
        while supervisor.poll() is None and time.monotonic() < deadline:
            try:
                pid_text = pid_file.read_text(encoding="ascii").strip()
            except (OSError, UnicodeError):
                pid_text = ""
            if pid_text.isdecimal() and int(pid_text) > 0:
                worker_pid = int(pid_text)
                break
            time.sleep(0.05)
        if worker_pid is None:
            if supervisor.poll() is None:
                supervisor.terminate()
            stdout, stderr = supervisor.communicate(timeout=5)
            pytest.fail(f"Windows worker supervisor did not publish a valid PID: {stdout}\n{stderr}")
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        worker_handle = kernel.OpenProcess(0x00100000, False, worker_pid)
        assert worker_handle, f"could not inspect worker process {worker_pid}"
        assert kernel.WaitForSingleObject(worker_handle, 0) == 258, "worker exited before parent crash test"

        supervisor.terminate()
        supervisor.wait(timeout=10)
        assert kernel.WaitForSingleObject(worker_handle, 10_000) == 0, (
            "closing the parent's Job Object did not terminate its worker"
        )
    finally:
        if supervisor.poll() is None:
            supervisor.terminate()
            supervisor.wait(timeout=10)
        if worker_handle:
            kernel.CloseHandle(worker_handle)
