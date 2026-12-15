"""OS-bounded, single-slot subprocess execution for untrusted tabular imports."""
from __future__ import annotations

import contextlib
import errno
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator

from src.workspace.store import workspaces_dir


MIB = 1024 * 1024
GIB = 1024 * MIB


def _bounded_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


IMPORT_MEMORY_BYTES = _bounded_env("HORIZON_IMPORT_MEMORY_BYTES", 2 * GIB, 512 * MIB, 8 * GIB)
IMPORT_TIMEOUT_SECONDS = _bounded_env("HORIZON_IMPORT_TIMEOUT_SECONDS", 300, 10, 3600)


class ImportSlotBusy(RuntimeError):
    """Another import is already using the host-wide resource budget."""


class ImportWorkerUnavailable(RuntimeError):
    """The OS could not apply the required process resource limit."""


class ImportWorkerTimeout(RuntimeError):
    """The bounded import exceeded its wall-clock budget."""


class ImportWorkerFailure(RuntimeError):
    def __init__(self, status_code: int, detail: Any):
        super().__init__(str(detail))
        self.status_code = status_code
        self.detail = detail


@contextlib.contextmanager
def import_slot() -> Iterator[int]:
    """Acquire a non-blocking OS lock shared by API processes on the same workspace volume."""
    root = workspaces_dir()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".horizon-import.lock"
    handle = lock_path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if getattr(exc, "winerror", None) in (33, 36) or exc.errno in (errno.EACCES, errno.EAGAIN):
                    raise ImportSlotBusy("An import is already running") from exc
                raise ImportWorkerUnavailable("Unable to acquire the import resource lock") from exc
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ImportSlotBusy("An import is already running") from exc
        yield handle.fileno()
    finally:
        handle.close()


_BOOTSTRAP = r'''import json, os, sys
request = json.loads(sys.stdin.readline())
memory = int(request["memory_bytes"])
timeout = int(request["timeout_seconds"])
if os.name != "nt":
    import resource
    if not hasattr(resource, "RLIMIT_AS") or not hasattr(resource, "RLIMIT_CPU"):
        raise RuntimeError("This platform cannot enforce import resource limits")
    for which, limit in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_CPU, timeout)):
        _, hard = resource.getrlimit(which)
        effective = min(limit, hard) if hard != resource.RLIM_INFINITY else limit
        resource.setrlimit(which, (effective, effective))
from src.workspace.import_worker import dispatch
from src.workspace.import_limits import ImportWorkerFailure
try:
    result = {"ok": True, "value": dispatch(request["operation"], request["payload"])}
except ImportWorkerFailure as exc:
    result = {"ok": False, "status_code": exc.status_code, "detail": exc.detail}
except Exception:
    result = {"ok": False, "status_code": 500, "detail": "Import processing failed"}
sys.stdout.write(json.dumps(result, ensure_ascii=False, default=str, separators=(",", ":")))
'''


class _IO_COUNTERS(__import__("ctypes").Structure):
    _fields_ = [(name, __import__("ctypes").c_ulonglong) for name in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(__import__("ctypes").Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", __import__("ctypes").c_longlong),
        ("PerJobUserTimeLimit", __import__("ctypes").c_longlong),
        ("LimitFlags", __import__("ctypes").c_ulong),
        ("MinimumWorkingSetSize", __import__("ctypes").c_size_t),
        ("MaximumWorkingSetSize", __import__("ctypes").c_size_t),
        ("ActiveProcessLimit", __import__("ctypes").c_ulong),
        ("Affinity", __import__("ctypes").c_size_t),
        ("PriorityClass", __import__("ctypes").c_ulong),
        ("SchedulingClass", __import__("ctypes").c_ulong),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(__import__("ctypes").Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", __import__("ctypes").c_size_t),
        ("JobMemoryLimit", __import__("ctypes").c_size_t),
        ("PeakProcessMemoryUsed", __import__("ctypes").c_size_t),
        ("PeakJobMemoryUsed", __import__("ctypes").c_size_t),
    ]


def _windows_memory_job(process: subprocess.Popen, memory_bytes: int):
    """Apply a kernel Job Object process-memory ceiling before the worker receives input."""
    import ctypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]
    kernel.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    kernel.SetInformationJobObject.restype = ctypes.c_int
    kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.AssignProcessToJobObject.restype = ctypes.c_int
    kernel.ResumeThread.argtypes = [ctypes.c_void_p]
    kernel.ResumeThread.restype = ctypes.c_ulong
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.CloseHandle.restype = ctypes.c_int

    job = kernel.CreateJobObjectW(None, None)
    if not job:
        raise ImportWorkerUnavailable("Unable to create the Windows import memory job")
    info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = 0x00000100 | 0x00002000  # process memory + kill on close
    info.ProcessMemoryLimit = memory_bytes
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        kernel.CloseHandle(job)
        raise ImportWorkerUnavailable("Unable to configure the Windows import memory limit")
    if not kernel.AssignProcessToJobObject(job, ctypes.c_void_p(int(process._handle))):
        kernel.CloseHandle(job)
        raise ImportWorkerUnavailable("Unable to assign the import worker to its memory limit")
    if kernel.ResumeThread(ctypes.c_void_p(int(process._thread))) == 0xFFFFFFFF:
        kernel.CloseHandle(job)
        raise ImportWorkerUnavailable("Unable to start the import worker under its memory limit")
    return kernel, job


def run_import_worker(operation: str, payload: dict[str, Any], *, acquire_slot: bool = True,
                      lock_fd: int | None = None) -> Any:
    """Run import work in a resource-capped child while retaining the host slot through child exit."""
    if operation not in {"assemble", "reassemble", "import", "preview", "plan", "fill", "probe"}:
        raise ValueError("Unsupported import operation")
    if not acquire_slot and lock_fd is None:
        raise RuntimeError("A held import slot descriptor is required")
    request = {
        "operation": operation,
        "payload": payload,
        "memory_bytes": IMPORT_MEMORY_BYTES,
        "timeout_seconds": IMPORT_TIMEOUT_SECONDS,
    }
    slot = import_slot() if acquire_slot else contextlib.nullcontext(lock_fd)
    with slot as held_lock_fd:
        worker_env = os.environ.copy()
        temporary_parent = workspaces_dir() / ".horizon-import-temp"
        temporary_parent.mkdir(parents=True, exist_ok=True)
        for stale in temporary_parent.glob("worker-*"):
            if stale.is_symlink():
                stale.unlink(missing_ok=True)
            elif stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
        with tempfile.TemporaryDirectory(prefix="worker-", dir=temporary_parent) as temporary:
            worker_env.update({"TMPDIR": temporary, "TEMP": temporary, "TMP": temporary})
            spawn_options = {}
            if os.name == "nt":
                spawn_options["creationflags"] = subprocess.CREATE_SUSPENDED
            elif held_lock_fd is not None:
                spawn_options["pass_fds"] = (held_lock_fd,)
            process = subprocess.Popen(
                [sys.executable, "-c", _BOOTSTRAP],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=Path(__file__).resolve().parents[2],
                env=worker_env,
                **spawn_options,
            )
            job = None
            try:
                if os.name == "nt":
                    job = _windows_memory_job(process, IMPORT_MEMORY_BYTES)
                try:
                    stdout, _stderr = process.communicate(json.dumps(request, ensure_ascii=False) + "\n",
                                                          timeout=IMPORT_TIMEOUT_SECONDS)
                except subprocess.TimeoutExpired as exc:
                    process.kill()
                    process.communicate()
                    raise ImportWorkerTimeout("Import exceeded its time budget") from exc
            except BaseException:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
                raise
            finally:
                if job:
                    kernel, handle = job
                    kernel.CloseHandle(handle)

    if process.returncode != 0:
        raise ImportWorkerFailure(422, "Import exceeded its configured process resource budget")
    try:
        result = json.loads(stdout)
    except (TypeError, ValueError) as exc:
        raise ImportWorkerFailure(500, "Import worker returned an invalid result") from exc
    if not result.get("ok"):
        raise ImportWorkerFailure(int(result.get("status_code", 500)), result.get("detail", "Import failed"))
    return result.get("value")
