"""OS-bounded, single-slot subprocess execution for untrusted tabular imports."""
from __future__ import annotations

import collections
import contextlib
import errno
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator

from src.workspace.store import workspaces_dir

logger = logging.getLogger("horizon.import")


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
def import_slot(index: int = 0) -> Iterator[int]:
    """Acquire a non-blocking OS lock shared by API processes on the same workspace volume.

    `index` : créneau de la file d'imports (M03-L08) ; le créneau 0 garde le nom historique du verrou."""
    if not 0 <= int(index) < 16:
        raise ValueError("Invalid import slot")
    root = workspaces_dir()
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / (".horizon-import.lock" if index == 0 else f".horizon-import-{int(index)}.lock")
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
        held = handle.fileno()
        _SLOT_INDEX[held] = int(index)
        try:
            yield held
        finally:
            _SLOT_INDEX.pop(held, None)
    finally:
        handle.close()


# Descripteur de verrou tenu -> numéro de créneau (M03-L08-F) : chaque créneau nettoie SES répertoires
# temporaires orphelins, jamais ceux d'un import concurrent tenu par un autre créneau.
_SLOT_INDEX: dict[int, int] = {}


def memory_limit_detail(limit_bytes: int) -> dict[str, str]:
    """Refus explicable d'un dépôt qui dépasse la mémoire autorisée (M03-L08-G) : rien n'est publié."""
    return {"code": "import_memory_limit",
            "message": f"Ce dépôt demande plus de mémoire que la limite d'un import "
                       f"({limit_bytes / GIB:.1f} Gio) : rien n'a été publié. Déposez-le en plusieurs fichiers "
                       "(par exemple un par année) ou retirez les colonnes inutiles."}


# M03-L08-G : mesures des derniers traitements (pic RSS déclaré par le worker, durée), bornées en nombre ;
# journalisées et lues par le benchmark, jamais renvoyées au client.
WORKER_METRICS: "collections.deque[dict[str, Any]]" = collections.deque(maxlen=50)

IMPORT_REQUEST_MAX_BYTES = 16 * MIB
IMPORT_RESULT_MAX_BYTES = 16 * MIB
IMPORT_DIAGNOSTIC_MAX_BYTES = 16 * 1024


_BOOTSTRAP = r'''import json, os, sys
memory = int(os.environ["HORIZON_WORKER_LIMIT_MEMORY_BYTES"])
timeout = int(os.environ["HORIZON_WORKER_LIMIT_TIMEOUT_SECONDS"])
request_limit = int(os.environ["HORIZON_WORKER_REQUEST_MAX_BYTES"])
result_limit = int(os.environ["HORIZON_WORKER_RESULT_MAX_BYTES"])

try:
    if os.name != "nt":
        import resource
        if not hasattr(resource, "RLIMIT_AS") or not hasattr(resource, "RLIMIT_CPU"):
            raise RuntimeError("This platform cannot enforce import resource limits")
        for which, limit in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_CPU, timeout + 5)):
            _, hard = resource.getrlimit(which)
            effective = min(limit, hard) if hard != resource.RLIM_INFINITY else limit
            resource.setrlimit(which, (effective, effective))
    if sys.platform == "linux":
        import ctypes, signal
        libc = ctypes.CDLL(None, use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,
                               ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        parent_pid = int(os.environ["HORIZON_WORKER_PARENT_PID"])
        if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
            raise RuntimeError("Unable to configure import parent-death cleanup")
        if os.getppid() != parent_pid:
            os._exit(125)
except Exception:
    sys.stdout.buffer.write(
        b'{"ok":false,"status_code":503,"detail":"Import resource limits unavailable"}'
    )
    sys.stdout.buffer.flush()
    raise SystemExit(0)

raw_request = sys.stdin.buffer.readline(request_limit + 1)
if len(raw_request) > request_limit or not raw_request.endswith(b"\n"):
    sys.stdout.buffer.write(
        b'{"ok":false,"status_code":413,"detail":"Import request exceeds its size limit"}'
    )
    sys.stdout.buffer.flush()
    raise SystemExit(0)
request = json.loads(raw_request)
import time as _time
_started = _time.monotonic()


def _peak_rss():
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("a", ctypes.c_size_t), ("b", ctypes.c_size_t), ("c", ctypes.c_size_t),
                            ("d", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = _PMC()
            counters.cb = ctypes.sizeof(_PMC)
            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi")
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return int(counters.PeakWorkingSetSize)
            return None
        import resource
        peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        return peak if sys.platform == "darwin" else peak * 1024
    except Exception:
        return None


from src.workspace.import_worker import dispatch
from src.workspace.import_limits import ImportWorkerFailure, memory_limit_detail
try:
    result = {"ok": True, "value": dispatch(request["operation"], request["payload"])}
except ImportWorkerFailure as exc:
    result = {"ok": False, "status_code": exc.status_code, "detail": exc.detail}
except MemoryError:
    result = {"ok": False, "status_code": 413, "detail": memory_limit_detail(memory)}
except Exception:
    result = {"ok": False, "status_code": 500, "detail": "Import processing failed"}
result["metrics"] = {"peak_rss": _peak_rss(), "seconds": round(_time.monotonic() - _started, 3)}

encoded_result = bytearray()
for part in json.JSONEncoder(ensure_ascii=False, default=str, separators=(",", ":")).iterencode(result):
    if len(part) > result_limit - len(encoded_result):
        encoded_result = bytearray(
            b'{"ok":false,"status_code":500,"detail":"Import result exceeds its size limit"}'
        )
        break
    encoded_part = part.encode("utf-8")
    if len(encoded_part) > result_limit - len(encoded_result):
        encoded_result = bytearray(
            b'{"ok":false,"status_code":500,"detail":"Import result exceeds its size limit"}'
        )
        break
    encoded_result.extend(encoded_part)
sys.stdout.buffer.write(encoded_result)
sys.stdout.buffer.flush()
'''


def _write_bounded_request(path: Path, request: dict[str, Any]) -> None:
    encoder = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"))
    written = 0
    with path.open("wb") as stream:
        for part in encoder.iterencode(request):
            if len(part) > IMPORT_REQUEST_MAX_BYTES - written:
                raise ImportWorkerFailure(413, "Import request exceeds its size limit")
            encoded = part.encode("utf-8")
            if len(encoded) > IMPORT_REQUEST_MAX_BYTES - written:
                raise ImportWorkerFailure(413, "Import request exceeds its size limit")
            stream.write(encoded)
            written += len(encoded)
        if written + 1 > IMPORT_REQUEST_MAX_BYTES:
            raise ImportWorkerFailure(413, "Import request exceeds its size limit")
        stream.write(b"\n")


def _start_bounded_reader(stream, terminate, *, max_bytes: int | None = None,
                          name: str = "horizon-import-output"):
    if max_bytes is None:
        max_bytes = IMPORT_RESULT_MAX_BYTES
    result: dict[str, bytes] = {}
    errors: list[BaseException] = []
    exceeded = threading.Event()

    def read_output() -> None:
        try:
            data = stream.read(max_bytes + 1)
            if len(data) > max_bytes:
                exceeded.set()
                try:
                    terminate()
                except Exception:
                    pass
            else:
                result["stdout"] = data
        except BaseException as exc:
            errors.append(exc)
            try:
                terminate()
            except Exception:
                pass

    reader = threading.Thread(target=read_output, name=name, daemon=True)
    reader.start()
    return reader, result, errors, exceeded


def _summarize_worker_stderr(data: bytes) -> str:
    """Return a bounded, content-free diagnostic summary for untrusted child output."""
    sample = data[:IMPORT_DIAGNOSTIC_MAX_BYTES].decode("utf-8", errors="replace").casefold()
    markers = (
        ("fatal_python", "fatal python error"),
        ("traceback", "traceback (most recent call last)"),
        ("module_not_found", "modulenotfounderror"),
        ("import_error", "importerror"),
        ("dll_load_failed", "dll load failed"),
        ("memory_error", "memoryerror"),
        ("access_denied", "access is denied"),
        ("file_not_found", "filenotfounderror"),
        ("python_path_config", "python path configuration"),
    )
    found = [name for name, marker in markers if marker in sample]
    return f"bytes_captured={len(data)} markers={','.join(found) if found else 'none'}"


def _join_bounded_reader(reader: threading.Thread, stream) -> None:
    reader.join(timeout=5)
    if reader.is_alive():
        try:
            stream.close()
        except Exception:
            pass
        reader.join(timeout=1)
        if reader.is_alive():
            raise ImportWorkerUnavailable("Unable to close the import worker output pipe")


def _windows_start_worker(request_path: Path, cwd: Path, worker_env: dict[str, str], memory_bytes: int):
    """Create a suspended child assigned atomically to a memory-limited Job Object."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9
    JOB_OBJECT_LIMIT_ACTIVE_PROCESS = 0x00000008
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    PROC_THREAD_ATTRIBUTE_HANDLE_LIST = 0x00020002
    PROC_THREAD_ATTRIBUTE_JOB_LIST = 0x0002000D
    CREATE_SUSPENDED = 0x00000004
    CREATE_UNICODE_ENVIRONMENT = 0x00000400
    EXTENDED_STARTUPINFO_PRESENT = 0x00080000
    CREATE_NO_WINDOW = 0x08000000
    STARTF_USE_STDHANDLES = 0x00000100
    HANDLE_FLAG_INHERIT = 0x00000001
    GENERIC_READ = 0x80000000
    GENERIC_WRITE = 0x40000000
    FILE_SHARE_READ = 0x00000001
    FILE_SHARE_READ_WRITE = 0x00000003
    OPEN_EXISTING = 3
    FILE_ATTRIBUTE_NORMAL = 0x00000080
    WAIT_INFINITE = 0xFFFFFFFF

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in (
            "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
            "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
        )]

    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class SecurityAttributes(ctypes.Structure):
        _fields_ = [
            ("nLength", wintypes.DWORD),
            ("lpSecurityDescriptor", ctypes.c_void_p),
            ("bInheritHandle", wintypes.BOOL),
        ]

    class StartupInfo(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("lpReserved", wintypes.LPWSTR),
            ("lpDesktop", wintypes.LPWSTR),
            ("lpTitle", wintypes.LPWSTR),
            ("dwX", wintypes.DWORD),
            ("dwY", wintypes.DWORD),
            ("dwXSize", wintypes.DWORD),
            ("dwYSize", wintypes.DWORD),
            ("dwXCountChars", wintypes.DWORD),
            ("dwYCountChars", wintypes.DWORD),
            ("dwFillAttribute", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("wShowWindow", wintypes.WORD),
            ("cbReserved2", wintypes.WORD),
            ("lpReserved2", ctypes.POINTER(wintypes.BYTE)),
            ("hStdInput", wintypes.HANDLE),
            ("hStdOutput", wintypes.HANDLE),
            ("hStdError", wintypes.HANDLE),
        ]

    class StartupInfoEx(ctypes.Structure):
        _fields_ = [("StartupInfo", StartupInfo), ("lpAttributeList", ctypes.c_void_p)]

    class ProcessInformation(ctypes.Structure):
        _fields_ = [
            ("hProcess", wintypes.HANDLE),
            ("hThread", wintypes.HANDLE),
            ("dwProcessId", wintypes.DWORD),
            ("dwThreadId", wintypes.DWORD),
        ]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel.QueryInformationJobObject.restype = wintypes.BOOL
    kernel.CreatePipe.argtypes = [
        ctypes.POINTER(wintypes.HANDLE), ctypes.POINTER(wintypes.HANDLE),
        ctypes.POINTER(SecurityAttributes), wintypes.DWORD,
    ]
    kernel.CreatePipe.restype = wintypes.BOOL
    kernel.SetHandleInformation.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD]
    kernel.SetHandleInformation.restype = wintypes.BOOL
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
        ctypes.POINTER(SecurityAttributes), wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.InitializeProcThreadAttributeList.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel.InitializeProcThreadAttributeList.restype = wintypes.BOOL
    kernel.UpdateProcThreadAttribute.argtypes = [
        ctypes.c_void_p, wintypes.DWORD, ctypes.c_size_t, ctypes.c_void_p,
        ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel.UpdateProcThreadAttribute.restype = wintypes.BOOL
    kernel.DeleteProcThreadAttributeList.argtypes = [ctypes.c_void_p]
    kernel.DeleteProcThreadAttributeList.restype = None
    kernel.CreateProcessW.argtypes = [
        wintypes.LPCWSTR, ctypes.POINTER(wintypes.WCHAR), ctypes.c_void_p, ctypes.c_void_p,
        wintypes.BOOL, wintypes.DWORD, ctypes.c_void_p, wintypes.LPCWSTR,
        ctypes.c_void_p, ctypes.POINTER(ProcessInformation),
    ]
    kernel.CreateProcessW.restype = wintypes.BOOL
    kernel.ResumeThread.argtypes = [wintypes.HANDLE]
    kernel.ResumeThread.restype = wintypes.DWORD
    kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.TerminateJobObject.restype = wintypes.BOOL
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.TerminateProcess.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    kernel.GetExitCodeProcess.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    invalid_handle = ctypes.c_void_p(-1).value
    job = None
    process_handle = None
    thread_handle = None
    stdout_read = None
    stdout_write = None
    stderr_read = None
    stderr_write = None
    request_handle = None
    stdout_stream = None
    stderr_stream = None
    attribute_buffer = None
    attribute_pointer = None
    attribute_list_initialized = False
    keep_worker = False

    def close_handle(handle) -> None:
        if handle not in (None, 0, invalid_handle):
            kernel.CloseHandle(handle)

    try:
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise ImportWorkerUnavailable("Unable to create the Windows import memory job")
        limits = ExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_ACTIVE_PROCESS
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        base_executable = getattr(sys, "_base_executable", None) or sys.executable
        uses_venv_launcher = os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(
            os.path.abspath(base_executable)
        )
        # A Windows venv launcher starts the base interpreter as its child; both stay in this job.
        limits.BasicLimitInformation.ActiveProcessLimit = 2 if uses_venv_launcher else 1
        limits.ProcessMemoryLimit = memory_bytes
        limits.JobMemoryLimit = memory_bytes
        if not kernel.SetInformationJobObject(
            job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(limits), ctypes.sizeof(limits),
        ):
            raise ImportWorkerUnavailable("Unable to configure the Windows import memory job")

        def read_job_memory() -> dict[str, int] | None:
            usage = ExtendedLimitInformation()
            returned = wintypes.DWORD()
            if not kernel.QueryInformationJobObject(
                job, JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, ctypes.byref(usage),
                ctypes.sizeof(usage), ctypes.byref(returned),
            ):
                return None
            return {
                "peak_process_commit_bytes": int(usage.PeakProcessMemoryUsed),
                "peak_job_commit_bytes": int(usage.PeakJobMemoryUsed),
            }

        inheritable = SecurityAttributes(ctypes.sizeof(SecurityAttributes), None, True)
        stdout_read_handle = wintypes.HANDLE()
        stdout_write_handle = wintypes.HANDLE()
        if not kernel.CreatePipe(ctypes.byref(stdout_read_handle), ctypes.byref(stdout_write_handle),
                                 ctypes.byref(inheritable), 0):
            raise ImportWorkerUnavailable("Unable to create the Windows import output pipe")
        stdout_read, stdout_write = stdout_read_handle.value, stdout_write_handle.value
        if not kernel.SetHandleInformation(stdout_read, HANDLE_FLAG_INHERIT, 0):
            raise ImportWorkerUnavailable("Unable to secure the Windows import output pipe")

        stderr_read_handle = wintypes.HANDLE()
        stderr_write_handle = wintypes.HANDLE()
        if not kernel.CreatePipe(ctypes.byref(stderr_read_handle), ctypes.byref(stderr_write_handle),
                                 ctypes.byref(inheritable), 0):
            raise ImportWorkerUnavailable("Unable to create the Windows import diagnostic pipe")
        stderr_read, stderr_write = stderr_read_handle.value, stderr_write_handle.value
        if not kernel.SetHandleInformation(stderr_read, HANDLE_FLAG_INHERIT, 0):
            raise ImportWorkerUnavailable("Unable to secure the Windows import diagnostic pipe")

        request_handle = kernel.CreateFileW(
            str(request_path), GENERIC_READ, FILE_SHARE_READ, ctypes.byref(inheritable),
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, None,
        )
        if not request_handle or request_handle == invalid_handle:
            raise ImportWorkerUnavailable("Unable to open the bounded Windows import request")
        attribute_size = ctypes.c_size_t()
        kernel.InitializeProcThreadAttributeList(None, 2, 0, ctypes.byref(attribute_size))
        if not attribute_size.value:
            raise ImportWorkerUnavailable("Windows process attributes are unavailable")
        attribute_buffer = ctypes.create_string_buffer(attribute_size.value)
        attribute_pointer = ctypes.cast(attribute_buffer, ctypes.c_void_p)
        if not kernel.InitializeProcThreadAttributeList(
            attribute_pointer, 2, 0, ctypes.byref(attribute_size),
        ):
            raise ImportWorkerUnavailable("Unable to initialize Windows process attributes")
        attribute_list_initialized = True

        inherited_handles = (wintypes.HANDLE * 3)(request_handle, stdout_write, stderr_write)
        job_handles = (wintypes.HANDLE * 1)(job)
        # PROC_THREAD_ATTRIBUTE_JOB_LIST is supported on Windows 10 / Server 2016+.
        # Assignment is atomic with process creation; older systems fail closed here.
        if not kernel.UpdateProcThreadAttribute(
            attribute_pointer, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, ctypes.cast(inherited_handles, ctypes.c_void_p),
            ctypes.sizeof(inherited_handles), None, None,
        ):
            raise ImportWorkerUnavailable("Unable to restrict inherited import worker handles")
        if not kernel.UpdateProcThreadAttribute(
            attribute_pointer, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST, ctypes.cast(job_handles, ctypes.c_void_p),
            ctypes.sizeof(job_handles), None, None,
        ):
            raise ImportWorkerUnavailable("Unable to assign the import worker to its memory job")

        startup = StartupInfoEx()
        startup.StartupInfo.cb = ctypes.sizeof(StartupInfoEx)
        startup.StartupInfo.dwFlags = STARTF_USE_STDHANDLES
        startup.StartupInfo.hStdInput = request_handle
        startup.StartupInfo.hStdOutput = stdout_write
        startup.StartupInfo.hStdError = stderr_write
        startup.lpAttributeList = attribute_pointer
        process_info = ProcessInformation()
        command_line = subprocess.list2cmdline([sys.executable, "-c", _BOOTSTRAP])
        command_buffer = ctypes.create_unicode_buffer(command_line)
        environment = "\0".join(
            f"{key}={value}" for key, value in sorted(worker_env.items(), key=lambda item: item[0].casefold())
        ) + "\0\0"
        environment_buffer = ctypes.create_unicode_buffer(environment)
        creation_flags = (
            CREATE_SUSPENDED | CREATE_UNICODE_ENVIRONMENT | EXTENDED_STARTUPINFO_PRESENT | CREATE_NO_WINDOW
        )
        if not kernel.CreateProcessW(
            sys.executable, command_buffer, None, None, True, creation_flags,
            ctypes.cast(environment_buffer, ctypes.c_void_p), str(cwd),
            ctypes.byref(startup), ctypes.byref(process_info),
        ):
            raise ImportWorkerUnavailable(
                f"Windows could not create the import worker in its memory job (error {ctypes.get_last_error()})"
            )
        process_handle = process_info.hProcess
        thread_handle = process_info.hThread
        kernel.DeleteProcThreadAttributeList(attribute_pointer)
        attribute_list_initialized = False

        for handle_name, handle in (("request_handle", request_handle), ("stdout_write", stdout_write),
                                    ("stderr_write", stderr_write)):
            if handle:
                if not kernel.CloseHandle(handle):
                    raise ImportWorkerUnavailable("Unable to close an inherited Windows worker handle")
                if handle_name == "request_handle":
                    request_handle = None
                elif handle_name == "stdout_write":
                    stdout_write = None
                else:
                    stderr_write = None

        stdout_fd = msvcrt.open_osfhandle(int(stdout_read), os.O_RDONLY | os.O_BINARY)
        stdout_read = None
        try:
            stdout_stream = os.fdopen(stdout_fd, "rb")
        except BaseException:
            os.close(stdout_fd)
            raise

        stderr_fd = msvcrt.open_osfhandle(int(stderr_read), os.O_RDONLY | os.O_BINARY)
        stderr_read = None
        try:
            stderr_stream = os.fdopen(stderr_fd, "rb")
        except BaseException:
            os.close(stderr_fd)
            raise

        previous_suspend_count = kernel.ResumeThread(thread_handle)
        if previous_suspend_count != 1:
            raise ImportWorkerUnavailable("Unable to resume the import worker under its memory job")
        if not kernel.CloseHandle(thread_handle):
            raise ImportWorkerUnavailable("Unable to close the Windows import thread handle")
        thread_handle = None

        worker = {
            "kernel": kernel,
            "job": job,
            "process": process_handle,
            "pid": process_info.dwProcessId,
            "stdout": stdout_stream,
            "stderr": stderr_stream,
            "read_job_memory": read_job_memory,
            "memory_limit_bytes": memory_bytes,
            "peak_memory": None,
        }
        keep_worker = True
        return worker
    except BaseException:
        if process_handle and job:
            if not kernel.TerminateJobObject(job, 1):
                kernel.TerminateProcess(process_handle, 1)
            close_handle(job)
            job = None
            kernel.WaitForSingleObject(process_handle, WAIT_INFINITE)
        raise
    finally:
        if attribute_list_initialized:
            kernel.DeleteProcThreadAttributeList(attribute_pointer)
        close_handle(thread_handle)
        close_handle(stdout_read)
        close_handle(stdout_write)
        close_handle(stderr_read)
        close_handle(stderr_write)
        close_handle(request_handle)
        if not keep_worker:
            if stdout_stream:
                try:
                    stdout_stream.close()
                except Exception:
                    pass
            if stderr_stream:
                try:
                    stderr_stream.close()
                except Exception:
                    pass
            close_handle(process_handle)
            close_handle(job)


def _windows_wait(worker, timeout_seconds: int, output_exceeded: threading.Event,
                  diagnostic_exceeded: threading.Event | None = None) -> int:
    import ctypes
    from ctypes import wintypes

    WAIT_OBJECT_0 = 0
    WAIT_TIMEOUT = 258
    WAIT_INFINITE = 0xFFFFFFFF
    kernel = worker["kernel"]
    process_handle = worker["process"]
    deadline = time.monotonic() + timeout_seconds
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if not worker["job"] or not kernel.TerminateJobObject(worker["job"], 1):
                kernel.TerminateProcess(process_handle, 1)
            kernel.WaitForSingleObject(process_handle, WAIT_INFINITE)
            worker["peak_memory"] = worker["read_job_memory"]()
            usage = worker.get("peak_memory") or {}
            logger.warning(
                "Windows import worker timed out: peak_process_commit_bytes=%s peak_job_commit_bytes=%s "
                "limit_bytes=%s",
                usage.get("peak_process_commit_bytes"), usage.get("peak_job_commit_bytes"),
                worker.get("memory_limit_bytes"),
            )
            raise ImportWorkerTimeout("Import exceeded its time budget")
        wait_ms = min(100, max(1, int(remaining * 1000)))
        status = kernel.WaitForSingleObject(process_handle, wait_ms)
        if status == WAIT_OBJECT_0:
            worker["peak_memory"] = worker["read_job_memory"]()
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(process_handle, ctypes.byref(exit_code)):
                raise ImportWorkerUnavailable("Unable to read the Windows import worker exit status")
            return exit_code.value
        if status != WAIT_TIMEOUT:
            raise ImportWorkerUnavailable("Unable to wait for the Windows import worker")
        if output_exceeded.is_set() or (diagnostic_exceeded and diagnostic_exceeded.is_set()):
            if not worker["job"] or not kernel.TerminateJobObject(worker["job"], 1):
                kernel.TerminateProcess(process_handle, 1)
            kernel.WaitForSingleObject(process_handle, WAIT_INFINITE)
            worker["peak_memory"] = worker["read_job_memory"]()
            exit_code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(process_handle, ctypes.byref(exit_code)):
                raise ImportWorkerUnavailable("Unable to read the Windows import worker exit status")
            return exit_code.value


def _run_windows_worker(request_path: Path, cwd: Path, worker_env: dict[str, str], memory_bytes: int,
                        timeout_seconds: int, diagnostic_stderr: list[bytes] | None = None) -> tuple[bytes, int]:
    WAIT_OBJECT_0 = 0
    WAIT_TIMEOUT = 258
    WAIT_INFINITE = 0xFFFFFFFF
    worker = _windows_start_worker(request_path, cwd, worker_env, memory_bytes)

    def terminate() -> None:
        if not worker["job"] or not worker["kernel"].TerminateJobObject(worker["job"], 1):
            worker["kernel"].TerminateProcess(worker["process"], 1)

    reader = None
    stderr_reader = None
    try:
        reader, output, errors, exceeded = _start_bounded_reader(
            worker["stdout"], terminate, name="horizon-import-stdout",
        )
        stderr_reader, stderr_output, stderr_errors, stderr_exceeded = _start_bounded_reader(
            worker["stderr"], terminate, max_bytes=IMPORT_DIAGNOSTIC_MAX_BYTES,
            name="horizon-import-stderr",
        )
        return_code = _windows_wait(worker, timeout_seconds, exceeded, stderr_exceeded)
        memory_observed = False
        if return_code != 0:
            usage = worker.get("peak_memory") or {}
            peak_process = usage.get("peak_process_commit_bytes")
            peak_job = usage.get("peak_job_commit_bytes")
            memory_observed = bool(peak_process and peak_process >= worker.get("memory_limit_bytes", 0)
                                   or peak_job and peak_job >= worker.get("memory_limit_bytes", 0))
            logger.error(
                "Windows import worker exited unexpectedly: exit_code=%s peak_process_commit_bytes=%s "
                "peak_job_commit_bytes=%s limit_bytes=%s resource_limit_observed=%s",
                return_code, peak_process, peak_job, worker.get("memory_limit_bytes"), memory_observed,
            )
        _join_bounded_reader(reader, worker["stdout"])
        _join_bounded_reader(stderr_reader, worker["stderr"])
        stderr_bytes = stderr_output.get("stdout", b"")
        if diagnostic_stderr is not None:
            diagnostic_stderr.append(stderr_bytes)
        if return_code != 0:
            logger.error("Windows import worker stderr summary: %s",
                         _summarize_worker_stderr(stderr_bytes))
        if errors or stderr_errors:
            raise ImportWorkerUnavailable("Unable to read the Windows import worker output")
        if exceeded.is_set():
            raise ImportWorkerFailure(500, "Import result exceeds its size limit")
        if stderr_exceeded.is_set():
            logger.error("Windows import worker diagnostic output exceeded its bounded capture")
        if return_code != 0 and memory_observed:
            # arrêt par la limite mémoire du Job Object, CONSTATÉ (pic ≥ limite) : refus classifié
            raise ImportWorkerFailure(413, memory_limit_detail(memory_bytes))
        return output.get("stdout", b""), return_code
    finally:
        kernel = worker["kernel"]
        process_handle = worker["process"]
        status = kernel.WaitForSingleObject(process_handle, 0)
        if status != WAIT_OBJECT_0:
            terminate()
            if worker["job"]:
                if not kernel.CloseHandle(worker["job"]):
                    kernel.TerminateProcess(process_handle, 1)
                worker["job"] = None
            kernel.WaitForSingleObject(process_handle, WAIT_INFINITE)
        if reader is not None:
            reader.join(timeout=5)
        if stderr_reader is not None:
            stderr_reader.join(timeout=5)
        try:
            worker["stdout"].close()
        except Exception:
            pass
        try:
            worker["stderr"].close()
        except Exception:
            pass
        if worker["job"]:
            kernel.CloseHandle(worker["job"])
        kernel.CloseHandle(process_handle)


def _run_posix_worker(request_path: Path, cwd: Path, worker_env: dict[str, str],
                      held_lock_fd: int | None, timeout_seconds: int) -> tuple[bytes, int]:
    spawn_options = {"pass_fds": (held_lock_fd,)} if held_lock_fd is not None else {}
    try:
        with request_path.open("rb") as request_stream:
            process = subprocess.Popen(
                [sys.executable, "-c", _BOOTSTRAP],
                stdin=request_stream,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                cwd=cwd,
                env=worker_env,
                **spawn_options,
            )
    except OSError as exc:
        raise ImportWorkerUnavailable("Unable to start the bounded import worker") from exc

    reader, output, errors, exceeded = _start_bounded_reader(
        process.stdout, lambda: process.kill() if process.poll() is None else None,
    )
    timed_out = False
    try:
        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            if process.poll() is None:
                process.kill()
            process.wait()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        _join_bounded_reader(reader, process.stdout)
        process.stdout.close()

    if timed_out:
        raise ImportWorkerTimeout("Import exceeded its time budget")
    if errors:
        raise ImportWorkerUnavailable("Unable to read the import worker output")
    if exceeded.is_set():
        raise ImportWorkerFailure(500, "Import result exceeds its size limit")
    return output.get("stdout", b""), return_code


def run_import_worker(operation: str, payload: dict[str, Any], *, acquire_slot: bool = True,
                      lock_fd: int | None = None, _diagnostic_stderr: list[bytes] | None = None) -> Any:
    """Run work in a resource-capped child while retaining the host slot through child exit."""
    if operation not in {"assemble", "reassemble", "import", "check", "preview", "plan", "fill", "probe"}:
        raise ValueError("Unsupported import operation")
    if _diagnostic_stderr is not None and (operation != "probe" or os.name != "nt"):
        raise ValueError("Worker stderr capture is restricted to the native Windows probe")
    if not acquire_slot and lock_fd is None:
        raise RuntimeError("A held import slot descriptor is required")
    request = {"operation": operation, "payload": payload}
    slot = import_slot() if acquire_slot else contextlib.nullcontext(lock_fd)
    with slot as held_lock_fd:
        worker_env = os.environ.copy()
        temporary_parent = workspaces_dir() / ".horizon-import-temp"
        temporary_parent.mkdir(parents=True, exist_ok=True)
        index = _SLOT_INDEX.get(held_lock_fd, 0) if held_lock_fd is not None else 0
        stale_patterns = [f"worker-{index}-*"] + (["worker-" + "?" * 8] if index == 0 else [])
        for stale in (s for pattern in stale_patterns for s in temporary_parent.glob(pattern)):
            if stale.is_symlink():
                stale.unlink(missing_ok=True)
            elif stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
        with tempfile.TemporaryDirectory(prefix=f"worker-{index}-", dir=temporary_parent) as temporary:
            worker_env.update({
                "TMPDIR": temporary,
                "TEMP": temporary,
                "TMP": temporary,
                "HORIZON_WORKER_LIMIT_MEMORY_BYTES": str(IMPORT_MEMORY_BYTES),
                "HORIZON_WORKER_LIMIT_TIMEOUT_SECONDS": str(IMPORT_TIMEOUT_SECONDS),
                "HORIZON_WORKER_REQUEST_MAX_BYTES": str(IMPORT_REQUEST_MAX_BYTES),
                "HORIZON_WORKER_RESULT_MAX_BYTES": str(IMPORT_RESULT_MAX_BYTES),
                "HORIZON_WORKER_PARENT_PID": str(os.getpid()),
            })
            request_path = Path(temporary) / "request.json"
            _write_bounded_request(request_path, request)
            cwd = Path(__file__).resolve().parents[2]
            if os.name == "nt":
                stdout, return_code = _run_windows_worker(
                    request_path, cwd, worker_env, IMPORT_MEMORY_BYTES, IMPORT_TIMEOUT_SECONDS,
                    diagnostic_stderr=_diagnostic_stderr,
                )
            else:
                stdout, return_code = _run_posix_worker(
                    request_path, cwd, worker_env, held_lock_fd, IMPORT_TIMEOUT_SECONDS,
                )

    if return_code != 0:
        logger.error(
            "Import worker exited with code %s; resource-limit termination could not be confirmed",
            return_code,
        )
        raise ImportWorkerFailure(
            422, "Import worker exited unexpectedly; resource-limit termination could not be confirmed",
        )
    try:
        result = json.loads(stdout)
    except (TypeError, ValueError) as exc:
        raise ImportWorkerFailure(500, "Import worker returned an invalid result") from exc
    if not isinstance(result, dict):
        raise ImportWorkerFailure(500, "Import worker returned an invalid result")
    metrics = result.pop("metrics", None)
    if isinstance(metrics, dict):
        record = {"operation": operation, "ok": bool(result.get("ok")),
                  "peak_rss": metrics.get("peak_rss") if isinstance(metrics.get("peak_rss"), int) else None,
                  "seconds": metrics.get("seconds") if isinstance(metrics.get("seconds"), (int, float)) else None}
        WORKER_METRICS.append(record)
        logger.info("Import worker %s: ok=%s peak_rss_bytes=%s seconds=%s", operation, record["ok"],
                    record["peak_rss"], record["seconds"])
    if not result.get("ok"):
        raise ImportWorkerFailure(int(result.get("status_code", 500)), result.get("detail", "Import failed"))
    return result.get("value")
