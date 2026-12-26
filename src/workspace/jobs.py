"""Tâches d'entraînement en arrière-plan (un processus séparé par tâche).

L'entraînement complet (validation → test → production) dure de quelques minutes
à beaucoup plus selon le volume : il ne doit pas bloquer l'interface. La tâche
écrit son état dans `<dossier du run>/../jobs/<id>.json` :

    state      queued | running | done | failed
    step       étape en cours (ex. « validation 3/6 : ets »)
    heartbeat  rafraîchi toutes les 15 s : au-delà de 2 min sans signe de vie ET si
               le processus n'existe plus, la tâche est considérée interrompue
               (processus tué, machine éteinte…)

    python -m src.workspace.jobs <pipeline.yaml> <job_id>   # lancé par start_job
"""
from __future__ import annotations

import datetime
import hashlib
import json
from functools import lru_cache
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Dict, Optional
import re

from src.config import ROOT, load_config

HEARTBEAT_S = 15
STALE_S = 120
_WRITE_LOCK = threading.Lock()


class WorkspaceOperationBusy(RuntimeError):
    """Another training or data mutation owns the workspace operation lock."""


class TrainingCancelled(Exception):
    """Cooperative stop requested before production publication."""


class TrainingTimedOut(TimeoutError):
    """Configured cooperative training deadline was reached."""


@contextmanager
def _process_lock(path: Path, blocking=True):
    """Exclusive local-filesystem lock, released by the OS on process exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            while True:
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    import errno
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    if not blocking:
                        yield False
                        return
                    time.sleep(0.1)
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                # Serialize first-byte creation under the byte-range lock on Windows.
                handle.write(b"\0")
                handle.flush()
        else:
            import fcntl
            mode = fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB)
            try:
                fcntl.flock(handle.fileno(), mode)
            except BlockingIOError:
                if blocking:
                    raise
                yield False
                return
        try:
            yield True
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _operation_lock_path(config_path: Path, root: Optional[Path] = None) -> Path:
    """`root` : dossier des espaces explicite (commande d'archivage) ; défaut WORKSPACES_DIR."""
    config_path = Path(config_path).resolve()
    try:
        from src.workspace.store import workspaces_dir
        root = Path(root).resolve() if root is not None else workspaces_dir().resolve()
        if config_path.parent.parent == root:
            return root / ".operation-locks" / f"{config_path.parent.name}.lock"
    except OSError:
        pass
    return jobs_dir(config_path) / ".workspace-operation.lock"


@contextmanager
def workspace_operation_lock(config_path: Path, blocking=True, root: Optional[Path] = None):
    """Serialize training starts, model runs, and workspace mutations on this host."""
    with _process_lock(_operation_lock_path(config_path, root), blocking=blocking) as acquired:
        if not acquired:
            raise WorkspaceOperationBusy("The workspace is busy with another operation.")
        yield


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def jobs_dir(config_path: Path) -> Path:
    config_path = Path(config_path)
    if config_path.exists():
        d = load_config(config_path).runs_dir.parent / "jobs"
    else:
        d = config_path.parent / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _stored_config_ref(config_path: Path) -> str:
    from src.workspace.paths import encode_config_ref
    from src.workspace.store import workspaces_dir

    return encode_config_ref(config_path, workspaces_dir())


def _prune_job_history(directory: Path) -> None:
    try:
        keep = int(os.environ.get("HORIZON_JOB_HISTORY_LIMIT", "100"))
    except ValueError as exc:
        raise RuntimeError("HORIZON_JOB_HISTORY_LIMIT must be an integer") from exc
    if not 1 <= keep <= 10000:
        raise RuntimeError("HORIZON_JOB_HISTORY_LIMIT must be between 1 and 10000")
    terminal = []
    for path in directory.glob("*.json"):
        try:
            status = _read(path)
            modified = path.stat().st_mtime_ns
        except (OSError, ValueError):
            continue
        if status.get("state") in ("done", "failed", "cancelled", "interrupted", "stale"):
            terminal.append((modified, path))
    for _, path in sorted(terminal, reverse=True)[keep:]:
        for artifact in (path, path.with_suffix(".log"), path.with_suffix(".state.lock")):
            try:
                artifact.unlink(missing_ok=True)
            except OSError:
                pass


def _job_timeout_seconds() -> int:
    try:
        timeout = int(os.environ.get("HORIZON_JOB_TIMEOUT_SECONDS", "0"))
    except ValueError as exc:
        raise RuntimeError("HORIZON_JOB_TIMEOUT_SECONDS must be an integer") from exc
    if not 0 <= timeout <= 31_536_000:
        raise RuntimeError("HORIZON_JOB_TIMEOUT_SECONDS must be between 0 and 31536000")
    return timeout


def _write(path: Path, **kw) -> Dict[str, Any]:
    with _WRITE_LOCK, _process_lock(path.with_suffix(".state.lock")):
        return _write_locked(path, **kw)


def _write_locked(path: Path, **kw) -> Dict[str, Any]:
    st = _read(path) if path.exists() else {}
    st.update(kw)
    tmp = path.with_suffix(f".{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(st, indent=2, ensure_ascii=False), encoding="utf-8")
    # Sous Windows, le remplacement échoue (accès refusé) si un lecteur a le fichier
    # ouvert à cet instant (l'application interroge l'état) : on réessaie brièvement.
    for attempt in range(50):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.1)
    return st


def pid_alive(pid: Optional[int]) -> bool:
    """Le processus existe-t-il encore ? (sans jamais l'affecter)

    Windows : `os.kill(pid, 0)` y TERMINE le processus ; on interroge donc son code
    de sortie via l'API Win32 (STILL_ACTIVE = 259)."""
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, int(pid))      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(k32.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(int(pid), 0)                               # POSIX : signal 0 = simple test
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read(path: Path) -> Dict[str, Any]:
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (PermissionError, json.JSONDecodeError):
            if attempt == 19:
                raise
            time.sleep(0.05)
    return {}


def _status_for_file(path: Path) -> Dict[str, Any]:
    st = _read(path)
    if st.get("state") in ("queued", "running"):
        try:
            age = (datetime.datetime.now() - datetime.datetime.fromisoformat(st["heartbeat"])).total_seconds()
        except (KeyError, TypeError, ValueError):
            age = STALE_S + 1
        # A missed heartbeat is not proof of death; only report stale when the PID is gone.
        if age > STALE_S and not pid_alive(st.get("pid")):
            st["state"] = "stale"
    log = path.with_suffix(".log")
    if log.exists():
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 65536))
            lines = handle.read(65536).decode("utf-8", errors="replace").splitlines()[-15:]
        st["log_tail"] = [_sanitize_public_text(line) for line in lines]
    return st


def job_status_by_id(config_path: Path, job_id: str) -> Optional[Dict[str, Any]]:
    """Read one exact task, never a neighboring job's JSON or log."""
    if not isinstance(job_id, str) or not re.fullmatch(r"[A-Za-z0-9-]{1,100}", job_id):
        return None
    path = jobs_dir(config_path) / f"{job_id}.json"
    return _status_for_file(path) if path.is_file() else None


def job_status(config_path: Path) -> Optional[Dict[str, Any]]:
    """État de la tâche la plus récente (None si aucune), avec la fin du journal."""
    files = sorted(jobs_dir(config_path).glob("*.json"))
    return _status_for_file(files[-1]) if files else None


def persistent_queue():
    from src.workspace.resources import training_settings
    settings = training_settings()
    if not settings.persistent_queue:
        return None
    from src.workspace.queue import TrainingQueue
    from src.workspace.store import workspaces_dir
    return TrainingQueue(workspaces_dir() / ".training-queue.sqlite",
                         max_pending=settings.max_queue_length,
                         history_limit=settings.queue_history_limit)


def _status_epoch(value):
    try:
        return datetime.datetime.fromisoformat(value).timestamp()
    except (TypeError, ValueError):
        return None


def _public_job_status(status: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not status:
        return None
    allowed = ("id", "state", "step", "error", "run_id", "submitted_at", "claimed_at",
               "started_at", "finished_at", "heartbeat", "resumed_from", "created_at",
               "position", "steps", "log_tail", "cancelable", "dispatcher_available",
               "publication_started")
    public = {key: status[key] for key in allowed if key in status}
    for key in ("step", "error"):
        if public.get(key) is not None:
            public[key] = _sanitize_public_text(public[key])
    if isinstance(public.get("log_tail"), list):
        public["log_tail"] = [_sanitize_public_text(line) for line in public["log_tail"]]
    if isinstance(public.get("steps"), list):
        public["steps"] = [
            [step[0], _sanitize_public_text(step[1])] if isinstance(step, (list, tuple)) and len(step) > 1
            else step for step in public["steps"]
        ]
    return public


def latest_job_status(config_path: Path) -> Optional[Dict[str, Any]]:
    """Return one authoritative, public-safe status with the exact worker record."""
    config_path = Path(config_path).resolve()
    current = job_status(config_path)
    queue = persistent_queue()
    if queue is None:
        return _public_job_status(current)
    request = queue.latest(config_path.parent)
    if request is None:
        return _public_job_status(current)
    if current and current.get("id") != request["id"]:
        current_epoch = _status_epoch(current.get("started_at"))
        if current_epoch is not None and current_epoch > request.get("created", 0):
            return _public_job_status(current)
    worker = _public_job_status(job_status_by_id(config_path, request["id"]) or {}) or {}

    def queue_time(value):
        if isinstance(value, (int, float)):
            return datetime.datetime.fromtimestamp(value).isoformat(timespec="seconds")
        return value

    state = request["state"]
    step = request.get("step") or worker.get("step") or "file d’attente"
    return {
        **worker,
        "id": request["id"],
        "state": state,
        "step": step,
        "created_at": queue_time(request.get("created")),
        "submitted_at": queue_time(request.get("created")),
        "claimed_at": queue_time(request.get("claimed_at")),
        "position": request.get("position"),
        "started_at": queue_time(request.get("started_at")) or worker.get("started_at"),
        "heartbeat": queue_time(request.get("heartbeat")) or worker.get("heartbeat"),
        "finished_at": queue_time(request.get("finished_at")) or worker.get("finished_at"),
        "run_id": request.get("run_id") or worker.get("run_id"),
        "error": request.get("error") or worker.get("error"),
        "steps": request.get("steps") or worker.get("steps") or [],
        "log_tail": worker.get("log_tail") or [],
        "publication_started": bool(request.get("publication_started", False)),
        "cancelable": (
            state in ("queued", "claimed", "running")
            and not request.get("publication_started", False)
        ),
        "dispatcher_available": queue.dispatcher_healthy(),
    }


def start_job(config_path: Path, resume: Optional[str] = None, *, job_id: Optional[str] = None,
              queue_context: Optional[Dict[str, str]] = None, security_context_id: Optional[str] = None,
              prepare=None) -> str:
    """Launch a worker; secure web jobs carry a durable authorizing identity context."""
    return _start_job(config_path, resume, job_id=job_id, queue_context=queue_context,
                      security_context_id=security_context_id, prepare=prepare, include_process=False)


def start_job_with_process(config_path: Path, resume: Optional[str] = None, *, job_id: Optional[str] = None,
                           queue_context: Optional[Dict[str, str]] = None,
                           security_context_id: Optional[str] = None, prepare=None):
    """Launch a worker and return its waitable process handle to the dispatcher."""
    return _start_job(config_path, resume, job_id=job_id, queue_context=queue_context,
                      security_context_id=security_context_id, prepare=prepare, include_process=True)


def _start_job(config_path: Path, resume: Optional[str], *, job_id: Optional[str],
               queue_context: Optional[Dict[str, str]], security_context_id: Optional[str],
               prepare, include_process: bool):
    config_path = Path(config_path).resolve()
    if os.environ.get("HORIZON_PERSISTENT_QUEUE", "0") == "1" and queue_context is None:
        raise RuntimeError("En mode file persistante, les entraînements doivent passer par la file.")
    try:
        with workspace_operation_lock(config_path, blocking=queue_context is not None):
            return _start_job_locked(config_path, resume, job_id, queue_context, security_context_id,
                                     prepare, include_process)
    except WorkspaceOperationBusy as exc:
        raise RuntimeError("Une autre opération utilise déjà cet espace.") from exc


def _start_job_locked(config_path: Path, resume: Optional[str], job_id: Optional[str] = None,
                      queue_context: Optional[Dict[str, str]] = None,
                      security_context_id: Optional[str] = None, prepare=None,
                      include_process: bool = False):

    config_path = Path(config_path).resolve()
    cur = job_status(config_path)
    if cur and cur["state"] in ("queued", "running"):
        raise RuntimeError(f"Un entraînement est déjà en cours ({cur.get('step', 'démarrage')}).")
    if prepare is not None:
        prepare()
    # M03-L06 : version de données épinglée à la soumission ; le worker la revérifie sous le verrou.
    if queue_context is not None:
        pinned_version = queue_context.get("dataset_version_id") or ""
    else:
        pinned_version = _pinned_version(config_path)
    if queue_context and not job_id:
        raise ValueError("A queue worker must use its durable job ID")
    _job_timeout_seconds()
    job_id = job_id or (datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + uuid.uuid4().hex)
    if not re.fullmatch(r"[A-Za-z0-9-]{1,100}", job_id):
        raise ValueError("Invalid job ID")
    d = jobs_dir(config_path)
    _prune_job_history(d)
    status_path = d / f"{job_id}.json"
    if status_path.exists():
        raise RuntimeError("Cet identifiant d'entraînement existe déjà.")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore",
           "HORIZON_WORKER_SUBPROCESS": "1", "HORIZON_EXPECTED_DATASET_VERSION": pinned_version}
    if queue_context:
        db_path = str(Path(queue_context.get("database", "")).resolve())
        token = queue_context.get("token", "")
        if not token or len(token) > 128:
            raise ValueError("Invalid queue lease")
        fingerprint = queue_context.get("input_fingerprint")
        if fingerprint is not None:
            if not re.fullmatch(r"[a-f0-9]{64}", str(fingerprint)):
                raise ValueError("Invalid training input fingerprint")
            env["HORIZON_QUEUE_FINGERPRINT"] = str(fingerprint)
        env.update(HORIZON_QUEUE_DB=db_path, HORIZON_QUEUE_TOKEN=token)
    security_context_id = security_context_id or (queue_context or {}).get("security_context_id")
    from src.security.auth import training_context_required
    if training_context_required() and not security_context_id:
        raise RuntimeError("Secure training requires an authorization context")
    if security_context_id:
        if not re.fullmatch(r"[A-Za-z0-9-]{1,100}", security_context_id):
            raise ValueError("Invalid training authorization context")
        env["HORIZON_SECURITY_JOB_ID"] = security_context_id
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = None
    try:
        if os.name == "nt":
            # This is only an admission probe. Windows workers acquire the authoritative
            # mutex themselves before running; a thread-owned mutex cannot be transferred.
            with _worker_slot(blocking=queue_context is not None):
                pass
            slot_context = nullcontext(None)
        else:
            slot_context = _worker_slot(blocking=queue_context is not None)
        with slot_context as slot:
            _write(status_path, id=job_id, state="queued", step="démarrage", started_at=_now(),
                   heartbeat=_now(), config=_stored_config_ref(config_path),
                   dataset_version_id=pinned_version or None)
            options = {
                "cwd": ROOT,
                "stdout": None,
                "stderr": subprocess.STDOUT,
                "env": env,
                "creationflags": flags,
                "start_new_session": os.name != "nt",
            }
            worker_args = [sys.executable, "-m", "src.workspace.jobs", str(config_path), job_id,
                           *([resume] if resume else [])]
            with open(d / f"{job_id}.log", "ab", buffering=0) as log:
                options["stdout"] = log
                if slot is None:
                    process = subprocess.Popen(worker_args, **options)
                else:
                    process = _popen_worker_with_slot(slot, worker_args, options)
                    slot.handoff()
    except WorkerCapacityFull:
        raise
    except OSError as exc:
        _write(status_path, state="failed", step="échec du démarrage",
               error=_safe_error(exc), finished_at=_now(), heartbeat=_now())
        raise RuntimeError("Impossible de lancer l’entraînement.") from exc

    # After Popen succeeds, never report a false failure: the child may already be publishing.
    # Its own status writes are authoritative if PID recording or the reaper thread fails.
    try:
        _write(status_path, pid=process.pid)
        threading.Thread(target=_watch_worker, args=(process, status_path), daemon=True).start()
    except Exception:
        pass
    return (job_id, process) if include_process else job_id


def _watch_worker(process, path: Path) -> None:
    """Record unexpected worker exits without overwriting terminal states."""
    code = process.wait()
    with _WRITE_LOCK, _process_lock(path.with_suffix(".state.lock")):
        state = _read(path)
    if state.get("state") in ("queued", "running", "cancelling"):
        _write_locked(path, state="failed", step="processus interrompu",

                          error=f"Worker exited with code {code}",
                          finished_at=_now(), heartbeat=_now())


class WorkerCapacityFull(RuntimeError):
    """No local worker slot is available for an immediate submission."""


class _BoundedTextWriter:
    def __init__(self, stream, path: Path, max_bytes: int):
        self.stream = stream
        self.path = path
        self.max_bytes = max_bytes
        self.lock = threading.Lock()

    def write(self, value):
        with self.lock:
            written = self.stream.write(value)
            self.stream.flush()
            try:
                if self.path.stat().st_size > self.max_bytes + self.max_bytes // 4:
                    keep = self.max_bytes * 3 // 4
                    with self.path.open("r+b") as log:
                        log.seek(-keep, os.SEEK_END)
                        tail = log.read(keep)
                        log.seek(0)
                        log.write(tail)
                        log.truncate()
            except OSError:
                pass
            return written

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


@lru_cache(maxsize=1)
def _windows_kernel32():
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    kernel32.CreateMutexW.restype = ctypes.c_void_p
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.ReleaseMutex.argtypes = [ctypes.c_void_p]
    kernel32.ReleaseMutex.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel32.CloseHandle.restype = ctypes.c_int
    return kernel32, ctypes


def _windows_mutex_name(root: Path, index: int) -> str:
    identity = hashlib.sha256(os.path.normcase(str(root.resolve())).encode("utf-8")).hexdigest()[:32]
    return f"Local\\HorizonWorkerSlot-{identity}-{index}"


def _create_windows_mutex(root: Path, index: int) -> int:
    kernel32, ctypes = _windows_kernel32()
    handle = kernel32.CreateMutexW(None, False, _windows_mutex_name(root, index))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return int(handle)


def _wait_windows_mutex(handle: int, timeout_ms: int) -> bool:
    kernel32, ctypes = _windows_kernel32()
    result = kernel32.WaitForSingleObject(ctypes.c_void_p(handle), timeout_ms)
    if result in (0x00000000, 0x00000080):
        # WAIT_ABANDONED also grants ownership; a slot mutex protects capacity only.
        return True
    if result == 0x00000102:
        return False
    raise ctypes.WinError(ctypes.get_last_error())


def _release_windows_mutex(handle: int) -> None:
    kernel32, ctypes = _windows_kernel32()
    if not kernel32.ReleaseMutex(ctypes.c_void_p(handle)):
        raise ctypes.WinError(ctypes.get_last_error())


def _close_windows_handle(handle: int) -> None:
    kernel32, ctypes = _windows_kernel32()
    if not kernel32.CloseHandle(ctypes.c_void_p(handle)):
        raise ctypes.WinError(ctypes.get_last_error())


class _WorkerSlotReservation:
    def __init__(self, handle, *, windows_mutex=False):
        self.handle = handle
        self.windows_mutex = windows_mutex
        self.owned = True
        self.transferred = False

    def fileno(self):
        return self.handle if self.windows_mutex else self.handle.fileno()

    def handoff(self):
        if self.windows_mutex:
            raise RuntimeError("A Windows mutex cannot be transferred between process threads")
        self.owned = False
        self.transferred = True

    def close(self):
        if self.windows_mutex:
            try:
                if self.owned:
                    _release_windows_mutex(self.handle)
                    self.owned = False
            finally:
                if self.handle is not None:
                    _close_windows_handle(self.handle)
                    self.handle = None
            return
        try:
            if self.owned:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
                self.owned = False
        finally:
            self.handle.close()


def _popen_worker_with_slot(reservation, args, options):
    """Start a POSIX child with the preclaimed file-lock descriptor it needs."""
    if os.name == "nt" or reservation.windows_mutex:
        raise RuntimeError("Windows workers must acquire their own slot mutex")
    options = dict(options)
    env = options.setdefault("env", dict(os.environ))
    env["HORIZON_SLOT_PRECLAIMED"] = "1"
    options["pass_fds"] = (reservation.fileno(),)
    return subprocess.Popen(args, **options)


@contextmanager
def _worker_slot(blocking=True):
    """Acquire one local worker slot; Windows workers own their mutex directly."""
    from src.workspace.store import workspaces_dir

    limit = int(os.environ.get("HORIZON_MAX_WORKERS", "2"))
    if not 1 <= limit <= 64:
        raise ValueError("HORIZON_MAX_WORKERS must be between 1 and 64")
    root = workspaces_dir().resolve() / ".worker-slots"
    root.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(limit):
            if os.name == "nt":
                handle = _create_windows_mutex(root, index)
                try:
                    acquired = _wait_windows_mutex(handle, 0)
                except Exception:
                    _close_windows_handle(handle)
                    raise
                if not acquired:
                    _close_windows_handle(handle)
                    continue
                reservation = _WorkerSlotReservation(handle, windows_mutex=True)
            else:
                handle = (root / f"{index}.lock").open("a+b")
                try:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    handle.close()
                    import errno
                    if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        continue
                    raise
                reservation = _WorkerSlotReservation(handle)
            try:
                yield reservation
            finally:
                reservation.close()
            return
        if not blocking:
            raise WorkerCapacityFull("La capacité locale d'entraînement est atteinte.")
        time.sleep(0.2)


def _sanitize_public_text(value: str) -> str:
    message = str(value).replace("\r", " ").replace("\n", " ")
    message = re.sub(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", message)
    message = re.sub(r"(?i)(password|passwd|secret|token|api[_-]?key|authorization)\s*[:=]\s*[^\s,;]+",
                     r"\1=[REDACTED]", message)
    return re.sub(r"(?<![A-Za-z0-9])(?:[A-Za-z]:\\|/(?!/))[^\s\"'<>;,]+", "[path]", message)


def _safe_error(exc: BaseException) -> str:
    return _sanitize_public_text(f"{type(exc).__name__}: {exc}")[:4000]


def _pinned_version(config_path: Path) -> str:
    """Version active vérifiée (vues concordantes) au moment de la demande ; "" si l'espace n'est pas
    versionné. Une version illisible ou des vues divergentes refusent la demande."""
    from src.workspace import versions
    from src.workspace.paths import workspace_root_for_config
    root = workspace_root_for_config(Path(config_path))
    return (versions.require_consistent(root) or "") if root is not None else ""


def _check_dataset_version(config_path: Path, expected: Optional[str]) -> None:
    """Sous le verrou de l'espace : la version active doit être celle de la demande et ses vues concorder.
    `expected` None (lancement direct, sans demande) : seule la concordance est exigée."""
    actual = _pinned_version(config_path)
    if expected is not None and actual != expected:
        raise RuntimeError(f"La version des données a changé depuis la demande d'entraînement "
                           f"({expected or 'non versionnées'} → {actual or 'non versionnées'}) : "
                           "relancez l'entraînement.")


def run_job(config_path: Path, job_id: str, resume: Optional[str] = None) -> None:
    path = jobs_dir(config_path) / f"{job_id}.json"
    timeout_seconds = _job_timeout_seconds()
    job_started = time.monotonic()
    try:
        max_log_bytes = int(os.environ.get("HORIZON_MAX_LOG_BYTES", str(2 * 1024 * 1024)))
    except ValueError as exc:
        raise RuntimeError("HORIZON_MAX_LOG_BYTES must be an integer") from exc
    if not 65536 <= max_log_bytes <= 100 * 1024 * 1024:
        raise RuntimeError("HORIZON_MAX_LOG_BYTES must be between 65536 and 104857600")
    if os.environ.get("HORIZON_WORKER_SUBPROCESS") == "1":
        bounded_output = _BoundedTextWriter(sys.stdout, path.with_suffix(".log"), max_log_bytes)
        sys.stdout = sys.stderr = bounded_output
    queue_db = os.environ.get("HORIZON_QUEUE_DB")
    queue_token = os.environ.get("HORIZON_QUEUE_TOKEN")
    queue = None
    if bool(queue_db) != bool(queue_token):
        raise RuntimeError("Incomplete durable queue lease")
    from src.workspace.queue import PUBLICATION_STEP
    if queue_db:
        from src.workspace.queue import TrainingQueue
        queue = TrainingQueue(Path(queue_db))
    elif os.environ.get("HORIZON_PERSISTENT_QUEUE") == "1":
        raise RuntimeError("Persistent queue mode requires a fenced queue lease")
    security_context_id = os.environ.get("HORIZON_SECURITY_JOB_ID")
    from src.security.auth import assert_training_authorized
    try:
        assert_training_authorized(security_context_id, config_path)
    except Exception as exc:
        message = _safe_error(exc)
        _write(path, state="failed", step="autorisation révoquée", error=message,
               finished_at=_now(), heartbeat=_now())
        if queue:
            try:
                queue.transition(job_id, queue_token, "failed", error=message, step="autorisation révoquée")
            except Exception:
                pass
        raise
    identity = uuid.uuid4().hex
    worker_lease = queue.worker_lease(job_id) if queue else nullcontext()
    if os.name == "nt":
        slot_context = _worker_slot(blocking=True)
    else:
        slot_context = nullcontext() if os.environ.get("HORIZON_SLOT_PRECLAIMED") == "1" else _worker_slot(
            blocking=False
        )
    stop = threading.Event()
    step = ["démarrage"]
    steps = []
    publication_lease = None

    def sync_queue():
        if queue is None:
            return
        try:
            queue.record_progress(job_id, queue_token, step[0], steps, os.getpid(), identity)
        except Exception as exc:
            print(f"[{_now()}] queue status unavailable ({type(exc).__name__})", flush=True)

    def beat():
        while not stop.wait(HEARTBEAT_S):
            _write(path, heartbeat=_now())
            sync_queue()

    def check_cancellation():
        if queue and queue.cancellation_requested(job_id, queue_token):
            raise TrainingCancelled("Annulation coopérative demandée.")
        if timeout_seconds and time.monotonic() - job_started >= timeout_seconds:
            raise TrainingTimedOut("Le délai maximal de l’entraînement est dépassé.")

    def progress(new_step: str):
        nonlocal publication_lease
        assert_training_authorized(security_context_id, config_path)
        if new_step == PUBLICATION_STEP:
            check_cancellation()
            if queue and not queue.begin_publication(job_id, queue_token):
                raise TrainingCancelled("Annulation demandée avant publication.")
            from src.security.auth import training_publication_lease
            publication_lease = training_publication_lease(security_context_id, config_path)
            publication_lease.__enter__()
        else:
            check_cancellation()
        timestamp = _now()
        print(f"[{timestamp}] {new_step}", flush=True)
        step[0] = str(new_step)[:300]
        steps.append([timestamp, step[0]])
        _write(path, step=step[0], heartbeat=timestamp, steps=steps[-1000:])
        sync_queue()

    with slot_context, worker_lease:
        if queue and not queue.worker_started(job_id, queue_token, os.getpid(), identity):
            _write(path, state="interrupted", step="réservation interrompue", finished_at=_now())
            return
        _write(path, state="queued", step="attente d’un worker", heartbeat=_now(), pid=os.getpid(),
               resumed_from=resume)
        heartbeat_thread = threading.Thread(target=beat, daemon=True)
        heartbeat_thread.start()
        try:
            with workspace_operation_lock(config_path, blocking=True):
                # ING-05 : sous le verrou, achever ou défaire un import interrompu avant de lire les données.
                from src.workspace.publish import needs_recovery, recover_locked
                if needs_recovery(Path(config_path).resolve().parent):
                    recover_locked(Path(config_path).resolve().parent)
                assert_training_authorized(security_context_id, config_path)
                step[0] = "démarrage"
                _write(path, state="running", step=step[0], heartbeat=_now())
                sync_queue()
                check_cancellation()
                expected_fingerprint = os.environ.get("HORIZON_QUEUE_FINGERPRINT")
                if queue and expected_fingerprint:
                    if not queue.fingerprint_matches(config_path, expected_fingerprint):
                        raise RuntimeError("La configuration ou les sources ont changé depuis la mise en file.")
                _check_dataset_version(config_path, os.environ.get("HORIZON_EXPECTED_DATASET_VERSION"))
                from src.pipeline import run_pipeline
                run_id = run_pipeline(load_config(config_path), progress=progress, resume=resume,
                                      _managed=True)
                _write(path, state="done", step="terminé", run_id=run_id, finished_at=_now(), heartbeat=_now())
                if queue:
                    try:
                        queue.transition(job_id, queue_token, "done", run_id=run_id, step="terminé")
                    except Exception as exc:
                        print(f"[{_now()}] queue final status unavailable ({type(exc).__name__})", flush=True)
        except TrainingCancelled as exc:
            message = _safe_error(exc)
            _write(path, state="cancelled", step="annulé", error=message,
                   finished_at=_now(), heartbeat=_now())
            if queue:
                try:
                    queue.transition(job_id, queue_token, "cancelled", step="annulé")
                except Exception as queue_exc:
                    print(f"[{_now()}] queue cancellation status unavailable ({type(queue_exc).__name__})",
                          flush=True)
        except Exception as exc:
            traceback.print_exc()
            message = _safe_error(exc)
            _write(path, state="failed", step="échec", error=message, finished_at=_now(), heartbeat=_now())
            if queue:
                try:
                    queue.transition(job_id, queue_token, "failed", error=message, step="échec")
                except Exception as queue_exc:
                    print(f"[{_now()}] queue failure status unavailable ({type(queue_exc).__name__})", flush=True)
            raise
        finally:
            stop.set()
            heartbeat_thread.join()
            if publication_lease is not None:
                try:
                    publication_lease.__exit__(None, None, None)
                except Exception as exc:
                    print(f"[{_now()}] publication authorization lease release failed ({type(exc).__name__})",
                          flush=True)


if __name__ == "__main__":
    run_job(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
