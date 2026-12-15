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
import json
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
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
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


def _operation_lock_path(config_path: Path) -> Path:
    config_path = Path(config_path).resolve()
    try:
        from src.workspace.store import workspaces_dir
        root = workspaces_dir().resolve()
        if config_path.parent.parent == root:
            return root / ".operation-locks" / f"{config_path.parent.name}.lock"
    except OSError:
        pass
    return jobs_dir(config_path) / ".workspace-operation.lock"


@contextmanager
def workspace_operation_lock(config_path: Path, blocking=True):
    """Serialize training starts, model runs, and workspace mutations on this host."""
    with _process_lock(_operation_lock_path(config_path), blocking=blocking) as acquired:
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
              queue_context: Optional[Dict[str, str]] = None, prepare=None) -> str:
    """Launch a worker; persistent mode requires a queue lease and stable queue ID."""
    return _start_job(config_path, resume, job_id=job_id, queue_context=queue_context,
                      prepare=prepare, include_process=False)


def start_job_with_process(config_path: Path, resume: Optional[str] = None, *, job_id: Optional[str] = None,
                           queue_context: Optional[Dict[str, str]] = None, prepare=None):
    """Launch a worker and return its waitable process handle to the dispatcher."""
    return _start_job(config_path, resume, job_id=job_id, queue_context=queue_context,
                      prepare=prepare, include_process=True)


def _start_job(config_path: Path, resume: Optional[str], *, job_id: Optional[str],
               queue_context: Optional[Dict[str, str]], prepare, include_process: bool):
    config_path = Path(config_path).resolve()
    if os.environ.get("HORIZON_PERSISTENT_QUEUE", "0") == "1" and queue_context is None:
        raise RuntimeError("En mode file persistante, les entraînements doivent passer par la file.")
    try:
        with workspace_operation_lock(config_path, blocking=queue_context is not None):
            return _start_job_locked(config_path, resume, job_id, queue_context, prepare, include_process)
    except WorkspaceOperationBusy as exc:
        raise RuntimeError("Une autre opération utilise déjà cet espace.") from exc


def _start_job_locked(config_path: Path, resume: Optional[str], job_id: Optional[str] = None,
                      queue_context: Optional[Dict[str, str]] = None, prepare=None,
                      include_process: bool = False):

    config_path = Path(config_path).resolve()
    cur = job_status(config_path)
    if cur and cur["state"] in ("queued", "running"):
        raise RuntimeError(f"Un entraînement est déjà en cours ({cur.get('step', 'démarrage')}).")
    if prepare is not None:
        prepare()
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
           "HORIZON_SLOT_PRECLAIMED": "1", "HORIZON_WORKER_SUBPROCESS": "1"}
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
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = None
    try:
        with _worker_slot(blocking=queue_context is not None) as slot:
            _write(status_path, id=job_id, state="queued", step="démarrage", started_at=_now(),
                   heartbeat=_now(), config=_stored_config_ref(config_path))
            options = {
                "cwd": ROOT,
                "stdout": None,
                "stderr": subprocess.STDOUT,
                "env": env,
                "creationflags": flags,
                "start_new_session": os.name != "nt",
            }
            if os.name == "nt":
                os.set_inheritable(slot.fileno(), True)
                options["close_fds"] = False
            else:
                options["pass_fds"] = (slot.fileno(),)
            with open(d / f"{job_id}.log", "ab", buffering=0) as log:
                options["stdout"] = log
                process = subprocess.Popen(
                    [sys.executable, "-m", "src.workspace.jobs", str(config_path), job_id,
                     *([resume] if resume else [])], **options)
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


class _WorkerSlotReservation:
    def __init__(self, handle):
        self.handle = handle
        self.transferred = False

    def fileno(self):
        return self.handle.fileno()

    def handoff(self):
        self.transferred = True


@contextmanager
def _worker_slot(blocking=True):
    """Reserve one shared local worker slot, optionally transferring it to a child."""
    from src.workspace.store import workspaces_dir

    limit = int(os.environ.get("HORIZON_MAX_WORKERS", "2"))
    if not 1 <= limit <= 64:
        raise ValueError("HORIZON_MAX_WORKERS must be between 1 and 64")
    root = workspaces_dir().resolve() / ".worker-slots"
    root.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(limit):
            handle = (root / f"{index}.lock").open("a+b")
            try:
                if os.name == "nt":
                    import msvcrt
                    handle.seek(0, os.SEEK_END)
                    if handle.tell() == 0:
                        handle.write(b"\\0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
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
                if reservation.transferred:
                    # The child inherited this descriptor and keeps the flock until it exits.
                    handle.close()
                else:
                    if os.name == "nt":
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                    handle.close()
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
    if queue_db:
        from src.workspace.queue import PUBLICATION_STEP, TrainingQueue
        queue = TrainingQueue(Path(queue_db))
    elif os.environ.get("HORIZON_PERSISTENT_QUEUE") == "1":
        raise RuntimeError("Persistent queue mode requires a fenced queue lease")
    identity = uuid.uuid4().hex
    worker_lease = queue.worker_lease(job_id) if queue else nullcontext()
    slot_context = nullcontext() if os.environ.get("HORIZON_SLOT_PRECLAIMED") == "1" else _worker_slot(blocking=False)
    stop = threading.Event()
    step = ["démarrage"]
    steps = []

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
        if queue and new_step == PUBLICATION_STEP:
            check_cancellation()
            if not queue.begin_publication(job_id, queue_token):
                raise TrainingCancelled("Annulation demandée avant publication.")
        else:
            check_cancellation()
        timestamp = _now()
        print(f"[{timestamp}] {new_step}", flush=True)
        step[0] = str(new_step)[:300]
        steps.append([timestamp, step[0]])
        _write(path, step=step[0], heartbeat=timestamp, steps=steps[-1000:])
        sync_queue()

    with worker_lease:
        if queue and not queue.worker_started(job_id, queue_token, os.getpid(), identity):
            _write(path, state="interrupted", step="réservation interrompue", finished_at=_now())
            return
        _write(path, state="queued", step="attente d’un worker", heartbeat=_now(), pid=os.getpid(),
               resumed_from=resume)
        heartbeat_thread = threading.Thread(target=beat, daemon=True)
        heartbeat_thread.start()
        try:
            with workspace_operation_lock(config_path, blocking=True):
                with slot_context:
                    step[0] = "démarrage"
                    _write(path, state="running", step=step[0], heartbeat=_now())
                    sync_queue()
                    check_cancellation()
                    expected_fingerprint = os.environ.get("HORIZON_QUEUE_FINGERPRINT")
                    if queue and expected_fingerprint:
                        actual_fingerprint = queue.input_fingerprint(config_path)
                        if actual_fingerprint != expected_fingerprint:
                            raise RuntimeError("La configuration ou les sources ont changé depuis la mise en file.")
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


if __name__ == "__main__":
    run_job(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
