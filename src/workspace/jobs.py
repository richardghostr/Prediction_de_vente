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
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Optional

from src.config import ROOT, load_config

HEARTBEAT_S = 15
STALE_S = 120
_WRITE_LOCK = threading.Lock()


@contextmanager
def _process_lock(path: Path):
    """Exclusive local-filesystem lock, released by the OS on process exit."""
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def jobs_dir(config_path: Path) -> Path:
    cfg = load_config(config_path)
    d = cfg.runs_dir.parent / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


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


def job_status(config_path: Path) -> Optional[Dict[str, Any]]:
    """État de la tâche la plus récente (None si aucune), avec la fin du journal."""
    files = sorted(jobs_dir(config_path).glob("*.json"))
    if not files:
        return None
    st = _read(files[-1])
    if st.get("state") in ("queued", "running"):
        age = (datetime.datetime.now() - datetime.datetime.fromisoformat(st["heartbeat"])).total_seconds()
        # signe de vie absent : interrompue seulement si le processus a disparu
        # (le battement peut manquer sans que l'entraînement soit arrêté)
        if age > STALE_S and not pid_alive(st.get("pid")):
            st["state"] = "stale"
    log = files[-1].with_suffix(".log")
    if log.exists():
        with log.open("rb") as handle:
            handle.seek(max(0, log.stat().st_size - 65536))
            st["log_tail"] = handle.read(65536).decode("utf-8", errors="replace").splitlines()[-15:]
    return st


def start_job(config_path: Path, resume: Optional[str] = None) -> str:
    """Lance l'entraînement complet en arrière-plan ; refuse s'il y en a déjà un en cours.
    `resume` : reprendre un run interrompu après sa validation (voir `run_pipeline`)."""
    config_path = Path(config_path).resolve()
    with _process_lock(jobs_dir(config_path) / '.start.lock'):
        return _start_job_locked(config_path, resume)


def _start_job_locked(config_path: Path, resume: Optional[str]) -> str:
    config_path = Path(config_path).resolve()
    cur = job_status(config_path)
    if cur and cur["state"] in ("queued", "running"):
        raise RuntimeError(f"Un entraînement est déjà en cours ({cur['step']}).")
    job_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f") + "-" + uuid.uuid4().hex
    d = jobs_dir(config_path)
    _write(d / f"{job_id}.json", id=job_id, state="queued", step="démarrage", started_at=_now(),
           heartbeat=_now(), config=str(config_path))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONWARNINGS": "ignore"}
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    try:
        with open(d / f"{job_id}.log", "w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, "-m", "src.workspace.jobs", str(config_path), job_id,
                          *([resume] if resume else [])],
                         cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags,
                         start_new_session=os.name != "nt")
        # Record the PID even while the child is still importing its dependencies.
        _write(d / f"{job_id}.json", pid=process.pid)
        # Reap children without blocking the request thread.
        threading.Thread(target=_watch_worker, args=(process, d / f"{job_id}.json"), daemon=True).start()
    except OSError as exc:
        _write(d / f"{job_id}.json", state="failed", step="échec du démarrage",
               error=str(exc), finished_at=_now(), heartbeat=_now())
        raise RuntimeError("Impossible de lancer l’entraînement.") from exc
    return job_id


def _watch_worker(process, path: Path) -> None:
    """Record unexpected worker exits without overwriting terminal states."""
    code = process.wait()
    with _WRITE_LOCK, _process_lock(path.with_suffix(".state.lock")):
        state = _read(path)
        if state.get("state") in ("queued", "running"):
            _write_locked(path, state="failed", step="processus interrompu",
                          error=f"Worker exited with code {code}",
                          finished_at=_now(), heartbeat=_now())


@contextmanager
def _worker_slot():
    """Limit active workers sharing a local workspace root."""
    from src.workspace.store import workspaces_dir

    limit = int(os.environ.get("HORIZON_MAX_WORKERS", "2"))
    if not 1 <= limit <= 64:
        raise ValueError("HORIZON_MAX_WORKERS must be between 1 and 64")
    root = workspaces_dir().resolve() / ".worker-slots"
    root.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(limit):
            with (root / f"{index}.lock").open("a+b") as handle:
                try:
                    if os.name == "nt":
                        import msvcrt
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    import errno
                    if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        continue
                    raise
                try:
                    yield
                finally:
                    if os.name == "nt":
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
                return
        time.sleep(0.5)


def run_job(config_path: Path, job_id: str, resume: Optional[str] = None) -> None:
    path = jobs_dir(config_path) / f"{job_id}.json"
    stop = threading.Event()

    def beat():
        while not stop.wait(HEARTBEAT_S):
            _write(path, heartbeat=_now())

    def progress(step: str):
        print(f"[{_now()}] {step}", flush=True)
        st = _read(path) or {}
        _write(path, step=step, heartbeat=_now(), steps=[*st.get("steps", []), [_now(), step]])

    _write(path, state="queued", step="attente d’un worker", heartbeat=_now(), pid=os.getpid(), resumed_from=resume)
    heartbeat_thread = threading.Thread(target=beat, daemon=True)
    heartbeat_thread.start()
    try:
        with _worker_slot():
            _write(path, state="running", step="démarrage", heartbeat=_now())
            from src.pipeline import run_pipeline
            run_id = run_pipeline(load_config(config_path), progress=progress, resume=resume)
            _write(path, state="done", step="terminé", run_id=run_id, finished_at=_now(), heartbeat=_now())
    except Exception as e:  # l'erreur est montrée telle quelle à l'utilisateur
        traceback.print_exc()
        _write(path, state="failed", step="échec", error=f"{type(e).__name__}: {e}", finished_at=_now(),
               heartbeat=_now())
        raise
    finally:
        stop.set()
        heartbeat_thread.join()


if __name__ == "__main__":
    run_job(Path(sys.argv[1]), sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
