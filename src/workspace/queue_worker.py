"""Opt-in process adapter for the persistent, single-host dispatcher."""
import os
import signal
import threading
import time
from pathlib import Path

from src.workspace import jobs
from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import TrainingQueue
from src.workspace.store import workspaces_dir


def execute_training(job, queue_path: Path):
    """Revalidate the requester before a worker slot or child process is consumed."""
    from src.security.auth import assert_training_authorized

    config = Path(job["config"])
    if not config.is_file():
        raise FileNotFoundError("Training configuration is unavailable")
    assert_training_authorized(job["id"], config)
    _assert_training_consent(job, config)
    queue_context = {"database": str(queue_path), "token": job["token"],
                     "input_fingerprint": job.get("input_fingerprint"),
                     "dataset_version_id": job.get("dataset_version_id") or "",
                     "security_context_id": job["id"]}
    job_id, process = jobs.start_job_with_process(
        config, resume=job["resume"], job_id=job["id"], queue_context=queue_context
    )

    while process.poll() is None:
        time.sleep(0.1)
    process.wait()

    state = jobs.job_status_by_id(config, job_id)
    if state is None:
        raise RuntimeError("Training worker status is unavailable")
    if state["state"] in ("done", "cancelled"):
        return
    if state["state"] in ("failed", "stale", "interrupted"):
        raise RuntimeError(state.get("error") or "Training worker stopped before completion")
    raise RuntimeError(
        f"Training worker exited with code {process.returncode} before recording a terminal state"
    )


def _assert_training_consent(job, config: Path) -> None:
    """M03-L10 : l'autorisation d'entraînement est revérifiée au démarrage effectif, pour la version épinglée à
    la demande. Registre supprimé, corrompu ou autorisation absente depuis la mise en file : refus, aucun
    processus d'entraînement n'est lancé."""
    from src.security.auth import training_context_organization, training_context_required
    from src.workspace import training_consent
    from src.workspace.paths import workspace_root_for_config
    root = workspace_root_for_config(config)
    if root is None:
        return                                   # configuration hors espace (démonstration) : pas de données client
    organization_id = training_context_organization(job["id"])
    if organization_id is None and training_context_required():
        raise RuntimeError("Training authorization context is unavailable")
    try:
        training_consent.check(root, dataset_version_id=job.get("dataset_version_id") or None,
                               organization_id=organization_id, workspace=root.name)
    except training_consent.ConsentError as exc:
        raise RuntimeError(str(exc)) from exc


def _queue(settings):
    return TrainingQueue(workspaces_dir() / ".training-queue.sqlite",
                         max_pending=settings.max_queue_length,
                         history_limit=settings.queue_history_limit)


def _watch_stop_file(stop: threading.Event, poll_seconds: float = 1.0) -> None:
    """Arrêt propre demandé par fichier (``HORIZON_STOP_FILE``), pour Windows.

    Sous Windows, un autre processus ne peut pas envoyer SIGINT ou SIGTERM de façon fiable à un worker
    lancé en arrière-plan. Le script d'arrêt crée donc ce fichier. Le worker cesse alors de réclamer des
    tâches, termine celles qu'il a acceptées (même sémantique qu'un SIGTERM), puis sort. Sans la variable,
    rien ne change.
    """
    path = os.environ.get("HORIZON_STOP_FILE")
    if not path:
        return
    stop_file = Path(path)
    stop_file.unlink(missing_ok=True)           # une demande ancienne ne doit pas arrêter un nouveau worker

    def watch():
        while not stop.wait(poll_seconds):
            if stop_file.exists():
                stop.set()
                return
    threading.Thread(target=watch, name="horizon-stop-file", daemon=True).start()


def main():
    from src.workspace.resources import training_settings

    settings = training_settings()
    if not settings.persistent_queue:
        raise RuntimeError("training-worker requires HORIZON_PERSISTENT_QUEUE=1")
    queue = _queue(settings)
    if os.environ.get("HORIZON_WORKER_HEALTHCHECK") == "1":
        return 0 if queue.dispatcher_status()["ready"] else 1

    stop = threading.Event()

    def shutdown(*_args):
        stop.set()
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    _watch_stop_file(stop)
    Dispatcher(queue, lambda job: execute_training(job, queue.path), limit=settings.max_workers).serve(stop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
