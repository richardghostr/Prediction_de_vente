"""Arrêt propre du worker par fichier de demande (runtime natif Windows)."""
import os
import subprocess
import sys
import time
from pathlib import Path

from src.config import ROOT
from src.workspace.queue import TrainingQueue


def _env(tmp_path: Path, stop_file: Path) -> dict:
    env = dict(os.environ)
    env.update(WORKSPACES_DIR=str(tmp_path / "workspaces"), HORIZON_PERSISTENT_QUEUE="1",
               HORIZON_MAX_WORKERS="1", HORIZON_STOP_FILE=str(stop_file))
    return env


def test_worker_exits_cleanly_when_the_stop_file_appears(tmp_path):
    stop_file = tmp_path / "worker.stop"
    stop_file.write_text("ancienne demande", encoding="utf-8")   # doit être ignorée au démarrage
    (tmp_path / "workspaces").mkdir()
    worker = subprocess.Popen([sys.executable, "-m", "src.workspace.queue_worker"], cwd=str(ROOT),
                              env=_env(tmp_path, stop_file))
    try:
        queue = TrainingQueue(tmp_path / "workspaces" / ".training-queue.sqlite")
        deadline = time.monotonic() + 60
        while not queue.dispatcher_status()["ready"]:
            assert worker.poll() is None, "le worker s'est arrêté à cause d'une ancienne demande"
            assert time.monotonic() < deadline, "le dispatcher n'est jamais devenu prêt"
            time.sleep(0.2)
        stop_file.write_text("stop", encoding="utf-8")
        assert worker.wait(30) == 0
        assert queue.dispatcher_status()["ready"] is False
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait(10)


def test_without_stop_file_variable_nothing_is_watched(monkeypatch):
    import threading

    from src.workspace import queue_worker
    monkeypatch.delenv("HORIZON_STOP_FILE", raising=False)
    before = {t.name for t in threading.enumerate()}
    queue_worker._watch_stop_file(threading.Event())
    assert "horizon-stop-file" not in {t.name for t in threading.enumerate()} - before
