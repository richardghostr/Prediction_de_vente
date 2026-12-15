import subprocess
import sys
import threading
import time

from src.workspace.dispatcher import Dispatcher
from src.workspace.queue import TrainingQueue


def test_dispatcher_drains_jobs(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    first = queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    second = queue.enqueue(tmp_path / "b", tmp_path / "b/config.yaml")
    stop = threading.Event()
    seen = []

    def execute(job):
        seen.append(job["id"])
        if job["id"] == first:
            raise RuntimeError("training failure")
        stop.set()

    dispatcher = Dispatcher(queue, execute, limit=1)
    timer = threading.Timer(5, stop.set)
    timer.start()
    try:
        dispatcher.serve(stop, poll_seconds=0.01)
    finally:
        timer.cancel()
    assert seen == [first, second]
    # Both workspaces can submit again after terminal transitions.
    queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    queue.enqueue(tmp_path / "b", tmp_path / "b/config.yaml")


def test_stopped_dispatcher_does_not_claim(tmp_path):
    queue = TrainingQueue(tmp_path / "queue.sqlite")
    job_id = queue.enqueue(tmp_path / "a", tmp_path / "a/config.yaml")
    stop = threading.Event()
    stop.set()
    Dispatcher(queue, lambda job: None).serve(stop)
    assert queue.claim(1)["id"] == job_id


def test_cancelled_child_keeps_capacity_until_process_exit(tmp_path, monkeypatch, fresh_env):
    from src.workspace import jobs, queue_worker

    queue = TrainingQueue(tmp_path / "queue.sqlite")
    workspaces = [tmp_path / name for name in ("first", "second", "third")]
    job_ids = [queue.enqueue(workspace, fresh_env.source_file) for workspace in workspaces]
    workspace_by_job = dict(zip(job_ids, workspaces))
    release_paths = {job_id: tmp_path / f"release-{index}" for index, job_id in enumerate(job_ids)}
    started = {job_id: threading.Event() for job_id in job_ids}
    processes = {}

    def start_job_with_process(_config, resume=None, *, job_id, queue_context):
        release = release_paths[job_id]
        if job_id == job_ids[2]:
            release.touch()
        script = (
            "import pathlib,sys,time\n"
            "print('ready', flush=True)\n"
            "gate=pathlib.Path(sys.argv[1])\n"
            "while not gate.exists():\n"
            "    time.sleep(0.01)\n"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script, str(release)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout.readline().strip() == "ready"
        process.stdout.close()
        processes[job_id] = process
        if job_id == job_ids[0]:
            assert queue.cancel(job_id, workspace=workspace_by_job[job_id])
            assert queue.transition(job_id, queue_context["token"], "cancelled")
        started[job_id].set()
        return job_id, process

    def job_status_by_id(_config, job_id):
        if job_id == job_ids[0]:
            return {"state": "cancelled"}
        process = processes[job_id]
        return {"state": "done" if process.poll() is not None else "running", "run_id": job_id}

    monkeypatch.setattr(jobs, "start_job_with_process", start_job_with_process)
    monkeypatch.setattr(jobs, "job_status_by_id", job_status_by_id)

    stop = threading.Event()
    dispatcher = Dispatcher(
        queue,
        lambda job: queue_worker.execute_training(job, queue.path),
        limit=2,
    )
    dispatcher_thread = threading.Thread(target=dispatcher.serve, args=(stop,), daemon=True)
    dispatcher_thread.start()

    try:
        assert started[job_ids[0]].wait(10)
        assert started[job_ids[1]].wait(10)
        assert queue.get(job_ids[0])["state"] == "cancelled"
        assert not started[job_ids[2]].is_set()
        assert processes[job_ids[0]].poll() is None
        assert processes[job_ids[1]].poll() is None

        release_paths[job_ids[0]].touch()
        assert started[job_ids[2]].wait(10)
        assert processes[job_ids[0]].poll() == 0
        assert processes[job_ids[1]].poll() is None
        assert queue.get(job_ids[2])["state"] in ("claimed", "running")

        release_paths[job_ids[1]].touch()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            states = [queue.get(job_id)["state"] for job_id in job_ids]
            if states == ["cancelled", "done", "done"]:
                break
            time.sleep(0.02)
        assert states == ["cancelled", "done", "done"]
    finally:
        for path in release_paths.values():
            path.touch(exist_ok=True)
        stop.set()
        dispatcher_thread.join(timeout=10)
        for process in processes.values():
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)

    assert not dispatcher_thread.is_alive()
