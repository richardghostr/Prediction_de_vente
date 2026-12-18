"""M03-L08-F — file d'imports bornée et équitable (ING-17).

Données et organisations synthétiques ; racine d'espaces temporaire par test. Les attentes sont écrites ici,
indépendamment du code : ordre de service, états finaux, refus, aucune exécution simultanée.
"""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from src.workspace import import_queue as iq

ROOT = Path(__file__).resolve().parents[2]


def _limits(**kw) -> iq.Limits:
    base = dict(concurrency=1, queue_max=20, per_org=5, running_per_org=1, wait_seconds=30.0)
    base.update(kw)
    return iq.Limits(**base)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "ws"))
    monkeypatch.setattr(iq, "POLL_SECONDS", 0.02)
    monkeypatch.setattr(iq, "HEARTBEAT_SECONDS", 0.2)
    (tmp_path / "ws").mkdir()
    return tmp_path / "ws"


def _state(queue: iq.ImportQueue, ticket_id: str) -> str:
    return queue.get(ticket_id)["state"]


def test_two_organizations_are_served_alternately_never_concurrently(root):
    queue = iq.ImportQueue(root, _limits())
    blocker = queue.admit("org-x", "ws-x", "import")             # occupe l'unique créneau
    order, running, peak = [], [0], [0]
    lock = threading.Lock()
    tickets = [("org-a", "a1"), ("org-a", "a2"), ("org-a", "a3"), ("org-b", "b1")]
    queued = [(label, queue.enqueue(org, f"ws-{org}", "import")) for org, label in tickets]

    def run(label, ticket):
        queue.wait(ticket)
        with lock:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
            order.append(label)
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        ticket.finish("succeeded")
    threads = [threading.Thread(target=run, args=item) for item in queued]
    for t in threads:
        t.start()
    time.sleep(0.3)                                              # tous prêts et en attente
    blocker.finish("succeeded")
    for t in threads:
        t.join(timeout=20)
    # a1 arrive en premier ; ensuite B, jamais servie, passe avant a2 et a3 (aucune famine)
    assert order == ["a1", "b1", "a2", "a3"]
    assert peak[0] == 1                                          # un seul traitement lourd à la fois
    assert all(_state(queue, t.id) == "succeeded" for _, t in queued)


def test_global_and_per_organization_limits_refuse_cleanly(root):
    queue = iq.ImportQueue(root, _limits(queue_max=3, per_org=2))
    a1, a2 = queue.enqueue("org-a", "ws", "upload"), queue.enqueue("org-a", "ws", "upload")
    with pytest.raises(iq.ImportQueueFull):
        queue.enqueue("org-a", "ws", "upload")                   # limite de l'organisation
    b1 = queue.enqueue("org-b", "ws-b", "upload")
    with pytest.raises(iq.ImportQueueFull):
        queue.enqueue("org-c", "ws-c", "upload")                 # limite de l'hôte
    for t in (a1, a2, b1):
        t.abandon("test")
    assert queue.enqueue("org-c", "ws-c", "upload").id           # places libérées


def test_expired_wait_processes_nothing_and_frees_its_place(root):
    queue = iq.ImportQueue(root, _limits(wait_seconds=0.5))
    holder = queue.admit("org-a", "ws", "import")
    late = queue.enqueue("org-b", "ws-b", "import")
    t0 = time.monotonic()
    with pytest.raises(iq.ImportQueueExpired):
        queue.wait(late)
    assert time.monotonic() - t0 < 5
    row = queue.get(late.id)
    assert row["state"] == "expired" and row["started"] is None and row["wait_seconds"] >= 0.5
    holder.finish("succeeded")


def test_cancel_only_affects_waiting_tickets(root):
    queue = iq.ImportQueue(root, _limits())
    running = queue.admit("org-a", "ws", "import")
    waiting = queue.enqueue("org-a", "ws", "import")
    errors = []

    def wait():
        try:
            queue.wait(waiting)
        except iq.ImportCancelled as exc:
            errors.append(exc)
    t = threading.Thread(target=wait)
    t.start()
    time.sleep(0.2)
    assert queue.cancel(waiting.id, "org-a") == "cancelled"
    t.join(timeout=10)
    assert errors and _state(queue, waiting.id) == "cancelled"
    assert queue.cancel(running.id, "org-a") == "running"        # un traitement en cours n'est pas interrompu
    with pytest.raises(KeyError):
        queue.cancel(running.id, "org-other")                    # autre organisation : introuvable
    running.finish("succeeded")
    assert _state(queue, running.id) == "succeeded"


def test_rights_rechecked_at_start_refuse_and_release_the_slot(root):
    queue = iq.ImportQueue(root, _limits())

    def revoked():
        raise PermissionError("droits retirés pendant l'attente")
    with pytest.raises(PermissionError):
        queue.admit("org-a", "ws", "import", recheck=revoked)
    rows = queue.snapshot(["org-a"])["tickets"]
    assert rows[0]["state"] == "failed" and "droits" in rows[0]["error"]
    nxt = queue.admit("org-a", "ws", "import")                   # créneau libéré
    nxt.finish("succeeded")


def test_per_organization_running_limit_with_two_host_slots(root):
    queue = iq.ImportQueue(root, _limits(concurrency=2, running_per_org=1, wait_seconds=1.0))
    first = queue.admit("org-a", "ws", "import")
    with pytest.raises(iq.ImportQueueExpired):
        queue.admit("org-a", "ws2", "import")                    # 2e créneau libre, mais pas pour org-a
    other = queue.admit("org-b", "ws-b", "import")               # l'autre organisation l'obtient
    assert queue.snapshot(["org-a", "org-b"])["host"]["running"] == 2
    first.finish("succeeded")
    other.finish("succeeded")


_DEAD_OWNER = r"""
import os, sys
sys.path.insert(0, sys.argv[1])
os.environ["WORKSPACES_DIR"] = sys.argv[2]
from src.workspace import import_queue as iq
q = iq.ImportQueue(None, iq.Limits(1, 20, 5, 1, 30.0))
t = q.admit("org-dead", "ws", "import")
w = q.enqueue("org-dead", "ws", "import")
print(t.id, w.id, flush=True)
os._exit(9)          # arrêt brutal : ni fin de ticket, ni libération explicite
"""


def test_tickets_of_a_dead_process_are_closed_never_rerun(root):
    proc = subprocess.run([sys.executable, "-c", _DEAD_OWNER, str(ROOT), str(root)], capture_output=True,
                          text=True, timeout=60)
    running_id, waiting_id = proc.stdout.split()
    queue = iq.ImportQueue(root, _limits())
    snap = queue.snapshot(["org-dead"])
    states = {t["id"]: t["state"] for t in snap["tickets"]}
    assert states == {running_id: "failed", waiting_id: "expired"}       # clos, jamais relancés
    assert "interrompu" in queue.get(running_id)["error"]
    ticket = queue.admit("org-alive", "ws", "import")                    # créneau du système libre
    ticket.finish("succeeded")
    assert queue.cleanup_orphan_locks() >= 0
    assert not list((root / ".horizon-import-tickets").glob(f"{running_id}.lock"))


def test_snapshot_shows_only_visible_tickets_and_separates_wait_and_run(root):
    queue = iq.ImportQueue(root, _limits())
    mine = queue.admit("org-a", "ws-a", "import")
    time.sleep(0.05)
    mine.finish("succeeded")
    other = queue.admit("org-b", "ws-b", "import")
    snap = queue.snapshot(["org-a"], ["ws-a"])
    assert [t["id"] for t in snap["tickets"]] == [mine.id]
    row = snap["tickets"][0]
    assert row["wait_seconds"] is not None and row["run_seconds"] >= 0.05
    assert snap["host"] == {"queued": 0, "running": 1}                   # compteurs anonymes seulement
    other.finish("succeeded")


def test_limits_are_bounded(monkeypatch):
    monkeypatch.setenv("HORIZON_IMPORT_CONCURRENCY", "9")
    with pytest.raises(RuntimeError):
        iq.Limits.from_env()
    monkeypatch.setenv("HORIZON_IMPORT_CONCURRENCY", "1")
    monkeypatch.setenv("HORIZON_IMPORT_RUNNING_PER_ORG", "2")
    with pytest.raises(RuntimeError):
        iq.Limits.from_env()                                     # jamais plus que la capacité globale
    monkeypatch.delenv("HORIZON_IMPORT_RUNNING_PER_ORG")
    assert iq.Limits.from_env().concurrency == 1                 # défaut : un traitement lourd à la fois
