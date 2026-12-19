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


# ------------------------------------------------------------------ renforcements (M03-L08, contrôles finaux)
def test_queue_size_is_bounded_to_protect_api_threads(monkeypatch):
    monkeypatch.setenv("HORIZON_IMPORT_QUEUE_MAX", "25")
    with pytest.raises(RuntimeError):
        iq.Limits.from_env()                                     # au plus 24 attentes synchrones (40 fils)
    monkeypatch.setenv("HORIZON_IMPORT_QUEUE_MAX", "24")
    assert iq.Limits.from_env().queue_max == 24


def test_pending_deposits_count_against_quota_and_host_budget(root):
    queue = iq.ImportQueue(root, _limits(reserved_max=100))
    seen = []

    def quota(pending):                                          # quota d'organisation : 70 octets en attente
        seen.append(pending)
        if pending > 70:
            raise PermissionError("quota")
    a = queue.enqueue("org-a", "ws", "upload", reserved_bytes=40, quota_check=quota)
    with pytest.raises(PermissionError):
        queue.enqueue("org-a", "ws", "upload", reserved_bytes=40, quota_check=quota)   # 40 + 40 > 70
    assert seen == [40, 80]
    b = queue.enqueue("org-b", "ws-b", "upload", reserved_bytes=50)
    with pytest.raises(iq.ImportQueueFull):
        queue.enqueue("org-c", "ws-c", "upload", reserved_bytes=20)     # hôte : 40 + 50 + 20 > 100
    a.abandon("test")
    assert queue.enqueue("org-c", "ws-c", "upload", reserved_bytes=20).id   # réservation libérée
    b.abandon("test")


def test_a_ticket_cannot_be_waited_twice(root):
    queue = iq.ImportQueue(root, _limits())
    ticket = queue.admit("org-a", "ws", "import")
    with pytest.raises(iq.ImportQueueError):
        queue.wait(ticket)                                       # déjà en cours : refus, rien relâché
    assert _state(queue, ticket.id) == "running" and queue._owner_alive(ticket.id)
    ticket.finish("succeeded")


def test_two_api_processes_never_run_two_imports_at_once(root):
    """Deux instances de la file (deux processus API sur le même volume) : chaque ticket s'exécute une fois,
    jamais deux à la fois (réclamation conditionnelle + verrou du système)."""
    queues = [iq.ImportQueue(root, _limits()), iq.ImportQueue(root, _limits())]
    running, peak, done = [0], [0], []
    guard = threading.Lock()

    def work(k):
        queue = queues[k % 2]
        ticket = queue.admit(f"org-{k % 3}", f"ws-{k}", "import")
        with guard:
            running[0] += 1
            peak[0] = max(peak[0], running[0])
        time.sleep(0.03)
        with guard:
            running[0] -= 1
            done.append(ticket.id)
        ticket.finish("succeeded")
    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert peak[0] == 1 and len(done) == len(set(done)) == 8
    states = {t["state"] for t in queues[0].snapshot([f"org-{i}" for i in range(3)])["tickets"]}
    assert states == {"succeeded"}


def test_async_wait_does_not_hold_api_threads(root, monkeypatch):
    import anyio
    monkeypatch.setattr(iq, "POLL_SECONDS", 0.2)                   # intervalle de production
    queue = iq.ImportQueue(root, _limits())
    holder = queue.admit("org-x", "ws", "import")
    borrowed = []

    async def main():
        limiter = anyio.to_thread.current_default_thread_limiter()
        tickets = [queue.enqueue(f"org-{i}", f"ws-{i}", "upload") for i in range(8)]

        async def waiter(t):
            with pytest.raises(iq.ImportCancelled):
                await queue.wait_async(t)
        async with anyio.create_task_group() as tg:
            for t in tickets:
                tg.start_soon(waiter, t)
            for _ in range(40):
                await anyio.sleep(0.025)
                borrowed.append(limiter.borrowed_tokens)
            for t in tickets:
                queue.cancel(t.id, t.organization_id)
    anyio.run(main)
    holder.finish("succeeded")
    # Les 8 attentes démarrent ensemble : leurs tours (transactions courtes) peuvent coïncider à un instant
    # donné, surtout sur un exécuteur lent (CI Linux du 18/12 : un échantillon à 8). La propriété vérifiée
    # est l'occupation dans la durée : une attente qui garderait son fil pendant la pause emprunterait
    # 8 jetons sur presque tous les échantillons, ce que ces deux assertions refusent.
    assert sum(b >= 8 for b in borrowed) <= len(borrowed) // 4   # 8 attentes, pas 8 fils occupés en continu
    assert sorted(borrowed)[len(borrowed) // 2] <= 2


def test_schema_1_database_is_upgraded_in_place(root):
    import sqlite3
    db = sqlite3.connect(root / ".horizon-import-queue.sqlite")
    db.execute("""CREATE TABLE import_tickets (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL UNIQUE,
                  organization_id TEXT NOT NULL, workspace TEXT NOT NULL, user_id TEXT, operation TEXT NOT NULL,
                  state TEXT NOT NULL, created REAL NOT NULL, started REAL, finished REAL, heartbeat REAL,
                  slot INTEGER, wait_seconds REAL, run_seconds REAL, error TEXT, ready INTEGER NOT NULL DEFAULT 0)""")
    db.execute("PRAGMA user_version=1")
    db.commit()
    db.close()
    queue = iq.ImportQueue(root, _limits())
    ticket = queue.enqueue("org-a", "ws", "upload", reserved_bytes=10)
    assert queue.get(ticket.id)["reserved_bytes"] == 10
    ticket.abandon("test")


def test_concurrent_orphan_cleanup_never_removes_a_live_ticket_lock(root):
    queue = iq.ImportQueue(root, _limits())
    live = queue.admit("org-a", "ws", "import")
    waiting = queue.enqueue("org-b", "ws-b", "import")
    stale = root / ".horizon-import-tickets" / ("f" * 32 + ".lock")
    stale.write_bytes(b"\0")
    results = []
    threads = [threading.Thread(target=lambda: results.append(queue.cleanup_orphan_locks())) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    queue.cleanup_orphan_locks()          # sous Windows, un fichier ouvert par un autre fil ne s'efface pas
    assert sum(results) <= 1 and not stale.exists()
    assert queue._owner_alive(live.id) and queue._owner_alive(waiting.id)
    waiting.abandon("test")
    live.finish("succeeded")


def test_checks_and_cleanup_never_recreate_a_missing_ticket_lock(root):
    """Constat CI Linux (L08) : une vérification ou un nettoyage qui recrée un verrou effacé par un autre fil
    compte deux suppressions et peut laisser un verrou fantôme. Ils ouvrent désormais sans création."""
    queue = iq.ImportQueue(root, _limits())
    missing = "e" * 32
    assert not queue._owner_alive(missing)
    assert not queue._lock_path(missing).exists()
    queue.lock_dir.mkdir(parents=True, exist_ok=True)
    assert queue.cleanup_orphan_locks() == 0
    assert not queue._lock_path(missing).exists()


def test_holder_retries_when_its_lock_file_was_unlinked_before_locking(root, monkeypatch):
    """POSIX : un nettoyage peut effacer le fichier entre son ouverture et son verrouillage par un nouveau ticket ;
    le détenteur le constate (fichier plus lié à son nom) et reprend un nouveau fichier, sans perdre le ticket."""
    calls = []
    real = iq._still_linked

    def first_unlinked(handle, path):
        calls.append(path)
        return False if len(calls) == 1 else real(handle, path)
    monkeypatch.setattr(iq, "_still_linked", first_unlinked)
    queue = iq.ImportQueue(root, _limits())
    ticket = queue.enqueue("org-a", "ws", "import")
    assert len(calls) == 2 and queue._owner_alive(ticket.id)
    ticket.abandon("test")
