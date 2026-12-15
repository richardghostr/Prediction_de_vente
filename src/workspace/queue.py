"""Persistent local queue primitives; dispatcher integration is separate."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3
import time
import uuid


class TrainingQueue:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS training_queue (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    workspace TEXT NOT NULL,
                    config TEXT NOT NULL,
                    resume TEXT,
                    state TEXT NOT NULL CHECK(state IN
                        ('queued','claimed','running','done','failed','cancelled')),
                    created REAL NOT NULL,
                    token TEXT
                )
            """)
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_workspace
                ON training_queue(workspace)
                WHERE state IN ('queued','claimed','running')
            """)

    @contextmanager
    def _transaction(self):
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def enqueue(self, workspace: Path, config: Path, resume=None):
        job_id = uuid.uuid4().hex
        with self._transaction() as db:
            db.execute("""
                INSERT INTO training_queue(id, workspace, config, resume, state, created)
                VALUES (?, ?, ?, ?, 'queued', ?)
            """, (job_id, str(Path(workspace).resolve()),
                  str(Path(config).resolve()), resume, time.time()))
        return job_id

    def claim(self, limit: int):
        if not 1 <= limit <= 64:
            raise ValueError("Worker limit must be between 1 and 64")
        with self._transaction() as db:
            active = db.execute("""
                SELECT COUNT(*) FROM training_queue
                WHERE state IN ('claimed','running')
            """).fetchone()[0]
            if active >= limit:
                return None
            row = db.execute("""
                SELECT * FROM training_queue WHERE state='queued' ORDER BY seq LIMIT 1
            """).fetchone()
            if row is None:
                return None
            token = uuid.uuid4().hex
            db.execute("UPDATE training_queue SET state='claimed', token=? WHERE id=?",
                       (token, row["id"]))
            return {**dict(row), "state": "claimed", "token": token}

    def transition(self, job_id: str, token: str, state: str):
        allowed = {"running": ("claimed",), "done": ("running",),
                   "failed": ("claimed", "running")}
        if state not in allowed:
            raise ValueError("Invalid worker transition")
        with self._transaction() as db:
            row = db.execute("SELECT state, token FROM training_queue WHERE id=?",
                             (job_id,)).fetchone()
            if row is None or row["token"] != token or row["state"] not in allowed[state]:
                return False
            db.execute("UPDATE training_queue SET state=? WHERE id=?", (state, job_id))
            return True

    def cancel(self, job_id: str):
        with self._transaction() as db:
            return db.execute("""
                UPDATE training_queue SET state='cancelled' WHERE id=? AND state='queued'
            """, (job_id,)).rowcount == 1


    def latest(self, workspace: Path):
        """Return the latest request for a workspace, excluding worker credentials."""
        with self._transaction() as db:
            row = db.execute("""
                SELECT id, workspace, config, resume, state, created
                FROM training_queue WHERE workspace=? ORDER BY seq DESC LIMIT 1
            """, (str(Path(workspace).resolve()),)).fetchone()
            return dict(row) if row is not None else None

    def counts(self):
        """Return queue depth and active reservation counts."""
        with self._transaction() as db:
            rows = db.execute("""
                SELECT state, COUNT(*) AS count FROM training_queue GROUP BY state
            """).fetchall()
            return {row["state"]: row["count"] for row in rows}
