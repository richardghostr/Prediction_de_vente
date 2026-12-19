"""Durable, single-host training queue with fenced worker ownership."""
from contextlib import contextmanager
import errno
import hashlib
import os
from pathlib import Path
import re
import sqlite3
import time
import uuid

from src.workspace.paths import (
    PathResolutionError,
    decode_config_ref,
    decode_workspace_ref,
    encode_config_ref,
    encode_workspace_ref,
    workspace_ref_key,
)
from src.workspace.runtime import runtime_build_id


SCHEMA_VERSION = 6
WORKER_PROTOCOL_VERSION = 3
FENCED_WORKER_PROTOCOLS = (2, WORKER_PROTOCOL_VERSION)
ACTIVE_STATES = ("queued", "claimed", "running", "cancelling")
TERMINAL_STATES = ("done", "failed", "cancelled", "interrupted")
PUBLICATION_STEP = "modèle de production (publication)"


def _public_error(value):
    message = str(value).replace("\r", " ").replace("\n", " ")
    message = re.sub(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/=-]+", "Bearer [REDACTED]", message)
    message = re.sub(r"(?i)(password|passwd|secret|token|api[_-]?key|authorization)\s*[:=]\s*[^\s,;]+",
                     r"\1=[REDACTED]", message)
    return re.sub(r"(?<![A-Za-z0-9])(?:[A-Za-z]:\\|/(?!/))[^\s\"'<>;,]+", "[path]", message)[:4000]


class QueueConflict(RuntimeError):
    """A workspace already has a queued or running training job."""


class QueueFull(RuntimeError):
    """The configured global queue limit has been reached."""


@contextmanager
def _file_lock(path: Path, blocking: bool):
    """An OS-released lock used to fence dispatchers and individual workers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            mode = msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK
            try:
                msvcrt.locking(handle.fileno(), mode, 1)
            except OSError as exc:
                if blocking or exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                yield False
                return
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


def _active_version(config_path: Path):
    """(version active, octets de settings.yaml) si l'espace est versionné ; None sinon ou si illisible."""
    from src.workspace import versions
    from src.workspace.paths import workspace_root_for_config
    root = workspace_root_for_config(Path(config_path))
    if root is None:
        return None
    try:
        current = versions.read_current(root)
    except versions.VersionError:
        return ("corrupted", b"")
    if current is None:
        return None
    settings = root / "settings.yaml"
    return current["dataset_version_id"], (settings.read_bytes() if settings.is_file() else b"")


class TrainingQueue:
    def __init__(self, path: Path, max_pending: int = 100, history_limit: int = 5000):
        if not 1 <= max_pending <= 10000:
            raise ValueError("Queue limit must be between 1 and 10000")
        if not 100 <= history_limit <= 100000:
            raise ValueError("Queue history limit must be between 100 and 100000")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_pending = max_pending
        self.history_limit = history_limit
        self._initialize()

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @staticmethod
    def _create_table(db):
        db.execute("""
            CREATE TABLE training_queue (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                id TEXT NOT NULL UNIQUE,
                workspace TEXT NOT NULL,
                config TEXT NOT NULL,
                resume TEXT,
                state TEXT NOT NULL CHECK(state IN
                    ('queued','claimed','running','cancelling','done','failed','cancelled','interrupted')),
                created REAL NOT NULL,
                token TEXT,
                protocol INTEGER NOT NULL DEFAULT 2,
                owner_id TEXT,
                claimed_at REAL,
                started_at REAL,
                heartbeat REAL,
                finished_at REAL,
                worker_pid INTEGER,
                worker_identity TEXT,
                step TEXT,
                steps TEXT NOT NULL DEFAULT '[]',
                run_id TEXT,
                error TEXT,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                publication_started INTEGER NOT NULL DEFAULT 0,
                input_fingerprint TEXT,
                dataset_version_id TEXT
            )
        """)

    def _initialize(self):
        with self._reader() as probe:
            version = probe.execute("PRAGMA user_version").fetchone()[0]
            queue_exists = probe.execute("""
                SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_queue'
            """).fetchone() is not None
            dispatcher_exists = probe.execute("""
                SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_dispatchers'
            """).fetchone() is not None
            dispatcher_columns = ({row["name"] for row in probe.execute(
                "PRAGMA table_info(training_dispatchers)"
            )} if dispatcher_exists else set())
        if version > SCHEMA_VERSION:
            raise RuntimeError("Training queue database schema is newer than this application")
        required_dispatcher_columns = {"protocol", "build_id", "persistent_mode"}
        if (version == SCHEMA_VERSION and queue_exists and dispatcher_exists
                and required_dispatcher_columns.issubset(dispatcher_columns)):
            return

        db = self._connect()
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN EXCLUSIVE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            exists = db.execute("""
                SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_queue'
            """).fetchone() is not None
            if version < 2:
                old_rows = []
                if exists:
                    db.execute("DROP INDEX IF EXISTS one_active_workspace")
                    old_rows = [dict(row) for row in db.execute("SELECT * FROM training_queue")]
                    db.execute("DROP TABLE training_queue")
                self._create_table(db)
                for row in old_rows:
                    old_state = row.get("state", "failed")
                    if old_state not in ("queued", "claimed", "running", "done", "failed", "cancelled"):
                        old_state = "interrupted"
                    db.execute("""
                        INSERT INTO training_queue
                        (seq,id,workspace,config,resume,state,created,token,protocol,step)
                        VALUES (?,?,?,?,?,?,?,?,1,?)
                    """, (row.get("seq"), row["id"], row["workspace"], row["config"],
                          row.get("resume"), old_state, row.get("created", time.time()),
                          row.get("token"), "Ancienne tâche — état conservé"))
                db.execute("PRAGMA user_version=2")
            elif not exists:
                self._create_table(db)
            if version < 3:
                columns = {row["name"] for row in db.execute("PRAGMA table_info(training_queue)")}
                if "publication_started" not in columns:
                    db.execute("ALTER TABLE training_queue ADD COLUMN publication_started INTEGER NOT NULL DEFAULT 0")
                if "input_fingerprint" not in columns:
                    db.execute("ALTER TABLE training_queue ADD COLUMN input_fingerprint TEXT")
                db.execute("""
                    UPDATE training_queue SET publication_started=1
                    WHERE state IN ('running','cancelling') AND step=?
                """, (PUBLICATION_STEP,))
                db.execute("PRAGMA user_version=3")
            if version < 4:
                db.execute("PRAGMA user_version=4")
            db.execute("""
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_workspace
                ON training_queue(workspace)
                WHERE state IN ('queued','claimed','running','cancelling')
            """)
            db.execute("""
                CREATE INDEX IF NOT EXISTS training_queue_fifo
                ON training_queue(state,seq)
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS training_dispatchers (
                    owner_id TEXT PRIMARY KEY,
                    pid INTEGER NOT NULL,
                    heartbeat REAL NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('running','stopped')),
                    protocol INTEGER,
                    build_id TEXT,
                    persistent_mode INTEGER
                )
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(training_dispatchers)")}
            for name, declaration in (
                ("protocol", "INTEGER"),
                ("build_id", "TEXT"),
                ("persistent_mode", "INTEGER"),
            ):
                if name not in columns:
                    db.execute(f"ALTER TABLE training_dispatchers ADD COLUMN {name} {declaration}")
            # M03-L06 : version de données épinglée à la soumission (NULL = tâche antérieure ou espace non
            # versionné ; jamais remplie a posteriori).
            columns = {row["name"] for row in db.execute("PRAGMA table_info(training_queue)")}
            if "dataset_version_id" not in columns:
                db.execute("ALTER TABLE training_queue ADD COLUMN dataset_version_id TEXT")
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @contextmanager
    def _transaction(self):
        db = self._connect()
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @contextmanager
    def _reader(self):
        db = self._connect()
        try:
            yield db
        finally:
            db.close()

    @property
    def dispatcher_lock_path(self):
        return self.path.with_suffix(self.path.suffix + ".dispatcher.lock")

    def worker_lock_path(self, job_id: str) -> Path:
        return self.path.parent / ".training-worker-locks" / f"{job_id}.lock"

    def dispatcher_lease(self):
        return _file_lock(self.dispatcher_lock_path, blocking=False)

    def worker_lease(self, job_id: str):
        return _file_lock(self.worker_lock_path(job_id), blocking=True)

    @staticmethod
    def input_fingerprint(config_path: Path, *, legacy: bool = False):
        """Fingerprint the queued config and the manifest that identifies its source data.

        M03-L06 (v2) : pour un espace versionné, l'empreinte couvre aussi la version de données active et
        les réglages de l'utilisateur (settings.yaml). `legacy=True` recalcule l'empreinte v1, seule
        connue des tâches soumises avant L06."""
        config_path = Path(config_path)
        if not config_path.is_file():
            return None
        from src.config import load_config

        cfg = load_config(config_path)
        manifest = cfg.data.sources_dir / "checksums.json"
        if not manifest.is_file():
            return None
        version = None if legacy else _active_version(config_path)
        digest = hashlib.sha256()
        digest.update(b"training-input-v2\\0config\\0" if version else b"training-input-v1\\0config\\0")
        digest.update(config_path.read_bytes())
        digest.update(b"\\0checksums\\0")
        digest.update(manifest.read_bytes())
        if version:
            vid, settings = version
            digest.update(b"\\0dataset\\0" + vid.encode("ascii"))
            digest.update(b"\\0settings\\0" + settings)
        return digest.hexdigest()

    @classmethod
    def fingerprint_matches(cls, config_path: Path, expected: str | None) -> bool:
        """Empreinte actuelle (v2) ou, pour une tâche soumise avant L06, empreinte v1 inchangée."""
        if not expected:
            return False
        return expected in (cls.input_fingerprint(config_path), cls.input_fingerprint(config_path, legacy=True))

    def enqueue(self, workspace: Path, config: Path, resume=None, dataset_version_id=None):
        job_id = uuid.uuid4().hex
        workspace_path = Path(workspace).resolve()
        config_path = Path(config).resolve()
        workspace_ref = encode_workspace_ref(workspace_path, self.path.parent)
        config_ref = encode_config_ref(config_path, self.path.parent)
        workspace_key = workspace_ref_key(workspace_ref, self.path.parent)
        input_fingerprint = self.input_fingerprint(config_path)
        if dataset_version_id is None:
            active = _active_version(config_path)
            dataset_version_id = active[0] if active else None
        try:
            with self._transaction() as db:
                active_rows = db.execute("""
                    SELECT workspace FROM training_queue
                    WHERE state IN ('queued','claimed','running','cancelling')
                """).fetchall()
                if any(workspace_ref_key(row["workspace"], self.path.parent) == workspace_key
                       for row in active_rows):
                    raise QueueConflict("Un entraînement est déjà en attente ou en cours pour cet espace.")
                if len(active_rows) >= self.max_pending:
                    raise QueueFull("La file d'entraînement est pleine. Réessayez plus tard.")
                db.execute("""
                    INSERT INTO training_queue
                    (id,workspace,config,resume,state,created,step,input_fingerprint,dataset_version_id)
                    VALUES (?,?,?,?,'queued',?,'file d’attente',?,?)
                """, (job_id, workspace_ref, config_ref, resume, time.time(), input_fingerprint,
                      dataset_version_id))
                self._prune(db)
        except sqlite3.IntegrityError as exc:
            raise QueueConflict("Un entraînement est déjà en attente ou en cours pour cet espace.") from exc
        return job_id

    def _prune(self, db):
        db.execute("""
            DELETE FROM training_queue
            WHERE state IN ('done','failed','cancelled','interrupted')
              AND seq NOT IN (
                SELECT seq FROM training_queue
                WHERE state IN ('done','failed','cancelled','interrupted')
                ORDER BY seq DESC LIMIT ?
              )
        """, (self.history_limit,))

    def claim(self, limit: int, owner_id: str | None = None):
        if not 1 <= limit <= 64:
            raise ValueError("Worker limit must be between 1 and 64")
        owner_id = owner_id or f"legacy-{os.getpid()}"
        with self._transaction() as db:
            active = db.execute("""
                SELECT COUNT(*) FROM training_queue
                WHERE state IN ('claimed','running','cancelling')
            """).fetchone()[0]
            if active >= limit:
                return None
            rows = db.execute("""
                SELECT * FROM training_queue WHERE state='queued' ORDER BY seq
            """).fetchall()
            for row in rows:
                try:
                    workspace_path = decode_workspace_ref(row["workspace"], self.path.parent)
                    config_path = decode_config_ref(row["config"], self.path.parent)
                except (PathResolutionError, OSError, ValueError):
                    db.execute("""
                        UPDATE training_queue SET state='interrupted',finished_at=?,heartbeat=?,
                            step='configuration de tâche introuvable',
                            error='Le chemin historique de cette tâche ne peut pas être résolu en sécurité.'
                        WHERE id=? AND state='queued'
                    """, (time.time(), time.time(), row["id"]))
                    continue
                pinned = row["dataset_version_id"] if "dataset_version_id" in row.keys() else None
                if pinned:
                    active = _active_version(config_path)
                    if not active or active[0] != pinned:
                        now = time.time()
                        db.execute("""
                            UPDATE training_queue SET state='failed',finished_at=?,heartbeat=?,
                                step='version de données modifiée',
                                error='La version des données a changé depuis la demande : relancez l’entraînement.'
                            WHERE id=? AND state='queued'
                        """, (now, now, row["id"]))
                        continue
                expected = row["input_fingerprint"]
                # M03-L06 : l'empreinte est vérifiée au claim pour toutes les tâches qui en portent une (y
                # compris les références @workspace/) ; une tâche historique sans empreinte reste refusée.
                if expected or not row["config"].startswith("@workspace/"):
                    if not self.fingerprint_matches(config_path, expected):
                        now = time.time()
                        db.execute("""
                            UPDATE training_queue SET state='interrupted',finished_at=?,heartbeat=?,
                                step='empreinte de tâche historique invalide',
                                error='La configuration ou les sources historiques ne correspondent plus.'
                            WHERE id=? AND state='queued'
                        """, (now, now, row["id"]))
                        continue
                token = uuid.uuid4().hex
                now = time.time()
                db.execute("""
                    UPDATE training_queue SET state='claimed',token=?,owner_id=?,claimed_at=?,heartbeat=?,
                        step='réservation du worker',protocol=? WHERE id=? AND state='queued'
                    """, (token, owner_id, now, now, WORKER_PROTOCOL_VERSION, row["id"]))
                return {**dict(row), "workspace": str(workspace_path), "config": str(config_path),
                        "state": "claimed", "token": token, "owner_id": owner_id,
                        "claimed_at": now, "heartbeat": now, "protocol": WORKER_PROTOCOL_VERSION,

                        "step": "réservation du worker"}
            return None

    def transition(self, job_id: str, token: str, state: str, *, error=None, run_id=None, step=None):
        allowed = {
            "running": ("claimed",),
            "done": ("running",),
            "failed": ("claimed", "running", "cancelling"),
            "cancelled": ("cancelling",),
            "interrupted": ("claimed", "running"),
        }
        if state not in allowed:
            raise ValueError("Invalid worker transition")
        now = time.time()
        with self._transaction() as db:
            row = db.execute("SELECT state,token FROM training_queue WHERE id=?", (job_id,)).fetchone()
            if row is None or row["token"] != token or row["state"] not in allowed[state]:
                return False
            if state == "running":
                db.execute("""
                    UPDATE training_queue SET state=?,started_at=COALESCE(started_at,?),heartbeat=?,step=?
                    WHERE id=? AND token=?
                """, (state, now, now, (step or "démarrage")[:300], job_id, token))
            else:
                db.execute("""
                    UPDATE training_queue SET state=?,finished_at=?,heartbeat=?,error=?,run_id=?,step=?
                    WHERE id=? AND token=?
                """, (state, now, now, _public_error(error) if error else None, run_id,
                      (step or state)[:300], job_id, token))
            return True

    def worker_started(self, job_id: str, token: str, pid: int, identity: str):
        now = time.time()
        with self._transaction() as db:
            return db.execute("""
                UPDATE training_queue SET worker_pid=?,worker_identity=?,heartbeat=?,
                    started_at=COALESCE(started_at,?),
                    step=CASE WHEN state='cancelling' THEN step ELSE 'démarrage' END
                WHERE id=? AND token=? AND state IN ('running','cancelling')
            """, (int(pid), identity[:128], now, now, job_id, token)).rowcount == 1

    def record_progress(self, job_id: str, token: str, step: str, steps=None, pid=None, identity=None):
        now = time.time()
        serialized_steps = None
        if steps is not None:
            serialized_steps = __import__("json").dumps(list(steps)[-1000:], ensure_ascii=False)
        with self._transaction() as db:
            return db.execute("""
                UPDATE training_queue SET
                    step=CASE WHEN state='cancelling' OR publication_started=1 THEN step ELSE ? END,
                    steps=COALESCE(?,steps),heartbeat=?,
                    worker_pid=COALESCE(?,worker_pid),worker_identity=COALESCE(?,worker_identity)
                WHERE id=? AND token=? AND state IN ('running','cancelling')
            """, ((str(step)[:300]), serialized_steps, now, pid, identity, job_id, token)).rowcount == 1

    def cancellation_requested(self, job_id: str, token: str) -> bool:
        with self._reader() as db:
            row = db.execute(
                "SELECT state,cancel_requested,token FROM training_queue WHERE id=?", (job_id,)
            ).fetchone()
            return bool(row and row["token"] == token and
                        (row["state"] == "cancelling" or row["cancel_requested"]))

    def begin_publication(self, job_id: str, token: str) -> bool:
        """Atomically close the cancellation window immediately before production publication."""
        now = time.time()
        with self._transaction() as db:
            updated = db.execute("""
                UPDATE training_queue SET publication_started=1,step=?,heartbeat=?
                WHERE id=? AND token=? AND state='running' AND cancel_requested=0
            """, (PUBLICATION_STEP, now, job_id, token)).rowcount
            return updated == 1

    def cancel(self, job_id: str, workspace: Path | None = None):
        with self._transaction() as db:
            row = db.execute(
                "SELECT state,publication_started,workspace FROM training_queue WHERE id=?", (job_id,)
            ).fetchone()
            if row is None:
                return False
            if workspace is not None:
                requested = workspace_ref_key(str(Path(workspace).resolve()), self.path.parent)
                if workspace_ref_key(row["workspace"], self.path.parent) != requested:
                    return False
            now = time.time()
            if row["state"] in ("queued", "claimed"):
                updated = db.execute(
                    "UPDATE training_queue SET state='cancelled',finished_at=?,heartbeat=?,step='annulé' "
                    "WHERE id=? AND state IN ('queued','claimed')",
                    (now, now, job_id),
                ).rowcount
                return updated == 1
            if row["state"] == "running" and not row["publication_started"]:
                updated = db.execute(
                    "UPDATE training_queue SET state='cancelling',cancel_requested=1,heartbeat=?,step='annulation demandée' "
                    "WHERE id=? AND state='running' AND publication_started=0",
                    (now, job_id),
                ).rowcount
                return updated == 1
            return False

    @staticmethod
    def _public(row):
        if row is None:
            return None
        item = dict(row)
        for key in ("workspace", "config", "resume", "token", "owner_id", "protocol",
                    "worker_pid", "worker_identity", "cancel_requested", "input_fingerprint"):
            item.pop(key, None)
        try:
            import json
            item["steps"] = json.loads(item.pop("steps", "[]"))
        except (TypeError, ValueError):
            item["steps"] = []
        item["publication_started"] = bool(item.get("publication_started", False))
        return item

    def latest(self, workspace: Path):
        """Return safe status for the latest request; never expose paths or lease tokens."""
        requested = workspace_ref_key(str(Path(workspace).resolve()), self.path.parent)
        with self._reader() as db:
            rows = db.execute("SELECT * FROM training_queue ORDER BY seq DESC").fetchall()
            row = next((candidate for candidate in rows
                        if workspace_ref_key(candidate["workspace"], self.path.parent) == requested), None)
            item = self._public(row)
            if row is not None and row["state"] == "queued":
                ahead = db.execute("""
                    SELECT COUNT(*) FROM training_queue WHERE state='queued' AND seq<?
                """, (row["seq"],)).fetchone()[0]
                item["position"] = int(ahead) + 1
            return item

    def get(self, job_id: str):
        with self._reader() as db:
            return self._public(db.execute("SELECT * FROM training_queue WHERE id=?", (job_id,)).fetchone())

    def counts(self):
        """Return queue depth and active reservation counts."""
        with self._reader() as db:
            rows = db.execute("""
                SELECT state,COUNT(*) AS count FROM training_queue GROUP BY state
            """).fetchall()
            return {row["state"]: row["count"] for row in rows}

    def heartbeat_dispatcher(self, owner_id: str, pid: int, status="running", *,
                             protocol: int = WORKER_PROTOCOL_VERSION, build_id: str | None = None,
                             persistent_mode: bool = True):
        now = time.time()
        with self._transaction() as db:
            db.execute("""
                INSERT INTO training_dispatchers
                    (owner_id,pid,heartbeat,status,protocol,build_id,persistent_mode)
                VALUES (?,?,?,?,?,?,?)
                ON CONFLICT(owner_id) DO UPDATE SET pid=excluded.pid,heartbeat=excluded.heartbeat,
                    status=excluded.status,protocol=excluded.protocol,build_id=excluded.build_id,
                    persistent_mode=excluded.persistent_mode
            """, (owner_id, int(pid), now, status, int(protocol), build_id or runtime_build_id(),
                  int(bool(persistent_mode))))

    def dispatcher_status(self, max_age: float = 60, expected_build_id: str | None = None):
        expected_build_id = expected_build_id or runtime_build_id()
        with self._reader() as db:
            row = db.execute("""
                SELECT heartbeat,status,protocol,build_id,persistent_mode
                FROM training_dispatchers ORDER BY heartbeat DESC LIMIT 1
            """).fetchone()

        now = time.time()
        age = max(0.0, now - row["heartbeat"]) if row else None
        available = bool(row and row["status"] == "running" and age <= max_age)
        protocol = row["protocol"] if row else None
        worker_build_id = row["build_id"] if row else None
        persistent_mode = row["persistent_mode"] if row else None
        protocol_compatible = protocol == WORKER_PROTOCOL_VERSION
        mode_compatible = persistent_mode == 1
        artifact_consistent = bool(worker_build_id and worker_build_id == expected_build_id)
        compatible = protocol_compatible and mode_compatible
        ready = available and compatible and artifact_consistent

        if not available:
            reason = "dispatcher_unavailable"
        elif protocol is None:
            reason = "worker_protocol_unknown"
        elif not protocol_compatible:
            reason = "worker_protocol_mismatch"
        elif not mode_compatible:
            reason = "persistent_mode_mismatch"
        elif not artifact_consistent:
            reason = "runtime_build_mismatch"
        else:
            reason = None

        return {
            "available": available,
            "compatible": compatible,
            "artifact_consistent": artifact_consistent,
            "ready": ready,
            "reason": reason,
            "protocol": protocol,
            "required_protocol": WORKER_PROTOCOL_VERSION,
            "build_id": worker_build_id,
            "expected_build_id": expected_build_id,
            "persistent_mode": bool(persistent_mode) if persistent_mode is not None else None,
            "heartbeat_age_seconds": round(age, 1) if age is not None else None,
        }

    def dispatcher_healthy(self, max_age: float = 60) -> bool:
        return self.dispatcher_status(max_age=max_age)["ready"]

    def recover_orphans(self, owner_id: str):
        """Fail closed for abandoned v2 claims only after acquiring each worker's OS lock.

        Old protocol rows are deliberately left untouched: their process identity was not
        recorded, so expiring them could overlap an old worker that is still publishing.
        """
        placeholders = ",".join("?" for _ in FENCED_WORKER_PROTOCOLS)
        with self._reader() as db:
            rows = db.execute(f"""
                SELECT id,token,state,protocol,owner_id FROM training_queue
                WHERE state IN ('claimed','running','cancelling') AND protocol IN ({placeholders})
                    AND owner_id IS NOT NULL AND owner_id<>?
            """, (*FENCED_WORKER_PROTOCOLS, owner_id)).fetchall()
        recovered = 0
        for row in rows:
            with _file_lock(self.worker_lock_path(row["id"]), blocking=False) as acquired:
                if not acquired:
                    continue
                now = time.time()
                with self._transaction() as db:
                    updated = db.execute(f"""
                        UPDATE training_queue SET state='interrupted',finished_at=?,heartbeat=?,
                            step='travailleur interrompu',error='Le worker s’est arrêté avant la fin.'
                        WHERE id=? AND token=? AND state IN ('claimed','running','cancelling')
                            AND protocol IN ({placeholders}) AND owner_id=?
                        """, (now, now, row["id"], row["token"],
                              *FENCED_WORKER_PROTOCOLS, row["owner_id"])).rowcount

                    recovered += updated
        return recovered
