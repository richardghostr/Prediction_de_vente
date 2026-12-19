"""File d'imports bornée, équitable entre organisations (M03-L08-F, ING-17).

Avant L08, un seul import à la fois pour tout l'hôte, et toute demande concurrente recevait un refus 409 :
un gros import d'une organisation bloquait toutes les autres, qui devaient réessayer au hasard. La file
garde le budget de ressources (par défaut UN traitement lourd à la fois, adapté à une machine chargée), mais
donne à chaque demande un ticket qui attend son tour, de façon équitable :

- capacité globale `HORIZON_IMPORT_CONCURRENCY` (défaut 1, maximum 4) : nombre de traitements simultanés ;
  chaque traitement détient en plus un verrou du système (`import_limits.import_slot` pour le premier
  créneau), libéré automatiquement à la mort du processus : jamais deux traitements sur un même créneau,
  même si la base de la file était périmée ;
- limites : `HORIZON_IMPORT_QUEUE_MAX` tickets actifs (attente + en cours) pour l'hôte (défaut 20),
  `HORIZON_IMPORT_QUEUE_PER_ORG` tickets actifs par organisation (défaut 3) et
  `HORIZON_IMPORT_RUNNING_PER_ORG` traitements simultanés par organisation (défaut 1) ; au-delà, refus propre
  (`ImportQueueFull`, HTTP 429), avant de recevoir le dépôt quand c'est possible ;
- un ticket n'est éligible qu'une fois son dépôt reçu (`ready`) : un envoi lent ne bloque pas la file ;
- équité : parmi les tickets en attente dont l'organisation n'a pas atteint sa limite, on sert d'abord
  l'organisation servie le moins récemment (tourniquet), puis l'ordre d'arrivée dans l'organisation. Une
  organisation qui enchaîne les dépôts ne peut donc pas affamer les autres ;
- attente bornée `HORIZON_IMPORT_QUEUE_WAIT_SECONDS` (défaut 120 s) : au-delà, le ticket est `expired`
  (HTTP 503, rien n'a été traité). Le temps d'attente et le temps d'exécution sont mesurés séparément ;
- états : `queued` (en attente), `running` (en cours), `succeeded` (réussi), `failed` (échoué), `cancelled`
  (annulé par l'utilisateur, seulement en attente), `expired` (attente dépassée) ;
- vivacité : chaque ticket est tenu par un verrou de fichier propre à son processus. Un ticket dont le
  verrou est libre appartient à un processus mort (arrêt brutal, redémarrage) : il est clos (`failed` s'il
  tournait, `expired` s'il attendait) et n'est JAMAIS relancé automatiquement (la requête HTTP qui le portait
  n'existe plus) : aucune double exécution après redémarrage ;
- au démarrage effectif, `recheck()` revérifie les droits de l'utilisateur (révocation pendant l'attente :
  refus, rien n'est traité). La version de départ et les décisions sont revérifiées sous le verrou de
  publication par l'import lui-même (jeton de plan, L07) ;
- les limites mémoire et durée du worker restent celles d'`import_limits` : passer par la file ne les
  contourne pas.

Aucun service externe : SQLite (WAL) dans la racine des espaces, comme la file d'entraînement. Le journal des
tickets terminés est borné (`HISTORY_LIMIT`)."""
from __future__ import annotations

import contextlib
import os
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

from src.workspace.store import workspaces_dir

STATES = ("queued", "running", "succeeded", "failed", "cancelled", "expired")
ACTIVE = ("queued", "running")
TERMINAL = ("succeeded", "failed", "cancelled", "expired")
OPERATIONS = ("upload", "reassemble", "import", "check", "preview", "plan", "fill")
HISTORY_LIMIT = 2000
POLL_SECONDS = 0.2
HEARTBEAT_SECONDS = 2.0
SCHEMA_VERSION = 2


def _bounded(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


@dataclass(frozen=True)
class Limits:
    concurrency: int
    queue_max: int
    per_org: int
    running_per_org: int
    wait_seconds: float
    reserved_max: int = 1024 ** 3

    @classmethod
    def from_env(cls) -> "Limits":
        concurrency = _bounded("HORIZON_IMPORT_CONCURRENCY", 1, 1, 4)
        return cls(concurrency=concurrency,
                   # borné : une attente synchrone (import, réassemblage) occupe un fil de l'API ; au plus 24
                   # des 40 fils du réservoir par défaut, les autres requêtes restent servies
                   queue_max=_bounded("HORIZON_IMPORT_QUEUE_MAX", 20, 1, 24),
                   per_org=_bounded("HORIZON_IMPORT_QUEUE_PER_ORG", 3, 1, 100),
                   running_per_org=_bounded("HORIZON_IMPORT_RUNNING_PER_ORG", 1, 1, concurrency),
                   wait_seconds=float(_bounded("HORIZON_IMPORT_QUEUE_WAIT_SECONDS", 120, 1, 3600)),
                   reserved_max=_bounded("HORIZON_IMPORT_QUEUE_MAX_BYTES", 1024 ** 3, 1024 ** 2, 64 * 1024 ** 3))


class ImportQueueError(RuntimeError):
    code = "import_queue"


class ImportQueueFull(ImportQueueError):
    """Trop de tickets actifs (hôte ou organisation) : refus propre, rien n'est reçu ni traité."""
    code = "import_queue_full"


class ImportQueueExpired(ImportQueueError):
    """Attente dépassée : le ticket est clos sans avoir été traité."""
    code = "import_queue_expired"


class ImportCancelled(ImportQueueError):
    """Ticket annulé pendant son attente : rien n'a été traité."""
    code = "import_cancelled"


def _still_linked(handle: Any, path: Path) -> bool:
    """POSIX : le fichier verrouillé est-il toujours celui qui porte ce nom ? (un fichier ouvert peut y être
    effacé ; un verrou pris sur un fichier effacé ne protège plus rien). Toujours vrai sous Windows, qui
    n'efface pas un fichier ouvert."""
    if os.name == "nt":
        return True
    try:
        return os.path.samestat(os.fstat(handle.fileno()), os.stat(path))
    except OSError:
        return False


@contextlib.contextmanager
def _try_lock(path: Path, *, create: bool = True) -> Iterator[Optional[Any]]:
    """Verrou de fichier non bloquant ; rend le descripteur (verrou tenu) ou None (déjà tenu ailleurs, ou
    fichier absent quand `create=False` : une vérification ou un nettoyage ne recrée jamais un verrou)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = path.open("a+b") if create else os.fdopen(os.open(path, os.O_RDWR | getattr(os, "O_BINARY", 0)),
                                                             "r+b")
    except FileNotFoundError:
        yield None
        return
    locked = False
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"\0")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                locked = True
            except OSError:
                locked = False
        else:
            import fcntl
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
            except OSError:
                locked = False
        yield handle if locked else None
    finally:
        handle.close()


class _Holder:
    """Verrou de vivacité d'un ticket, tenu par le processus qui attend ou exécute le ticket."""

    def __init__(self, path: Path):
        self.path = path
        for _ in range(5):
            self._cm = _try_lock(path)
            self.handle = self._cm.__enter__()
            if self.handle is None:
                self._cm.__exit__(None, None, None)
                raise ImportQueueError("Ticket lock unavailable")
            if _still_linked(self.handle, path):        # POSIX : effacé entre l'ouverture et le verrou → reprendre
                return
            self._cm.__exit__(None, None, None)
        raise ImportQueueError("Ticket lock unavailable")

    def release(self) -> None:
        if self._cm is not None:
            self._cm.__exit__(None, None, None)
            self._cm = None
            with contextlib.suppress(OSError):
                self.path.unlink()


@dataclass
class Ticket:
    id: str
    organization_id: str
    workspace: str
    operation: str
    queue: "ImportQueue"
    holder: _Holder = field(repr=False)
    slot_fd: Optional[int] = None
    wait_seconds: float = 0.0
    _slot_cm: Any = field(default=None, repr=False)
    _started: float = 0.0
    _beat: Optional[threading.Event] = field(default=None, repr=False)
    _waiting: bool = field(default=False, repr=False)
    _created: float = field(default=0.0, repr=False)
    _last_beat: float = field(default=0.0, repr=False)
    _last_recover: float = field(default=0.0, repr=False)

    def abandon(self, reason: str) -> None:
        """Clôt un ticket encore EN ATTENTE (réception interrompue) : `cancelled`, rien n'a été traité."""
        try:
            self.queue._close(self.id, "cancelled", reason, None, only_queued=True)
        finally:
            self.holder.release()

    def finish(self, state: str = "succeeded", error: Optional[str] = None) -> None:
        if self._beat is not None:
            self._beat.set()
        try:
            run = time.monotonic() - self._started if self._started else None
            self.queue._close(self.id, state, error, run)
        finally:
            if self._slot_cm is not None:
                self._slot_cm.__exit__(None, None, None)
                self._slot_cm = None
            self.holder.release()


class ImportQueue:
    def __init__(self, root: Optional[Path] = None, limits: Optional[Limits] = None,
                 slot_factory: Optional[Callable[[int], Any]] = None):
        self.root = Path(root) if root is not None else workspaces_dir()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / ".horizon-import-queue.sqlite"
        self.lock_dir = self.root / ".horizon-import-tickets"
        self.limits = limits or Limits.from_env()
        self.slot_factory = slot_factory or _default_slot
        self._initialize()

    # ------------------------------------------------------------------ base
    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        return db

    @contextlib.contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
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

    def _initialize(self) -> None:
        db = self._connect()
        try:
            db.execute("PRAGMA journal_mode=WAL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError("Import queue database schema is newer than this application")
            db.execute("""
                CREATE TABLE IF NOT EXISTS import_tickets (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    id TEXT NOT NULL UNIQUE,
                    organization_id TEXT NOT NULL,
                    workspace TEXT NOT NULL,
                    user_id TEXT,
                    operation TEXT NOT NULL,
                    state TEXT NOT NULL CHECK(state IN
                        ('queued','running','succeeded','failed','cancelled','expired')),
                    created REAL NOT NULL,
                    started REAL,
                    finished REAL,
                    heartbeat REAL,
                    slot INTEGER,
                    wait_seconds REAL,
                    run_seconds REAL,
                    error TEXT,
                    ready INTEGER NOT NULL DEFAULT 0,
                    reserved_bytes INTEGER NOT NULL DEFAULT 0
                )""")
            columns = {r[1] for r in db.execute("PRAGMA table_info(import_tickets)")}
            if "reserved_bytes" not in columns:          # base créée par une version antérieure (schéma 1)
                db.execute("ALTER TABLE import_tickets ADD COLUMN reserved_bytes INTEGER NOT NULL DEFAULT 0")
            db.execute("CREATE INDEX IF NOT EXISTS import_tickets_state ON import_tickets(state, seq)")
            db.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        finally:
            db.close()

    def _lock_path(self, ticket_id: str) -> Path:
        return self.lock_dir / f"{ticket_id}.lock"

    def _owner_alive(self, ticket_id: str) -> bool:
        path = self._lock_path(ticket_id)
        with _try_lock(path, create=False) as free:
            if free is None:
                return path.exists()                      # tenu ailleurs (vivant), ou absent (mort)
            return False

    def _recover(self, db: sqlite3.Connection) -> None:
        """Clôt les tickets dont le processus est mort (verrou libre) ; ne relance jamais rien."""
        now = time.time()
        for row in db.execute("SELECT id, state, created, started FROM import_tickets "
                              "WHERE state IN ('queued','running')").fetchall():
            if self._owner_alive(row["id"]):
                continue
            if row["state"] == "running":
                db.execute("UPDATE import_tickets SET state='failed', finished=?, run_seconds=?, error=? "
                           "WHERE id=? AND state='running'",
                           (now, now - (row["started"] or now), "interrompu (processus arrêté)", row["id"]))
            else:
                db.execute("UPDATE import_tickets SET state='expired', finished=?, wait_seconds=?, error=? "
                           "WHERE id=? AND state='queued'",
                           (now, now - row["created"], "abandonné (processus arrêté)", row["id"]))
            with contextlib.suppress(OSError):
                self._lock_path(row["id"]).unlink()

    def _prune(self, db: sqlite3.Connection) -> None:
        db.execute("""DELETE FROM import_tickets WHERE state IN ('succeeded','failed','cancelled','expired')
                      AND seq NOT IN (SELECT seq FROM import_tickets
                                      WHERE state IN ('succeeded','failed','cancelled','expired')
                                      ORDER BY seq DESC LIMIT ?)""", (HISTORY_LIMIT,))

    def cleanup_orphan_locks(self) -> int:
        """Supprime les fichiers de verrou de tickets inconnus ou terminés et non tenus (nettoyage borné)."""
        if not self.lock_dir.is_dir():
            return 0
        removed = 0
        db = self._connect()
        try:
            active = {r["id"] for r in db.execute(
                "SELECT id FROM import_tickets WHERE state IN ('queued','running')")}
        finally:
            db.close()
        for path in list(self.lock_dir.glob("*.lock"))[:10_000]:
            if path.stem in active:
                continue
            with _try_lock(path, create=False) as free:      # jamais recréé
                if free is None or not _still_linked(free, path):
                    continue                                  # tenu, absent ou déjà remplacé : on n'y touche pas
                if os.name != "nt":
                    # POSIX : effacé SOUS le verrou ; un détenteur qui verrouillerait ce fichier ensuite constate
                    # qu'il n'est plus lié à ce nom et reprend un nouveau fichier (`_Holder`)
                    with contextlib.suppress(OSError):
                        path.unlink()
                        removed += 1
                    continue
            # Windows : un fichier ouvert ne s'efface pas ; si un détenteur l'a rouvert entre-temps, l'effacement
            # échoue et le verrou reste en place
            with contextlib.suppress(OSError):
                path.unlink()
                removed += 1
        return removed

    # ------------------------------------------------------------------ admission
    def enqueue(self, organization_id: str, workspace: str, operation: str,
                user_id: Optional[str] = None, *, reserved_bytes: int = 0,
                quota_check: Optional[Callable[[int], None]] = None) -> Ticket:
        """`reserved_bytes` : taille annoncée du dépôt qui sera reçu pendant l'attente (M03-L08). Les dépôts en
        attente comptent dans le quota de l'organisation (`quota_check(octets réservés)`, qui lève si le quota
        serait dépassé) et dans un budget de l'hôte (`HORIZON_IMPORT_QUEUE_MAX_BYTES`) : l'attente ne permet
        pas de contourner les quotas de stockage temporaire."""
        if operation not in OPERATIONS:
            raise ValueError("Unsupported import operation")
        if reserved_bytes < 0:
            raise ValueError("reserved_bytes must be >= 0")
        ticket_id = uuid.uuid4().hex
        holder = _Holder(self._lock_path(ticket_id))
        try:
            with self._tx() as db:
                self._recover(db)
                active = db.execute("SELECT organization_id, reserved_bytes FROM import_tickets "
                                    "WHERE state IN ('queued','running')").fetchall()
                if len(active) >= self.limits.queue_max:
                    raise ImportQueueFull("La file d'imports est pleine : réessayez dans quelques minutes.")
                if sum(1 for r in active if r["organization_id"] == organization_id) >= self.limits.per_org:
                    raise ImportQueueFull("Votre organisation a déjà plusieurs imports en attente ou en cours : "
                                          "attendez la fin de l'un d'eux.")
                if reserved_bytes and sum(r["reserved_bytes"] for r in active) + reserved_bytes \
                        > self.limits.reserved_max:
                    raise ImportQueueFull("Trop de fichiers sont déjà en attente de traitement sur le serveur : "
                                          "réessayez dans quelques minutes.")
                if quota_check is not None:
                    quota_check(sum(r["reserved_bytes"] for r in active if r["organization_id"] == organization_id)
                                + reserved_bytes)
                now = time.time()
                db.execute("INSERT INTO import_tickets(id, organization_id, workspace, user_id, operation, "
                           "state, created, heartbeat, reserved_bytes) VALUES (?,?,?,?,?,'queued',?,?,?)",
                           (ticket_id, organization_id, workspace, user_id, operation, now, now,
                            int(reserved_bytes)))
                self._prune(db)
        except BaseException:
            holder.release()
            raise
        return Ticket(ticket_id, organization_id, workspace, operation, self, holder)

    def _next(self, db: sqlite3.Connection) -> Optional[str]:
        """Ticket à servir : organisation servie le moins récemment, puis ordre d'arrivée."""
        running = db.execute("SELECT organization_id, COUNT(*) AS n FROM import_tickets WHERE state='running' "
                             "GROUP BY organization_id").fetchall()
        busy = {r["organization_id"]: r["n"] for r in running}
        if sum(busy.values()) >= self.limits.concurrency:
            return None
        row = db.execute("""
            SELECT q.id, q.organization_id FROM import_tickets q
            LEFT JOIN (SELECT organization_id, MAX(started) AS last FROM import_tickets
                       WHERE started IS NOT NULL GROUP BY organization_id) s
              ON s.organization_id = q.organization_id
            WHERE q.state='queued' AND q.ready=1
            ORDER BY COALESCE(s.last, 0) ASC, q.seq ASC""").fetchall()
        for candidate in row:
            if busy.get(candidate["organization_id"], 0) < self.limits.running_per_org:
                return candidate["id"]
        return None

    def _prepare(self, ticket: Ticket) -> None:
        if ticket._waiting or ticket._slot_cm is not None:
            raise ImportQueueError("Ce ticket d'import est déjà en attente ou en cours.")
        ticket._waiting = True
        ticket._created = time.monotonic()
        with self._tx() as db:      # prêt à être servi (un dépôt encore en réception ne bloque personne)
            db.execute("UPDATE import_tickets SET ready=1 WHERE id=? AND state='queued'", (ticket.id,))

    def _attempt(self, ticket: Ticket, should_stop: Optional[Callable[[], bool]] = None) -> bool:
        """Un tour d'attente (une transaction courte) : True si le ticket vient de prendre un créneau."""
        waited = time.monotonic() - ticket._created
        expired = False
        with self._tx() as db:
            if time.monotonic() - ticket._last_recover >= HEARTBEAT_SECONDS:
                self._recover(db)            # borné : pas à chaque tour d'attente
                ticket._last_recover = time.monotonic()
            state = db.execute("SELECT state FROM import_tickets WHERE id=?", (ticket.id,)).fetchone()
            if state is None or state["state"] == "cancelled":
                raise ImportCancelled("Import annulé pendant son attente : rien n'a été traité.")
            if state["state"] != "queued":
                raise ImportQueueError("Ticket d'import dans un état inattendu.")
            if waited >= self.limits.wait_seconds or (should_stop is not None and should_stop()):
                db.execute("UPDATE import_tickets SET state='expired', finished=?, wait_seconds=?, "
                           "error=? WHERE id=? AND state='queued'",
                           (time.time(), waited, "attente dépassée", ticket.id))
                expired = True               # validé à la sortie du bloc (une exception l'annulerait)
            elif self._next(db) == ticket.id:
                slot = self._take_slot()
                if slot is not None:
                    index, cm, fd = slot
                    ticket._slot_cm, ticket.slot_fd = cm, fd     # rendu par `_abort` si la validation échoue
                    claimed = db.execute(
                        "UPDATE import_tickets SET state='running', started=?, heartbeat=?, slot=?, wait_seconds=? "
                        "WHERE id=? AND state='queued'", (time.time(), time.time(), index, waited, ticket.id))
                    if claimed.rowcount != 1:            # réclamation atomique : jamais deux exécutions
                        raise ImportQueueError("Ticket d'import déjà pris en charge.")
                    ticket.wait_seconds = waited
                    return True
            if time.monotonic() - ticket._last_beat >= HEARTBEAT_SECONDS:
                db.execute("UPDATE import_tickets SET heartbeat=? WHERE id=?", (time.time(), ticket.id))
                ticket._last_beat = time.monotonic()
        if expired:
            raise ImportQueueExpired("Le serveur est occupé par d'autres imports : votre dépôt n'a pas "
                                     "été traité. Réessayez dans quelques minutes.")
        return False

    def _abort(self, ticket: Ticket, exc: BaseException) -> None:
        if ticket._slot_cm is not None:         # créneau pris mais état `running` non validé : rendu
            with contextlib.suppress(Exception):
                ticket._slot_cm.__exit__(None, None, None)
            ticket._slot_cm = ticket.slot_fd = None
        if not isinstance(exc, (ImportCancelled, ImportQueueExpired)):
            with contextlib.suppress(Exception):
                self._close(ticket.id, "expired", "attente interrompue", None, only_queued=True)
        ticket._waiting = False
        ticket.holder.release()

    def _begin(self, ticket: Ticket, recheck: Optional[Callable[[], None]]) -> Ticket:
        ticket._waiting = False
        ticket._started = time.monotonic()
        if recheck is not None:
            try:
                recheck()
            except BaseException as exc:
                ticket.finish("failed", "droits revérifiés au démarrage : refusé")
                raise exc
        ticket._beat = threading.Event()
        threading.Thread(target=self._heartbeat, args=(ticket.id, ticket._beat), daemon=True).start()
        return ticket

    def wait(self, ticket: Ticket, recheck: Optional[Callable[[], None]] = None,
             should_stop: Optional[Callable[[], bool]] = None) -> Ticket:
        """Attend le tour du ticket (fil bloqué), prend un créneau du système, puis le marque `running`."""
        self._prepare(ticket)
        try:
            while not self._attempt(ticket, should_stop):
                time.sleep(POLL_SECONDS)
        except BaseException as exc:
            self._abort(ticket, exc)
            raise
        return self._begin(ticket, recheck)

    async def wait_async(self, ticket: Ticket, recheck: Optional[Callable[[], None]] = None) -> Ticket:
        """Même attente sans occuper de fil pendant les pauses (M03-L08) : chaque tour est une transaction
        courte exécutée dans le réservoir de fils, la pause est asynchrone. Des imports en attente ne peuvent
        donc pas épuiser les fils de l'API."""
        import anyio
        from starlette.concurrency import run_in_threadpool
        await run_in_threadpool(self._prepare, ticket)
        try:
            while not await run_in_threadpool(self._attempt, ticket):
                await anyio.sleep(POLL_SECONDS)
        except BaseException as exc:
            self._abort(ticket, exc)             # court (une transaction, un verrou) : aussi si la requête est annulée
            raise
        return await run_in_threadpool(self._begin, ticket, recheck)

    def admit(self, organization_id: str, workspace: str, operation: str, *, user_id: Optional[str] = None,
              recheck: Optional[Callable[[], None]] = None) -> Ticket:
        return self.wait(self.enqueue(organization_id, workspace, operation, user_id), recheck)

    @contextlib.contextmanager
    def running(self, organization_id: str, workspace: str, operation: str, *, user_id: Optional[str] = None,
                recheck: Optional[Callable[[], None]] = None) -> Iterator[Ticket]:
        ticket = self.admit(organization_id, workspace, operation, user_id=user_id, recheck=recheck)
        try:
            yield ticket
        except BaseException as exc:
            ticket.finish("failed", _public(exc))
            raise
        ticket.finish("succeeded")

    def _take_slot(self):
        for index in range(self.limits.concurrency):
            cm = self.slot_factory(index)
            try:
                fd = cm.__enter__()
            except _busy_errors():
                continue
            return index, cm, fd
        return None

    def _heartbeat(self, ticket_id: str, stop: threading.Event) -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            with contextlib.suppress(sqlite3.Error):
                with self._tx() as db:
                    db.execute("UPDATE import_tickets SET heartbeat=? WHERE id=? AND state='running'",
                               (time.time(), ticket_id))

    def _close(self, ticket_id: str, state: str, error: Optional[str], run_seconds: Optional[float],
               only_queued: bool = False) -> None:
        with self._tx() as db:
            current = db.execute("SELECT state FROM import_tickets WHERE id=?", (ticket_id,)).fetchone()
            if current is None or current["state"] in TERMINAL:
                return
            if only_queued and current["state"] != "queued":
                return
            db.execute("UPDATE import_tickets SET state=?, finished=?, run_seconds=?, error=? WHERE id=?",
                       (state, time.time(), run_seconds, (error or None) and str(error)[:300], ticket_id))

    # ------------------------------------------------------------------ consultation et annulation
    def cancel(self, ticket_id: str, organization_id: str) -> str:
        """Annule un ticket EN ATTENTE de cette organisation. Un traitement en cours n'est pas interrompu (la
        publication est atomique) : `running` est renvoyé tel quel."""
        with self._tx() as db:
            row = db.execute("SELECT state, organization_id FROM import_tickets WHERE id=?",
                             (ticket_id,)).fetchone()
            if row is None or row["organization_id"] != organization_id:
                raise KeyError(ticket_id)
            if row["state"] == "queued":
                db.execute("UPDATE import_tickets SET state='cancelled', finished=?, error=? WHERE id=?",
                           (time.time(), "annulé par l'utilisateur", ticket_id))
                return "cancelled"
            return row["state"]

    def get(self, ticket_id: str) -> Optional[Dict[str, Any]]:
        db = self._connect()
        try:
            row = db.execute("SELECT * FROM import_tickets WHERE id=?", (ticket_id,)).fetchone()
            return dict(row) if row else None
        finally:
            db.close()

    def snapshot(self, organization_ids: List[str], workspaces: Optional[List[str]] = None,
                 limit: int = 50) -> Dict[str, Any]:
        """Tickets visibles (organisations et espaces de l'appelant) + compteurs globaux anonymes."""
        with self._tx() as db:
            self._recover(db)
        db = self._connect()
        try:
            rows = db.execute("SELECT * FROM import_tickets ORDER BY seq DESC LIMIT ?", (HISTORY_LIMIT,)).fetchall()
            queued = [r for r in reversed(rows) if r["state"] == "queued"]
        finally:
            db.close()
        position = {r["id"]: i + 1 for i, r in enumerate(queued)}
        visible = [r for r in rows if r["organization_id"] in organization_ids
                   and (workspaces is None or r["workspace"] in workspaces)][:limit]
        return {
            "limits": {"concurrency": self.limits.concurrency, "queue_max": self.limits.queue_max,
                       "per_organization": self.limits.per_org,
                       "running_per_organization": self.limits.running_per_org,
                       "wait_seconds": self.limits.wait_seconds, "reserved_max_bytes": self.limits.reserved_max},
            "host": {"queued": len(queued), "running": sum(1 for r in rows if r["state"] == "running")},
            "tickets": [{"id": r["id"], "workspace": r["workspace"], "operation": r["operation"],
                         "state": r["state"], "position": position.get(r["id"]),
                         "created": r["created"], "started": r["started"], "finished": r["finished"],
                         "wait_seconds": _round(r["wait_seconds"]), "run_seconds": _round(r["run_seconds"]),
                         "error": r["error"]} for r in visible],
        }


def _round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 3)


def _public(exc: BaseException) -> str:
    name = type(exc).__name__
    status = getattr(exc, "status_code", None)
    return f"{name} {status}" if status else name


def _busy_errors():
    from src.workspace.import_limits import ImportSlotBusy
    return (ImportSlotBusy,)


def _default_slot(index: int):
    from src.workspace import import_limits
    return import_limits.import_slot(index)


_QUEUES: Dict[str, ImportQueue] = {}
_QUEUES_LOCK = threading.Lock()


def get_queue() -> ImportQueue:
    """File de la racine d'espaces courante (une instance par racine et par jeu de limites)."""
    limits = Limits.from_env()
    root = workspaces_dir()
    key = f"{root}|{limits}"
    with _QUEUES_LOCK:
        queue = _QUEUES.get(key)
        if queue is None:
            queue = _QUEUES[key] = ImportQueue(root, limits)
        return queue
