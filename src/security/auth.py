"""Persistent identities, opaque sessions, tenant authorization, and audit events.

The SQLite store is intentionally single-host, matching Horizon's workspace and
training-queue filesystem model. A missing identity or tenant binding always
fails closed; no workspace is assigned to an organization automatically.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import sqlite3
import stat
import threading
import time
import uuid
from typing import Any, Iterator, Optional

from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher


SESSION_ABSOLUTE_SECONDS = 12 * 60 * 60
SESSION_IDLE_SECONDS = 30 * 60
SESSION_TOUCH_SECONDS = 60
INVITATION_TTL_SECONDS = 72 * 60 * 60
AUTH_WINDOW_SECONDS = 15 * 60
AUTH_MAX_FAILURES = 10
AUTH_IP_MAX_FAILURES = 100
# M06-L09-SEC (SEC-B) : échecs de vérification du mot de passe ACTUEL lors d'un changement, par compte authentifié,
# sur la même fenêtre glissante que la connexion. Plus bas que AUTH_MAX_FAILURES : l'appelant détient déjà une session.
PASSWORD_CHANGE_MAX_FAILURES = 5
# v2 (M06-L09-SEC, SEC-C) : table additive `invitation_revocations` ; aucune table existante modifiée.
DB_SCHEMA_VERSION = 2
ROLES = ("viewer", "analyst", "org_admin")
ROLE_RANK = {"viewer": 1, "analyst": 2, "org_admin": 3}
ACTION_ROLES = {
    "read": frozenset(ROLES),
    "write": frozenset(("analyst", "org_admin")),
    "simulate": frozenset(("analyst", "org_admin")),
    "export": frozenset(("analyst", "org_admin")),
    "train": frozenset(("analyst", "org_admin")),
    "delete": frozenset(("org_admin",)),
}

_PASSWORDS = PasswordHash((Argon2Hasher(time_cost=2, memory_cost=19_456, parallelism=1),))
_DUMMY_HASH = _PASSWORDS.hash(secrets.token_urlsafe(32))
_INIT_LOCK = threading.Lock()
_INITIALIZED: set[str] = set()
_LOGIN_HASH_LIMIT = threading.BoundedSemaphore(4)
_WORKSPACE_SLUG = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,39}\Z")
_TOKEN = re.compile(r"[A-Za-z0-9_-]{32,100}\Z")
_EMAIL = re.compile(r"[^\s@<>]{1,128}@[^\s@<>.](?:[^\s@<>]*[^\s@<>.])?\.[A-Za-z0-9-]{2,63}\Z")


class SecurityError(RuntimeError):
    """Base class for expected security-policy rejections."""


class InvalidCredentials(SecurityError):
    pass


class RateLimitExceeded(SecurityError):
    def __init__(self, retry_after: int):
        super().__init__("Too many authentication attempts")
        self.retry_after = max(1, int(retry_after))


class InvalidInvitation(SecurityError):
    pass


class InvitationRequiresSignIn(SecurityError):
    pass


class WorkspaceNotVisible(SecurityError):
    pass


class AuditUnavailable(SecurityError):
    """The audit event of a state change could not be written; the change was rolled back."""


class InvitationNotPending(SecurityError):
    """The invitation can no longer be revoked: it was accepted, has expired, or is already revoked."""

    def __init__(self, state: str):
        super().__init__(f"Invitation is {state}")
        self.state = state


class PermissionDenied(SecurityError):
    pass


class StorageQuotaExceeded(SecurityError):
    pass


class TrainingAuthorizationRevoked(SecurityError):
    pass


@dataclass(frozen=True)
class Principal:
    id: str
    email: str
    display_name: str
    is_platform_admin: bool


@dataclass(frozen=True)
class AuthenticatedSession:
    principal: Principal
    csrf_hash: str


def database_path() -> Path:
    """Return the shared, durable identity database path without exposing its contents."""
    raw = os.environ.get("HORIZON_SECURITY_DB")
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            raise RuntimeError("HORIZON_SECURITY_DB must be an absolute path")
        return path.resolve()
    from src.workspace.store import workspaces_dir
    return (workspaces_dir() / ".horizon-security.sqlite").resolve()


def _open(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if not path.exists():
        try:
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(descriptor)
        except FileExistsError:
            pass
    if os.name != "nt":
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
    db = sqlite3.connect(path, timeout=15, isolation_level=None)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    db.execute("PRAGMA busy_timeout=15000")
    return db


def initialize_database() -> None:
    path = database_path()
    key = str(path)
    with _INIT_LOCK:
        if key in _INITIALIZED and path.is_file():
            return
        db = _open(path)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=FULL")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > DB_SCHEMA_VERSION:
                raise RuntimeError("Horizon security database schema is newer than this application")
            db.execute("BEGIN IMMEDIATE")
            db.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    display_name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('active','disabled')),
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_login_at REAL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS organizations (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('active','disabled')),
                    created_at REAL NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS memberships (
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
                    organization_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE RESTRICT,
                    role TEXT NOT NULL CHECK(role IN ('viewer','analyst','org_admin')),
                    created_at REAL NOT NULL,
                    PRIMARY KEY(user_id, organization_id)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS platform_admins (
                    user_id TEXT PRIMARY KEY REFERENCES users(id) ON DELETE RESTRICT,
                    created_at REAL NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS workspace_bindings (
                    workspace_slug TEXT PRIMARY KEY,
                    organization_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE RESTRICT,
                    assigned_by TEXT REFERENCES users(id) ON DELETE RESTRICT,
                    assigned_at REAL NOT NULL
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS auth_sessions (
                    session_hash TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    csrf_hash TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    last_seen_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    revoked_at REAL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS auth_sessions_user ON auth_sessions(user_id)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS invitations (
                    token_hash TEXT PRIMARY KEY,
                    organization_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE RESTRICT,
                    email TEXT NOT NULL COLLATE NOCASE,
                    role TEXT NOT NULL CHECK(role IN ('viewer','analyst','org_admin')),
                    created_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    accepted_at REAL,
                    accepted_user_id TEXT REFERENCES users(id) ON DELETE RESTRICT
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS invitations_org ON invitations(organization_id, expires_at)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS auth_attempts (
                    bucket_hash TEXT NOT NULL,
                    attempted_at REAL NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS auth_attempts_time ON auth_attempts(bucket_hash, attempted_at)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    occurred_at REAL NOT NULL,
                    request_id TEXT,
                    actor_id TEXT REFERENCES users(id) ON DELETE SET NULL,
                    organization_id TEXT REFERENCES organizations(id) ON DELETE SET NULL,
                    workspace_slug TEXT,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT,
                    result TEXT NOT NULL CHECK(result IN ('success','denied','failure')),
                    reason_code TEXT,
                    details_json TEXT NOT NULL DEFAULT '{}'
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS audit_events_org_time ON audit_events(organization_id, occurred_at)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS training_contexts (
                    job_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT,
                    organization_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE RESTRICT,
                    workspace_slug TEXT NOT NULL,
                    submitted_at REAL NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS training_context_workspace ON training_contexts(workspace_slug)")
            # v2 : révocation d'invitation. Table séparée : le format des invitations existantes n'est pas modifié ;
            # une invitation sans ligne ici n'est pas révoquée (compatibilité des invitations historiques).
            db.execute("""
                CREATE TABLE IF NOT EXISTS invitation_revocations (
                    token_hash TEXT PRIMARY KEY REFERENCES invitations(token_hash) ON DELETE RESTRICT,
                    revoked_at REAL NOT NULL,
                    revoked_by TEXT NOT NULL REFERENCES users(id) ON DELETE RESTRICT
                )
            """)
            db.execute(f"PRAGMA user_version={DB_SCHEMA_VERSION}")
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()
        _INITIALIZED.add(key)


@contextmanager
def connection(*, write: bool = False) -> Iterator[sqlite3.Connection]:
    initialize_database()
    db = _open(database_path())
    try:
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db
        if write:
            db.commit()
    except BaseException:
        if write:
            db.rollback()
        raise
    finally:
        db.close()


def _clean_label(value: str, *, maximum: int = 120) -> str:
    if not isinstance(value, str):
        raise ValueError("A text value is required")
    value = " ".join(value.split()).strip()
    if not value or len(value) > maximum or any(ord(c) < 32 for c in value):
        raise ValueError("Text value is empty or exceeds its allowed length")
    return value


def normalize_email(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid email address")
    email = value.strip().lower()
    if len(email) > 254 or not _EMAIL.fullmatch(email):
        raise ValueError("Invalid email address")
    return email


def validate_password(value: str) -> str:
    if not isinstance(value, str) or len(value) < 12 or len(value) > 128 or len(value.encode("utf-8")) > 512:
        raise ValueError("Password must contain 12 to 128 characters")
    return value


def hash_password(password: str) -> str:
    return _PASSWORDS.hash(validate_password(password))


def verify_password(password: str, encoded: str) -> bool:
    if not isinstance(password, str) or len(password.encode("utf-8", errors="ignore")) > 512:
        return False
    try:
        return _PASSWORDS.verify(password, encoded)
    except (TypeError, ValueError):
        return False


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _role(role: str) -> str:
    if role not in ROLES:
        raise ValueError("Unknown organization role")
    return role


def create_initial_platform_admin(email: str, display_name: str, password: str) -> str:
    """Create the first platform administrator; never creates a default account."""
    normalized = normalize_email(email)
    name = _clean_label(display_name)
    encoded = hash_password(password)
    now = time.time()
    user_id = str(uuid.uuid4())
    with connection(write=True) as db:
        if db.execute("SELECT 1 FROM platform_admins LIMIT 1").fetchone():
            raise SecurityError("A platform administrator is already configured")
        db.execute(
            "INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (user_id, normalized, name, encoded, "active", now, now),
        )
        db.execute("INSERT INTO platform_admins(user_id,created_at) VALUES(?,?)", (user_id, now))
    return user_id


def create_organization(name: str, *, actor_id: Optional[str] = None, request_id: Optional[str] = None) -> str:
    """Crée une organisation. Avec `actor_id` (route HTTP) : rôle d'administrateur de plateforme revérifié et audit
    `organization.create` écrit DANS la transaction (M06-L09-SEC, SEC-L09-E) ; sans `actor_id` (console locale,
    fixtures), comportement M02 inchangé."""
    organization_id = str(uuid.uuid4())
    label = _clean_label(name)
    with connection(write=True) as db:
        if actor_id is not None:
            _require_platform_admin_tx(db, actor_id)
        db.execute(
            "INSERT INTO organizations(id,name,status,created_at) VALUES(?,?,?,?)",
            (organization_id, label, "active", time.time()),
        )
        if actor_id is not None:
            _audit_tx(db, actor_id=actor_id, action="organization.create", request_id=request_id,
                      organization_id=organization_id, resource_type="identity", resource_id=organization_id)
    return organization_id


def add_membership(user_id: str, organization_id: str, role: str) -> None:
    now = time.time()
    with connection(write=True) as db:
        db.execute(
            "INSERT INTO memberships(user_id,organization_id,role,created_at) VALUES(?,?,?,?)",
            (user_id, organization_id, _role(role), now),
        )


def revoke_user_sessions(user_id: str) -> None:
    with connection(write=True) as db:
        db.execute("DELETE FROM auth_sessions WHERE user_id=?", (user_id,))


def create_session(user_id: str) -> tuple[str, str]:
    token = secrets.token_urlsafe(32)
    csrf = secrets.token_urlsafe(32)
    now = time.time()
    with connection(write=True) as db:
        user = db.execute("SELECT status FROM users WHERE id=?", (user_id,)).fetchone()
        if not user or user["status"] != "active":
            raise InvalidCredentials("Authentication required")
        db.execute(
            "INSERT INTO auth_sessions(session_hash,user_id,csrf_hash,created_at,last_seen_at,expires_at) "
            "VALUES(?,?,?,?,?,?)",
            (_digest(token), user_id, _digest(csrf), now, now, now + SESSION_ABSOLUTE_SECONDS),
        )
    return token, csrf


def authenticate_session(token: Optional[str]) -> Optional[AuthenticatedSession]:
    if not token or not _TOKEN.fullmatch(token):
        return None
    now = time.time()
    with connection(write=True) as db:
        row = db.execute("""
            SELECT s.session_hash,s.csrf_hash,s.created_at,s.last_seen_at,s.expires_at,
                   u.id,u.email,u.display_name,u.status,
                   EXISTS(SELECT 1 FROM platform_admins p WHERE p.user_id=u.id) AS platform_admin
            FROM auth_sessions s JOIN users u ON u.id=s.user_id
            WHERE s.session_hash=? AND s.revoked_at IS NULL
        """, (_digest(token),)).fetchone()
        if not row or row["status"] != "active" or row["expires_at"] <= now or row["last_seen_at"] <= now - SESSION_IDLE_SECONDS:
            if row:
                db.execute("DELETE FROM auth_sessions WHERE session_hash=?", (row["session_hash"],))
            return None
        if now - row["last_seen_at"] >= SESSION_TOUCH_SECONDS:
            db.execute("UPDATE auth_sessions SET last_seen_at=? WHERE session_hash=?", (now, row["session_hash"]))
        return AuthenticatedSession(
            Principal(row["id"], row["email"], row["display_name"], bool(row["platform_admin"])),
            row["csrf_hash"],
        )


def csrf_token_valid(token: Optional[str], csrf: Optional[str]) -> bool:
    if not token or not csrf or not _TOKEN.fullmatch(token) or not _TOKEN.fullmatch(csrf):
        return False
    with connection() as db:
        row = db.execute("""
            SELECT s.csrf_hash,s.expires_at,s.last_seen_at,u.status
            FROM auth_sessions s JOIN users u ON u.id=s.user_id
            WHERE s.session_hash=? AND s.revoked_at IS NULL
        """, (_digest(token),)).fetchone()
    now = time.time()
    return bool(row and row["status"] == "active" and row["expires_at"] > now
                and row["last_seen_at"] > now - SESSION_IDLE_SECONDS
                and hmac.compare_digest(row["csrf_hash"], _digest(csrf)))


def revoke_session(token: Optional[str]) -> None:
    if not token or not _TOKEN.fullmatch(token):
        return
    with connection(write=True) as db:
        db.execute("DELETE FROM auth_sessions WHERE session_hash=?", (_digest(token),))


def _login_buckets(email: Optional[str], remote_address: str) -> tuple[Optional[str], str]:
    # Do not trust X-Forwarded-For here; use only the connection peer established by Uvicorn.
    account = _digest("email:" + email) if email else None
    peer = _digest("peer:" + remote_address[:200])
    return account, peer


def _bucket_retry_after(db: sqlite3.Connection, bucket: str, now: float, limit: int) -> int:
    """Count failed attempts and negative-timestamp reservations still being verified."""
    attempts = db.execute(
        "SELECT ABS(attempted_at) AS attempted_at FROM auth_attempts "
        "WHERE bucket_hash=? AND ABS(attempted_at)>? ORDER BY ABS(attempted_at)",
        (bucket, now - AUTH_WINDOW_SECONDS),
    ).fetchall()
    if len(attempts) < limit:
        return 0
    expirations_needed = len(attempts) - limit + 1
    retry_at = float(attempts[expirations_needed - 1]["attempted_at"]) + AUTH_WINDOW_SECONDS
    return max(1, math.ceil(retry_at - now))


def _finish_login_attempt(
    reservations: list[tuple[int, str]], account_bucket: Optional[str], now: float, outcome: str,
) -> None:
    with connection(write=True) as db:
        for row_id, bucket in reservations:
            if outcome == "failed":
                db.execute(
                    "UPDATE auth_attempts SET attempted_at=? WHERE rowid=? AND bucket_hash=?",
                    (now, row_id, bucket),
                )
            else:
                db.execute("DELETE FROM auth_attempts WHERE rowid=? AND bucket_hash=?", (row_id, bucket))
        if outcome != "success":
            return None
        if account_bucket:
            db.execute("DELETE FROM auth_attempts WHERE bucket_hash=? AND attempted_at>0", (account_bucket,))
        return None


def authenticate_credentials(email: str, password: str, remote_address: str) -> dict[str, str]:
    normalized = email.strip().lower()[:254] if isinstance(email, str) else ""
    valid_address = bool(_EMAIL.fullmatch(normalized))
    lookup_email = normalized if valid_address else "invalid-address"
    account_bucket, peer_bucket = _login_buckets(
        lookup_email if valid_address else None, remote_address or "unknown",
    )
    now = time.time()
    row_buckets = [bucket for bucket in (account_bucket, peer_bucket) if bucket]
    reservations: list[tuple[int, str]] = []
    with connection(write=True) as db:
        db.execute("DELETE FROM auth_attempts WHERE ABS(attempted_at)<?", (now - 24 * 60 * 60,))
        retry_after = max(
            _bucket_retry_after(db, account_bucket, now, AUTH_MAX_FAILURES) if account_bucket else 0,
            _bucket_retry_after(db, peer_bucket, now, AUTH_IP_MAX_FAILURES),
        )
        if retry_after:
            raise RateLimitExceeded(retry_after)
        row = db.execute(
            "SELECT id,email,display_name,password_hash,status FROM users WHERE email=? COLLATE NOCASE",
            (lookup_email,),
        ).fetchone()
        # Reserve a slot before Argon2 verification so parallel requests share the same limit.
        for bucket in row_buckets:
            cursor = db.execute(
                "INSERT INTO auth_attempts(bucket_hash,attempted_at) VALUES(?,?)", (bucket, -now),
            )
            reservations.append((int(cursor.lastrowid), bucket))
    try:
        with _LOGIN_HASH_LIMIT:
            encoded = row["password_hash"] if row else _DUMMY_HASH
            password_valid = verify_password(password, encoded)
    except BaseException:
        _finish_login_attempt(reservations, account_bucket, now, "abandoned")
        raise
    if not password_valid or not row or row["status"] != "active":
        _finish_login_attempt(reservations, account_bucket, now, "failed")
        raise InvalidCredentials("Invalid email or password")
    _finish_login_attempt(reservations, account_bucket, now, "success")
    with connection(write=True) as db:
        db.execute("UPDATE users SET last_login_at=?,updated_at=? WHERE id=?", (now, now, row["id"]))
        admin = db.execute("SELECT 1 FROM platform_admins WHERE user_id=?", (row["id"],)).fetchone()
    return {
        "id": row["id"], "email": row["email"], "display_name": row["display_name"],
        "is_platform_admin": bool(admin),
    }


def _password_change_bucket(user_id: str) -> str:
    return _digest("password-change:" + user_id)


def change_password(user_id: str, current_password: str, new_password: str, *,
                    request_id: Optional[str] = None) -> tuple[str, str]:
    """Change le mot de passe d'un compte authentifié (M02), avec limitation des échecs (M06-L09-SEC, SEC-B).

    Limitation par compte (jamais par adresse réseau, jamais partagée avec la connexion) : au plus
    `PASSWORD_CHANGE_MAX_FAILURES` échecs de vérification du mot de passe actuel sur `AUTH_WINDOW_SECONDS` glissantes,
    puis `RateLimitExceeded(retry_after)` jusqu'à ce que l'échec le plus ancien sorte de la fenêtre (aucun blocage
    permanent). Une place est réservée AVANT la vérification Argon2 (même mécanisme que la connexion), ce qui tient
    la limite entre sessions, fils et processus partageant la base. Une réussite efface le compteur du compte.
    Le contrat M02 est inchangé : toutes les sessions du compte sont supprimées, une nouvelle session est émise."""
    bucket = _password_change_bucket(user_id)
    now = time.time()
    with connection(write=True) as db:
        db.execute("DELETE FROM auth_attempts WHERE ABS(attempted_at)<?", (now - 24 * 60 * 60,))
        retry_after = _bucket_retry_after(db, bucket, now, PASSWORD_CHANGE_MAX_FAILURES)
        if retry_after:
            raise RateLimitExceeded(retry_after)
        row = db.execute("SELECT password_hash,status FROM users WHERE id=?", (user_id,)).fetchone()
        cursor = db.execute("INSERT INTO auth_attempts(bucket_hash,attempted_at) VALUES(?,?)", (bucket, -now))
        reservation = [(int(cursor.lastrowid), bucket)]
    try:
        with _LOGIN_HASH_LIMIT:
            valid = bool(row and row["status"] == "active"
                         and verify_password(current_password, row["password_hash"]))
            encoded_new = hash_password(new_password) if valid else None
    except BaseException:
        _finish_login_attempt(reservation, None, now, "abandoned")
        raise
    if not valid:
        _finish_login_attempt(reservation, None, now, "failed")
        raise InvalidCredentials("Current password is incorrect")
    try:
        with connection(write=True) as db:
            changed = db.execute(
                "UPDATE users SET password_hash=?,updated_at=? WHERE id=? AND status='active'",
                (encoded_new, time.time(), user_id),
            ).rowcount
            if changed == 1:
                db.execute("DELETE FROM auth_sessions WHERE user_id=?", (user_id,))
                _audit_tx(db, actor_id=user_id, action="auth.password_change", request_id=request_id,
                          resource_type="identity")
    except BaseException:
        # Rien n'a été appliqué (audit indisponible, base occupée) : la tentative n'est pas comptée comme un échec.
        _finish_login_attempt(reservation, None, now, "abandoned")
        raise
    if changed != 1:
        _finish_login_attempt(reservation, None, now, "abandoned")
        raise InvalidCredentials("Current password is incorrect")
    _finish_login_attempt(reservation, bucket, now, "success")
    return create_session(user_id)


def reset_user_password(email: str, password: str) -> str:
    normalized = normalize_email(email)
    encoded = hash_password(password)
    now = time.time()
    with connection(write=True) as db:
        row = db.execute("SELECT id FROM users WHERE email=? COLLATE NOCASE", (normalized,)).fetchone()
        if not row:
            raise WorkspaceNotVisible("User not found")
        db.execute("UPDATE users SET password_hash=?,updated_at=? WHERE id=?", (encoded, now, row["id"]))
        db.execute("DELETE FROM auth_sessions WHERE user_id=?", (row["id"],))
        _audit_tx(db, actor_id=None, action="auth.password_reset_console", resource_type="user",
                  resource_id=row["id"])
    return row["id"]


def memberships_for(user_id: str) -> list[dict[str, str]]:
    with connection() as db:
        rows = db.execute("""
            SELECT m.organization_id,o.name AS organization_name,m.role
            FROM memberships m JOIN organizations o ON o.id=m.organization_id
            WHERE m.user_id=? AND o.status='active'
            ORDER BY o.name COLLATE NOCASE
        """, (user_id,)).fetchall()
    return [dict(row) for row in rows]


def manageable_organizations(principal: Principal) -> list[dict[str, str]]:
    if principal.is_platform_admin:
        with connection() as db:
            rows = db.execute("SELECT id AS organization_id,name AS organization_name FROM organizations "
                              "WHERE status='active' ORDER BY name COLLATE NOCASE").fetchall()
        return [{**dict(row), "role": "org_admin"} for row in rows]
    return [membership for membership in memberships_for(principal.id) if membership["role"] == "org_admin"]


def _workspace_meta(slug: str, root: Optional[Path] = None) -> Optional[tuple[Path, dict[str, Any]]]:
    """Dossier et métadonnées d'un espace, avec les contrôles de `_workspace_path` (une seule lecture du fichier).

    Contrôles : identifiant valide ; ni le dossier ni `workspace.json` ne sont des liens ; le dossier résolu est un
    enfant direct de la racine résolue, le fichier un enfant direct du dossier résolu ; le fichier déclare ce même
    identifiant. `root` (racine déjà résolue) évite de la résoudre à chaque espace d'une liste ; le dossier n'est
    résolu qu'une fois (SEC-D)."""
    if not isinstance(slug, str) or not _WORKSPACE_SLUG.fullmatch(slug):
        return None
    if root is None:
        from src.workspace.store import workspaces_dir
        root = workspaces_dir().resolve()
    candidate = root / slug
    try:
        if candidate.is_symlink():
            return None
        resolved = candidate.resolve()
        if resolved.parent != root:
            return None
        marker = candidate / "workspace.json"
        if marker.is_symlink() or marker.resolve().parent != resolved or not marker.is_file():
            return None
        metadata = json.loads(marker.read_text(encoding="utf-8"))
        if metadata.get("slug") != slug:
            return None
    except (OSError, ValueError, TypeError):
        return None
    return resolved, metadata


def _workspace_path(slug: str) -> Optional[Path]:
    found = _workspace_meta(slug)
    return found[0] if found else None


def authorize_workspace(principal: Principal, slug: str, action: str = "read") -> dict[str, Any]:
    """Authorize both tenant membership and the exact workspace object before service access."""
    if action not in ACTION_ROLES:
        raise ValueError("Unknown workspace action")
    if slug == "demo":
        if action == "read" and principal.is_platform_admin:
            return {"organization_id": None, "role": "platform_admin", "workspace_slug": slug}
        raise WorkspaceNotVisible("Workspace not visible")
    if not _workspace_path(slug):
        raise WorkspaceNotVisible("Workspace not visible")
    with connection() as db:
        row = db.execute("""
            SELECT b.organization_id,m.role,o.status AS organization_status
            FROM workspace_bindings b
            JOIN memberships m ON m.organization_id=b.organization_id AND m.user_id=?
            JOIN organizations o ON o.id=b.organization_id
            JOIN users u ON u.id=m.user_id
            WHERE b.workspace_slug=? AND u.status='active'
        """, (principal.id, slug)).fetchone()
    if not row or row["organization_status"] != "active":
        raise WorkspaceNotVisible("Workspace not visible")
    if row["role"] not in ACTION_ROLES[action]:
        raise PermissionDenied("Workspace action is not permitted")
    return {"organization_id": row["organization_id"], "role": row["role"], "workspace_slug": slug}


def accessible_spaces(principal: Principal) -> list[dict[str, Any]]:
    """Espaces visibles : rattachés à une organisation active dont l'utilisateur actif est membre, et présents sur le
    disque avec des métadonnées valides (`_workspace_meta`, mêmes contrôles que l'autorisation).

    M06-L09-SEC (SEC-D, UX-76) : une seule requête SQL (le rôle vient de la jointure d'appartenance, au lieu d'une
    connexion par espace), une seule lecture de `workspace.json` par espace rattaché, aucun parcours des espaces non
    rattachés. Règles d'accès inchangées ; équivalence vérifiée contre l'ancienne implémentation
    (`tests/unit/test_m06_l09_sec_spaces.py`)."""
    with connection() as db:
        rows = db.execute("""
            SELECT b.workspace_slug,b.organization_id,o.name AS organization_name,m.role
            FROM workspace_bindings b
            JOIN memberships m ON m.organization_id=b.organization_id AND m.user_id=?
            JOIN organizations o ON o.id=b.organization_id
            JOIN users u ON u.id=m.user_id
            WHERE o.status='active' AND u.status='active'
        """, (principal.id,)).fetchall()
    from src.workspace.store import workspaces_dir
    root = workspaces_dir().resolve()
    visible = []
    for row in rows:
        slug = row["workspace_slug"]
        found = _workspace_meta(slug, root)
        if found is None:
            continue
        path, metadata = found
        visible.append({
            "id": slug,
            "name": metadata["name"],
            "kind": "workspace",
            "has_data": (path / "pipeline.yaml").exists(),
            "organization_id": row["organization_id"],
            "organization_name": row["organization_name"],
            "role": row["role"],
        })
    visible.sort(key=lambda item: (item["organization_name"].casefold(), item["name"].casefold()))
    if principal.is_platform_admin:
        visible.insert(0, {"id": "demo", "name": "Démo — données de référence", "kind": "demo"})
    return visible


def require_organization_admin(principal: Principal, organization_id: str) -> str:
    with connection() as db:
        row = db.execute("""
            SELECT m.role,o.status FROM memberships m JOIN organizations o ON o.id=m.organization_id
            JOIN users u ON u.id=m.user_id
            WHERE m.user_id=? AND m.organization_id=? AND u.status='active'
        """, (principal.id, organization_id)).fetchone()
    if principal.is_platform_admin:
        with connection() as db:
            org = db.execute("SELECT status FROM organizations WHERE id=?", (organization_id,)).fetchone()
        if org and org["status"] == "active":
            return "platform_admin"
    if not row or row["status"] != "active":
        raise WorkspaceNotVisible("Organization not visible")
    if row["role"] != "org_admin":
        raise PermissionDenied("Organization administration is not permitted")
    return row["role"]


def _require_organization_admin_tx(db: sqlite3.Connection, principal: Principal, organization_id: str) -> str:
    """Revérifie, DANS la transaction d'écriture `db` (BEGIN IMMEDIATE), que l'auteur peut administrer l'organisation
    (M06-L09-SEC, SEC-L09-D). Les écritures d'identité étant sérialisées par SQLite, un droit retiré et validé avant
    cette lecture est vu ; un droit retiré après attend la fin de cette transaction. Le rôle d'administrateur de
    plateforme est relu en base (jamais tiré de la session seule)."""
    org = db.execute("SELECT status FROM organizations WHERE id=?", (organization_id,)).fetchone()
    actor = db.execute("""
        SELECT u.status, EXISTS(SELECT 1 FROM platform_admins p WHERE p.user_id=u.id) AS platform_admin
        FROM users u WHERE u.id=?
    """, (principal.id,)).fetchone()
    if not actor or actor["status"] != "active":
        raise PermissionDenied("Organization administration is not permitted")
    if not org or org["status"] != "active":
        raise WorkspaceNotVisible("Organization not visible")
    if actor["platform_admin"]:
        return "platform_admin"
    row = db.execute("SELECT role FROM memberships WHERE user_id=? AND organization_id=?",
                     (principal.id, organization_id)).fetchone()
    if not row:
        raise WorkspaceNotVisible("Organization not visible")
    if row["role"] != "org_admin":
        raise PermissionDenied("Organization administration is not permitted")
    return row["role"]


def _require_platform_admin_tx(db: sqlite3.Connection, actor_id: str) -> None:
    row = db.execute("""
        SELECT 1 FROM platform_admins p JOIN users u ON u.id=p.user_id WHERE p.user_id=? AND u.status='active'
    """, (actor_id,)).fetchone()
    if row is None:
        raise PermissionDenied("Platform administrator role required")


def _audit_tx(db: sqlite3.Connection, **event: Any) -> None:
    """Audit d'une écriture administrative réussie, dans SA transaction : en cas d'échec, tout est annulé."""
    try:
        _insert_audit(db, result="success", **event)
    except sqlite3.Error as exc:
        raise AuditUnavailable("Audit event could not be recorded; nothing was applied") from exc


def create_workspace_binding(slug: str, organization_id: str, actor_id: str, *,
                             request_id: Optional[str] = None) -> None:
    if _workspace_path(slug) is None:
        raise WorkspaceNotVisible("Workspace not visible")
    now = time.time()
    with connection(write=True) as db:
        organization = db.execute("SELECT status FROM organizations WHERE id=?", (organization_id,)).fetchone()
        if not organization or organization["status"] != "active":
            raise WorkspaceNotVisible("Organization not visible")
        current = db.execute("SELECT organization_id FROM workspace_bindings WHERE workspace_slug=?", (slug,)).fetchone()
        if current:
            if current["organization_id"] == organization_id:
                return
            raise SecurityError("Workspace already has an organization assignment")
        db.execute(
            "INSERT INTO workspace_bindings(workspace_slug,organization_id,assigned_by,assigned_at) VALUES(?,?,?,?)",
            (slug, organization_id, actor_id, now),
        )
        _audit_tx(db, actor_id=actor_id, action="workspace.assign", request_id=request_id,
                  organization_id=organization_id, workspace_slug=slug, resource_type="workspace",
                  resource_id=slug, details={"state": "created"})


def workspace_slug_known(slug: str) -> bool:
    """Identifiant déjà utilisé, même par un espace supprimé : audit, files et vues y restent attachés, il n'est donc
    jamais redonné (C00, TRV-03). `demo` est réservé à l'espace de démonstration."""
    with connection() as db:
        return slug == "demo" or db.execute(
            "SELECT 1 FROM workspace_bindings WHERE workspace_slug=? UNION ALL "
            "SELECT 1 FROM audit_events WHERE workspace_slug=? LIMIT 1", (slug, slug)).fetchone() is not None


def if_unbound(slug: str, action) -> bool:
    """Exécute `action` seulement si l'espace n'est rattaché à personne ; aucun rattachement ne peut naître pendant."""
    with connection(write=True) as db:
        if db.execute("SELECT 1 FROM workspace_bindings WHERE workspace_slug=?", (slug,)).fetchone():
            return False
        action()
    return True


def release_workspace_binding(slug: str, organization_id: str, actor_id: str, *,
                              request_id: Optional[str] = None) -> None:
    """Retire le rattachement d'un espace supprimé et l'inscrit à l'audit, dans une seule transaction. Refusé si
    l'espace a changé d'organisation ou si l'auteur n'en est plus administrateur depuis l'autorisation."""
    with connection(write=True) as db:
        row = db.execute("""
            SELECT m.role FROM workspace_bindings b
            JOIN memberships m ON m.organization_id=b.organization_id AND m.user_id=?
            JOIN organizations o ON o.id=b.organization_id JOIN users u ON u.id=m.user_id
            WHERE b.workspace_slug=? AND b.organization_id=? AND o.status='active' AND u.status='active'
        """, (actor_id, slug, organization_id)).fetchone()
        if row is None:
            raise WorkspaceNotVisible("Workspace not visible")
        if row["role"] not in ACTION_ROLES["delete"]:
            raise PermissionDenied("Workspace action is not permitted")
        db.execute("DELETE FROM workspace_bindings WHERE workspace_slug=?", (slug,))
        _audit_tx(db, actor_id=actor_id, action="workspace.delete", request_id=request_id,
                  organization_id=organization_id, workspace_slug=slug, resource_type="workspace",
                  resource_id=slug, details={"state": "deleted"})


def workspace_deletion_recorded(slug: str) -> bool:
    """La suppression est-elle prouvée par l'audit (et le rattachement retiré) ?"""
    with connection() as db:
        return db.execute("""
            SELECT 1 FROM audit_events WHERE workspace_slug=? AND action='workspace.delete' AND result='success'
            AND NOT EXISTS (SELECT 1 FROM workspace_bindings WHERE workspace_slug=?) LIMIT 1
        """, (slug, slug)).fetchone() is not None


def assign_workspace(slug: str, organization_id: str, actor_id: str, *, reassign: bool = False,
                     request_id: Optional[str] = None) -> dict[str, Any]:
    """Rattache un espace à une organisation ; l'audit est écrit dans la MÊME transaction (M06-L09-SEC, SEC-A).

    Retourne `{"outcome": "created" | "reassigned" | "unchanged", "previous_organization_id": ...}`. Si
    l'événement d'audit ne peut pas être écrit, la transaction est annulée et `AuditUnavailable` est levée :
    aucun rattachement n'est appliqué sans sa trace. En cas de réaffectation, l'organisation de départ reçoit son
    propre événement (`transferred_out`), sans l'identifiant de l'organisation d'arrivée."""
    now = time.time()
    with connection(write=True) as db:
        # dans la transaction : une suppression concurrente renomme le dossier AVANT de retirer le rattachement
        if _workspace_path(slug) is None:
            raise WorkspaceNotVisible("Workspace not visible")
        organization = db.execute("SELECT status FROM organizations WHERE id=?", (organization_id,)).fetchone()
        if not organization or organization["status"] != "active":
            raise WorkspaceNotVisible("Organization not visible")
        current = db.execute("SELECT organization_id FROM workspace_bindings WHERE workspace_slug=?", (slug,)).fetchone()
        previous = current["organization_id"] if current else None
        if previous is not None and previous != organization_id and not reassign:
            raise SecurityError("Reassignment requires explicit confirmation")
        outcome = "unchanged" if previous == organization_id else "reassigned" if previous else "created"
        if outcome != "unchanged":
            db.execute("""
                INSERT INTO workspace_bindings(workspace_slug,organization_id,assigned_by,assigned_at)
                VALUES(?,?,?,?)
                ON CONFLICT(workspace_slug) DO UPDATE SET
                    organization_id=excluded.organization_id,
                    assigned_by=excluded.assigned_by,
                    assigned_at=excluded.assigned_at
            """, (slug, organization_id, actor_id, now))
        try:
            _insert_audit(db, actor_id=actor_id, action="workspace.assign", result="success", request_id=request_id,
                          organization_id=organization_id, workspace_slug=slug, resource_type="workspace",
                          resource_id=slug, details={"state": outcome})
            if outcome == "reassigned":
                _insert_audit(db, actor_id=actor_id, action="workspace.assign", result="success",
                              request_id=request_id, organization_id=previous, workspace_slug=slug,
                              resource_type="workspace", resource_id=slug, details={"state": "transferred_out"})
        except sqlite3.Error as exc:
            raise AuditUnavailable("Audit event could not be recorded; nothing was applied") from exc
    return {"outcome": outcome, "previous_organization_id": previous}


def create_invitation(principal: Principal, organization_id: str, email: str, role: str, *,
                      request_id: Optional[str] = None) -> tuple[str, float]:
    """Crée une invitation. Droit contrôlé avant (réponse rapide) PUIS revérifié dans la transaction d'écriture
    (SEC-L09-D) ; audit `membership.invitation_create` dans la même transaction (SEC-L09-E), identifié par
    l'identifiant public de l'invitation (jamais le jeton ni son empreinte)."""
    role = _role(role)
    normalized = normalize_email(email)
    require_organization_admin(principal, organization_id)
    now = time.time()
    token = secrets.token_urlsafe(32)
    with connection(write=True) as db:
        _require_organization_admin_tx(db, principal, organization_id)
        user = db.execute("SELECT id FROM users WHERE email=? COLLATE NOCASE", (normalized,)).fetchone()
        if user and db.execute(
            "SELECT 1 FROM memberships WHERE user_id=? AND organization_id=?", (user["id"], organization_id)
        ).fetchone():
            raise SecurityError("User is already a member of this organization")
        db.execute("""
            INSERT INTO invitations(token_hash,organization_id,email,role,created_by,created_at,expires_at)
            VALUES(?,?,?,?,?,?,?)
        """, (_digest(token), organization_id, normalized, role, principal.id, now,
              now + INVITATION_TTL_SECONDS))
        _audit_tx(db, actor_id=principal.id, action="membership.invitation_create", request_id=request_id,
                  organization_id=organization_id, resource_type="invitation",
                  resource_id=invitation_public_id(_digest(token)), details={"role": role})
    return token, now + INVITATION_TTL_SECONDS


def accept_invitation(token: str, display_name: str, password: Optional[str],
                      principal: Optional[Principal] = None, *, request_id: Optional[str] = None) -> dict[str, Any]:
    if not isinstance(token, str) or not _TOKEN.fullmatch(token):
        raise InvalidInvitation("Invitation is invalid or expired")
    now = time.time()
    with connection() as db:
        invitation = db.execute("""
            SELECT i.organization_id,i.email,i.role,i.expires_at,i.accepted_at,o.status AS organization_status,
                   EXISTS(SELECT 1 FROM invitation_revocations r WHERE r.token_hash=i.token_hash) AS revoked
            FROM invitations i JOIN organizations o ON o.id=i.organization_id
            WHERE i.token_hash=?
        """, (_digest(token),)).fetchone()
        if not invitation or invitation["accepted_at"] is not None or invitation["expires_at"] <= now \
                or invitation["organization_status"] != "active" or invitation["revoked"]:
            raise InvalidInvitation("Invitation is invalid or expired")
        existing = db.execute("SELECT id,status FROM users WHERE email=? COLLATE NOCASE",
                              (invitation["email"],)).fetchone()
    if existing:
        if not principal or principal.id != existing["id"] or existing["status"] != "active":
            raise InvitationRequiresSignIn("Sign in with the invited account to accept this invitation")
        user_id = existing["id"]
        encoded = None
        name = None
    else:
        if principal:
            raise InvalidInvitation("Invitation is invalid or expired")
        encoded = hash_password(password or "")
        name = _clean_label(display_name)
        user_id = str(uuid.uuid4())
    with connection(write=True) as db:
        # Même transaction d'écriture (BEGIN IMMEDIATE) que la révocation : l'une des deux l'emporte, jamais les deux.
        current = db.execute("""
            SELECT i.accepted_at,i.expires_at,
                   EXISTS(SELECT 1 FROM invitation_revocations r WHERE r.token_hash=i.token_hash) AS revoked
            FROM invitations i WHERE i.token_hash=?
        """, (_digest(token),)).fetchone()
        if not current or current["accepted_at"] is not None or current["expires_at"] <= time.time() \
                or current["revoked"]:
            raise InvalidInvitation("Invitation is invalid or expired")
        org = db.execute("SELECT status FROM organizations WHERE id=?", (invitation["organization_id"],)).fetchone()
        if not org or org["status"] != "active":
            raise InvalidInvitation("Invitation is invalid or expired")
        if encoded is not None:
            db.execute("""
                INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?)
            """, (user_id, invitation["email"], name, encoded, "active", now, now))
        if db.execute("SELECT 1 FROM memberships WHERE user_id=? AND organization_id=?",
                      (user_id, invitation["organization_id"])).fetchone():
            raise InvalidInvitation("Invitation is invalid or expired")
        db.execute("INSERT INTO memberships(user_id,organization_id,role,created_at) VALUES(?,?,?,?)",
                   (user_id, invitation["organization_id"], invitation["role"], now))
        db.execute("UPDATE invitations SET accepted_at=?,accepted_user_id=? WHERE token_hash=?",
                   (now, user_id, _digest(token)))
        _audit_tx(db, actor_id=user_id, action="auth.invitation_accept", request_id=request_id,
                  organization_id=invitation["organization_id"], resource_type="invitation",
                  resource_id=invitation_public_id(_digest(token)), details={"role": invitation["role"]})
        user = db.execute("SELECT id,email,display_name FROM users WHERE id=?", (user_id,)).fetchone()
    return {"user": dict(user), "organization_id": invitation["organization_id"]}


def invitation_public_id(token_hash: str) -> str:
    """Identifiant d'affichage d'une invitation : dérivé à sens unique de l'empreinte, qui n'est jamais exposée.
    Calculable pour les invitations historiques, sans colonne ajoutée."""
    return _digest("invitation-id:" + token_hash)[:24]


def invitation_state(row: Any, now: float) -> str:
    if row["accepted_at"] is not None:
        return "accepted"
    if row["revoked_at"] is not None:
        return "revoked"
    return "expired" if row["expires_at"] <= now else "pending"


def revoke_invitation(principal: Principal, organization_id: str, invitation_id: str, *,
                      request_id: Optional[str] = None) -> dict[str, Any]:
    """Révoque une invitation encore valable et non utilisée (M06-L09-SEC, SEC-C).

    Droits : administrateur de l'organisation (ou de la plateforme). Invitation inconnue ou d'une autre organisation :
    `WorkspaceNotVisible` (404, rien n'est révélé). Acceptée, expirée ou déjà révoquée : `InvitationNotPending`.
    La révocation, son audit et la vérification de l'état sont faits dans une seule transaction d'écriture, sérialisée
    avec l'acceptation : l'état final est unique. L'invitation est conservée (historique) ; aucun compte ni accès
    existant n'est touché."""
    require_organization_admin(principal, organization_id)
    if not isinstance(invitation_id, str) or not re.fullmatch(r"[0-9a-f]{24}", invitation_id):
        raise WorkspaceNotVisible("Invitation not found")
    now = time.time()
    with connection(write=True) as db:
        # Rôle revérifié DANS la transaction d'écriture : un rôle retiré pendant l'action est refusé.
        _require_organization_admin_tx(db, principal, organization_id)
        rows = db.execute("""
            SELECT i.token_hash,i.email,i.role,i.expires_at,i.accepted_at,r.revoked_at
            FROM invitations i LEFT JOIN invitation_revocations r ON r.token_hash=i.token_hash
            WHERE i.organization_id=?
        """, (organization_id,)).fetchall()
        row = next((r for r in rows if invitation_public_id(r["token_hash"]) == invitation_id), None)
        if row is None:
            raise WorkspaceNotVisible("Invitation not found")
        state = invitation_state(row, now)
        if state != "pending":
            raise InvitationNotPending(state)
        db.execute("INSERT INTO invitation_revocations(token_hash,revoked_at,revoked_by) VALUES(?,?,?)",
                   (row["token_hash"], now, principal.id))
        try:
            _insert_audit(db, actor_id=principal.id, action="membership.invitation_revoke", result="success",
                          request_id=request_id, organization_id=organization_id, resource_type="invitation",
                          resource_id=invitation_id, details={"role": row["role"], "state": "revoked"})
        except sqlite3.Error as exc:
            raise AuditUnavailable("Audit event could not be recorded; nothing was applied") from exc
    return {"id": invitation_id, "email": row["email"], "role": row["role"], "status": "revoked", "revoked_at": now}


def organization_members(principal: Principal, organization_id: str) -> list[dict[str, Any]]:
    require_organization_admin(principal, organization_id)
    with connection() as db:
        rows = db.execute("""
            SELECT u.id,u.email,u.display_name,u.status,m.role,m.created_at
            FROM memberships m JOIN users u ON u.id=m.user_id
            WHERE m.organization_id=? ORDER BY u.email COLLATE NOCASE
        """, (organization_id,)).fetchall()
    return [dict(row) for row in rows]


def change_membership(principal: Principal, organization_id: str, user_id: str,
                      role: Optional[str] = None, *, remove: bool = False,
                      request_id: Optional[str] = None) -> None:
    """Change le rôle d'un membre ou retire son accès. Droit de l'auteur contrôlé avant puis revérifié dans la
    transaction d'écriture (SEC-L09-D), règle du dernier administrateur dans la même transaction (M02), audit
    `membership.role_change` / `membership.revoke` dans la même transaction (SEC-L09-E)."""
    require_organization_admin(principal, organization_id)
    if not remove and role is None:
        raise ValueError("A role is required")
    if role is not None:
        role = _role(role)
        if ROLE_RANK[role] > ROLE_RANK["org_admin"]:
            raise PermissionDenied("Cannot grant a role above your own")
    with connection(write=True) as db:
        _require_organization_admin_tx(db, principal, organization_id)
        target = db.execute("""
            SELECT m.role,u.status FROM memberships m JOIN users u ON u.id=m.user_id
            WHERE m.organization_id=? AND m.user_id=?
        """, (organization_id, user_id)).fetchone()
        if not target:
            raise WorkspaceNotVisible("Membership not found")
        next_role = None if remove else role
        removing_admin = target["role"] == "org_admin" and (remove or next_role != "org_admin")
        if removing_admin:
            count = db.execute("""
                SELECT COUNT(*) FROM memberships m JOIN users u ON u.id=m.user_id
                WHERE m.organization_id=? AND m.role='org_admin' AND u.status='active'
            """, (organization_id,)).fetchone()[0]
            if count <= 1:
                raise SecurityError("An organization must retain at least one active administrator")
        if remove:
            db.execute("DELETE FROM memberships WHERE organization_id=? AND user_id=?", (organization_id, user_id))
        else:
            db.execute("UPDATE memberships SET role=? WHERE organization_id=? AND user_id=?",
                       (next_role, organization_id, user_id))
        db.execute("DELETE FROM auth_sessions WHERE user_id=?", (user_id,))
        if remove:
            _audit_tx(db, actor_id=principal.id, action="membership.revoke", request_id=request_id,
                      organization_id=organization_id, resource_type="membership", resource_id=user_id)
        else:
            _audit_tx(db, actor_id=principal.id, action="membership.role_change", request_id=request_id,
                      organization_id=organization_id, resource_type="membership", resource_id=user_id,
                      details={"role": next_role})


def disable_user(user_id: str, *, actor_id: Optional[str] = None, request_id: Optional[str] = None) -> None:
    """Désactive un compte et ferme ses sessions. Avec `actor_id` (route HTTP) : rôle d'administrateur de plateforme
    revérifié et audit `user.disable` dans la même transaction (SEC-L09-E)."""
    now = time.time()
    with connection(write=True) as db:
        if actor_id is not None:
            _require_platform_admin_tx(db, actor_id)
        changed = db.execute("UPDATE users SET status='disabled',updated_at=? WHERE id=?", (now, user_id)).rowcount
        if not changed:
            raise WorkspaceNotVisible("User not found")
        db.execute("DELETE FROM auth_sessions WHERE user_id=?", (user_id,))
        if actor_id is not None:
            _audit_tx(db, actor_id=actor_id, action="user.disable", request_id=request_id,
                      resource_type="user", resource_id=user_id)


def _insert_audit(db: sqlite3.Connection, *, actor_id: Optional[str], action: str, result: str,
                  request_id: Optional[str] = None, organization_id: Optional[str] = None,
                  workspace_slug: Optional[str] = None, resource_type: str = "http",
                  resource_id: Optional[str] = None, reason_code: Optional[str] = None,
                  details: Optional[dict[str, Any]] = None) -> None:
    """Écrit un événement d'audit dans la transaction `db` de l'appelant (atomicité avec l'action tracée)."""
    allowed_details = {k: str(v)[:80] for k, v in (details or {}).items()
                       if k in {"role", "state", "status"} and v is not None}
    db.execute("""
        INSERT INTO audit_events(
            event_id,occurred_at,request_id,actor_id,organization_id,workspace_slug,
            action,resource_type,resource_id,result,reason_code,details_json
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
    """, (str(uuid.uuid4()), time.time(), request_id, actor_id, organization_id,
          workspace_slug, action[:200], resource_type[:80], resource_id[:100] if resource_id else None,
          result, reason_code[:80] if reason_code else None,
          json.dumps(allowed_details, sort_keys=True, separators=(",", ":"))))


def audit_event(*, actor_id: Optional[str], action: str, result: str,
                request_id: Optional[str] = None, organization_id: Optional[str] = None,
                workspace_slug: Optional[str] = None, resource_type: str = "http",
                resource_id: Optional[str] = None, reason_code: Optional[str] = None,
                details: Optional[dict[str, Any]] = None) -> None:
    with connection(write=True) as db:
        _insert_audit(db, actor_id=actor_id, action=action, result=result, request_id=request_id,
                      organization_id=organization_id, workspace_slug=workspace_slug,
                      resource_type=resource_type, resource_id=resource_id, reason_code=reason_code,
                      details=details)


def audit_events(principal: Principal, organization_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    require_organization_admin(principal, organization_id)
    limit = max(1, min(int(limit), 500))
    with connection() as db:
        rows = db.execute("""
            SELECT event_id,occurred_at,request_id,actor_id,organization_id,workspace_slug,
                   action,resource_type,resource_id,result,reason_code,details_json
            FROM audit_events WHERE organization_id=? ORDER BY occurred_at DESC LIMIT ?
        """, (organization_id, limit)).fetchall()
    return [{**{k: row[k] for k in row.keys() if k != "details_json"},
             "details": json.loads(row["details_json"])} for row in rows]


def _workspace_slugs_for_org(db: sqlite3.Connection, organization_id: str) -> list[str]:
    rows = db.execute("SELECT workspace_slug FROM workspace_bindings WHERE organization_id=?",
                      (organization_id,)).fetchall()
    return [row["workspace_slug"] for row in rows]


def organization_storage_usage(organization_id: str) -> int:
    """Count regular files without following symlinks, bounded against pathological trees."""
    from src.workspace.store import workspaces_dir
    root = workspaces_dir().resolve()
    with connection() as db:
        slugs = _workspace_slugs_for_org(db, organization_id)
    total = 0
    visited = 0
    for slug in slugs:
        base = _workspace_path(slug)
        if base is None:
            continue
        stack = [base]
        while stack:
            directory = stack.pop()
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        visited += 1
                        if visited > 1_000_000:
                            raise StorageQuotaExceeded("Storage usage cannot be safely calculated")
                        try:
                            if entry.is_symlink():
                                continue
                            if entry.is_dir(follow_symlinks=False):
                                stack.append(Path(entry.path))
                            elif entry.is_file(follow_symlinks=False):
                                resolved = Path(entry.path).resolve()
                                resolved.relative_to(root)
                                total += entry.stat(follow_symlinks=False).st_size
                        except (OSError, ValueError):
                            continue
            except OSError as exc:
                raise StorageQuotaExceeded("Storage usage cannot be safely calculated") from exc
    return total


def enforce_storage_quota(organization_id: str, incoming_bytes: int) -> None:
    try:
        limit = int(os.environ.get("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES", str(20 * 1024 ** 3)))
    except ValueError as exc:
        raise RuntimeError("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES must be an integer") from exc
    if not 1 <= limit <= 10 * 1024 ** 4:
        raise RuntimeError("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES must be between 1 and 10 TiB")
    if incoming_bytes < 0 or organization_storage_usage(organization_id) + incoming_bytes > limit:
        raise StorageQuotaExceeded("Organization storage quota exceeded")


def register_training_context(job_id: str, principal: Principal, organization_id: str, workspace_slug: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9-]{1,100}", job_id):
        raise ValueError("Invalid training job id")
    result = authorize_workspace(principal, workspace_slug, "train")
    if result["organization_id"] != organization_id:
        raise WorkspaceNotVisible("Workspace not visible")
    with connection(write=True) as db:
        db.execute("""
            INSERT INTO training_contexts(job_id,user_id,organization_id,workspace_slug,submitted_at)
            VALUES(?,?,?,?,?)
        """, (job_id, principal.id, organization_id, workspace_slug, time.time()))


def training_context_organization(job_id: Optional[str]) -> Optional[str]:
    """Organisation enregistrée à la soumission de la tâche (lecture seule), ou None si inconnue."""
    if not job_id or not re.fullmatch(r"[A-Za-z0-9-]{1,100}", job_id):
        return None
    with connection() as db:
        row = db.execute("SELECT organization_id FROM training_contexts WHERE job_id=?", (job_id,)).fetchone()
    return row["organization_id"] if row else None


def training_context_required() -> bool:
    mode = os.environ.get("HORIZON_ENV", "production").strip().lower()
    value = os.environ.get("HORIZON_ENFORCE_TRAINING_CONTEXT", "1")
    if value not in ("0", "1"):
        raise RuntimeError("HORIZON_ENFORCE_TRAINING_CONTEXT must be 0 or 1")
    if value == "0" and mode not in ("test", "development"):
        raise RuntimeError("Unscoped training is allowed only in test or development mode")
    return value == "1"


def assert_training_authorized(job_id: Optional[str], config_path: Path) -> None:
    if not training_context_required():
        return
    if not job_id or not re.fullmatch(r"[A-Za-z0-9-]{1,100}", job_id):
        raise TrainingAuthorizationRevoked("Training authorization context is unavailable")
    from src.workspace.paths import workspace_root_for_config
    from src.workspace.store import workspaces_dir
    root = workspaces_dir().resolve()
    workspace_root = workspace_root_for_config(Path(config_path))
    if workspace_root is None or workspace_root.is_symlink() or workspace_root.parent != root:
        raise TrainingAuthorizationRevoked("Training authorization context is unavailable")
    slug = workspace_root.name
    if _workspace_path(slug) != workspace_root:
        raise TrainingAuthorizationRevoked("Training authorization context is unavailable")
    with connection() as db:
        row = db.execute("""
            SELECT t.user_id,t.organization_id,t.workspace_slug,u.status AS user_status,
                   o.status AS organization_status,m.role,b.organization_id AS current_organization_id
            FROM training_contexts t
            JOIN users u ON u.id=t.user_id
            JOIN organizations o ON o.id=t.organization_id
            JOIN memberships m ON m.user_id=t.user_id AND m.organization_id=t.organization_id
            JOIN workspace_bindings b ON b.workspace_slug=t.workspace_slug
            WHERE t.job_id=?
        """, (job_id,)).fetchone()
    if (not row or row["workspace_slug"] != slug or row["user_status"] != "active"
            or row["organization_status"] != "active"
            or row["current_organization_id"] != row["organization_id"]
            or row["role"] not in ACTION_ROLES["train"]):
        raise TrainingAuthorizationRevoked("Training authorization was revoked")


@contextmanager
def training_publication_lease(job_id: Optional[str], config_path: Path):
    """Serialize membership revocation with the final model publication boundary."""
    if not training_context_required():
        yield
        return
    if not job_id or not re.fullmatch(r"[A-Za-z0-9-]{1,100}", job_id):
        raise TrainingAuthorizationRevoked("Training authorization context is unavailable")
    from src.workspace.paths import workspace_root_for_config
    from src.workspace.store import workspaces_dir
    root = workspaces_dir().resolve()
    workspace_root = workspace_root_for_config(Path(config_path))
    if workspace_root is None or workspace_root.parent != root or _workspace_path(workspace_root.name) != workspace_root:
        raise TrainingAuthorizationRevoked("Training authorization context is unavailable")
    db = _open(database_path())
    try:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("""
            SELECT t.workspace_slug,t.organization_id,u.status AS user_status,o.status AS organization_status,
                   m.role,b.organization_id AS current_organization_id
            FROM training_contexts t
            JOIN users u ON u.id=t.user_id
            JOIN organizations o ON o.id=t.organization_id
            JOIN memberships m ON m.user_id=t.user_id AND m.organization_id=t.organization_id
            JOIN workspace_bindings b ON b.workspace_slug=t.workspace_slug
            WHERE t.job_id=?
        """, (job_id,)).fetchone()
        if (not row or row["workspace_slug"] != workspace_root.name or row["user_status"] != "active"
                or row["organization_status"] != "active"
                or row["current_organization_id"] != row["organization_id"]
                or row["role"] not in ACTION_ROLES["train"]):
            raise TrainingAuthorizationRevoked("Training authorization was revoked")
        yield
        db.commit()
    except BaseException:
        db.rollback()
        raise
    finally:
        db.close()


def validate_production_security_config() -> None:
    mode = os.environ.get("HORIZON_ENV", "production").strip().lower()
    secure_cookie = os.environ.get("HORIZON_COOKIE_SECURE", "1")
    if secure_cookie not in ("0", "1"):
        raise RuntimeError("HORIZON_COOKIE_SECURE must be 0 or 1")
    if mode == "production" and secure_cookie != "1":
        raise RuntimeError("Secure cookies are mandatory in production")
    if mode == "production" and not os.environ.get("HORIZON_ALLOWED_HOSTS", "").strip():
        raise RuntimeError("HORIZON_ALLOWED_HOSTS is required in production")
    training_context_required()


def is_secure_cookie() -> bool:
    return os.environ.get("HORIZON_COOKIE_SECURE", "1") == "1"


def trusted_hosts() -> Optional[list[str]]:
    raw = os.environ.get("HORIZON_ALLOWED_HOSTS", "").strip()
    if not raw:
        return None
    hosts = [host.strip() for host in raw.split(",") if host.strip()]
    if not hosts or "*" in hosts:
        raise RuntimeError("HORIZON_ALLOWED_HOSTS must be an explicit comma-separated allowlist")
    return hosts
