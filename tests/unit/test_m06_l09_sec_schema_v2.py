"""M06-L09-SEC finalisation (A5) : schéma d'identité v2 vérifié sur copies synthétiques.

Installation neuve, migration v1 → v2 d'une base peuplée, redémarrage, nouvelle tentative, interruption pendant la
migration, conservation des comptes / organisations / invitations, intégrité, restauration d'une sauvegarde v1 et
application antérieure face à une base v2. Aucune base réelle : chaque test crée sa base dans `tmp_path`."""
import hashlib
import secrets
from contextlib import contextmanager
import sqlite3
import time

import pytest

PASS = secrets.token_urlsafe(20)
V1_TABLES = {"users", "organizations", "memberships", "platform_admins", "workspace_bindings", "auth_sessions",
             "invitations", "auth_attempts", "audit_events", "training_contexts"}


@pytest.fixture
def db_env(tmp_path, monkeypatch):
    from src.security import auth
    path = tmp_path / "identite.sqlite"
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(path))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "ws"))
    yield auth, path
    auth._INITIALIZED.discard(str(path.resolve()))


@contextmanager
def _raw(path):
    """Connexion SQLite brute validée PUIS fermée (sous Windows, un fichier ouvert ne peut pas être remplacé)."""
    con = sqlite3.connect(path)
    try:
        with con:
            yield con
    finally:
        con.close()


def _restart(auth, path):
    """Simule un redémarrage du processus : la base est relue et l'initialisation rejouée."""
    auth._INITIALIZED.discard(str(path.resolve()))
    auth.initialize_database()


def _tables(path):
    with _raw(path) as raw:
        return {r[0] for r in raw.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _version(path):
    with _raw(path) as raw:
        return raw.execute("PRAGMA user_version").fetchone()[0]


def _fingerprint(path, tables=V1_TABLES):
    """Empreinte du contenu des tables v1 (toutes les lignes, ordre stable)."""
    h = hashlib.sha256()
    with _raw(path) as raw:
        for t in sorted(tables):
            for row in sorted(map(repr, raw.execute(f"SELECT * FROM {t}").fetchall())):
                h.update(f"{t}|{row}\n".encode())
    return h.hexdigest()


def _integrity(path):
    with _raw(path) as raw:
        return (raw.execute("PRAGMA integrity_check").fetchone()[0], raw.execute("PRAGMA foreign_key_check").fetchall())


def _to_v1(auth, path):
    """Ramène la base à l'état v1 exact : la v2 n'ajoute que `invitation_revocations` (vérifié contre le code v1 au
    SHA 7ed6d66, voir MIGRATION_IDENTITE_V2.md §2)."""
    with _raw(path) as raw:
        assert raw.execute("SELECT COUNT(*) FROM invitation_revocations").fetchone()[0] == 0
        raw.execute("DROP TABLE invitation_revocations")
        raw.execute("PRAGMA user_version=1")
    auth._INITIALIZED.discard(str(path.resolve()))


def _populate(auth):
    """Base v1 peuplée : plateforme, 2 organisations, membres, invitations en attente / acceptée / expirée,
    session, rattachement, audit, tentatives."""
    uid = auth.create_initial_platform_admin("root@example.invalid", "Racine", PASS)
    root = auth.Principal(uid, "root@example.invalid", "Racine", True)
    o1, o2 = auth.create_organization("Organisation une"), auth.create_organization("Organisation deux")
    tok, _ = auth.create_invitation(root, o1, "membre@example.invalid", "analyst")
    auth.accept_invitation(tok, "Membre", PASS)
    pending, _ = auth.create_invitation(root, o1, "attente@example.invalid", "viewer")
    other, _ = auth.create_invitation(root, o2, "autre@example.invalid", "org_admin")
    expired, _ = auth.create_invitation(root, o2, "expiree@example.invalid", "viewer")
    with auth.connection(write=True) as db:
        db.execute("UPDATE invitations SET expires_at=? WHERE email='expiree@example.invalid'", (time.time() - 10,))
        db.execute("INSERT INTO workspace_bindings(workspace_slug,organization_id,assigned_by,assigned_at) "
                   "VALUES('espace-synthetique',?,?,?)", (o1, uid, time.time()))
    auth.create_session(uid)
    auth.audit_event(actor_id=uid, action="qa.synthetic", result="success", organization_id=o1)
    return {"root": root, "o1": o1, "o2": o2, "pending": pending, "other": other, "expired": expired}


def test_fresh_install_is_v2_and_intact(db_env):
    auth, path = db_env
    auth.initialize_database()
    assert _version(path) == 2
    assert V1_TABLES | {"invitation_revocations"} <= _tables(path)
    assert _integrity(path) == ("ok", [])


def test_migration_v1_to_v2_preserves_everything(db_env):
    auth, path = db_env
    auth.initialize_database()
    w = _populate(auth)
    _to_v1(auth, path)
    before = _fingerprint(path)
    assert _version(path) == 1 and "invitation_revocations" not in _tables(path)
    _restart(auth, path)                                                  # migration au démarrage
    assert _version(path) == 2 and "invitation_revocations" in _tables(path)
    assert _fingerprint(path) == before                                   # comptes, organisations, invitations…
    assert _integrity(path) == ("ok", [])
    # Invitations historiques : en attente utilisable, autre révocable, expirée refusée.
    assert auth.accept_invitation(w["pending"], "Attente", PASS)["organization_id"] == w["o1"]
    with auth.connection() as db:
        th = db.execute("SELECT token_hash FROM invitations WHERE email='autre@example.invalid'").fetchone()[0]
    auth.revoke_invitation(w["root"], w["o2"], auth.invitation_public_id(th))
    with pytest.raises(auth.InvalidInvitation):
        auth.accept_invitation(w["other"], "Autre", PASS)
    with pytest.raises(auth.InvalidInvitation):
        auth.accept_invitation(w["expired"], "Expirée", PASS)


def test_restart_and_repeated_migration_are_idempotent(db_env):
    auth, path = db_env
    auth.initialize_database()
    w = _populate(auth)
    with auth.connection() as db:
        th = db.execute("SELECT token_hash FROM invitations WHERE email='autre@example.invalid'").fetchone()[0]
    auth.revoke_invitation(w["root"], w["o2"], auth.invitation_public_id(th))
    full = V1_TABLES | {"invitation_revocations"}
    ref = _fingerprint(path, full)
    for _ in range(3):
        _restart(auth, path)
        assert _version(path) == 2 and _fingerprint(path, full) == ref
    # Nouvelle tentative après un marqueur de version revenu à 1 alors que la table existe (reprise manuelle) :
    # la migration est rejouée sans rien perdre, la révocation est conservée.
    with _raw(path) as raw:
        raw.execute("PRAGMA user_version=1")
    _restart(auth, path)
    assert _version(path) == 2 and _fingerprint(path, full) == ref
    with pytest.raises(auth.InvalidInvitation):
        auth.accept_invitation(w["other"], "Autre", PASS)


class _FailingConnection:
    """Connexion qui échoue au moment d'écrire le numéro de version : simule une interruption de la migration
    après la création de la nouvelle table, avant la validation."""

    def __init__(self, inner):
        self._inner = inner

    def execute(self, sql, *args):
        if sql.strip().upper().startswith("PRAGMA USER_VERSION=") and sql.strip().endswith("2"):
            raise sqlite3.OperationalError("interruption simulée de la migration")
        return self._inner.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def test_interrupted_migration_leaves_v1_intact_then_succeeds(db_env, monkeypatch):
    auth, path = db_env
    auth.initialize_database()
    _populate(auth)
    _to_v1(auth, path)
    before = _fingerprint(path)
    real_open = auth._open
    monkeypatch.setattr(auth, "_open", lambda p: _FailingConnection(real_open(p)))
    with pytest.raises(sqlite3.OperationalError, match="interruption"):
        auth.initialize_database()
    monkeypatch.setattr(auth, "_open", real_open)
    # Transaction annulée : ni table partielle ni numéro de version ; données v1 intactes.
    assert _version(path) == 1 and "invitation_revocations" not in _tables(path)
    assert _fingerprint(path) == before and _integrity(path) == ("ok", [])
    assert str(path.resolve()) not in auth._INITIALIZED                  # pas considérée comme prête
    auth.initialize_database()
    assert _version(path) == 2 and _fingerprint(path) == before


def test_restoring_v1_backup_loses_later_changes_explicitly(db_env, tmp_path):
    """Conséquence documentée d'une restauration ancienne : tout ce qui suit la sauvegarde est perdu, y compris
    les révocations (un lien révoqué redevient utilisable s'il n'a pas expiré) et les changements de rôle."""
    auth, path = db_env
    auth.initialize_database()
    w = _populate(auth)
    _to_v1(auth, path)
    backup = tmp_path / "sauvegarde_v1.sqlite"
    with _raw(path) as src, _raw(backup) as dst:
        src.backup(dst)                                                    # sauvegarde cohérente (API SQLite)
    _restart(auth, path)                                                   # migration v2
    with auth.connection() as db:
        th = db.execute("SELECT token_hash FROM invitations WHERE email='autre@example.invalid'").fetchone()[0]
        member = db.execute("SELECT id FROM users WHERE email='membre@example.invalid'").fetchone()[0]
    auth.revoke_invitation(w["root"], w["o2"], auth.invitation_public_id(th))
    auth.change_membership(w["root"], w["o1"], member, "viewer")
    # Restauration (processus arrêté) : la copie v1 remplace la base ; l'application v2 la migre au démarrage.
    path.unlink()
    for suffix in ("-wal", "-shm"):
        p = path.with_name(path.name + suffix)
        if p.exists():
            p.unlink()
    with _raw(backup) as src, _raw(path) as dst:
        src.backup(dst)
    _restart(auth, path)
    assert _version(path) == 2 and _integrity(path) == ("ok", [])
    with auth.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM invitation_revocations").fetchone()[0] == 0   # révocation perdue
        assert db.execute("SELECT role FROM memberships WHERE user_id=? AND organization_id=?",
                          (member, w["o1"])).fetchone()[0] == "analyst"                     # rôle d'avant
    assert auth.accept_invitation(w["other"], "Autre", PASS)["organization_id"] == w["o2"]  # lien revenu utilisable


def test_older_application_refuses_v2_database(db_env, monkeypatch):
    auth, path = db_env
    auth.initialize_database()
    auth._INITIALIZED.discard(str(path.resolve()))
    monkeypatch.setattr(auth, "DB_SCHEMA_VERSION", 1)                     # application antérieure (v1)
    with pytest.raises(RuntimeError, match="newer"):
        auth.initialize_database()
    assert _version(path) == 2
