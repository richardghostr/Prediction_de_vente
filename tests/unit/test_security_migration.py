import os
import sqlite3
import stat

from src.security.migrate import _restore, _snapshot


def test_security_snapshot_preserves_database_and_restricts_permissions(tmp_path):
    source = tmp_path / "security.sqlite"
    snapshot = tmp_path / "backups" / "before-migration.sqlite"
    with sqlite3.connect(source) as db:
        db.execute("CREATE TABLE identities(id TEXT PRIMARY KEY)")
        db.execute("INSERT INTO identities VALUES('synthetic-user')")

    _snapshot(source, snapshot)
    with sqlite3.connect(snapshot) as db:
        assert db.execute("SELECT id FROM identities").fetchone() == ("synthetic-user",)
    if os.name != "nt":
        assert stat.S_IMODE(snapshot.stat().st_mode) == 0o600
        assert stat.S_IMODE(snapshot.parent.stat().st_mode) == 0o700

    restored = tmp_path / "restored.sqlite"
    with sqlite3.connect(restored) as db:
        db.execute("CREATE TABLE prior_state(value TEXT)")
        db.execute("INSERT INTO prior_state VALUES('replace-me')")
    _restore(snapshot, restored)
    with sqlite3.connect(restored) as db:
        assert db.execute("SELECT id FROM identities").fetchone() == ("synthetic-user",)
