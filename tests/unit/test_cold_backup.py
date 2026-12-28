"""Sauvegarde à froid et retour arrière, sur une installation SYNTHÉTIQUE (jamais l'installation réelle)."""
import importlib.util
import sqlite3
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "cold_backup", Path(__file__).resolve().parents[2] / "scripts" / "maintenance" / "cold_backup.py")
CB = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CB)


def _install(root: Path) -> Path:
    (root / "workspaces" / "org" / "espace" / "inventory").mkdir(parents=True)
    (root / "workspaces" / "org" / "espace" / "inventory" / "journal.jsonl").write_text('{"d": 1}\n', "utf-8")
    con = sqlite3.connect(root / "workspaces" / ".horizon-security.sqlite")
    con.execute("create table t(x)")
    con.execute("insert into t values (1)")
    con.commit()
    con.close()
    (root / "models").mkdir()
    (root / "models" / "m.bin").write_bytes(b"\x00\x01" * 100)
    (root / "configs").mkdir()
    (root / "configs" / "pipeline.yaml").write_text("a: 1\n", "utf-8")
    (root / "workspaces" / "__pycache__").mkdir()
    (root / "workspaces" / "__pycache__" / "x.pyc").write_bytes(b"x")
    (root / ".env").write_text("SECRET_SYNTHETIQUE=ne-pas-afficher\n", "utf-8")
    return root


def test_backup_verify_restore_round_trip(tmp_path, capsys):
    src = _install(tmp_path / "src")
    before = {p: CB.sha256(p) for p in CB.iter_files(src)}
    m = CB.backup(src, tmp_path / "bk", git_sha="abc")
    assert m["verification"] == "ok" and m["files"] == 5 and m["problems"] == []
    assert m["sqlite_integrity"] == {"workspaces/.horizon-security.sqlite": "ok"}
    assert m["sensitive_files"] == [".env"]
    assert not any("__pycache__" in e["path"] for e in m["entries"])
    assert {p: CB.sha256(p) for p in CB.iter_files(src)} == before           # source jamais modifiée
    assert CB.verify(tmp_path / "bk")["verification"] == "ok"
    res = CB.restore(tmp_path / "bk", tmp_path / "restaure")
    assert res["identique"] and res["compares"] == 5
    assert CB.compare(tmp_path / "bk", src)["identique"]
    assert CB.main(["verify", "--backup", str(tmp_path / "bk")]) == 0
    assert "ne-pas-afficher" not in capsys.readouterr().out                 # secret jamais affiché


def test_backup_never_overwrites_and_refuses_open_sqlite(tmp_path):
    src = _install(tmp_path / "src")
    (tmp_path / "bk").mkdir()
    with pytest.raises(CB.BackupError, match="existe déjà"):
        CB.backup(src, tmp_path / "bk")
    (src / "workspaces" / ".horizon-security.sqlite-wal").write_bytes(b"")
    with pytest.raises(CB.BackupError, match="ouverte"):
        CB.backup(src, tmp_path / "bk2")
    assert not (tmp_path / "bk2").exists()


def test_restore_refuses_non_empty_target_and_tampered_backup(tmp_path):
    src = _install(tmp_path / "src")
    CB.backup(src, tmp_path / "bk")
    tgt = tmp_path / "occupe"
    tgt.mkdir()
    (tgt / "garder.txt").write_text("x", "utf-8")
    with pytest.raises(CB.BackupError, match="pas vide"):
        CB.restore(tmp_path / "bk", tgt)
    assert (tgt / "garder.txt").read_text("utf-8") == "x"
    (tmp_path / "bk" / "files" / "configs" / "pipeline.yaml").write_text("a: 2\n", "utf-8")
    v = CB.verify(tmp_path / "bk")
    assert v["verification"] == "echec" and v["modifies_ou_absents"] == ["configs/pipeline.yaml"]
    with pytest.raises(CB.BackupError, match="non vérifiée"):
        CB.restore(tmp_path / "bk", tmp_path / "vide")


def test_compare_reports_changes_by_path_only(tmp_path):
    src = _install(tmp_path / "src")
    CB.backup(src, tmp_path / "bk")
    (src / "models" / "m.bin").write_bytes(b"autre")
    (src / "models" / "nouveau.bin").write_bytes(b"n")
    c = CB.compare(tmp_path / "bk", src)
    assert c["differents"] == ["models/m.bin"] and c["ajoutes"] == ["models/nouveau.bin"] and not c["identique"]


def test_wal_database_check_creates_no_sidecar_file(tmp_path):
    src = _install(tmp_path / "src")
    con = sqlite3.connect(src / "workspaces" / ".training-queue.sqlite")
    con.execute("pragma journal_mode=wal")
    con.execute("create table q(x)")
    con.commit()
    con.close()                                   # fermeture propre : plus de -wal ni de -shm côté source
    assert not CB.live_files(src)
    m = CB.backup(src, tmp_path / "bk")
    assert m["sqlite_integrity"]["workspaces/.training-queue.sqlite"] == "ok"
    v = CB.verify(tmp_path / "bk")
    assert v["verification"] == "ok" and v["en_trop"] == []
    assert not list((tmp_path / "bk" / "files").rglob("*-wal")) and not list((tmp_path / "bk").rglob("*-shm"))
