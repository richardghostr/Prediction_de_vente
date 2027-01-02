"""C00 / TRV-04 — rien de durable n'est omis en silence, et chaque sauvegarde est restaurée pour de vrai.

Installations synthétiques dans des dossiers temporaires ; jamais une sauvegarde personnelle.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
from pathlib import Path

import pytest

from src.analytics import saved_views as SV
from src.security import auth
from src.workspace import backup as B
from test_m03_l06_versioning import do_import, frame

PASSWORD = "phrase de passe synthetique C00"


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Deux organisations, un espace chacune, deux utilisateurs avec leurs vues, et tous les modules récents."""
    from src.workspace.store import create_workspace
    root = tmp_path / "source"
    for var in ("HORIZON_SECURITY_DB", "HORIZON_PREFS_DIR", "HORIZON_MAPPING_MEMORY_DB"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("WORKSPACES_DIR", str(root))
    root.mkdir()
    admin = auth.create_initial_platform_admin("plateforme@example.invalid", "Plateforme", PASSWORD)
    out = {"root": root, "tmp": tmp_path, "admin": admin, "spaces": {}, "orgs": {}, "set_root": lambda p: monkeypatch.setenv(
        "WORKSPACES_DIR", str(p))}
    for key in ("a", "b"):
        org = out["orgs"][key] = auth.create_organization(f"Organisation {key}")
        ws = create_workspace(f"Commerce {key}")
        auth.create_workspace_binding(ws.slug, org, admin)
        do_import(ws, frame(qty=3))
        for rel, text in {"inventory/manifest.json": '{"batches": []}', "inventory/journal/2027-01.jsonl": '{"n": 1}\n',
                          "inventory/settings.json": '{"revision": 1}', "catalog/current.json": '{"version": "v2"}',
                          "catalog/versions/v1.json": '{"version": "v1"}', "runs/r1/run.json": '{"stage": "production"}',
                          "runs/r1/model_production.pkl": "synthetique", "runs/r1/issued/i1.json": "{}"}.items():
            p = ws.path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        out["spaces"][key] = ws
    for user, key, name in (("user-1", "a", "Mes ventes"), ("user-2", "a", "Ancien référentiel"), ("user-2", "b", "Vue B")):
        params = {"period": "last28", "compare": "previous"}
        if name.startswith("Ancien"):
            params = {"catalog_version": "v1", "cat_category": ["Boissons"]}
        SV.create(user, out["orgs"][key], out["spaces"][key].slug, name, params)
    return out


def _tree(root: Path, skip=(".sqlite", ".lock", "-wal", "-shm")):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*")
            if p.is_file() and not p.name.endswith(skip)}


def _views(site, user, key):
    return [(v["name"], v["params"]) for v in SV.list_views(user, site["orgs"][key], site["spaces"][key].slug)]


def test_everything_durable_is_restored_identically(site):
    before = {(u, k): _views(site, u, k) for u in ("user-1", "user-2") for k in ("a", "b")}
    assert len(before[("user-1", "a")]) == 1 and before[("user-2", "a")][0][1]["catalog_version"] == "v1"
    summary = B.create_backup(site["root"], site["tmp"] / "s")
    assert summary["preferences"] == 2 and B.verify_backup(site["tmp"] / "s") == []
    report = B.restore_backup(site["tmp"] / "s", site["tmp"] / "r")
    assert report["not_included"] == [] and _tree(site["tmp"] / "r") == _tree(site["root"])
    site["set_root"](site["tmp"] / "r")
    assert {(u, k): _views(site, u, k) for u, k in before} == before
    assert _views(site, "user-1", "b") == []                             # jamais la vue d'une autre organisation
    with auth.connection() as db:
        bound = dict(db.execute("SELECT workspace_slug,organization_id FROM workspace_bindings").fetchall())
    assert bound == {site["spaces"][k].slug: site["orgs"][k] for k in ("a", "b")}


def test_state_placed_elsewhere_by_configuration_is_included(site, monkeypatch):
    other = site["tmp"] / "ailleurs"
    other.mkdir()
    for name, var in ((".horizon-security.sqlite", "HORIZON_SECURITY_DB"),
                      (".horizon-mapping-memory.sqlite", "HORIZON_MAPPING_MEMORY_DB")):
        if name == ".horizon-security.sqlite":
            B._backup_sqlite(site["root"] / name, other / name)
            (site["root"] / name).unlink()
        else:
            sqlite3.connect(other / name).close()
        monkeypatch.setenv(var, str(other / name))
    (site["root"] / ".horizon-preferences").rename(other / "vues")
    monkeypatch.setenv("HORIZON_PREFS_DIR", str(other / "vues"))
    summary = B.create_backup(site["root"], site["tmp"] / "s")
    assert {".horizon-security.sqlite", ".horizon-mapping-memory.sqlite"} <= set(summary["databases"])
    assert summary["preferences"] == 2
    B.restore_backup(site["tmp"] / "s", site["tmp"] / "r")
    assert (site["tmp"] / "r" / ".horizon-security.sqlite").is_file()
    assert len(list((site["tmp"] / "r" / ".horizon-preferences").glob("*.json"))) == 2


def test_what_is_left_out_is_declared(site):
    (site["root"] / ".horizon-import-queue.sqlite").write_bytes(b"")
    (site["root"] / ".etat-inconnu").mkdir()
    (site["root"] / "dossier-sans-metadonnees").mkdir()
    out = B.create_backup(site["root"], site["tmp"] / "s")
    assert {".horizon-import-queue.sqlite", ".etat-inconnu", "dossier-sans-metadonnees"} <= set(out["not_copied"])


def test_previous_format_is_still_restored_and_says_what_it_lacks(site):
    s = site["tmp"] / "s"
    B.create_backup(site["root"], s)
    m = json.loads((s / B.MANIFEST).read_text(encoding="utf-8"))          # telle qu'écrite par la version 1.0
    m = {k: v for k, v in m.items() if k in ("created_at", "workspaces", "databases", "files")}
    m.update(schema="horizon.backup/1.0", files={k: v for k, v in m["files"].items() if k.startswith("workspaces/")})
    (s / B.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    shutil.rmtree(s / "preferences")
    report = B.restore_backup(s, site["tmp"] / "r")
    assert report["not_included"] == ["vues enregistrées"] and len(report["workspaces"]) == 2


@pytest.mark.parametrize("where", ["create", "restore"])
def test_interruption_never_looks_like_a_complete_result(site, monkeypatch, where):
    s, r = site["tmp"] / "s", site["tmp"] / "r"
    if where == "restore":
        B.create_backup(site["root"], s)
    real, calls = B._copy_file, []

    def stop(src, dst):
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return real(src, dst)
    monkeypatch.setattr(B, "_copy_file", stop)
    with pytest.raises(KeyboardInterrupt):
        B.create_backup(site["root"], s) if where == "create" else B.restore_backup(s, r)
    monkeypatch.setattr(B, "_copy_file", real)
    if where == "create":
        assert B.verify_backup(s) == [{"code": "manifest_unreadable", "path": B.MANIFEST}]
        with pytest.raises(B.BackupError):
            B.restore_backup(s, r)
    assert not r.exists()


def test_insufficient_space_is_refused_before_copying(site, monkeypatch):
    usage = type("U", (), {"free": 10})()
    monkeypatch.setattr(B.shutil, "disk_usage", lambda p: usage)
    with pytest.raises(B.BackupError) as exc:
        B.create_backup(site["root"], site["tmp"] / "s")
    assert exc.value.code == "insufficient_space" and not list((site["tmp"] / "s").rglob("*.json"))


def test_unreadable_file_stops_the_backup_with_its_name(site, monkeypatch):
    real = B._copy_file

    def refuse(src, dst):
        if Path(src).name == "2027-01.jsonl":
            raise PermissionError(13, "refusé")
        return real(src, dst)
    monkeypatch.setattr(B, "_copy_file", refuse)
    with pytest.raises(B.BackupError) as exc:
        B.create_backup(site["root"], site["tmp"] / "s")
    assert exc.value.code == "file_unreadable" and exc.value.details["path"].endswith("2027-01.jsonl")
    assert not (site["tmp"] / "s" / B.MANIFEST).exists()


def test_file_changing_during_the_copy_is_copied_again(site, monkeypatch):
    """Le journal des décisions s'écrit sans le verrou d'opération : la copie doit être un état réel."""
    journal = site["spaces"]["a"].path / "inventory/journal/2027-01.jsonl"
    real, done = B._copy_file, []

    def busy(src, dst):
        real(src, dst)
        if Path(src) == journal and not done:
            done.append(1)
            journal.write_text('{"n": 1}\n{"n": 2}\n', encoding="utf-8")
            (journal.parent / "2027-02.jsonl").write_text('{"n": 3}\n', encoding="utf-8")
            (journal.parent / ".tmp-abc.json").write_text("partiel", encoding="utf-8")
    monkeypatch.setattr(B, "_copy_file", busy)
    B.create_backup(site["root"], site["tmp"] / "s")
    copy = site["tmp"] / "s" / "workspaces" / site["spaces"]["a"].slug / "inventory/journal"
    assert (copy / "2027-01.jsonl").read_text(encoding="utf-8").count("\n") == 2 and (copy / "2027-02.jsonl").is_file()
    assert not (copy / ".tmp-abc.json").exists() and B.verify_backup(site["tmp"] / "s") == []


def test_space_that_never_settles_is_refused(site, monkeypatch):
    journal = site["spaces"]["a"].path / "inventory/journal/2027-01.jsonl"
    real = B._copy_file

    def busy(src, dst):
        real(src, dst)
        if Path(src) == journal:
            journal.write_text(journal.read_text(encoding="utf-8") + "x\n", encoding="utf-8")
    monkeypatch.setattr(B, "_copy_file", busy)
    with pytest.raises(B.BackupError) as exc:
        B.create_backup(site["root"], site["tmp"] / "s")
    assert exc.value.code == "changing_files"


def test_views_written_during_the_backup_stay_readable(site):
    stop, errors = threading.Event(), []

    def write():
        i = 0
        while not stop.is_set() and i < 45:
            try:
                SV.create("user-1", site["orgs"]["a"], site["spaces"]["a"].slug, f"Vue {i}", {"period": "last28"})
            except Exception as exc:                                     # noqa: BLE001
                errors.append(repr(exc))
            i += 1
            stop.wait(0.02)
    t = threading.Thread(target=write)
    t.start()
    try:
        B.create_backup(site["root"], site["tmp"] / "s")
    finally:
        stop.set()
        t.join()
    assert not errors
    for p in (site["tmp"] / "s" / "preferences").iterdir():
        assert json.loads(p.read_text(encoding="utf-8"))["views"]


def test_nothing_existing_is_overwritten(site):
    s, r = site["tmp"] / "s", site["tmp"] / "r"
    B.create_backup(site["root"], s)
    frozen = _tree(s)
    with pytest.raises(B.BackupError):
        B.create_backup(site["root"], s)
    r.mkdir()
    (r / "a-moi.txt").write_text("x", encoding="utf-8")
    with pytest.raises(B.BackupError):
        B.restore_backup(s, r)
    assert _tree(s) == frozen and [p.name for p in r.iterdir()] == ["a-moi.txt"]


def test_altered_views_are_detected(site):
    s = site["tmp"] / "s"
    B.create_backup(site["root"], s)
    next((s / "preferences").iterdir()).write_text("{}", encoding="utf-8")
    (s / "preferences" / "intrus.json").write_text("{}", encoding="utf-8")
    assert {p["code"] for p in B.verify_backup(s)} == {"file_altered", "file_unexpected"}


def test_cold_backup_refuses_to_look_complete_when_state_is_elsewhere(site, monkeypatch):
    from scripts.maintenance import cold_backup as C
    inst = site["tmp"] / "installation"
    (inst / "workspaces").mkdir(parents=True)
    (inst / "workspaces" / ".horizon-preferences").mkdir()
    (inst / "workspaces" / ".horizon-preferences" / "u.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("WORKSPACES_DIR", str(inst / "workspaces"))
    m = C.backup(inst, site["tmp"] / "froid")
    assert m["verification"] == "ok" and "workspaces/.horizon-preferences/u.json" in [e["path"] for e in m["entries"]]
    monkeypatch.setenv("HORIZON_PREFS_DIR", str(site["tmp"] / "vues-ailleurs"))
    with pytest.raises(C.BackupError) as exc:
        C.backup(inst, site["tmp"] / "froid2")
    assert "HORIZON_PREFS_DIR" in str(exc.value) and str(site["tmp"]) not in str(exc.value)
    assert not (site["tmp"] / "froid2").exists()


@pytest.mark.parametrize("held", ["operation", "publication"])
def test_backup_from_another_program_uses_the_server_locks(site, monkeypatch, held):
    """Programme sans WORKSPACES_DIR du serveur : il attend quand même les verrous que tient le serveur."""
    from src.workspace.jobs import workspace_operation_lock
    from src.workspace.publish import publication_lock
    ws, done = site["spaces"]["a"], []
    lock = workspace_operation_lock(ws.config_path) if held == "operation" else publication_lock(ws.path)
    with lock:
        monkeypatch.setenv("WORKSPACES_DIR", str(site["tmp"] / "ailleurs"))
        t = threading.Thread(target=lambda: done.append(B.create_backup(site["root"], site["tmp"] / "bk")), daemon=True)
        t.start()
        t.join(1.5)
        waiting = t.is_alive()
    t.join(30)
    assert waiting and done and B.verify_backup(site["tmp"] / "bk") == []


def test_lock_files_are_never_copied(site):
    """Un verrou tenu est illisible sous Windows, et n'a aucun sens dans une copie."""
    lock = site["spaces"]["a"].path / "jobs" / ".publish.lock"
    lock.parent.mkdir(exist_ok=True)
    lock.write_bytes(b"\0")
    B.create_backup(site["root"], site["tmp"] / "bk")
    assert not [p for p in (site["tmp"] / "bk").rglob("*.lock")]


@pytest.mark.parametrize("change", ["suppression", "creation"])
def test_space_created_or_deleted_during_the_backup_is_refused(site, monkeypatch, change):
    """La base d'identité et les dossiers copiés doivent décrire les mêmes espaces."""
    from src.workspace.store import create_workspace, delete_workspace
    real, done = B._backup_sqlite, []
    auth.add_membership(site["admin"], site["orgs"]["b"], "org_admin")

    def after_databases(src, dst):
        real(src, dst)
        if dst.name == ".horizon-security.sqlite" and not done:
            done.append(1)
            if change == "suppression":
                slug = site["spaces"]["b"].slug
                delete_workspace(slug, release=lambda: auth.release_workspace_binding(
                    slug, site["orgs"]["b"], site["admin"]))
            else:
                auth.create_workspace_binding(create_workspace("Nouveau").slug, site["orgs"]["a"], site["admin"])

    monkeypatch.setattr(B, "_backup_sqlite", after_databases)
    with pytest.raises(B.BackupError) as exc:
        B.create_backup(site["root"], site["tmp"] / "bk")
    assert exc.value.code == "spaces_changed" and not (site["tmp"] / "bk" / B.MANIFEST).exists()
    B.create_backup(site["root"], site["tmp"] / "bk2")                       # une seconde tentative réussit
    assert B.verify_backup(site["tmp"] / "bk2") == []


@pytest.mark.parametrize("target", ["inventory", ".horizon-preferences"])
def test_unreadable_folder_stops_the_backup(site, monkeypatch, target):
    import os
    real = os.scandir

    def refuse(path="."):
        if Path(os.fspath(path)).name == target:
            raise PermissionError(13, "Accès refusé", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", refuse)
    with pytest.raises(B.BackupError) as exc:
        B.create_backup(site["root"], site["tmp"] / "bk")
    assert exc.value.code == "file_unreadable" and not (site["tmp"] / "bk" / B.MANIFEST).exists()


def test_file_removed_during_its_own_copy_leaves_nothing_behind(site, monkeypatch):
    marker = site["spaces"]["a"].path / "jobs" / "job.cancel"
    marker.parent.mkdir(exist_ok=True)
    marker.write_text("x", encoding="utf-8")
    real = shutil.copystat

    def vanish(src, dst, **kw):
        if Path(src).name == "job.cancel":
            Path(src).unlink()
        return real(src, dst, **kw)

    monkeypatch.setattr(B.shutil, "copystat", vanish)
    B.create_backup(site["root"], site["tmp"] / "bk")
    assert B.verify_backup(site["tmp"] / "bk") == []


def test_cold_backup_refuses_state_inside_the_installation_but_not_copied(site, monkeypatch):
    from scripts.maintenance import cold_backup as CB
    source = site["tmp"] / "installation"
    (source / "workspaces").mkdir(parents=True)
    monkeypatch.setenv("WORKSPACES_DIR", str(source / "workspaces"))
    monkeypatch.setenv("HORIZON_PREFS_DIR", str(source / "state" / "views"))
    with pytest.raises(CB.BackupError, match="HORIZON_PREFS_DIR"):
        CB.backup(source, site["tmp"] / "froid")
    monkeypatch.setenv("HORIZON_PREFS_DIR", str(source / "workspaces" / "vues"))
    CB.backup(source, site["tmp"] / "froid")


def test_space_moved_to_another_organization_during_the_backup_is_refused(site, monkeypatch):
    """Sinon les données importées par B seraient restaurées sous les droits de A."""
    real, done = B._backup_sqlite, []

    def after_databases(src, dst):
        real(src, dst)
        if dst.name == ".horizon-security.sqlite" and not done:
            done.append(1)
            auth.assign_workspace(site["spaces"]["a"].slug, site["orgs"]["b"], site["admin"], reassign=True)

    monkeypatch.setattr(B, "_backup_sqlite", after_databases)
    with pytest.raises(B.BackupError) as exc:
        B.create_backup(site["root"], site["tmp"] / "bk")
    assert exc.value.code == "spaces_changed"


@pytest.mark.parametrize("damage", ["preferences", "databases", "extra_database"])
def test_manifest_that_no_longer_matches_is_refused(site, damage):
    bk = site["tmp"] / "bk"
    B.create_backup(site["root"], bk)
    m = json.loads((bk / B.MANIFEST).read_text(encoding="utf-8"))
    if damage == "preferences":                                         # vues retirées du dossier ET de la liste
        m["files"] = {k: v for k, v in m["files"].items() if not k.startswith("preferences/")}
        shutil.rmtree(bk / "preferences")
    elif damage == "databases":
        del m["databases"]
    else:
        del m["databases"][".horizon-security.sqlite"]
    (bk / B.MANIFEST).write_text(json.dumps(m), encoding="utf-8")
    assert B.verify_backup(bk)
    with pytest.raises(B.BackupError):
        B.restore_backup(bk, site["tmp"] / "restaure")


def test_cold_backup_says_when_the_settings_describe_another_installation(site, monkeypatch):
    from scripts.maintenance import cold_backup as CB
    source = site["tmp"] / "installation"
    (source / "workspaces").mkdir(parents=True)
    assert CB.backup(source, site["tmp"] / "froid")["espaces_configures_ailleurs"] is True
    monkeypatch.setenv("WORKSPACES_DIR", str(source / "espaces"))        # dans l'installation, mais jamais copié
    with pytest.raises(CB.BackupError, match="WORKSPACES_DIR"):
        CB.backup(source, site["tmp"] / "froid2")


def test_unreadable_identity_database_is_never_taken_for_an_empty_one(site, monkeypatch):
    db = site["root"] / ".horizon-security.sqlite"
    assert len(B._bindings(db)) == 2 and B._bindings(site["tmp"] / "absente.sqlite") == []

    class Busy:
        def execute(self, *_):
            raise sqlite3.OperationalError("database is locked")

        def close(self):
            pass

    monkeypatch.setattr(B.sqlite3, "connect", lambda *_a, **_k: Busy())
    with pytest.raises(sqlite3.OperationalError):
        B._bindings(db)
