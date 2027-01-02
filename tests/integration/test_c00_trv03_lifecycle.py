"""C00 / TRV-03 — cycle de vie d'un espace : rien d'orphelin, rien de réattribué, audit conservé.

Organisations et espaces synthétiques jetables, dans le dossier temporaire des tests.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time

import pytest

from src.security import auth
from src.workspace import store
from tests.module05.test_m05_l09_api import _member


@pytest.fixture(scope="module")
def world(authenticated_client_factory, security_account):
    from src.serve.api import app
    root = authenticated_client_factory(app)
    a, b = security_account["organization_id"], auth.create_organization("C00 TRV-03 autre organisation")
    return {"root": root, "a": a, "b": b,
            "admin_a": _member(security_account, a, "admin-a-c00@example.invalid", "org_admin"),
            "admin_b": _member(security_account, b, "admin-b-c00@example.invalid", "org_admin"),
            "analyst_a": _member(security_account, a, "analyst-a-c00@example.invalid", "analyst"),
            "viewer_a": _member(security_account, a, "viewer-a-c00@example.invalid", "viewer"),
            "actor": security_account["user_id"]}


def _create(client, name):
    r = client.post("/api/spaces", json={"name": name})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _delete(client, sid, name):
    return client.request("DELETE", f"/api/spaces/{sid}", json={"confirm": name})


def _bound(slug):
    with auth.connection() as db:
        row = db.execute("SELECT organization_id FROM workspace_bindings WHERE workspace_slug=?", (slug,)).fetchone()
    return row[0] if row else None


def _audit(slug, action="workspace.delete"):
    with auth.connection() as db:
        return [dict(r) for r in db.execute("SELECT * FROM audit_events WHERE workspace_slug=? AND action=?",
                                            (slug, action))]


def _seen(client):
    return {s["id"]: s["name"] for s in client.get("/api/spaces").json()}


def _dirs():
    return {p.name for p in store.workspaces_dir().iterdir() if p.is_dir()}


@pytest.mark.parametrize("first,second", [("a", "b"), ("b", "a")])
def test_deleted_space_never_reappears_in_the_other_organization(world, first, second):
    name = f"Commerce cyclique {first}"
    one, two = world[f"admin_{first}"], world[f"admin_{second}"]
    sid = _create(one, name)
    assert _delete(one, sid, name).status_code == 200
    assert _bound(sid) is None
    assert [e["organization_id"] for e in _audit(sid)] == [world[first]] and _audit(sid, "workspace.assign")
    again = _create(two, name)
    assert again != sid                                                  # identifiant jamais réattribué
    assert _bound(again) == world[second]
    assert again not in _seen(one) and sid not in _seen(one) and sid not in _seen(two)
    for c in (one, two):
        assert c.get(f"/api/spaces/{sid}").status_code == 404            # ancienne adresse, session déjà ouverte
    assert one.get(f"/api/spaces/{again}").status_code == 404
    activity = one.get(f"/api/admin/organizations/{world[first]}/activity").json()
    assert any(e["action"] == "Espace supprimé" for e in activity["events"])


def test_existing_orphan_binding_never_receives_a_foreign_space(world):
    """Rattachement laissé par une ancienne suppression : non corrigé d'office, mais sans effet sur les autres."""
    name = "Orphelin historique"
    sid = _create(world["admin_a"], name)
    shutil.rmtree(store.workspaces_dir() / sid)                          # état laissé par l'ancienne version
    new = _create(world["admin_b"], name)
    assert new != sid and _bound(sid) == world["a"]
    assert name not in _seen(world["admin_a"]).values()
    assert new in _seen(world["admin_b"])


def test_failed_association_leaves_no_folder(world, monkeypatch):
    before = _dirs()

    def refuse(*a, **k):
        raise auth.AuditUnavailable("audit")
    monkeypatch.setattr(auth, "create_workspace_binding", refuse)
    r = world["admin_a"].post("/api/spaces", json={"name": "Jamais créé"})
    assert r.status_code == 503 and _dirs() == before


def test_reserved_demo_identifier_is_not_given_to_a_company(world):
    sid = _create(world["admin_a"], "Demo")
    assert sid != "demo" and world["admin_a"].get(f"/api/spaces/{sid}").status_code == 200


def test_simultaneous_creations_get_distinct_spaces(world):
    out = []
    go = threading.Barrier(4)

    def create(c):
        go.wait()
        out.append(c.post("/api/spaces", json={"name": "Création simultanée"}))
    threads = [threading.Thread(target=create, args=(world[k],)) for k in ("admin_a", "admin_b") * 2]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [r.status_code for r in out] == [201] * 4
    ids = [r.json()["id"] for r in out]
    assert len(set(ids)) == 4 and all(_bound(r.json()["id"]) == r.json()["organization_id"] for r in out)


def test_only_an_organization_admin_deletes(world):
    name = "Droits de suppression"
    sid = _create(world["admin_a"], name)
    assert [_delete(world[k], sid, name).status_code for k in ("viewer_a", "analyst_a", "admin_b")] == [403, 403, 404]
    assert _delete(world["admin_a"], sid, "autre nom").status_code == 422
    assert _bound(sid) == world["a"] and sid in _seen(world["admin_a"]) and not _audit(sid)


def test_platform_admin_without_membership_cannot_delete(world):
    name = "Organisation B seulement"
    sid = _create(world["admin_b"], name)
    assert _delete(world["root"], sid, name).status_code == 404 and _bound(sid) == world["b"]


@pytest.mark.parametrize("error,status", [(sqlite3.OperationalError("disk I/O error"), 503),
                                          (sqlite3.IntegrityError("audit"), 503)])
def test_audit_failure_deletes_nothing(world, monkeypatch, error, status):
    name = "Audit en panne"
    sid = _create(world["admin_a"], name)
    marker = store.workspaces_dir() / sid / "upload" / "ventes.csv"
    marker.write_text("date,qte\n", encoding="utf-8")
    real = auth._insert_audit

    def failing(db, **event):
        if event["action"] == "workspace.delete":
            raise error
        return real(db, **event)
    monkeypatch.setattr(auth, "_insert_audit", failing)
    r = _delete(world["admin_a"], sid, name)
    assert r.status_code == status, r.text
    assert marker.is_file() and _bound(sid) == world["a"] and sid in _seen(world["admin_a"])
    assert not [d for d in _dirs() if d.startswith((".retrait-", ".suppression-"))]
    monkeypatch.setattr(auth, "_insert_audit", real)
    assert _delete(world["admin_a"], sid, name).status_code == 200


def test_space_moved_meanwhile_is_not_deleted(world, monkeypatch):
    """Réaffectation par la plateforme entre l'autorisation et la suppression : refus, rien n'est perdu."""
    name = "Déplacé entre-temps"
    sid = _create(world["admin_a"], name)
    real = store.delete_workspace

    def moved(slug, **kw):
        auth.assign_workspace(slug, world["b"], world["actor"], reassign=True)
        return real(slug, **kw)
    monkeypatch.setattr("src.serve.web.delete_workspace", moved)
    assert _delete(world["admin_a"], sid, name).status_code == 404
    assert _bound(sid) == world["b"] and (store.workspaces_dir() / sid / "workspace.json").is_file()


def test_folder_in_use_deletes_nothing(world, monkeypatch):
    name = "Fichier ouvert"
    sid = _create(world["admin_a"], name)

    def refuse(self, target):
        raise PermissionError(13, "utilisé par un autre programme")
    monkeypatch.setattr(store.Path, "rename", refuse)
    r = _delete(world["admin_a"], sid, name)
    monkeypatch.undo()
    assert r.status_code == 409 and _bound(sid) == world["a"] and sid in _seen(world["admin_a"])


def _startup():
    return store.purge_leftovers(auth.workspace_deletion_recorded)


def test_stop_before_the_decision_is_recorded_restores_the_space(world):
    name = "Arrêt avant enregistrement"
    sid = _create(world["admin_a"], name)
    root = store.workspaces_dir()
    (root / sid).rename(root / f".retrait-{sid}~20270102-120000")
    assert sid not in _seen(world["admin_a"])
    _startup()
    assert sid in _seen(world["admin_a"]) and not list(root.glob(".retrait-*"))


def test_stop_after_the_decision_finishes_the_erasure(world, monkeypatch):
    name = "Arrêt après enregistrement"
    sid = _create(world["admin_a"], name)
    monkeypatch.setattr(store.shutil, "rmtree", lambda *a, **k: None)    # arrêt avant l'effacement
    r = _delete(world["admin_a"], sid, name)
    monkeypatch.undo()
    root = store.workspaces_dir()
    assert r.status_code == 200 and r.json()["left"] and _bound(sid) is None and list(root.glob(f".retrait-{sid}~*"))
    assert sid not in _seen(world["admin_a"])
    _startup()
    assert not list(root.glob(".retrait-*")) and not (root / sid).exists()


def test_recovery_leaves_a_deletion_in_progress_alone(world):
    from src.workspace.jobs import workspace_operation_lock
    sid = _create(world["admin_a"], "Suppression en cours ailleurs")
    root = store.workspaces_dir()
    config, hidden = root / sid / "pipeline.yaml", root / f".retrait-{sid}~20270102-120000"
    done = threading.Event()
    held = threading.Event()

    def other_process():
        with workspace_operation_lock(config, blocking=False):
            held.set()
            done.wait(20)
    t = threading.Thread(target=other_process)
    t.start()
    held.wait(20)
    (root / sid).rename(hidden)
    _startup()
    still = hidden.exists()
    done.set()
    t.join()
    _startup()
    assert still and (root / sid).exists() and not hidden.exists()


def test_running_recommendation_calculation_blocks_deletion(world):
    from src.inventory import compute_job as CJ
    name = "Calcul en cours"
    sid = _create(world["admin_a"], name)
    with CJ.lock_for(sid):
        r = _delete(world["admin_a"], sid, name)
    assert r.status_code == 409 and "calcul" in r.json()["detail"] and sid in _seen(world["admin_a"])
    assert _delete(world["admin_a"], sid, name).status_code == 200


def test_diagnostic_is_read_only_and_finds_every_mismatch(world, capsys):
    from src.security import orphans
    root = store.workspaces_dir()
    ok = _create(world["admin_a"], "Diagnostic sain")
    missing = _create(world["admin_a"], "Diagnostic dossier absent")
    shutil.rmtree(root / missing)
    unbound = store.create_workspace("Diagnostic non rattaché").slug
    swapped = _create(world["admin_a"], "Diagnostic recréé")
    meta = root / swapped / "workspace.json"
    meta.write_text(json.dumps({**json.loads(meta.read_text(encoding="utf-8")),
                                "created_at": "2999-01-01T00:00:00"}), encoding="utf-8")
    broken = _create(world["admin_a"], "Diagnostic illisible")
    (root / broken / "workspace.json").write_text("{", encoding="utf-8")

    def state():
        db = auth.database_path()
        return ({p.as_posix(): (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob("*") if p.is_file()
                 and ".horizon-security" not in p.name}, db.stat().st_mtime_ns)
    before = state()
    time.sleep(0.02)
    assert orphans.main() == 1                                           # écarts trouvés
    assert state() == before
    text = capsys.readouterr().out
    found = json.loads(text)
    assert missing in found["bindings_without_folder"] and unbound in found["folders_without_binding"]
    assert swapped in found["folders_newer_than_binding"] and broken in found["unreadable_metadata"]
    assert all(ok not in v for v in found.values() if isinstance(v, list))
    assert "Diagnostic" not in text and world["a"] not in text           # ni nom commercial, ni organisation


# ------------------------------------------------------------------------------ constats de la revue Codex (C00)
def test_reassignment_started_before_a_deletion_cannot_revive_the_space(world, monkeypatch):
    name = "Réaffectation suspendue"
    sid = _create(world["admin_a"], name)
    real, done = auth.connection, []

    def suspended(*, write=False):
        if write and not done:                                           # dossier déjà vérifié, écriture pas commencée
            done.append(1)
            assert _delete(world["admin_a"], sid, name).status_code == 200
        return real(write=write)
    monkeypatch.setattr(auth, "connection", suspended)
    with pytest.raises(auth.WorkspaceNotVisible):
        auth.assign_workspace(sid, world["b"], world["actor"], reassign=True)
    monkeypatch.undo()
    assert done and _bound(sid) is None and auth.workspace_deletion_recorded(sid)


@pytest.mark.parametrize("when", ["refus", "redemarrage"])
def test_late_upload_does_not_prevent_the_restoration(world, monkeypatch, when):
    """Un dépôt déjà autorisé recrée le dossier pendant une suppression qui échoue : l'espace revient quand même."""
    name = f"Dépôt tardif {when}"
    sid = _create(world["admin_a"], name)
    root = store.workspaces_dir()
    late = root / sid / "inventory" / "pending" / "x"
    if when == "refus":
        def release(*a, **k):
            late.mkdir(parents=True)
            raise auth.AuditUnavailable("audit")
        monkeypatch.setattr(auth, "release_workspace_binding", release)
        assert _delete(world["admin_a"], sid, name).status_code == 503
    else:
        (root / sid).rename(root / f".retrait-{sid}~20270102-120000")
        late.mkdir(parents=True)
        _startup()
    assert sid in _seen(world["admin_a"]) and not late.exists()
    aside = list(root.glob(f".conflit-{sid}~*"))
    assert len(aside) == 1 and (aside[0] / "inventory" / "pending" / "x").is_dir()       # mis de côté, pas effacé


def test_late_upload_after_a_deletion_is_erased_at_startup(world):
    name = "Dépôt après suppression"
    sid = _create(world["admin_a"], name)
    assert _delete(world["admin_a"], sid, name).status_code == 200
    ghost = store.workspaces_dir() / sid / "inventory" / "pending"
    ghost.mkdir(parents=True)
    _startup()
    assert not (store.workspaces_dir() / sid).exists()


def test_publication_waiting_for_a_deletion_does_not_recreate_the_folder(world):
    from src.workspace.publish import ImportTransaction
    gone = store.workspaces_dir() / "espace-disparu"
    with pytest.raises(FileNotFoundError):
        with ImportTransaction(gone):
            pass
    assert not gone.exists()


@pytest.mark.parametrize("length", [38, 39, 40, 80])
def test_long_names_can_be_created_again_after_deletion(world, length):
    name = (f"n{length}" + "x" * 80)[:length]
    for _ in range(3):
        sid = _create(world["admin_a"], name)
        assert len(sid) <= 40
        assert _delete(world["admin_a"], sid, name).status_code == 200


def test_failed_creation_never_erases_a_space_assigned_meanwhile(world, monkeypatch):
    """Un administrateur rattache le dossier à B entre sa création et son association à A."""
    def taken(slug, *_a, **_k):
        auth.assign_workspace(slug, world["b"], world["actor"])
        raise auth.SecurityError("déjà rattaché")

    monkeypatch.setattr(auth, "create_workspace_binding", taken)
    before = _dirs()
    assert world["admin_a"].post("/api/spaces", json={"name": "Course à la création"}).status_code == 409
    new = _dirs() - before
    assert len(new) == 1 and _bound(new.pop()) == world["b"]


def test_recovery_erases_read_only_files(world):
    import os
    name = "Fichiers protégés"
    sid = _create(world["admin_a"], name)
    assert _delete(world["admin_a"], sid, name).status_code == 200
    left = store.workspaces_dir() / f".retrait-{sid}~20270102-000000"
    (left / "datasets").mkdir(parents=True)
    (left / "datasets" / "v1.csv").write_text("x", encoding="utf-8")
    os.chmod(left / "datasets" / "v1.csv", 0o444)
    _startup()
    assert not left.exists()
