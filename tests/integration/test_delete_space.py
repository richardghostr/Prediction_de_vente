"""Suppression d'un espace d'entreprise et de toutes ses données, par l'API.

Espaces créés pour le test dans le dossier temporaire des tests (WORKSPACES_DIR) : aucune
donnée réelle n'est touchée."""
import os
import shutil

import pytest


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve.api import app
    return authenticated_client_factory(app)


def _space_with_files(client, name):
    from src.workspace.store import get_workspace
    sid = client.post("/api/spaces", json={"name": name}).json()["id"]
    ws = get_workspace(sid)
    (ws.path / "uploads").mkdir(exist_ok=True)
    (ws.path / "uploads" / "ventes.csv").write_text("date,qte\n2024-01-01,3\n", encoding="utf-8")
    (ws.path / "fills" / "abc").mkdir(parents=True)
    (ws.path / "fills" / "abc" / "result.csv").write_text("x\n", encoding="utf-8")
    return sid, ws.path


def _ids(client):
    return {s["id"] for s in client.get("/api/spaces").json()}


def test_delete_removes_folder_and_space(client):
    sid, path = _space_with_files(client, "Épicerie à effacer")
    assert sid in _ids(client)
    r = client.request("DELETE", f"/api/spaces/{sid}", json={"confirm": "Épicerie à effacer"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["name"] == "Épicerie à effacer" and out["files"] >= 3 and out["left"] == []
    assert not path.exists()
    assert not list(path.parent.glob(".suppression-*"))          # rien ne traîne
    assert sid not in _ids(client)
    assert client.get(f"/api/spaces/{sid}").status_code == 404
    # une seconde suppression : 404, pas d'erreur serveur
    assert client.request("DELETE", f"/api/spaces/{sid}", json={"confirm": "Épicerie à effacer"}).status_code == 404


def test_wrong_confirmation_deletes_nothing(client):
    sid, path = _space_with_files(client, "Boulangerie Martin")
    for bad in ["", "boulangerie martin", "Boulangerie", sid + "x"]:
        r = client.request("DELETE", f"/api/spaces/{sid}", json={"confirm": bad})
        assert r.status_code == 422, (bad, r.text)
    assert path.exists() and sid in _ids(client)
    # sans corps du tout : refus aussi
    assert client.request("DELETE", f"/api/spaces/{sid}").status_code == 422
    assert path.exists()


def test_demo_cannot_be_deleted(client):
    r = client.request("DELETE", "/api/spaces/demo", json={"confirm": "demo"})
    assert r.status_code == 404


def test_running_training_blocks_deletion(client, cfg, monkeypatch):
    from src.serve import web
    from src.workspace.store import get_workspace
    sid, path = _space_with_files(client, "Magasin occupe")
    shutil.copy(os.environ["PIPELINE_CONFIG"], get_workspace(sid).config_path)   # config valide
    monkeypatch.setattr(web, "latest_job_status", lambda _p: {"state": "running"})
    r = client.request("DELETE", f"/api/spaces/{sid}", json={"confirm": "Magasin occupe"})
    assert r.status_code == 409
    assert path.exists()


@pytest.mark.parametrize("slug", ["..", ".", ".suppression-x", "../workspaces", "a/b", "a\\b", " x"])
def test_store_refuses_unsafe_slugs(slug):
    from src.workspace.store import delete_workspace, get_workspace
    with pytest.raises(FileNotFoundError):
        get_workspace(slug)
    with pytest.raises(FileNotFoundError):
        delete_workspace(slug)


def test_purge_leftovers_and_hidden_folders(client):
    from src.workspace.store import list_workspaces, purge_leftovers, workspaces_dir
    root = workspaces_dir()
    root.mkdir(parents=True, exist_ok=True)
    left = root / ".suppression-vieux-20260101-000000"
    (left / "sous").mkdir(parents=True)
    (left / "sous" / "f.txt").write_text("x", encoding="utf-8")
    assert all(not w.slug.startswith(".") for w in list_workspaces())
    assert purge_leftovers() >= 1
    assert not left.exists()
