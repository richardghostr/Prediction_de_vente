"""M03-L08 — file d'imports par HTTP : saturation, révocation pendant l'attente, visibilité et annulation (RBAC,
isolation entre organisations). Comptes, organisations et fichiers synthétiques uniquement."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

CSV = b"Date,Magasin,Article,Qte\n2024-01-01,A,P1,1\n"


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _space(client, org, name):
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _member(security_account, org, email, role):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    token, _ = auth.create_invitation(admin, org, email, role)
    auth.accept_invitation(token, f"Membre {role}", "member passphrase for L08 queue tests")
    browser = TestClient(app)
    r = browser.post("/api/auth/login", json={"email": email, "password": "member passphrase for L08 queue tests"})
    assert r.status_code == 200, r.text
    browser.headers.update({"X-CSRF-Token": browser.cookies.get("horizon_csrf")})
    user = next(m for m in auth.organization_members(admin, org) if m["email"] == email)
    return browser, user["id"] if "id" in user else user["user_id"]


class Hold:
    """Bloque le premier aperçu (créneau occupé) jusqu'à `release`."""

    def __init__(self, monkeypatch):
        from src.serve import web
        self.entered, self.release = threading.Event(), threading.Event()
        original = web._bounded_import

        def delayed(operation, payload, *args, **kwargs):
            if operation == "preview" and not self.entered.is_set():
                self.entered.set()
                assert self.release.wait(timeout=20)
            return original(operation, payload, *args, **kwargs)
        monkeypatch.setattr(web, "_bounded_import", delayed)


def _upload(client, sid, name="v.csv"):
    return client.post(f"/api/spaces/{sid}/upload", files={"file": (name, CSV, "text/csv")})


def _wait_queued(client, sid, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        rows = [t for t in client.get("/api/imports/queue").json()["tickets"]
                if t["workspace"] == sid and t["state"] == "queued"]
        if rows:
            return rows[0]
        time.sleep(0.05)
    raise AssertionError("aucun ticket en attente")


def test_full_queue_is_refused_cleanly_before_receiving(client, security_account, monkeypatch):
    org = security_account["organization_id"]
    a, b = _space(client, org, "L08 file pleine A"), _space(client, org, "L08 file pleine B")
    hold = Hold(monkeypatch)
    monkeypatch.setenv("HORIZON_IMPORT_QUEUE_PER_ORG", "1")
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_upload, client, a)
        assert hold.entered.wait(timeout=10)
        try:
            refused = _upload(client, b)
        finally:
            hold.release.set()
        assert first.result(timeout=30).status_code == 200
    assert refused.status_code == 429, refused.text
    assert refused.json()["detail"]["code"] == "import_queue_full"
    from src.workspace.store import get_workspace
    assert not list((get_workspace(b).path / "upload" / "_pending").glob("*"))  # rien reçu ni conservé


def test_rights_revoked_while_waiting_refuse_the_import(client, security_account, monkeypatch):
    from src.security import auth
    org = security_account["organization_id"]
    a, b = _space(client, org, "L08 révocation A"), _space(client, org, "L08 révocation B")
    analyst, user_id = _member(security_account, org, "l08-analyst@example.invalid", "analyst")
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_upload, client, a)
        assert hold.entered.wait(timeout=10)
        second = pool.submit(_upload, analyst, b)
        _wait_queued(client, b)
        admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
        auth.change_membership(admin, org, user_id, "viewer")           # droits retirés pendant l'attente
        hold.release.set()
        assert first.result(timeout=30).status_code == 200
        denied = second.result(timeout=30)
    assert denied.status_code in (401, 403), denied.text
    from src.workspace.store import get_workspace
    assert not list((get_workspace(b).path / "upload" / "_pending").glob("*"))  # rien traité
    rows = {t["workspace"]: t for t in client.get("/api/imports/queue").json()["tickets"]}
    assert rows[b]["state"] == "failed" and rows[b]["started"] is not None


def test_queue_visibility_and_cancellation_respect_roles_and_tenants(client, security_account, monkeypatch):
    from src.security import auth
    org = security_account["organization_id"]
    a, b = _space(client, org, "L08 annulation A"), _space(client, org, "L08 annulation B")
    viewer, _ = _member(security_account, org, "l08-viewer@example.invalid", "viewer")
    other_org = auth.create_organization("Synthetic L08 Tenant B")
    stranger, _ = _member(security_account, other_org, "l08-stranger@example.invalid", "org_admin")
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_upload, client, a)
        assert hold.entered.wait(timeout=10)
        second = pool.submit(_upload, client, b)
        ticket = _wait_queued(client, b)
        # autre organisation : ne voit rien, ne peut rien annuler
        assert all(t["workspace"] not in (a, b) for t in stranger.get("/api/imports/queue").json()["tickets"])
        assert stranger.delete(f"/api/imports/queue/{ticket['id']}").status_code == 404
        # lecteur : voit, mais ne peut pas annuler
        assert any(t["id"] == ticket["id"] for t in viewer.get("/api/imports/queue").json()["tickets"])
        assert viewer.delete(f"/api/imports/queue/{ticket['id']}").status_code == 403
        ok = client.delete(f"/api/imports/queue/{ticket['id']}")
        assert ok.status_code == 200 and ok.json()["state"] == "cancelled"
        cancelled = second.result(timeout=30)
        running = [t for t in client.get("/api/imports/queue").json()["tickets"]
                   if t["workspace"] == a and t["state"] == "running"]
        assert running and client.delete(f"/api/imports/queue/{running[0]['id']}").status_code == 409
        hold.release.set()
        assert first.result(timeout=30).status_code == 200
    assert cancelled.status_code == 409 and cancelled.json()["detail"]["code"] == "import_cancelled"
    assert client.delete("/api/imports/queue/not-a-ticket").status_code == 404
    text = client.get("/api/imports/queue").text
    assert "workspaces" not in text and ":\\\\" not in text                       # aucun chemin interne
