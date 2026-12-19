"""M03-L08 — file d'imports par HTTP : saturation, révocation pendant l'attente, visibilité et annulation (RBAC,
isolation entre organisations). Comptes, organisations et fichiers synthétiques uniquement."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

CSV = b"Date,Magasin,Article,Qte\n2024-01-01,A,P1,1\n"


def _grant_training_consent(client, sid):
    """M03-L10 : tout nouvel entraînement exige l'autorisation explicite de la version active (ou, pour un espace
    antérieur sans version, la création tracée d'une version historique)."""
    st = client.get(f"/api/spaces/{sid}/training-consent").json()
    body = ({"dataset_version_id": st["dataset_version_id"], "confirm": True} if st["dataset_version_id"]
            else {"dataset_version_id": None, "confirm": True, "initialize_historical": True})
    r = client.post(f"/api/spaces/{sid}/training-consent", json=body)
    assert r.status_code == 200 and r.json()["granted"] is True, r.text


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


# ------------------------------------------------------------------ renforcements (M03-L08, contrôles finaux)
def _started_order(spaces):
    from src.security import auth
    from src.workspace import import_queue
    with auth.connection() as db:
        orgs = sorted({r["organization_id"] for r in db.execute(
            f"SELECT organization_id FROM workspace_bindings WHERE workspace_slug IN ({','.join('?' * len(spaces))})",
            spaces).fetchall()})
    rows = import_queue.get_queue().snapshot(orgs, spaces, limit=200)
    started = [t for t in rows["tickets"] if t["started"] is not None]
    return [t["workspace"] for t in sorted(started, key=lambda t: t["started"])]


def test_second_organization_is_served_before_the_backlog_of_the_first(client, security_account, monkeypatch):
    from src.security import auth
    org = security_account["organization_id"]
    a = [_space(client, org, f"L08 equite A{i}") for i in range(3)]
    other = auth.create_organization("Synthetic L08 Tenant equite")
    other_admin, _ = _member(security_account, other, "l08-fair@example.invalid", "org_admin")
    b = _space(other_admin, other, "L08 equite B")
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_upload, client, a[0])]
        assert hold.entered.wait(timeout=10)
        for sid in a[1:]:
            futures.append(pool.submit(_upload, client, sid))
            _wait_queued(client, sid)
        futures.append(pool.submit(_upload, other_admin, b))           # arrivée APRÈS les 2 en attente de A
        _wait_queued(other_admin, b)
        hold.release.set()
        assert all(f.result(timeout=60).status_code == 200 for f in futures)
    assert _started_order(a + [b]) == [a[0], b, a[1], a[2]]              # B ne subit pas l'arriéré de A


def test_global_saturation_is_a_clean_429_for_every_organization(client, security_account, monkeypatch):
    from src.security import auth
    org = security_account["organization_id"]
    a, a2 = _space(client, org, "L08 sature A"), _space(client, org, "L08 sature A2")
    other = auth.create_organization("Synthetic L08 Tenant sature")
    other_admin, _ = _member(security_account, other, "l08-full@example.invalid", "org_admin")
    b = _space(other_admin, other, "L08 sature B")
    monkeypatch.setenv("HORIZON_IMPORT_QUEUE_MAX", "2")
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_upload, client, a)
        assert hold.entered.wait(timeout=10)
        second = pool.submit(_upload, client, a2)
        _wait_queued(client, a2)
        full = _upload(other_admin, b)
        hold.release.set()
        assert first.result(timeout=30).status_code == 200 and second.result(timeout=30).status_code == 200
    assert full.status_code == 429 and full.json()["detail"]["code"] == "import_queue_full"
    from src.workspace.store import get_workspace
    assert not list((get_workspace(b).path / "upload").rglob("*.csv"))      # rien reçu ni écrit


def test_expired_wait_is_a_503_and_nothing_is_processed(client, security_account, monkeypatch):
    org = security_account["organization_id"]
    a, b = _space(client, org, "L08 expire A"), _space(client, org, "L08 expire B")
    monkeypatch.setenv("HORIZON_IMPORT_QUEUE_WAIT_SECONDS", "1")
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_upload, client, a)
        assert hold.entered.wait(timeout=10)
        late = _upload(client, b)
        hold.release.set()
        assert first.result(timeout=30).status_code == 200
    assert late.status_code == 503 and late.json()["detail"]["code"] == "import_queue_expired"
    from src.workspace.store import get_workspace
    assert not list((get_workspace(b).path / "upload").rglob("*.csv"))
    rows = {t["workspace"]: t for t in client.get("/api/imports/queue").json()["tickets"]}
    assert rows[b]["state"] == "expired" and rows[b]["started"] is None and rows[b]["wait_seconds"] >= 1


def test_pending_uploads_count_against_the_organization_quota(client, security_account, monkeypatch):
    org = security_account["organization_id"]
    a, b = _space(client, org, "L08 quota A"), _space(client, org, "L08 quota B")
    from src.security import auth
    used = auth.organization_storage_usage(org)
    hold = Hold(monkeypatch)
    payload = b"Date,Magasin,Article,Qte\n" + b"2024-01-01,A,P1,1\n" * 4000          # ~70 Ko
    monkeypatch.setenv("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES", str(used + 100_000))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(lambda: client.post(f"/api/spaces/{a}/upload",
                                                files={"file": ("a.csv", payload, "text/csv")}))
        assert hold.entered.wait(timeout=10)
        # 70 Ko réservés par le premier dépôt + 70 Ko annoncés > 100 Ko libres : refus AVANT réception
        over = client.post(f"/api/spaces/{b}/upload", files={"file": ("b.csv", payload, "text/csv")})
        hold.release.set()
        first.result(timeout=30)
    assert over.status_code == 413 and over.json()["detail"] == "Quota de stockage de l'organisation dépassé."
    from src.workspace.store import get_workspace
    assert not list((get_workspace(b).path / "upload").rglob("*.csv"))


def test_data_version_changed_while_waiting_makes_the_plan_stale(client, security_account, monkeypatch):
    """Pendant l'attente, le verrou d'opération de l'espace (tenu dès l'admission par la route) bloque toute
    autre modification PAR L'API (409). Un écrivain qui contournerait l'API (autre processus) peut encore
    publier : le plan confirmé, revérifié sous le verrou de publication au démarrage, est alors `plan_stale`."""
    import pandas as pd
    from src.workspace.ingest import ingest
    from src.workspace.store import get_workspace
    org = security_account["organization_id"]
    sid = _space(client, org, "L08 version pendant attente")
    other = _space(client, org, "L08 version autre espace")

    def frame(start, end, bump=0):
        return pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": "M1", "Article": "A1",
                              "Qte": str(d.day % 5 + 1 + bump)} for d in pd.date_range(start, end)])

    def body(df, name):
        up = client.post(f"/api/spaces/{sid}/upload",
                         files={"file": (name, df.to_csv(index=False).encode("utf-8"), "text/csv")})
        assert up.status_code == 200, up.text
        u = up.json()
        return {"upload_id": u["upload_id"], "mapping": u["mapping"], "missing_days": "zero", "holidays": "none"}
    first = client.post(f"/api/spaces/{sid}/import", json=body(frame("2024-01-01", "2024-06-30"), "v1.csv"))
    assert first.status_code == 200, first.text
    fix = body(frame("2024-06-01", "2024-06-30", bump=2), "fix.csv")
    pre = client.post(f"/api/spaces/{sid}/import", json=fix)
    assert pre.status_code == 409, pre.text
    d = pre.json()["detail"]
    confirmed = {**fix, "mode": "correction", "confirm": True, "plan": d["plan"], "correction": d["proposed_scope"]}
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        busy = pool.submit(_upload, client, other)                      # occupe le créneau
        assert hold.entered.wait(timeout=10)
        waiting = pool.submit(client.post, f"/api/spaces/{sid}/import", json=confirmed)
        _wait_queued(client, sid)
        blocked = client.post(f"/api/spaces/{sid}/import", json=fix)    # autre modification par l'API
        assert blocked.status_code == 409 and "opération" in blocked.text
        mapping = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
                   "price": None, "on_promo": None, "stock": None}
        july = frame("2024-07-01", "2024-07-31")
        ingest(get_workspace(sid), july, mapping, upload_name="juillet.csv",               # hors API
               upload_bytes=july.to_csv(index=False).encode("utf-8"), missing_days="zero", holidays="none")
        hold.release.set()
        assert busy.result(timeout=60).status_code == 200
        stale = waiting.result(timeout=60)
    assert stale.status_code in (409, 422) and "plan_stale" in stale.text, stale.text[:300]
    assert len(client.get(f"/api/spaces/{sid}/versions").json()["versions"]) == 2       # correction non appliquée


def test_platform_admin_sees_only_member_organizations_and_host_counters(client, security_account, monkeypatch):
    from src.security import auth
    other = auth.create_organization("Synthetic L08 Tenant admin")
    other_admin, _ = _member(security_account, other, "l08-admin-view@example.invalid", "org_admin")
    b = _space(other_admin, other, "L08 admin B")
    hold = Hold(monkeypatch)
    a = _space(client, security_account["organization_id"], "L08 admin A")
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_upload, client, a)
        assert hold.entered.wait(timeout=10)
        second = pool.submit(_upload, other_admin, b)
        ticket = _wait_queued(other_admin, b)
        view = client.get("/api/imports/queue")                     # administrateur de plateforme (+ « demo »)
        assert view.status_code == 200
        assert all(t["workspace"] != b for t in view.json()["tickets"])        # pas membre de l'organisation B
        assert view.json()["host"]["queued"] >= 1                              # compteurs anonymes
        assert client.delete(f"/api/imports/queue/{ticket['id']}").status_code in (403, 404)
        hold.release.set()
        assert first.result(timeout=30).status_code == 200 and second.result(timeout=30).status_code == 200


def test_training_submission_is_not_blocked_by_a_running_import(client, security_account, monkeypatch, tmp_path):
    import pandas as pd
    from src.serve import web
    from src.workspace import jobs
    from src.workspace.queue import TrainingQueue
    org = security_account["organization_id"]
    trained = _space(client, org, "L08 entrainement")
    rows = [f"{d.strftime('%Y-%m-%d')},M1,A1,{d.day % 5 + 1}" for d in pd.date_range("2023-01-01", "2024-06-30")]
    up = client.post(f"/api/spaces/{trained}/upload",
                     files={"file": ("v.csv", ("Date,Magasin,Article,Qte\n" + "\n".join(rows)).encode(), "text/csv")})
    assert up.status_code == 200, up.text
    u = up.json()
    done = client.post(f"/api/spaces/{trained}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                              "missing_days": "zero", "holidays": "none"})
    assert done.status_code == 200, done.text
    _grant_training_consent(client, trained)
    queue = TrainingQueue(tmp_path / "training-queue.sqlite", max_pending=2)
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setattr(jobs, "persistent_queue", lambda: queue)
    monkeypatch.setattr(web, "persistent_queue", lambda: queue)
    other = _space(client, org, "L08 import pendant entrainement")
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=1) as pool:
        importing = pool.submit(_upload, client, other)
        assert hold.entered.wait(timeout=10)
        t0 = time.monotonic()
        submitted = client.post(f"/api/spaces/{trained}/train")          # file d'entraînement distincte
        assert time.monotonic() - t0 < 5
        hold.release.set()
        assert importing.result(timeout=30).status_code == 200
    assert submitted.status_code == 202, submitted.text
    assert client.get(f"/api/spaces/{trained}/job").json()["state"] == "queued"
