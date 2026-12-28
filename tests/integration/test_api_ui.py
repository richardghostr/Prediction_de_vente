"""API de prévision historique (/health, /model-info, /metrics, /predict) sur le run de test."""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(trained_run, authenticated_client_factory):
    from src.serve.api import app
    return authenticated_client_factory(app)


@pytest.fixture(scope="module")
def records(panel):
    df = panel[panel.date >= "2023-11-01"][["date", "store_id", "product_id", "quantity", "price", "on_promo"]]
    df = df.assign(date=df.date.dt.strftime("%Y-%m-%d"))
    return df.astype(object).where(df.notna(), None).to_dict("records")


def test_anonymous_login_is_public_but_workspace_api_is_protected(security_account):
    from src.serve.api import app

    anonymous = TestClient(app)
    assert anonymous.get("/api/spaces").status_code == 401
    response = anonymous.post("/api/auth/login", json={
        "email": security_account["email"], "password": security_account["password"],
    })
    assert response.status_code == 200, response.text


def test_login_rate_limit_returns_calculated_retry_after(monkeypatch):
    from src.security import auth
    from src.serve.api import app

    def rate_limited(*_args, **_kwargs):
        raise auth.RateLimitExceeded(37)

    monkeypatch.setattr(auth, "authenticate_credentials", rate_limited)
    response = TestClient(app).post("/api/auth/login", json={
        "email": "qa-user@example.invalid", "password": "incorrect",
    })
    assert response.status_code == 429
    assert response.headers["retry-after"] == "37"
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["detail"] == "Too many authentication attempts"


def test_csrf_origin_and_security_headers(security_account):
    from src.serve.api import app

    browser = TestClient(app)
    fixed_token = "a" * 43
    browser.cookies.set("horizon_session", fixed_token)
    login = browser.post("/api/auth/login", json={
        "email": security_account["email"], "password": security_account["password"],
    })
    assert login.status_code == 200
    assert browser.cookies.get("horizon_session", domain="testserver.local", path="/") != fixed_token
    csrf = browser.cookies.get("horizon_csrf")
    assert csrf
    payload = {"name": "Blocked Mutation", "organization_id": security_account["organization_id"]}
    assert browser.post("/api/spaces", json=payload).status_code == 403
    assert browser.post("/api/auth/logout").status_code == 403
    assert browser.post("/api/auth/change-password", json={
        "current_password": security_account["password"],
        "new_password": "a new sufficiently long password",
    }).status_code == 403
    cross_origin_invitation = browser.post(
        "/api/auth/invitations/accept",
        json={"token": "x" * 43, "display_name": "Test User", "password": "a long enough password"},
        headers={"Origin": "https://attacker.example.invalid"},
    )
    assert cross_origin_invitation.status_code == 403
    cross_origin = browser.post(
        "/api/spaces", json=payload,
        headers={"Origin": "https://attacker.example.invalid", "X-CSRF-Token": csrf},
    )
    assert cross_origin.status_code == 403
    headers = browser.get("/health/live").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert headers["content-security-policy"] == (
        "default-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
        "img-src 'self' data:; font-src 'self' data:; connect-src 'self'; worker-src 'none'; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'self'"
    )
    assert "content-security-policy-report-only" not in headers
    assert headers["cache-control"] == "no-store"


def test_known_cross_tenant_workspace_ids_are_hidden_on_all_resource_routes(security_account):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    from src.workspace.store import create_workspace

    organization_b = auth.create_organization("Synthetic Cross-Tenant B")
    workspace_b = create_workspace("Synthetic Private Workspace B")
    auth.create_workspace_binding(workspace_b.slug, organization_b, security_account["user_id"])

    browser = TestClient(app)
    login = browser.post("/api/auth/login", json={
        "email": security_account["email"], "password": security_account["password"],
    })
    assert login.status_code == 200, login.text
    csrf = browser.cookies.get("horizon_csrf")
    assert csrf
    browser.headers.update({"X-CSRF-Token": csrf})

    visible = browser.get("/api/spaces")
    assert visible.status_code == 200
    assert workspace_b.slug not in {item["id"] for item in visible.json()}

    space = workspace_b.slug
    cases = [
        ("GET", f"/api/spaces/{space}", None),
        ("GET", f"/api/spaces/{space}/stores?q=a", None),
        ("DELETE", f"/api/spaces/{space}", {"confirm": workspace_b.name}),
        ("POST", f"/api/spaces/{space}/upload", None),
        ("POST", f"/api/spaces/{space}/assemble", {"upload_id": "a" * 32, "overrides": {}}),
        ("POST", f"/api/spaces/{space}/import", {"upload_id": "a" * 32, "mapping": {}}),
        ("GET", f"/api/spaces/{space}/quality", None),
        ("PUT", f"/api/spaces/{space}/exclusions", {"keys": []}),
        ("PUT", f"/api/spaces/{space}/unreliable", {"apply": False}),
        ("GET", f"/api/spaces/{space}/calendar", None),
        ("PUT", f"/api/spaces/{space}/calendar", {"calendar": None}),
        ("POST", f"/api/spaces/{space}/train", None),
        ("GET", f"/api/spaces/{space}/job", None),
        ("POST", f"/api/spaces/{space}/job/cancel", None),
        ("GET", f"/api/spaces/{space}/dashboard", None),
        ("GET", f"/api/spaces/{space}/forecasts", None),
        ("GET", f"/api/spaces/{space}/forecasts.csv", None),
        ("GET", f"/api/spaces/{space}/series?store=store&product=product", None),
        ("POST", f"/api/spaces/{space}/simulate", {
            "store": "store", "product": "product", "horizon": 7, "plan": [],
        }),
        ("GET", f"/api/spaces/{space}/performance", None),
        ("GET", f"/api/spaces/{space}/explain", None),
        ("GET", f"/api/spaces/{space}/tracking", None),
        ("GET", f"/api/spaces/{space}/plan", None),
        ("POST", f"/api/spaces/{space}/plan", None),
        ("DELETE", f"/api/spaces/{space}/plan/{'b' * 32}", None),
        ("DELETE", f"/api/spaces/{space}/plan", None),
        ("GET", f"/api/spaces/{space}/plan/modele.csv", None),
        ("POST", f"/api/spaces/{space}/fill", None),
        ("GET", f"/api/spaces/{space}/fill/modele.csv", None),
        ("GET", f"/api/spaces/{space}/fill/{'c' * 32}/download", None),
    ]
    for method, path, body in cases:
        response = browser.request(method, path, json=body) if body is not None else browser.request(method, path)
        assert response.status_code == 404, f"{method} {path}: {response.status_code} {response.text}"

    cross_org_creation = browser.post("/api/spaces", json={
        "name": "Platform Admin Managed Workspace", "organization_id": organization_b,
    })
    assert cross_org_creation.status_code == 201, cross_org_creation.text
    created_slug = cross_org_creation.json()["id"]
    with pytest.raises(auth.WorkspaceNotVisible):
        auth.authorize_workspace(auth.Principal(
            security_account["user_id"], security_account["email"],
            "Synthetic QA Administrator", True,
        ), created_slug, "read")
    org_events = auth.audit_events(
        auth.Principal(security_account["user_id"], security_account["email"],
                       "Synthetic QA Administrator", True),
        organization_b,
    )
    assert any(
        event["action"] == "POST /api/spaces"
        and event["organization_id"] == organization_b
        and event["resource_id"] == created_slug
        for event in org_events
    )


def test_historical_global_routes_reject_non_platform_members(security_account):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app

    platform_admin = auth.Principal(
        security_account["user_id"], security_account["email"], "Synthetic QA Administrator", True,
    )
    invitation, _expires_at = auth.create_invitation(
        platform_admin, security_account["organization_id"],
        "global-route-analyst@example.invalid", "analyst",
    )
    auth.accept_invitation(invitation, "Global Route Analyst", "global route test passphrase")
    browser = TestClient(app)
    login = browser.post("/api/auth/login", json={
        "email": "global-route-analyst@example.invalid", "password": "global route test passphrase",
    })
    assert login.status_code == 200, login.text

    for path in ("/health", "/model-info", "/metrics"):
        assert browser.get(path).status_code == 404
    assert browser.post("/predict", json={}).status_code == 403


def test_workspace_creation_is_audited_with_tenant_context(client, security_account):
    organization_id = security_account["organization_id"]
    created = client.post("/api/spaces", json={
        "name": "Audited Workspace", "organization_id": organization_id,
    })
    assert created.status_code == 201, created.text
    events = client.get(f"/api/security/organizations/{organization_id}/audit")
    assert events.status_code == 200
    assert any(
        event["action"] == "POST /api/spaces"
        and event["organization_id"] == organization_id
        and event["resource_id"] == created.json()["id"]
        for event in events.json()["events"]
    )


def test_health_and_model_info(client, trained_run):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["run_id"] == trained_run.name
    mi = client.get("/model-info").json()
    assert mi["validation"]["WAPE"] > 0 and mi["test"]["WAPE"] > 0 and mi["selection"]["selected"] == mi["model"]
    m = client.get("/metrics").json()
    assert set(m["candidates"]) >= {"naive", "lightgbm"}


def test_predict(client, records):
    r = client.post("/predict", json={"records": records, "horizon": 7})
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["total"]) == 7 and len(j["per_series"]) == 7 * 4
    assert all(row["quantity_pred"] >= 0 for row in j["per_series"])


def test_predict_accepts_legacy_value_alias(client, records):
    legacy = [{**{k: v for k, v in r.items() if k != "quantity"}, "value": r["quantity"]} for r in records]
    assert client.post("/predict", json={"records": legacy}).status_code == 200


@pytest.mark.parametrize("patch", [{"quantity": -3}, {"price": 0}, {"date": "pas une date"}])
def test_predict_rejects_invalid_records(client, records, patch):
    bad = [dict(records[0], **patch)] + records[1:]
    assert client.post("/predict", json={"records": bad}).status_code == 422


def test_predict_rejects_duplicates(client, records):
    r = client.post("/predict", json={"records": records + records[:1]})
    assert r.status_code == 422 and "doublon" in r.json()["detail"]
