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


def test_csrf_origin_and_security_headers(security_account):
    from src.serve.api import app

    browser = TestClient(app)
    login = browser.post("/api/auth/login", json={
        "email": security_account["email"], "password": security_account["password"],
    })
    assert login.status_code == 200
    csrf = browser.cookies.get("horizon_csrf")
    assert csrf
    payload = {"name": "Blocked Mutation", "organization_id": security_account["organization_id"]}
    assert browser.post("/api/spaces", json=payload).status_code == 403
    cross_origin = browser.post(
        "/api/spaces", json=payload,
        headers={"Origin": "https://attacker.example.invalid", "X-CSRF-Token": csrf},
    )
    assert cross_origin.status_code == 403
    headers = browser.get("/health/live").headers
    assert headers["x-content-type-options"] == "nosniff"
    assert headers["referrer-policy"] == "strict-origin-when-cross-origin"
    assert headers["cache-control"] == "no-store"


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
