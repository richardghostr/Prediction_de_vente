"""SEC-07 (consolidation M01-M03) : garde-fous de configuration en production et attributs du cookie de session.

Aucune exposition réseau : configuration lue par `validate_production_security_config` et cookie émis par l'API
via le client de test, sur une identité synthétique.
"""
import pytest


@pytest.mark.parametrize("env,message", [
    ({"HORIZON_ENV": "production", "HORIZON_COOKIE_SECURE": "0", "HORIZON_ALLOWED_HOSTS": "horizon.example"},
     "Secure cookies are mandatory"),
    ({"HORIZON_ENV": "production", "HORIZON_COOKIE_SECURE": "1", "HORIZON_ALLOWED_HOSTS": ""},
     "HORIZON_ALLOWED_HOSTS is required"),
    ({"HORIZON_ENV": "production", "HORIZON_COOKIE_SECURE": "maybe", "HORIZON_ALLOWED_HOSTS": "horizon.example"},
     "must be 0 or 1"),
])
def test_production_refuses_insecure_configuration(monkeypatch, env, message):
    from src.security import auth
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(RuntimeError, match=message):
        auth.validate_production_security_config()


def test_production_defaults_are_secure_and_wildcard_hosts_are_refused(monkeypatch):
    from src.security import auth
    monkeypatch.delenv("HORIZON_ENV", raising=False)            # défaut : production
    monkeypatch.delenv("HORIZON_COOKIE_SECURE", raising=False)  # défaut : cookie Secure
    monkeypatch.setenv("HORIZON_ALLOWED_HOSTS", "horizon.example")
    monkeypatch.setenv("HORIZON_ENFORCE_TRAINING_CONTEXT", "1")
    auth.validate_production_security_config()
    assert auth.is_secure_cookie() is True
    monkeypatch.setenv("HORIZON_ALLOWED_HOSTS", "*")
    with pytest.raises(RuntimeError, match="explicit"):
        auth.trusted_hosts()


def test_session_cookie_is_secure_httponly_and_samesite_when_secure_mode_is_on(monkeypatch, security_account):
    from fastapi.testclient import TestClient
    from src.serve.api import app
    monkeypatch.setenv("HORIZON_COOKIE_SECURE", "1")
    client = TestClient(app, base_url="https://testserver")
    r = client.post("/api/auth/login", json={"email": security_account["email"],
                                             "password": security_account["password"]})
    assert r.status_code == 200, r.text
    cookies = {h.split("=", 1)[0]: h.lower() for h in r.headers.get_list("set-cookie")}
    session = cookies["horizon_session"]
    assert "secure" in session and "httponly" in session and "samesite=lax" in session
    assert "secure" in cookies["horizon_csrf"] and "httponly" not in cookies["horizon_csrf"]   # lu par le client


@pytest.mark.parametrize("env,hsts", [("production", True), ("development", False)])
def test_security_headers_isolate_origin_and_hsts_only_in_production(monkeypatch, env, hsts):
    from fastapi.testclient import TestClient
    from src.serve.api import app
    monkeypatch.setenv("HORIZON_ENV", env)
    response = TestClient(app).get("/health/live")
    assert response.headers["cross-origin-opener-policy"] == "same-origin"
    assert response.headers["cross-origin-resource-policy"] == "same-origin"
    assert "report-only" not in " ".join(response.headers.keys()).lower()
    assert ("strict-transport-security" in response.headers) is hsts
    if hsts:
        assert response.headers["strict-transport-security"] == "max-age=63072000"
