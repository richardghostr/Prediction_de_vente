import base64

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from src.serve.access import OperatorAccess


def test_operator_gate(monkeypatch):
    monkeypatch.setenv("HORIZON_ACCESS_USER", "operator")
    monkeypatch.setenv("HORIZON_ACCESS_PASSWORD", "test-only-password-123")

    async def endpoint(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[Route("/", endpoint, methods=["GET", "POST"])])
    client = TestClient(OperatorAccess(app))
    assert client.get("/").status_code == 401
    assert client.get("/", headers={"Authorization": "Basic !!!"}).status_code == 401
    assert client.get("/", auth=("operator", "wrong")).status_code == 401
    auth = ("operator", "test-only-password-123")
    assert client.get("/", auth=auth).status_code == 200
    assert client.post("/", auth=auth, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403


def test_safe_health_probes_do_not_require_operator_auth(monkeypatch):
    monkeypatch.setenv("HORIZON_ACCESS_USER", "operator")
    monkeypatch.setenv("HORIZON_ACCESS_PASSWORD", "test-only-password-123")

    async def endpoint(request):
        return PlainTextResponse("ok")

    app = Starlette(routes=[
        Route("/health/live", endpoint),
        Route("/health/ready", endpoint),
        Route("/", endpoint),
    ])
    client = TestClient(OperatorAccess(app))
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.get("/").status_code == 401


def test_incomplete_configuration_fails(monkeypatch):
    monkeypatch.setenv("HORIZON_ACCESS_USER", "operator")
    monkeypatch.delenv("HORIZON_ACCESS_PASSWORD", raising=False)
    with pytest.raises(RuntimeError):
        OperatorAccess(Starlette())
