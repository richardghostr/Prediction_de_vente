import asyncio

from fastapi import HTTPException
import pytest

from src.security.middleware import MAX_JSON_BODY, RequestBodyLimitMiddleware


def test_streamed_body_without_content_length_is_bounded():
    messages = [
        {"type": "http.request", "body": b"x" * MAX_JSON_BODY, "more_body": True},
        {"type": "http.request", "body": b"y", "more_body": False},
    ]
    scope = {"type": "http", "method": "POST", "path": "/api/auth/login", "headers": []}

    async def receive():
        return messages.pop(0)

    async def send(_message):
        return None

    async def app(_scope, limited_receive, _send):
        await limited_receive()
        await limited_receive()

    middleware = RequestBodyLimitMiddleware(app)

    async def exercise():
        with pytest.raises(HTTPException) as error:
            await middleware(scope, receive, send)
        assert error.value.status_code == 413
        assert "limite autorisée de 2 Mio" in error.value.detail
        assert "aucune modification n'a été appliquée" in error.value.detail

    asyncio.run(exercise())


def test_chunked_upload_body_is_bounded_without_content_length(monkeypatch):
    from src.serve import web
    from src.security import middleware as security_middleware

    monkeypatch.setattr(web, "MAX_UPLOAD", 8)
    monkeypatch.setattr(security_middleware, "UPLOAD_BODY_OVERHEAD", 0)
    messages = [
        {"type": "http.request", "body": b"x" * 8, "more_body": True},
        {"type": "http.request", "body": b"y", "more_body": False},
    ]
    scope = {"type": "http", "method": "POST", "path": "/api/spaces/acme/upload", "headers": []}

    async def receive():
        return messages.pop(0)

    async def send(_message):
        return None

    async def app(_scope, limited_receive, _send):
        await limited_receive()
        await limited_receive()

    async def exercise():
        with pytest.raises(HTTPException) as error:
            await RequestBodyLimitMiddleware(app)(scope, receive, send)
        assert error.value.status_code == 413
        assert "limite autorisée de 8 octets" in error.value.detail
        assert "données précédentes ne sont pas modifiées" in error.value.detail

    asyncio.run(exercise())


def test_declared_oversized_body_is_rejected_before_app_runs():
    called = False
    sent = []
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/auth/login",
        "headers": [(b"content-length", str(MAX_JSON_BODY + 1).encode("ascii"))],
    }

    async def receive():
        raise AssertionError("the request body should not be read")

    async def send(message):
        sent.append(message)

    async def app(_scope, _receive, _send):
        nonlocal called
        called = True

    middleware = RequestBodyLimitMiddleware(app)
    asyncio.run(middleware(scope, receive, send))
    assert not called
    assert sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 413
    body = b"".join(message.get("body", b"") for message in sent)
    assert b"limite autoris\xc3\xa9e de 2 Mio" in body
