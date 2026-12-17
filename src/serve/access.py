"""Temporary single-operator protection, not tenant authorization.

Enable with HORIZON_ACCESS_PASSWORD and HORIZON_ACCESS_USER.
Use only behind HTTPS or on loopback. Never expose unprotected Horizon.
"""
import base64
import binascii
import hmac
import os

from starlette.responses import PlainTextResponse


class OperatorAccess:
    def __init__(self, app):
        self.app = app
        self.user = os.environ.get("HORIZON_ACCESS_USER", "")
        self.password = os.environ.get("HORIZON_ACCESS_PASSWORD", "")
        if bool(self.user) != bool(self.password):
            raise RuntimeError("Configure both HORIZON_ACCESS_USER and HORIZON_ACCESS_PASSWORD")
        if self.password and (len(self.password) < 16 or ":" in self.user):
            raise RuntimeError("Invalid operator credentials: password must have at least 16 characters")

    async def __call__(self, scope, receive, send):
        public_health_paths = {"/health/live", "/health/ready"}
        if (scope["type"] != "http" or not self.password
                or scope.get("path") in public_health_paths):
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        auth = headers.get(b"authorization", b"")
        scheme, _, encoded = auth.partition(b" ")
        valid = False
        if scheme.lower() == b"basic":
            try:
                raw = base64.b64decode(encoded, validate=True)
                expected = (self.user + ":" + self.password).encode("utf-8")
                valid = hmac.compare_digest(raw, expected)
            except (ValueError, binascii.Error):
                pass
        if not valid:
            response = PlainTextResponse(
                "Authentication required", status_code=401,
                headers={"WWW-Authenticate": 'Basic realm="Horizon", charset="UTF-8"',
                         "Cache-Control": "no-store"},
            )
            await response(scope, receive, send)
            return
        # Reject cross-origin browser mutations (Basic credentials may be cached).
        if scope["method"] not in ("GET", "HEAD", "OPTIONS"):
            if headers.get(b"sec-fetch-site") == b"cross-site":
                await PlainTextResponse("Cross-site request denied", status_code=403)(scope, receive, send)
                return
        await self.app(scope, receive, send)
