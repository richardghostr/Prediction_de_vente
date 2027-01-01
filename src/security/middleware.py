"""Fail-closed session, CSRF, request-size, audit, and response-header middleware."""
from __future__ import annotations

from http.cookies import SimpleCookie
import logging
import re
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.responses import JSONResponse

from src.security import auth

logger = logging.getLogger("horizon.security")
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
PUBLIC_PATHS = {"/", "/favicon.svg", "/health/live", "/health/ready"}
PUBLIC_AUTH_POSTS = {"/api/auth/login", "/api/auth/invitations/accept"}
UPLOAD_SUFFIXES = ("/upload", "/plan", "/fill", "/inventory/imports/preview")
# M05-L09-B : le dépôt d'un fichier d'inventaire suit la limite des dépôts ; la route plafonne en plus à 64 Mio
# (lecture en flux, `inventory_api.MAX_INVENTORY_UPLOAD`). Les autres routes d'inventaire gardent la limite JSON.
# M03-L09 : dépôt du parcours guidé (`POST /api/spaces/{space}/imports`), même limite que `/upload` ; les étapes
# JSON (`/imports/{id}/mapping`, `/check`…) gardent la limite JSON.
# M06-L09-BIS : dépôt d'un référentiel produits (`POST /api/spaces/{space}/catalog/imports`), même règle que
# l'inventaire : limite des dépôts ici, plafond de 64 Mio en flux dans la route (`catalog.store.MAX_UPLOAD`) ;
# aperçu, publication et réactivation gardent la limite JSON.
_GUIDED_DEPOSIT = re.compile(r"^/api/spaces/[^/]+/(?:catalog/)?imports$")
MAX_JSON_BODY = 2 * 1024 * 1024
UPLOAD_BODY_OVERHEAD = 16 * 1024 * 1024


def _cookies(scope) -> dict[str, str]:
    headers = dict(scope.get("headers", ()))
    raw = headers.get(b"cookie", b"").decode("latin-1", errors="ignore")
    parsed = SimpleCookie()
    try:
        parsed.load(raw)
    except Exception:
        return {}
    return {key: morsel.value for key, morsel in parsed.items()}


def _origin_is_same_host(origin: str, host_header: str) -> bool:
    try:
        parsed_origin = urlsplit(origin)
        parsed_host = urlsplit("//" + host_header)
        if (parsed_origin.scheme not in ("http", "https") or not parsed_origin.hostname
                or not parsed_host.hostname or parsed_host.username or parsed_host.password
                or parsed_origin.username or parsed_origin.password):
            return False
        scheme = parsed_origin.scheme.lower()
        origin_port = parsed_origin.port or (443 if scheme == "https" else 80)
        host_port = parsed_host.port or (443 if scheme == "https" else 80)
        return parsed_origin.hostname.casefold() == parsed_host.hostname.casefold() and origin_port == host_port
    except ValueError:
        return False


def _is_upload(path: str) -> bool:
    return (path.startswith("/api/spaces/") and path.endswith(UPLOAD_SUFFIXES)) or bool(_GUIDED_DEPOSIT.match(path))


def _request_limit(path: str) -> int:
    if _is_upload(path):
        from src.serve.web import MAX_UPLOAD
        return MAX_UPLOAD + UPLOAD_BODY_OVERHEAD
    return MAX_JSON_BODY


def _request_too_large_detail(
    path: str, limit: int, observed_bytes: int | None = None, *, declared: bool = False,
) -> str:
    if _is_upload(path):
        from src.serve.web import MAX_UPLOAD, _format_upload_size

        upload_limit = _format_upload_size(MAX_UPLOAD)
        state = "déclaré" if declared else "reçu"
        observed = (
            f" Le corps multipart {state} est de {observed_bytes:,} octets.".replace(",", " ")
            if observed_bytes is not None else ""
        )
        return (
            f"Votre dépôt dépasse la limite autorisée de {upload_limit} (métadonnées multipart comprises)."
            f"{observed} Réduisez le volume des fichiers avant de réessayer; les données précédentes ne sont "
            "pas modifiées."
        )
    limit_mib = f"{limit / 1024 ** 2:,.0f}".replace(",", " ")
    return (
        f"Le corps de la requête dépasse la limite autorisée de {limit_mib} Mio. Réduisez le contenu avant "
        "de réessayer; aucune modification n'a été appliquée."
    )


class RequestBodyLimitMiddleware:
    """Bound declared and streamed request bodies, including chunked requests without a length."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") in SAFE_METHODS:
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        limit = _request_limit(path)
        headers = dict(scope.get("headers", ()))
        declared = headers.get(b"content-length")
        if declared is not None:
            try:
                size = int(declared)
            except (TypeError, ValueError):
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
                return
            if size < 0:
                await JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)(scope, receive, send)
                return
            if size > limit:
                await JSONResponse(
                    {"detail": _request_too_large_detail(path, limit, size, declared=True)}, status_code=413,
                )(scope, receive, send)
                return

        total = 0

        async def limited_receive():
            nonlocal total
            message = await receive()
            if message.get("type") == "http.request":
                total += len(message.get("body", b""))
                if total > limit:
                    raise HTTPException(status_code=413, detail=_request_too_large_detail(path, limit, total))
            return message

        await self.app(scope, limited_receive, send)


class SecurityMiddleware:
    """Protect every API route except the explicit login/invitation/public allowlist."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()
        public = path in PUBLIC_PATHS or path.startswith("/assets/")
        public_auth = method == "POST" and path in PUBLIC_AUTH_POSTS
        protected = (path.startswith("/api/") and not public_auth) or path in {
            "/health", "/model-info", "/metrics", "/predict",
        }
        state = scope.setdefault("state", {})
        state["request_id"] = __import__("secrets").token_hex(16)
        principal = None
        cookies = _cookies(scope)
        session_token = cookies.get("horizon_session")

        if protected or public_auth:
            try:
                session = auth.authenticate_session(session_token)
            except Exception:
                logger.exception("Security session lookup failed")
                await JSONResponse({"detail": "Authentication service unavailable"}, status_code=503,
                                   headers={"Cache-Control": "no-store"})(scope, receive, send)
                return
            principal = session.principal if session else None
            state["principal"] = principal
            state["session_token"] = session_token
            if protected and not principal:
                await JSONResponse({"detail": "Authentication required"}, status_code=401,
                                   headers={"Cache-Control": "no-store"})(scope, receive, send)
                return

        if method not in SAFE_METHODS and (protected or public_auth):
            request_headers = dict(scope.get("headers", ()))
            origin = request_headers.get(b"origin")
            host = request_headers.get(b"host", b"").decode("latin-1", errors="ignore")
            if origin and not _origin_is_same_host(origin.decode("latin-1", errors="ignore"), host):
                await JSONResponse({"detail": "Cross-origin request denied"}, status_code=403,
                                   headers={"Cache-Control": "no-store"})(scope, receive, send)
                return
            if protected:
                csrf_header = request_headers.get(b"x-csrf-token", b"").decode("latin-1", errors="ignore")
                csrf_cookie = cookies.get("horizon_csrf")
                if not auth.csrf_token_valid(session_token, csrf_cookie) or not csrf_header \
                        or not auth.csrf_token_valid(session_token, csrf_header) \
                        or not __import__("hmac").compare_digest(csrf_cookie or "", csrf_header):
                    await JSONResponse({"detail": "CSRF validation failed"}, status_code=403,
                                       headers={"Cache-Control": "no-store"})(scope, receive, send)
                    return

        if path in {"/health", "/model-info", "/metrics", "/predict"}:
            if not principal or not principal.is_platform_admin:
                await JSONResponse({"detail": "Resource not found"}, status_code=404,
                                   headers={"Cache-Control": "no-store"})(scope, receive, send)
                return

        status_code = 500

        async def audited_send(message):
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 500))
            await send(message)

        try:
            await self.app(scope, receive, audited_send)
        finally:
            if principal and path.startswith("/api/") and method not in SAFE_METHODS:
                try:
                    route = scope.get("route")
                    route_path = getattr(route, "path", path)
                    path_params = scope.get("path_params") or {}
                    organization_id = state.get("organization_id")
                    workspace_slug = (
                        state.get("workspace_slug") or path_params.get("space") or path_params.get("workspace")
                    )
                    result = "success" if status_code < 400 else "denied" if status_code in (401, 403, 404) else "failure"
                    auth.audit_event(
                        actor_id=principal.id,
                        request_id=state.get("request_id"),
                        organization_id=organization_id,
                        workspace_slug=workspace_slug,
                        action=f"{method} {route_path}",
                        resource_type="api_route",
                        resource_id=workspace_slug,
                        result=result,
                        reason_code=None if result == "success" else f"http_{status_code}",
                    )
                except Exception:
                    logger.exception("Security audit write failed")


class SecurityHeadersMiddleware:
    """Apply baseline headers and the same-origin enforcing content security policy."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        path = scope.get("path", "")
        state = scope.setdefault("state", {})
        request_id = state.get("request_id") or __import__("secrets").token_hex(16)
        state["request_id"] = request_id

        async def send_with_headers(message):
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", ()))
                existing = {key.lower() for key, _ in headers}
                response_headers = {
                    b"x-content-type-options": b"nosniff",
                    b"referrer-policy": b"strict-origin-when-cross-origin",
                    b"permissions-policy": b"camera=(), microphone=(), geolocation=()",
                    b"x-frame-options": b"SAMEORIGIN",
                    # Isolation d'origine : l'application n'ouvre aucune fenêtre et ne sert aucune ressource à
                    # une autre origine (SPA servie par la même origine).
                    b"cross-origin-opener-policy": b"same-origin",
                    b"cross-origin-resource-policy": b"same-origin",
                    b"content-security-policy": (
                        b"default-src 'self'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; "
                        b"img-src 'self' data:; font-src 'self' data:; connect-src 'self'; worker-src 'none'; "
                        b"object-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'self'"
                    ),
                    b"x-request-id": request_id.encode("ascii"),
                }
                if path.startswith("/api/") or path in {"/", "/health", "/health/live", "/health/ready"}:
                    response_headers[b"cache-control"] = b"no-store"
                from src.security.auth import is_secure_cookie
                if __import__("os").environ.get("HORIZON_ENV", "production").strip().lower() == "production":
                    response_headers[b"strict-transport-security"] = b"max-age=63072000"
                for key, value in response_headers.items():
                    if key not in existing:
                        headers.append((key, value))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
