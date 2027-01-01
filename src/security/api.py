"""Session, invitation, organization-administration, and audit HTTP endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from src.security import auth

router = APIRouter(prefix="/api/auth", tags=["identity"])
admin_router = APIRouter(prefix="/api/security", tags=["security administration"])


class LoginPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=512)


class ChangePasswordPayload(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=512)
    new_password: str = Field(..., min_length=12, max_length=128)


class AcceptInvitationPayload(BaseModel):
    token: str = Field(..., min_length=32, max_length=100)
    display_name: str = Field(..., min_length=1, max_length=120)
    password: Optional[str] = Field(None, min_length=12, max_length=128)


class OrganizationPayload(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)


class InvitationPayload(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    role: str = Field(..., pattern="^(viewer|analyst|org_admin)$")


class MembershipPayload(BaseModel):
    role: str = Field(..., pattern="^(viewer|analyst|org_admin)$")


class WorkspaceAssignmentPayload(BaseModel):
    organization_id: str = Field(..., min_length=1, max_length=64)
    reassign: bool = False


def principal_from_request(request: Request) -> auth.Principal:
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise HTTPException(401, "Authentication required", headers={"Cache-Control": "no-store"})
    return principal


def _audit(request: Request, *, actor_id: Optional[str], action: str, result: str,
           organization_id: Optional[str] = None, workspace_slug: Optional[str] = None,
           resource_type: str = "identity",
           resource_id: Optional[str] = None, reason_code: Optional[str] = None,
           details: Optional[dict] = None) -> None:
    auth.audit_event(
        actor_id=actor_id,
        action=action,
        result=result,
        request_id=getattr(request.state, "request_id", None),
        organization_id=organization_id,
        workspace_slug=workspace_slug,
        resource_type=resource_type,
        resource_id=resource_id,
        reason_code=reason_code,
        details=details,
    )


def _set_session_cookies(response: Response, token: str, csrf: str) -> None:
    secure = auth.is_secure_cookie()
    response.set_cookie(
        "horizon_session", token, max_age=auth.SESSION_ABSOLUTE_SECONDS, path="/",
        secure=secure, httponly=True, samesite="lax",
    )
    response.set_cookie(
        "horizon_csrf", csrf, max_age=auth.SESSION_ABSOLUTE_SECONDS, path="/",
        secure=secure, httponly=False, samesite="lax",
    )


def _clear_session_cookies(response: Response) -> None:
    secure = auth.is_secure_cookie()
    response.delete_cookie("horizon_session", path="/", secure=secure, httponly=True, samesite="lax")
    response.delete_cookie("horizon_csrf", path="/", secure=secure, httponly=False, samesite="lax")


def _public_user(principal: auth.Principal) -> dict:
    return {
        "id": principal.id,
        "email": principal.email,
        "display_name": principal.display_name,
        "is_platform_admin": principal.is_platform_admin,
        "organizations": auth.memberships_for(principal.id),
    }


@router.post("/login")
def login(body: LoginPayload, request: Request, response: Response):
    remote_address = request.client.host if request.client else "unknown"
    try:
        user = auth.authenticate_credentials(body.email, body.password, remote_address)
    except auth.RateLimitExceeded as exc:
        _audit(request, actor_id=None, action="auth.login", result="denied", reason_code="rate_limited")
        raise HTTPException(
            429,
            "Too many authentication attempts",
            headers={"Retry-After": str(exc.retry_after), "Cache-Control": "no-store"},
        ) from exc
    except auth.InvalidCredentials as exc:
        _audit(request, actor_id=None, action="auth.login", result="denied", reason_code="credentials_rejected")
        raise HTTPException(401, "Invalid email or password", headers={"Cache-Control": "no-store"}) from exc
    token, csrf = auth.create_session(user["id"])
    principal = auth.Principal(user["id"], user["email"], user["display_name"], user["is_platform_admin"])
    _set_session_cookies(response, token, csrf)
    _audit(request, actor_id=principal.id, action="auth.login", result="success")
    return {"user": _public_user(principal)}


@router.post("/logout")
def logout(request: Request, response: Response):
    principal = principal_from_request(request)
    auth.revoke_session(getattr(request.state, "session_token", None))
    _clear_session_cookies(response)
    _audit(request, actor_id=principal.id, action="auth.logout", result="success")
    return {"status": "signed_out"}


@router.get("/me")
def me(request: Request):
    return {"user": _public_user(principal_from_request(request))}


@router.post("/change-password")
def change_password(body: ChangePasswordPayload, request: Request, response: Response):
    """Changement de mot de passe (session + CSRF exigés par le middleware). M06-L09-SEC (SEC-B) : échecs limités par
    compte (429 + Retry-After) ; messages en français ; ni mot de passe ni empreinte dans l'audit."""
    principal = principal_from_request(request)
    try:
        token, csrf = auth.change_password(principal.id, body.current_password, body.new_password)
    except auth.RateLimitExceeded as exc:
        _audit(request, actor_id=principal.id, action="auth.password_change", result="denied",
               reason_code="rate_limited")
        minutes = max(1, -(-exc.retry_after // 60))
        raise HTTPException(429, {
            "code": "password_change_rate_limited",
            "message": "Trop d'essais du mot de passe actuel. Réessayez dans "
                       f"{minutes} minute{'s' if minutes > 1 else ''} ; votre session reste ouverte.",
            "retry_after": exc.retry_after,
        }, headers={"Retry-After": str(exc.retry_after), "Cache-Control": "no-store"}) from exc
    except auth.InvalidCredentials as exc:
        _audit(request, actor_id=principal.id, action="auth.password_change", result="denied",
               reason_code="credentials_rejected")
        raise HTTPException(400, {"code": "current_password_incorrect",
                                  "message": "Le mot de passe actuel est incorrect."},
                            headers={"Cache-Control": "no-store"}) from exc
    _set_session_cookies(response, token, csrf)
    _audit(request, actor_id=principal.id, action="auth.password_change", result="success")
    return {"status": "password_changed"}


@router.post("/invitations/accept")
def accept_invitation(body: AcceptInvitationPayload, request: Request, response: Response):
    principal = getattr(request.state, "principal", None)
    try:
        accepted = auth.accept_invitation(body.token, body.display_name, body.password, principal)
    except auth.InvitationRequiresSignIn as exc:
        raise HTTPException(401, str(exc)) from exc
    except (auth.InvalidInvitation, ValueError) as exc:
        raise HTTPException(400, "Invitation is invalid or expired") from exc
    if principal is None:
        token, csrf = auth.create_session(accepted["user"]["id"])
        _set_session_cookies(response, token, csrf)
        principal = auth.Principal(
            accepted["user"]["id"], accepted["user"]["email"], accepted["user"]["display_name"], False
        )
    _audit(request, actor_id=principal.id, action="auth.invitation_accept", result="success",
           organization_id=accepted["organization_id"])
    return {"status": "accepted", "user": _public_user(principal)}


def _require_platform_admin(request: Request) -> auth.Principal:
    principal = principal_from_request(request)
    if not principal.is_platform_admin:
        raise HTTPException(403, "Platform administrator role required")
    return principal


def _map_security_error(exc: Exception) -> HTTPException:
    if isinstance(exc, auth.WorkspaceNotVisible):
        return HTTPException(404, "Resource not found")
    if isinstance(exc, auth.PermissionDenied):
        return HTTPException(403, "Action not permitted")
    if isinstance(exc, auth.SecurityError):
        return HTTPException(409, str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(422, str(exc))
    return HTTPException(500, "Security operation failed")


@admin_router.get("/organizations")
def manageable_organizations(request: Request):
    return {"organizations": auth.manageable_organizations(principal_from_request(request))}


@admin_router.post("/organizations", status_code=201)
def create_organization(body: OrganizationPayload, request: Request):
    principal = _require_platform_admin(request)
    try:
        organization_id = auth.create_organization(body.name)
    except ValueError as exc:
        raise _map_security_error(exc) from exc
    _audit(request, actor_id=principal.id, action="organization.create", result="success",
           organization_id=organization_id, resource_id=organization_id)
    return {"id": organization_id, "name": body.name.strip()}


@admin_router.get("/organizations/{organization_id}/members")
def list_members(organization_id: str, request: Request):
    principal = principal_from_request(request)
    try:
        return {"members": auth.organization_members(principal, organization_id)}
    except auth.SecurityError as exc:
        raise _map_security_error(exc) from exc


@admin_router.post("/organizations/{organization_id}/invitations", status_code=201)
def create_invitation(organization_id: str, body: InvitationPayload, request: Request):
    principal = principal_from_request(request)
    try:
        token, expires_at = auth.create_invitation(principal, organization_id, body.email, body.role)
    except (auth.SecurityError, ValueError) as exc:
        raise _map_security_error(exc) from exc
    _audit(request, actor_id=principal.id, action="membership.invitation_create", result="success",
           organization_id=organization_id, resource_type="invitation", details={"role": body.role})
    # The bearer token is returned once for secure out-of-band delivery; it is never stored in plaintext.
    return {"invitation_token": token, "expires_at": expires_at, "delivery": "manual"}


@admin_router.post("/organizations/{organization_id}/invitations/{invitation_id}/revoke")
def revoke_invitation(organization_id: str, invitation_id: str, request: Request):
    """Révocation d'une invitation en attente (SEC-C). 200 = révoquée et tracée ; 404 = inconnue ou étrangère ;
    409 = déjà acceptée, expirée ou révoquée (état renvoyé) ; 503 = rien n'a été appliqué (audit indisponible).
    Ne retire jamais un accès existant : le retrait d'un membre reste `DELETE .../members/{user_id}`."""
    principal = principal_from_request(request)
    try:
        revoked = auth.revoke_invitation(principal, organization_id, invitation_id,
                                         request_id=getattr(request.state, "request_id", None))
    except auth.InvitationNotPending as exc:
        messages = {
            "accepted": "Cette invitation a déjà été acceptée : elle ne peut plus être révoquée. Pour retirer l'accès, "
                        "retirez le membre.",
            "expired": "Cette invitation a expiré : elle est déjà inutilisable.",
            "revoked": "Cette invitation est déjà révoquée.",
        }
        raise HTTPException(409, {"code": "invitation_not_pending", "state": exc.state,
                                  "message": messages.get(exc.state, "Cette invitation n'est plus en attente.")}) from exc
    except auth.AuditUnavailable as exc:
        raise HTTPException(503, "Journal d'audit indisponible : aucune modification n'a été appliquée. "
                                 "Réessayez plus tard.") from exc
    except (auth.SecurityError, ValueError) as exc:
        raise _map_security_error(exc) from exc
    return {"status": "revoked", "invitation": {"id": revoked["id"], "email": revoked["email"], "role": revoked["role"]}}


@admin_router.patch("/organizations/{organization_id}/members/{user_id}")
def update_membership(organization_id: str, user_id: str, body: MembershipPayload, request: Request):
    principal = principal_from_request(request)
    try:
        auth.change_membership(principal, organization_id, user_id, body.role)
    except (auth.SecurityError, ValueError) as exc:
        raise _map_security_error(exc) from exc
    _audit(request, actor_id=principal.id, action="membership.role_change", result="success",
           organization_id=organization_id, resource_type="membership", resource_id=user_id,
           details={"role": body.role})
    return {"status": "updated"}


@admin_router.delete("/organizations/{organization_id}/members/{user_id}")
def remove_membership(organization_id: str, user_id: str, request: Request):
    principal = principal_from_request(request)
    try:
        auth.change_membership(principal, organization_id, user_id, remove=True)
    except (auth.SecurityError, ValueError) as exc:
        raise _map_security_error(exc) from exc
    _audit(request, actor_id=principal.id, action="membership.revoke", result="success",
           organization_id=organization_id, resource_type="membership", resource_id=user_id)
    return {"status": "revoked"}


@admin_router.get("/organizations/{organization_id}/audit")
def organization_audit(organization_id: str, request: Request, limit: int = 100):
    principal = principal_from_request(request)
    try:
        events = auth.audit_events(principal, organization_id, limit=limit)
    except (auth.SecurityError, ValueError) as exc:
        raise _map_security_error(exc) from exc
    return {"events": events}


@admin_router.post("/workspaces/{workspace_slug}/assign")
def assign_workspace(workspace_slug: str, body: WorkspaceAssignmentPayload, request: Request):
    """Rattachement d'un espace (administrateur de plateforme). Le rattachement et son audit sont écrits ensemble
    (SEC-A) : 200 = appliqué et tracé ; 503 = rien n'a été appliqué ; 409 = réaffectation non confirmée."""
    principal = _require_platform_admin(request)
    try:
        result = auth.assign_workspace(workspace_slug, body.organization_id, principal.id, reassign=body.reassign,
                                       request_id=getattr(request.state, "request_id", None))
    except auth.AuditUnavailable as exc:
        raise HTTPException(503, "Journal d'audit indisponible : aucune modification n'a été appliquée. "
                                 "Réessayez plus tard.") from exc
    except (auth.SecurityError, ValueError) as exc:
        raise _map_security_error(exc) from exc
    # Après validation de la transaction : l'espace ne doit plus être servi depuis un cache de l'ancienne
    # organisation. `invalidate` ne fait que vider un dictionnaire en mémoire.
    from src.serve import service
    service.invalidate(workspace_slug)
    return {"status": "assigned", "workspace": workspace_slug, "organization_id": body.organization_id,
            "outcome": result["outcome"]}


@admin_router.post("/users/{user_id}/disable")
def disable_user(user_id: str, request: Request):
    principal = _require_platform_admin(request)
    try:
        auth.disable_user(user_id)
    except auth.SecurityError as exc:
        raise _map_security_error(exc) from exc
    _audit(request, actor_id=principal.id, action="user.disable", result="success",
           resource_type="user", resource_id=user_id)
    return {"status": "disabled"}
