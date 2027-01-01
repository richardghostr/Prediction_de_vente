"""M06-L09 : lectures de l'administration et du compte (contrat `administration/1`).

Lecture seule. Aucune route d'écriture : les écritures restent celles de M02 (`src/security/api.py` : invitation,
rôle, retrait, mot de passe) et des modules métier (calendrier M04, réglages M05). Chaque lecture d'organisation
passe par `auth.require_organization_admin` (membre non administrateur : 403 ; organisation étrangère ou
inexistante : 404, sans rien révéler). Jamais de jeton, d'empreinte, d'identifiant de requête, de chemin local ni
de donnée commerciale.

- `GET /api/account`                      : mon profil (tout utilisateur connecté, sur lui-même seulement) ;
- `GET /api/account/permissions`          : matrice des droits (identique pour tous) et mes rôles ;
- `GET /api/admin/organizations/{o}/overview`     : l'organisation (administrateurs) ;
- `GET /api/admin/organizations/{o}/spaces`       : ses espaces, état léger, paginé ;
- `GET /api/admin/organizations/{o}/invitations`  : invitations connues (statuts dérivés, jamais le jeton ni son
  empreinte ; identifiant public à sens unique), filtrées par statut, recherche, paginées (M06-L09-SEC) ;
- `GET /api/admin/organizations/{o}/activity`     : activité administrative traduite.
"""
from __future__ import annotations

import datetime as dt
import re
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request

from src.security import auth
from src.serve import permissions as P

router = APIRouter(prefix="/api", tags=["administration"])
_ORG_RE = re.compile(r"[A-Za-z0-9-]{1,64}\Z")
NO_STORE = {"Cache-Control": "no-store"}


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _principal(request: Request) -> auth.Principal:
    principal = getattr(request.state, "principal", None)
    if principal is None:
        raise HTTPException(401, "Authentication required", headers=NO_STORE)
    return principal


def _admin(request: Request, organization_id: str) -> auth.Principal:
    principal = _principal(request)
    if not _ORG_RE.fullmatch(organization_id or ""):
        raise HTTPException(404, "Organisation introuvable.")
    try:
        auth.require_organization_admin(principal, organization_id)
    except auth.WorkspaceNotVisible as exc:
        raise HTTPException(404, "Organisation introuvable.") from exc
    except auth.PermissionDenied as exc:
        raise HTTPException(403, "L'administration de cette organisation est réservée à ses administrateurs.") from exc
    return principal


# ------------------------------------------------------------------------------------------------ compte
@router.get("/account")
def account(request: Request):
    principal = _principal(request)
    with auth.connection() as db:
        user = db.execute("SELECT email,display_name,status,created_at FROM users WHERE id=?",
                          (principal.id,)).fetchone()
        token = getattr(request.state, "session_token", None)
        session = db.execute("SELECT created_at,last_seen_at,expires_at FROM auth_sessions WHERE session_hash=?",
                             (auth._digest(token),)).fetchone() if token else None
        # espaces rattachés par organisation : même décompte que la vue d'ensemble et la liste paginée (une requête,
        # aucune lecture de dossier ; `accessible_spaces` relirait chaque espace : 4 s pour 1 000 espaces en L09)
        per_org: Dict[str, int] = {r[0]: r[1] for r in db.execute(
            "SELECT b.organization_id, COUNT(*) FROM workspace_bindings b JOIN memberships m "
            "ON m.organization_id=b.organization_id AND m.user_id=? GROUP BY b.organization_id", (principal.id,)).fetchall()}
    memberships = [{**m, "role_label": P.ROLE_LABELS.get(m["role"], m["role"]),
                    "spaces": per_org.get(m["organization_id"], 0)} for m in auth.memberships_for(principal.id)]
    return {
        "schema": "compte/1",
        "user": {"email": user["email"], "display_name": user["display_name"], "status": user["status"],
                 "created_at": _iso(user["created_at"]), "is_platform_admin": principal.is_platform_admin},
        "memberships": memberships,
        "session": {"started_at": _iso(session["created_at"]) if session else None,
                    "expires_at": _iso(session["expires_at"]) if session else None,
                    "idle_minutes": auth.SESSION_IDLE_SECONDS // 60,
                    "absolute_hours": auth.SESSION_ABSOLUTE_SECONDS // 3600},
        "capabilities": {
            "change_password": True,
            "forgotten_password": False,
            "admin_password_reset": False,
            "session_list": False,
            "sign_out_everywhere": "via_password_change",
            "profile_edit": False,
        },
    }


@router.get("/account/permissions")
def account_permissions(request: Request):
    principal = _principal(request)
    out = P.matrix()
    out["mine"] = [{"organization_id": m["organization_id"], "organization_name": m["organization_name"],
                    "role": m["role"], "role_label": P.ROLE_LABELS.get(m["role"], m["role"])}
                   for m in auth.memberships_for(principal.id)]
    out["platform_admin"] = principal.is_platform_admin
    return out


# ------------------------------------------------------------------------------------------------ organisation
def _members(db, organization_id: str) -> List[Dict[str, Any]]:
    return [dict(r) for r in db.execute("""
        SELECT u.id,u.display_name,u.status,m.role FROM memberships m JOIN users u ON u.id=m.user_id
        WHERE m.organization_id=?""", (organization_id,)).fetchall()]


def _bound_slugs(db, organization_id: str) -> List[str]:
    return [r[0] for r in db.execute("SELECT workspace_slug FROM workspace_bindings WHERE organization_id=? "
                                     "ORDER BY workspace_slug", (organization_id,)).fetchall()]


@router.get("/admin/organizations/{organization_id}/overview")
def organization_overview(organization_id: str, request: Request):
    principal = _admin(request, organization_id)
    now = time.time()
    with auth.connection() as db:
        org = db.execute("SELECT name,status,created_at FROM organizations WHERE id=?", (organization_id,)).fetchone()
        members = _members(db, organization_id)
        inv = db.execute("""SELECT
              SUM(CASE WHEN i.accepted_at IS NULL AND r.revoked_at IS NULL AND i.expires_at>? THEN 1 ELSE 0 END),
              SUM(CASE WHEN i.accepted_at IS NULL AND r.revoked_at IS NULL AND i.expires_at<=? THEN 1 ELSE 0 END),
              SUM(CASE WHEN i.accepted_at IS NULL AND r.revoked_at IS NOT NULL THEN 1 ELSE 0 END)
            FROM invitations i LEFT JOIN invitation_revocations r ON r.token_hash=i.token_hash
            WHERE i.organization_id=?""", (now, now, organization_id)).fetchone()
        slugs = _bound_slugs(db, organization_id)
    by_role = {r: sum(1 for m in members if m["role"] == r) for r in auth.ROLES}
    mine = next((m["role"] for m in members if m["id"] == principal.id), None)
    return {
        "schema": "administration/1",
        "organization": {"id": organization_id, "name": org["name"], "status": org["status"],
                         "created_at": _iso(org["created_at"])},
        "my_role": mine or ("platform_admin" if principal.is_platform_admin else None),
        "members": {"total": len(members), "by_role": by_role,
                    "disabled": sum(1 for m in members if m["status"] != "active"),
                    "active_admins": sum(1 for m in members if m["role"] == "org_admin" and m["status"] == "active")},
        "invitations": {"pending": int(inv[0] or 0), "expired": int(inv[1] or 0), "revoked": int(inv[2] or 0)},
        "spaces": {"total": len(slugs)},
        "rules": [
            "Une organisation garde toujours au moins un administrateur actif : le serveur refuse de retirer le dernier.",
            "Modifier le rôle d'un membre ou le retirer ferme toutes ses sessions ouvertes.",
            "Une invitation est un lien à usage unique, valable 72 heures ; Horizon n'envoie aucun message. "
            "Une invitation en attente peut être révoquée : le lien devient inutilisable.",
        ],
    }


def _space_state(slug: str) -> Dict[str, Any]:
    from src.inventory import store as ST
    from src.utils.clock import server_today
    from src.workspace import dataset_ops, versions
    from src.workspace.jobs import latest_job_status
    from src.workspace.store import get_workspace
    try:
        ws = get_workspace(slug)
        name = ws.name
    except (FileNotFoundError, KeyError, ValueError, OSError):
        return {"id": slug, "name": None, "state": "missing"}
    out: Dict[str, Any] = {"id": slug, "name": name, "has_data": ws.has_data}
    try:
        info = versions.lineage(ws.path)
        vid = info.get("dataset_version_id")
        out["versions"] = len(versions.version_ids(ws.path))
        published = versions.describe(ws.path, vid).get("created_at") if vid else None
        out["last_published_at"] = published
        if published:
            out["age_days"] = (server_today() - dt.date.fromisoformat(str(published)[:10])).days
        model = dataset_ops.model_status(ws.path)
        out["model"] = model.get("state")
    except Exception:                                   # état illisible : signalé, jamais deviné
        out["model"] = out.get("model") or "unreadable"
    try:
        out["inventory_batches"] = len(ST.manifest(ws.path).get("batches", []))
    except Exception:
        out["inventory_batches"] = None
    job = None
    if ws.has_data:
        try:
            job = latest_job_status(ws.config_path)
        except Exception:
            job = None
    running = bool(job and job.get("state") in ("queued", "claimed", "running", "cancelling"))
    out["training"] = "running" if running else None
    if not ws.has_data:
        state = "empty"
    elif running:
        state = "processing"
    elif out.get("model") == "different":
        state = "model_behind"
    elif out.get("model") in ("aligned", "unknown"):
        state = "forecasts"
    else:
        state = "data"
    out["state"] = state
    return out


@router.get("/admin/organizations/{organization_id}/spaces")
def organization_spaces(organization_id: str, request: Request, page: int = Query(1, ge=1, le=10_000),
                        size: int = Query(25, ge=1, le=50)):
    _admin(request, organization_id)
    with auth.connection() as db:
        slugs = _bound_slugs(db, organization_id)
    chunk = slugs[(page - 1) * size: page * size]
    rows = [_space_state(s) for s in chunk]
    return {"schema": "administration/1", "total": len(slugs), "page": page, "size": size, "rows": rows}


_INV_STATUSES = ("pending", "accepted", "expired", "revoked")


@router.get("/admin/organizations/{organization_id}/invitations")
def organization_invitations(organization_id: str, request: Request,
                             status: Optional[str] = Query(None, pattern="^(pending|accepted|expired|revoked|history)$"),
                             q: Optional[str] = Query(None, max_length=120),
                             page: int = Query(1, ge=1, le=10_000), size: int = Query(25, ge=1, le=100)):
    """Invitations de l'organisation. En attente d'abord (expiration la plus proche en tête), puis l'historique du plus
    récent au plus ancien. `membership_active` distingue une invitation acceptée d'un accès encore actif."""
    _admin(request, organization_id)
    now = time.time()
    with auth.connection() as db:
        rows = db.execute("""
            SELECT i.token_hash,i.email,i.role,i.created_at,i.expires_at,i.accepted_at,
                   u.display_name AS created_by, r.revoked_at, ru.display_name AS revoked_by,
                   (m.user_id IS NOT NULL) AS membership_active
            FROM invitations i
            LEFT JOIN users u ON u.id=i.created_by
            LEFT JOIN invitation_revocations r ON r.token_hash=i.token_hash
            LEFT JOIN users ru ON ru.id=r.revoked_by
            LEFT JOIN memberships m ON m.user_id=i.accepted_user_id AND m.organization_id=i.organization_id
            WHERE i.organization_id=?""", (organization_id,)).fetchall()
    items = []
    for r in rows:
        st = auth.invitation_state(r, now)
        items.append((st, r))
    counts = {k: sum(1 for st, _ in items if st == k) for k in _INV_STATUSES}
    needle = (q or "").strip().casefold()
    chosen = [(st, r) for st, r in items
              if (status is None or st == status or (status == "history" and st != "pending")) and (not needle or needle in r["email"].casefold())]
    chosen.sort(key=lambda x: (0, x[1]["expires_at"]) if x[0] == "pending" else (1, -x[1]["created_at"]))
    total = len(chosen)
    out = []
    for st, r in chosen[(page - 1) * size: page * size]:
        out.append({"id": auth.invitation_public_id(r["token_hash"]), "email": r["email"], "role": r["role"],
                    "role_label": P.ROLE_LABELS.get(r["role"], r["role"]), "status": st,
                    "created_at": _iso(r["created_at"]), "expires_at": _iso(r["expires_at"]),
                    "accepted_at": _iso(r["accepted_at"]), "created_by": r["created_by"],
                    "revoked_at": _iso(r["revoked_at"]), "revoked_by": r["revoked_by"],
                    "membership_active": bool(r["membership_active"]) if st == "accepted" else None,
                    "revocable": st == "pending"})
    return {"schema": "administration/1", "invitations": out, "total": total, "page": page, "size": size,
            "counts": counts, "known_statuses": list(_INV_STATUSES),
            "note": "Révoquer une invitation en attente rend son lien inutilisable ; cela ne retire aucun accès "
                    "existant. Une invitation acceptée ne se révoque pas : retirez le membre si nécessaire."}


# Actions traduites. Les autres écritures sont comptées, jamais détaillées.
_ACTIONS = {
    "membership.invitation_create": "Invitation créée",
    "auth.invitation_accept": "Invitation acceptée",
    "membership.invitation_revoke": "Invitation révoquée",
    "membership.role_change": "Rôle modifié",
    "membership.revoke": "Accès retiré",
    "organization.create": "Organisation créée",
    "workspace.assign": "Espace rattaché à l'organisation",
    "POST /api/spaces": "Espace créé",
    "DELETE /api/spaces/{space}": "Espace supprimé",
    "PUT /api/spaces/{space}/calendar": "Jours de fermeture modifiés",
    "PUT /api/spaces/{space}/inventory/settings": "Réglages de commande modifiés",
    "POST /api/spaces/{space}/training-consent": "Entraînement autorisé sur une version",
    "POST /api/spaces/{space}/imports/{iid}/publish": "Version de données publiée",
    "POST /api/spaces/{space}/versions/{vid}/activate": "Version de données réactivée",
    "POST /api/spaces/{space}/train": "Entraînement demandé",
}
_RESULTS = {"success": "réussi", "denied": "refusé", "failure": "échec"}


@router.get("/admin/organizations/{organization_id}/activity")
def organization_activity(organization_id: str, request: Request, limit: int = Query(50, ge=1, le=200)):
    principal = _admin(request, organization_id)
    events = auth.audit_events(principal, organization_id, limit=500)
    from src.workspace.store import list_workspaces
    with auth.connection() as db:
        names = {m["id"]: m["display_name"] for m in _members(db, organization_id)}
        bound = set(_bound_slugs(db, organization_id))
        invitees = {}
        if any(e["resource_type"] == "invitation" and e["resource_id"] for e in events):
            invitees = {auth.invitation_public_id(r[0]): r[1] for r in db.execute(
                "SELECT token_hash,email FROM invitations WHERE organization_id=?", (organization_id,)).fetchall()}
    seen = bound | {e["workspace_slug"] for e in events if e["workspace_slug"]}    # espaces déjà connus de l'organisation
    spaces = {w.slug: w.name for w in list_workspaces() if w.slug in seen}
    rows, other = [], 0
    for e in events:
        label = _ACTIONS.get(e["action"])
        if e["action"] == "workspace.assign" and (e.get("details") or {}).get("state") == "transferred_out":
            label = "Espace transféré vers une autre organisation"
        if label is None:
            other += 1
            continue
        actor = names.get(e["actor_id"]) if e["actor_id"] else None
        target = None
        if e["resource_type"] == "membership" and e["resource_id"]:
            target = names.get(e["resource_id"]) or "ancien membre"
        elif e["resource_type"] == "invitation" and e["resource_id"]:
            target = invitees.get(e["resource_id"])
        elif e["workspace_slug"]:
            target = spaces.get(e["workspace_slug"]) or "espace supprimé ou non rattaché"
        role = (e.get("details") or {}).get("role")
        rows.append({"at": _iso(e["occurred_at"]), "action": label,
                     "actor": actor or ("ancien membre" if e["actor_id"] else "inconnu"),
                     "target": target, "role": P.ROLE_LABELS.get(role) if role else None,
                     "result": _RESULTS.get(e["result"], e["result"])})
        if len(rows) >= limit:
            break
    return {"schema": "administration/1", "events": rows, "other_operations": other, "scanned": len(events),
            "note": "Journal d'audit du serveur, non signé : il décrit les opérations enregistrées, il ne constitue "
                    "pas une preuve infalsifiable."}
