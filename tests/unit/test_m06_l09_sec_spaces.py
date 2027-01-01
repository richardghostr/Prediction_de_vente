"""M06-L09-SEC / SEC-D (UX-76) : `auth.accessible_spaces` optimisé, règles d'accès inchangées.

`reference_accessible_spaces` est la copie exacte de l'implémentation antérieure (M02, au SHA 7ed6d66). Les deux
sont comparées, à l'identique (mêmes espaces, identifiants, rôles, organisations, ordre), sur des cas limites :
plusieurs organisations et rôles, organisation désactivée, compte désactivé, appartenance retirée, espace rattaché
mais absent du disque, dossier non rattaché, métadonnées d'un autre espace, fichier illisible, administrateur de
plateforme (entrée « démo »). Données synthétiques dans le dossier temporaire du test."""
import json
import secrets
import time

import pytest


def reference_accessible_spaces(principal):
    """Copie de l'implémentation M02 antérieure à SEC-D (ne pas modifier : c'est la référence)."""
    from src.security import auth
    from src.security.auth import _workspace_path, connection, memberships_for
    from src.workspace.store import list_workspaces
    with connection() as db:
        rows = db.execute("""
            SELECT b.workspace_slug,b.organization_id,o.name AS organization_name
            FROM workspace_bindings b
            JOIN memberships m ON m.organization_id=b.organization_id AND m.user_id=?
            JOIN organizations o ON o.id=b.organization_id
            JOIN users u ON u.id=m.user_id
            WHERE o.status='active' AND u.status='active'
        """, (principal.id,)).fetchall()
        bindings = {row["workspace_slug"]: dict(row) for row in rows}
    existing = {workspace.slug: workspace for workspace in list_workspaces()}
    visible = []
    for slug, binding in bindings.items():
        workspace = existing.get(slug)
        if workspace is None or _workspace_path(slug) is None:
            continue
        visible.append({
            "id": slug,
            "name": workspace.name,
            "kind": "workspace",
            "has_data": workspace.has_data,
            "organization_id": binding["organization_id"],
            "organization_name": binding["organization_name"],
            "role": next((m["role"] for m in memberships_for(principal.id)
                          if m["organization_id"] == binding["organization_id"]), "viewer"),
        })
    visible.sort(key=lambda item: (item["organization_name"].casefold(), item["name"].casefold()))
    if principal.is_platform_admin:
        visible.insert(0, {"id": "demo", "name": "Démo — données de référence", "kind": "demo"})
    assert auth  # référence figée
    return visible


@pytest.fixture
def world(tmp_path, monkeypatch):
    from src.security import auth
    from src.workspace.store import create_workspace
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(tmp_path / "sec.sqlite"))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "ws"))
    auth.initialize_database()
    pw = secrets.token_urlsafe(20)
    admin_id = auth.create_initial_platform_admin("plat@example.invalid", "Plateforme", pw)
    root = auth.Principal(admin_id, "plat@example.invalid", "Plateforme", True)
    orgs = {k: auth.create_organization(n) for k, n in
            (("a", "Zèbre SA"), ("b", "alpha sarl"), ("c", "Organisation désactivée"), ("d", "Étrangère"))}
    users = {}
    for key, roles in (("multi", {"a": "viewer", "b": "org_admin", "c": "analyst"}), ("solo", {"a": "analyst"}),
                       ("gone", {"a": "viewer"})):
        email = f"{key}@example.invalid"
        tok, _ = auth.create_invitation(root, orgs[next(iter(roles))], email, roles[next(iter(roles))])
        uid = auth.accept_invitation(tok, key, pw)["user"]["id"]
        for o, r in list(roles.items())[1:]:
            auth.add_membership(uid, orgs[o], r)
        users[key] = auth.Principal(uid, email, key, False)
    auth.add_membership(admin_id, orgs["d"], "org_admin")
    slugs = {}
    names = ["Épicerie", "épicerie bis", "Alpha", "zoo", "Données", "Magasin 東京", "Vide"]
    for i, n in enumerate(names):
        ws = create_workspace(n)
        slugs[n] = ws.slug
        org = orgs["a"] if i % 3 == 0 else orgs["b"] if i % 3 == 1 else orgs["c"]
        auth.create_workspace_binding(ws.slug, org, admin_id)
        if i % 2 == 0:
            (ws.path / "pipeline.yaml").write_text("data: {}\n", encoding="utf-8")
    foreign = create_workspace("Étranger")
    auth.create_workspace_binding(foreign.slug, orgs["d"], admin_id)
    create_workspace("Non rattaché")                                   # dossier sans rattachement
    # rattaché mais absent du disque
    with auth.connection(write=True) as db:
        db.execute("INSERT INTO workspace_bindings VALUES('fantome-absent',?,?,?)", (orgs["a"], admin_id, time.time()))
        db.execute("UPDATE organizations SET status='disabled' WHERE id=?", (orgs["c"],))
    # métadonnées d'un autre espace, puis fichier illisible
    meta = tmp_path / "ws" / slugs["zoo"] / "workspace.json"
    m = json.loads(meta.read_text(encoding="utf-8")); m["slug"] = "autre"; meta.write_text(json.dumps(m), encoding="utf-8")
    (tmp_path / "ws" / slugs["Vide"] / "workspace.json").write_text("{pas du json", encoding="utf-8")
    auth.change_membership(root, orgs["a"], users["gone"].id, remove=True)
    return {"auth": auth, "root": root, "users": users, "orgs": orgs, "slugs": slugs}


def test_equivalence_with_previous_implementation(world):
    auth = world["auth"]
    principals = [world["root"], *world["users"].values()]
    for p in principals:
        assert auth.accessible_spaces(p) == reference_accessible_spaces(p), p.email
    multi = auth.accessible_spaces(world["users"]["multi"])
    # rôle propre à chaque organisation, organisation désactivée et espaces invalides exclus
    assert {(s["organization_id"], s["role"]) for s in multi} == {(world["orgs"]["a"], "viewer"),
                                                                 (world["orgs"]["b"], "org_admin")}
    ids = {s["id"] for s in multi}
    assert "fantome-absent" not in ids and world["slugs"]["zoo"] not in ids and world["slugs"]["Vide"] not in ids
    assert auth.accessible_spaces(world["users"]["gone"]) == []          # appartenance retirée : plus rien
    assert auth.accessible_spaces(world["root"])[0]["id"] == "demo"


def test_equivalence_after_revocation_and_disable(world):
    auth = world["auth"]
    solo = world["users"]["solo"]
    assert auth.accessible_spaces(solo) == reference_accessible_spaces(solo) != []
    auth.disable_user(solo.id)
    assert auth.accessible_spaces(solo) == reference_accessible_spaces(solo) == []


def test_single_sql_query_whatever_the_number_of_spaces(world, monkeypatch):
    """Aucune requête par ligne : une seule connexion, quel que soit le nombre d'espaces visibles."""
    auth = world["auth"]
    opened = []
    real = auth.connection

    def counting(*a, **k):
        opened.append(1)
        return real(*a, **k)
    monkeypatch.setattr(auth, "connection", counting)
    assert len(auth.accessible_spaces(world["users"]["multi"])) >= 3
    assert len(opened) == 1
