"""M06-L09-SEC / SEC-E (C) : le refus serveur du « dernier administrateur » tient sous modifications concurrentes.

Deux administrateurs d'une organisation s'abaissent (ou se retirent) mutuellement au même instant : la vérification
et l'écriture sont dans une même transaction `BEGIN IMMEDIATE` (M02, inchangé), donc une seule opération réussit et
l'organisation garde toujours un administrateur actif. Comptes synthétiques."""
import secrets
import threading

import pytest


@pytest.fixture
def org(tmp_path, monkeypatch):
    from src.security import auth
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(tmp_path / "sec.sqlite"))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "ws"))
    auth.initialize_database()
    pw = secrets.token_urlsafe(20)
    uid = auth.create_initial_platform_admin("plat@example.invalid", "Plateforme", pw)
    root = auth.Principal(uid, "plat@example.invalid", "Plateforme", True)
    return auth, root, pw


def _two_admins(auth, root, pw):
    o = auth.create_organization(f"Concurrence {secrets.token_hex(3)}")
    admins = []
    for k in ("a", "b"):
        email = f"{k}-{secrets.token_hex(3)}@example.invalid"
        tok, _ = auth.create_invitation(root, o, email, "org_admin")
        u = auth.accept_invitation(tok, k, pw)["user"]
        admins.append(auth.Principal(u["id"], email, k, False))
    return o, admins


def _active_admins(auth, o):
    with auth.connection() as db:
        return db.execute("SELECT COUNT(*) FROM memberships m JOIN users u ON u.id=m.user_id "
                          "WHERE m.organization_id=? AND m.role='org_admin' AND u.status='active'", (o,)).fetchone()[0]


@pytest.mark.parametrize("remove", [False, True])
@pytest.mark.parametrize("round_", range(3))
def test_mutual_demotion_keeps_one_admin(org, remove, round_):
    auth, root, pw = org
    o, (a, b) = _two_admins(auth, root, pw)
    barrier = threading.Barrier(2)
    out = {}

    def act(actor, target):
        barrier.wait()
        try:
            auth.change_membership(actor, o, target.id, None if remove else "viewer", remove=remove)
            out[actor.id] = "ok"
        except auth.SecurityError as exc:
            out[actor.id] = type(exc).__name__
    ts = [threading.Thread(target=act, args=(a, b)), threading.Thread(target=act, args=(b, a))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert sorted(out.values()).count("ok") == 1, out
    assert _active_admins(auth, o) == 1
