"""M06-L09-SEC / SEC-B : limitation des échecs au changement de mot de passe (`POST /api/auth/change-password`).

Convention (D-M06-101) : au plus `PASSWORD_CHANGE_MAX_FAILURES` (5) échecs de vérification du mot de passe actuel par
compte authentifié sur la fenêtre glissante de la connexion (`AUTH_WINDOW_SECONDS`, 15 min), puis 429 jusqu'à la sortie
de l'échec le plus ancien. Compteur propre au compte (ni partagé avec la connexion ni par adresse réseau) ; une réussite
l'efface. Horloge contrôlée pour les frontières. Comptes et mots de passe synthétiques, générés à l'exécution."""
from concurrent.futures import ThreadPoolExecutor
import secrets

import pytest
from fastapi.testclient import TestClient

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _pw():
    return "synthetique " + secrets.token_urlsafe(18)       # généré à l'exécution, jamais écrit dans le dépôt


@pytest.fixture
def store(tmp_path, monkeypatch):
    from src.security import auth
    monkeypatch.setenv("HORIZON_SECURITY_DB", str(tmp_path / "security.sqlite"))
    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    auth.initialize_database()
    return auth


def _user(auth, org=None):
    admin_pw = _pw()
    if org is None:
        admin = auth.create_initial_platform_admin(f"p-{secrets.token_hex(4)}@example.invalid", "Plateforme", admin_pw)
        org = auth.create_organization("SEC-B")
        root = auth.Principal(admin, "x", "Plateforme", True)
    else:
        root = org[1]
        org = org[0]
    email = f"u-{secrets.token_hex(4)}@example.invalid"
    pw = _pw()
    token, _ = auth.create_invitation(root, org, email, "viewer")
    uid = auth.accept_invitation(token, "Membre", pw)["user"]["id"]
    return {"id": uid, "email": email, "pw": pw, "org": (org, root)}


def test_limit_boundaries_with_controlled_clock(store, monkeypatch):
    auth = store
    u = _user(auth)
    t0 = 1_900_000_000.0
    clock = [t0]
    monkeypatch.setattr(auth.time, "time", lambda: clock[0])
    for _ in range(auth.PASSWORD_CHANGE_MAX_FAILURES):
        with pytest.raises(auth.InvalidCredentials):
            auth.change_password(u["id"], "mauvais mot de passe", _pw())
    # la limite s'applique même au bon mot de passe, avant toute vérification
    with pytest.raises(auth.RateLimitExceeded) as exc:
        auth.change_password(u["id"], u["pw"], _pw())
    assert exc.value.retry_after == auth.AUTH_WINDOW_SECONDS
    clock[0] = t0 + auth.AUTH_WINDOW_SECONDS - 1                  # une seconde avant la sortie de fenêtre
    with pytest.raises(auth.RateLimitExceeded) as exc:
        auth.change_password(u["id"], u["pw"], _pw())
    assert exc.value.retry_after == 1
    clock[0] = t0 + auth.AUTH_WINDOW_SECONDS                      # frontière exacte : rétabli
    new = _pw()
    token, csrf = auth.change_password(u["id"], u["pw"], new)
    assert auth.authenticate_session(token).principal.id == u["id"]


def test_sliding_window_and_reset_after_success(store, monkeypatch):
    auth = store
    u = _user(auth)
    t0 = 1_900_000_000.0
    clock = [t0]
    monkeypatch.setattr(auth.time, "time", lambda: clock[0])
    for i in range(auth.PASSWORD_CHANGE_MAX_FAILURES - 1):         # 4 échecs espacés d'une minute
        clock[0] = t0 + 60 * i
        with pytest.raises(auth.InvalidCredentials):
            auth.change_password(u["id"], "mauvais", _pw())
    new = _pw()
    auth.change_password(u["id"], u["pw"], new)                    # réussite : compteur effacé
    for _ in range(auth.PASSWORD_CHANGE_MAX_FAILURES):
        with pytest.raises(auth.InvalidCredentials):
            auth.change_password(u["id"], "mauvais", _pw())
    with pytest.raises(auth.RateLimitExceeded):
        auth.change_password(u["id"], new, _pw())
    # échecs espacés : la place se libère quand le plus ancien sort de la fenêtre
    v = _user(auth, u["org"])
    for i in range(auth.PASSWORD_CHANGE_MAX_FAILURES):
        clock[0] = t0 + 10_000 + 60 * i
        with pytest.raises(auth.InvalidCredentials):
            auth.change_password(v["id"], "mauvais", _pw())
    with pytest.raises(auth.RateLimitExceeded) as exc:
        auth.change_password(v["id"], v["pw"], _pw())
    assert exc.value.retry_after == auth.AUTH_WINDOW_SECONDS - 60 * (auth.PASSWORD_CHANGE_MAX_FAILURES - 1)


def test_no_effect_on_other_user_nor_on_login(store):
    auth = store
    a = _user(auth)
    b = _user(auth, a["org"])
    for _ in range(auth.PASSWORD_CHANGE_MAX_FAILURES):
        with pytest.raises(auth.InvalidCredentials):
            auth.change_password(a["id"], "mauvais", _pw())
    with pytest.raises(auth.RateLimitExceeded):
        auth.change_password(a["id"], a["pw"], _pw())
    # autre utilisateur : non concerné
    auth.change_password(b["id"], b["pw"], _pw())
    # connexion du compte limité : non bloquée (compteurs distincts), donc pas de déni de service par une session volée
    assert auth.authenticate_credentials(a["email"], a["pw"], "127.0.0.1")["id"] == a["id"]


def test_parallel_attempts_respect_the_limit(store):
    auth = store
    u = _user(auth)

    def attempt(_):
        try:
            auth.change_password(u["id"], "mauvais", _pw())
        except auth.RateLimitExceeded:
            return "limited"
        except auth.InvalidCredentials:
            return "rejected"
        return "changed"
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, range(12)))
    assert outcomes.count("changed") == 0
    assert outcomes.count("rejected") <= auth.PASSWORD_CHANGE_MAX_FAILURES
    assert outcomes.count("limited") >= 12 - auth.PASSWORD_CHANGE_MAX_FAILURES
    with pytest.raises(auth.RateLimitExceeded):
        auth.change_password(u["id"], u["pw"], _pw())


def test_no_plaintext_password_stored(store):
    auth = store
    u = _user(auth)
    wrong, new = _pw(), _pw()
    with pytest.raises(auth.InvalidCredentials):
        auth.change_password(u["id"], wrong, _pw())
    auth.change_password(u["id"], u["pw"], new)
    with auth.connection() as db:
        tables = [r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        dump = " ".join(str(v) for t in tables for row in db.execute(f"SELECT * FROM {t}") for v in tuple(row))
    for secret in (wrong, new, u["pw"]):
        assert secret not in dump


# ------------------------------------------------------------------------------------------------ HTTP
def _client(email, pw):
    from src.serve.api import app
    c = TestClient(app)
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    c.headers.update({"X-CSRF-Token": c.cookies.get("horizon_csrf")})
    return c


def test_http_contract(security_account, caplog):
    from src.security import auth
    root = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    u = _user(auth, (security_account["organization_id"], root))
    tab1, tab2 = _client(u["email"], u["pw"]), _client(u["email"], u["pw"])
    wrong = _pw()
    r = tab1.post("/api/auth/change-password", json={"current_password": wrong, "new_password": _pw()})
    assert r.status_code == 400
    assert r.json()["detail"] == {"code": "current_password_incorrect", "message": "Le mot de passe actuel est incorrect."}
    for _ in range(auth.PASSWORD_CHANGE_MAX_FAILURES - 1):
        assert tab1.post("/api/auth/change-password",
                         json={"current_password": wrong, "new_password": _pw()}).status_code == 400
    r = tab1.post("/api/auth/change-password", json={"current_password": u["pw"], "new_password": _pw()})
    assert r.status_code == 429
    assert int(r.headers["Retry-After"]) > 0 and r.headers["Cache-Control"] == "no-store"
    d = r.json()["detail"]
    assert d["code"] == "password_change_rate_limited" and "Réessayez dans" in d["message"]
    # la limitation ne ferme pas la session : l'utilisateur reste connecté dans ses deux onglets
    assert tab1.get("/api/account").status_code == 200 and tab2.get("/api/account").status_code == 200
    # journal : refus tracés, sans aucune valeur saisie
    with auth.connection() as db:
        rows = db.execute("SELECT result,reason_code,details_json FROM audit_events WHERE actor_id=? AND "
                          "action='auth.password_change'", (u["id"],)).fetchall()
    assert [r["reason_code"] for r in rows].count("credentials_rejected") == auth.PASSWORD_CHANGE_MAX_FAILURES
    assert [r["reason_code"] for r in rows].count("rate_limited") == 1
    assert all(r["details_json"] == "{}" for r in rows)
    assert wrong not in caplog.text and u["pw"] not in caplog.text


def test_http_success_closes_other_sessions_and_keeps_new_one(security_account):
    from src.security import auth
    root = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    u = _user(auth, (security_account["organization_id"], root))
    tab, other = _client(u["email"], u["pw"]), _client(u["email"], u["pw"])
    old_cookie = tab.cookies.get("horizon_session")
    new = _pw()
    r = tab.post("/api/auth/change-password", json={"current_password": u["pw"], "new_password": new})
    assert r.status_code == 200 and r.json() == {"status": "password_changed"}
    assert tab.cookies.get("horizon_session") != old_cookie
    tab.headers.update({"X-CSRF-Token": tab.cookies.get("horizon_csrf")})
    assert tab.get("/api/account").status_code == 200                # la session nouvellement émise est conservée
    assert other.get("/api/account").status_code == 401             # l'autre session est fermée
    assert auth.authenticate_session(old_cookie) is None
    # sans CSRF : refusé par le middleware (inchangé)
    bare = TestClient(tab.app)
    bare.cookies = tab.cookies
    assert bare.post("/api/auth/change-password", json={"current_password": new, "new_password": _pw()}).status_code == 403
