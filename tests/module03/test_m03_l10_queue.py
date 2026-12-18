"""M03-L10-F — file d'imports vue depuis le parcours guidé, avec deux organisations et une barrière contrôlée
(`Hold`) : position réelle, double soumission, annulation, droits retirés PENDANT l'attente de l'étape `check`.

Un seul traitement lourd à la fois (réglage par défaut) ; aucun volume important.
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from test_m03_l08_api import Hold, _member as _member_with_id, _upload as _occupy, _wait_queued
from test_m03_l09_api import _space, deposit, sales, step

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _mapped(browser, sid):
    d = deposit(browser, sid, "v.csv", sales("2024-01-01", "2024-07-31"))
    imp, up = d["import"], d["upload"]
    m = step(browser, sid, imp["id"], "mapping", mapping=up["mapping"], revision=imp["revision"])
    assert m.status_code == 200, m.text
    return m.json()["import"]


def _check(browser, sid, imp):
    return step(browser, sid, imp["id"], "check", missing_days="zero", holidays="none", revision=imp["revision"])


def _other_org(security_account, label):
    """Organisation B : son administrateur crée l'espace ; un analyste y importe."""
    from src.security import auth
    org = auth.create_organization(f"Synthetic L10 {label} {uuid.uuid4().hex[:6]}")
    owner, _ = _member_with_id(security_account, org, f"l10-{label}-adm-{uuid.uuid4().hex[:6]}@example.invalid",
                               "org_admin")
    sid = _space(owner, org, f"L10 {label} B")
    browser, user_id = _member_with_id(security_account, org, f"l10-{label}-{uuid.uuid4().hex[:6]}@example.invalid",
                                       "analyst")
    return org, browser, user_id, sid


def test_rights_revoked_while_the_check_step_waits_do_no_business_work(client, security_account, monkeypatch):
    from src.security import auth
    from src.workspace.store import get_workspace
    a = _space(client, security_account["organization_id"], "L10 file A")
    org_b, analyst, user_id, b = _other_org(security_account, "revocation")
    imp = _mapped(analyst, b)
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_occupy, client, a)                              # organisation A occupe le créneau
        assert hold.entered.wait(timeout=10)
        waiting = pool.submit(_check, analyst, b, imp)                       # organisation B attend (étape check)
        ticket = _wait_queued(analyst, b)
        assert ticket["position"] == 1 and ticket["started"] is None        # position réelle, rien inventé
        admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
        auth.change_membership(admin, org_b, user_id, "viewer")              # droits retirés pendant l'attente
        hold.release.set()
        assert first.result(timeout=30).status_code == 200
        denied = waiting.result(timeout=30)
    assert denied.status_code in (401, 403), denied.text
    assert client.get(f"/api/spaces/{b}/imports/{imp['id']}").status_code == 404   # autre organisation
    # la révocation ferme aussi les sessions du membre (M02) : état lu sur le disque
    import json
    detail = json.loads((get_workspace(b).path / "imports" / f"{imp['id']}.json").read_text(encoding="utf-8"))
    assert detail["state"] == "mapped" and not detail.get("busy")            # aucun contrôle effectué
    assert analyst.get(f"/api/spaces/{b}/imports").status_code == 401        # session fermée
    from src.workspace import versions
    assert versions.read_current(get_workspace(b).path) is None             # rien publié
    from src.ingestion import imports as sessions
    assert sessions.read_view(get_workspace(b).path, imp["id"], "check") is None   # aucun aperçu calculé


def test_double_submission_and_cancellation_of_a_waiting_check(client, security_account, monkeypatch):
    a = _space(client, security_account["organization_id"], "L10 annulation A")
    org_b, analyst, _uid, b = _other_org(security_account, "annulation")
    imp = _mapped(analyst, b)
    hold = Hold(monkeypatch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_occupy, client, a)
        assert hold.entered.wait(timeout=10)
        waiting = pool.submit(_check, analyst, b, imp)
        ticket = _wait_queued(analyst, b)
        again = _check(analyst, b, imp)                                      # double clic pendant l'attente
        assert again.status_code == 409, again.text
        # l'autre organisation ne voit pas ce ticket et ne peut pas l'annuler
        assert all(t["id"] != ticket["id"] for t in client.get("/api/imports/queue").json()["tickets"])
        assert client.delete(f"/api/imports/queue/{ticket['id']}").status_code == 404
        assert analyst.delete(f"/api/imports/queue/{ticket['id']}").status_code == 200
        cancelled = waiting.result(timeout=30)
        hold.release.set()
        assert first.result(timeout=30).status_code == 200
    assert cancelled.status_code in (409, 410, 499, 503), cancelled.text
    detail = analyst.get(f"/api/spaces/{b}/imports/{imp['id']}").json()["import"]
    assert detail["state"] == "mapped" and not detail.get("busy")
    retry = _check(analyst, b, detail)                                       # reprise possible, sans attente
    assert retry.status_code == 200, retry.text
    assert retry.json()["import"]["state"] == "ready"
