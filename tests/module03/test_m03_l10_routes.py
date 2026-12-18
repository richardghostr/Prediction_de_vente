"""M03-L10-B — anciennes routes d'import (`/upload`, `/assemble`, `/import`) : façades dépréciées qui partagent les
services, protections et règles du parcours guidé ; aucune ne permet de contourner une garantie (D76).

Données synthétiques ; valeurs attendues calculées ici.
"""
from __future__ import annotations

import pandas as pd
import pytest

from test_m03_l09_api import _member, _space, publish, qty, sales, step, through_check

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _upload(client, sid, name, data):
    r = client.post(f"/api/spaces/{sid}/upload", files={"file": (name, data, "text/csv")})
    assert r.status_code == 200, r.text
    return r


def _import(client, sid, up, **extra):
    return client.post(f"/api/spaces/{sid}/import", json={"upload_id": up["upload_id"], "mapping": up["mapping"],
                                                         "missing_days": "zero", "holidays": "none", **extra})


def _code(r):
    d = r.json()["detail"]
    return d.get("code") if isinstance(d, dict) else d


def test_old_routes_are_flagged_deprecated_and_point_to_the_guided_route(client, security_account):
    sid = _space(client, security_account["organization_id"], "L10 routes depreciees")
    up = _upload(client, sid, "v.csv", sales("2024-01-01", "2024-07-31"))
    assert up.headers["Deprecation"] == "true"
    assert up.headers["Link"] == f'</api/spaces/{sid}/imports>; rel="successor-version"'
    r = _import(client, sid, up.json())
    assert r.status_code == 200 and r.headers["Deprecation"] == "true"
    guided = client.post(f"/api/spaces/{sid}/imports", files={"file": ("w.csv", sales("2024-08-01", "2024-08-31"),
                                                                        "text/csv")})
    assert guided.status_code == 201 and "Deprecation" not in guided.headers


def test_old_import_refuses_an_overlap_without_an_explicit_decision_like_the_guided_check(client, security_account):
    """Chevauchement avec des valeurs différentes : aucune des deux voies ne tranche d'office."""
    sid = _space(client, security_account["organization_id"], "L10 parite chevauchement")
    imp, _ = through_check(client, sid, "v1.csv", sales("2024-01-01", "2024-07-31"))
    assert publish(client, sid, imp).status_code == 200
    changed = sales("2024-06-01", "2024-07-31", bump=3)
    old = _import(client, sid, _upload(client, sid, "c.csv", changed).json())
    assert old.status_code == 409 and _code(old) == "import_mode_required", old.text
    blind = _import(client, sid, _upload(client, sid, "c.csv", changed).json(), mode="correction", confirm=True)
    assert blind.status_code == 422 and _code(blind) == "plan_required", blind.text      # pas de correction à l'aveugle
    _imp, view = through_check(client, sid, "c.csv", changed)
    assert view["decision"]["code"] == "import_mode_required"
    quantity = client.get(f"/api/spaces/{sid}/versions").json()
    assert len(quantity["versions"]) == 1                                    # rien publié par les refus


def test_old_import_refuses_unanswered_quality_problems_like_the_guided_check(client, security_account):
    sid = _space(client, security_account["organization_id"], "L10 parite qualite")
    rows = [f"{d:%Y-%m-%d},M1,A1,{qty(d, 'M1', 'A1')}" for d in pd.date_range("2024-01-01", "2024-07-31")]
    rows[50] = "pas une date,M1,A1,4"
    data = ("Date,Magasin,Article,Quantité\n" + "\n".join(rows) + "\n").encode("utf-8")
    old = _import(client, sid, _upload(client, sid, "f.csv", data).json())
    assert old.status_code in (409, 422), old.text
    assert client.get(f"/api/spaces/{sid}/versions").json()["current"] is None
    _imp, view = through_check(client, sid, "f.csv", data)
    assert view["decision"]["kind"] == "quality"


def test_old_routes_keep_the_same_role_rules(client, security_account):
    org = security_account["organization_id"]
    sid = _space(client, org, "L10 parite roles")
    up = _upload(client, sid, "v.csv", sales("2024-01-01", "2024-07-31")).json()
    viewer = _member(security_account, org, f"viewer-l10-{sid[:8]}@example.invalid", "viewer")
    for method, path, kw in [
            ("post", "upload", {"files": {"file": ("v.csv", b"Date,Magasin,Article,Q\n", "text/csv")}}),
            ("post", "assemble", {"json": {"upload_id": up["upload_id"], "overrides": {}}}),
            ("post", "import", {"json": {"upload_id": up["upload_id"], "mapping": up["mapping"]}}),
            ("post", "imports", {"files": {"file": ("v.csv", b"Date,Magasin,Article,Q\n", "text/csv")}})]:
        r = getattr(viewer, method)(f"/api/spaces/{sid}/{path}", **kw)
        assert r.status_code == 403, (path, r.status_code)
    assert client.get(f"/api/spaces/{sid}/versions").json()["current"] is None


def test_old_import_is_refused_during_a_training_like_the_guided_publication(client, security_account, monkeypatch):
    from src.serve import web
    sid = _space(client, security_account["organization_id"], "L10 parite entrainement")
    up = _upload(client, sid, "v.csv", sales("2024-01-01", "2024-07-31")).json()
    monkeypatch.setattr(web, "latest_job_status", lambda *_a, **_k: {"state": "running"})
    r = _import(client, sid, up)
    assert r.status_code == 409
    imp = client.post(f"/api/spaces/{sid}/imports", files={"file": ("v.csv", sales("2024-01-01", "2024-07-31"),
                                                                     "text/csv")}).json()["import"]
    c = step(client, sid, imp["id"], "check", missing_days="zero", holidays="none", revision=imp["revision"])
    assert c.status_code == 409
