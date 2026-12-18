"""M03-L06 — API des versions de données : consultation, détail et différences, retour arrière confirmé,
inventaire de rétention ; contrôles d'organisation et de rôle (lecteur sans droit d'écriture, BV) ; ZIP
dont les originaux sont conservés (BI) ; quota vérifié avant publication (BT) ; préparation d'un import
pendant un entraînement et publication refusée (BR). Aucun chemin interne n'est exposé."""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _csv(qty=3, days=200, start="2024-01-01") -> bytes:
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d")
    df = pd.concat([pd.DataFrame({"Date": dates, "Magasin": s, "Article": p, "Quantité": qty})
                    for s in ("M1", "M2") for p in ("A1", "A2")], ignore_index=True)
    return df.to_csv(index=False).encode("utf-8")


def _space(client, org, name):
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _import(client, sid, files):
    up = client.post(f"/api/spaces/{sid}/upload", files=files)
    assert up.status_code == 200, up.text
    u = up.json()
    body = {"upload_id": u["upload_id"], "mapping": u["mapping"], "missing_days": "zero", "holidays": "none"}
    imp = client.post(f"/api/spaces/{sid}/import", json=body)
    if imp.status_code == 409 and imp.json()["detail"].get("code") == "import_mode_required":
        # M03-L07 : un dépôt qui diffère des ventes déjà importées n'est jamais appliqué en silence ; ces tests
        # L06 publient chaque fois l'historique complet → remplacement demandé et confirmé sur le plan reçu.
        imp = client.post(f"/api/spaces/{sid}/import", json={**body, "mode": "replace", "confirm": True,
                                                             "plan": imp.json()["detail"]["plan"]})
    return u, imp


def _no_internal_paths(doc):
    text = json.dumps(doc, ensure_ascii=False)
    assert ":\\\\" not in text and "/tmp/" not in text and "workspaces" not in text and "raw/" not in text


def test_versions_list_detail_diff_and_confirmed_rollback(client, security_account):
    sid = _space(client, security_account["organization_id"], "L06 versions API")
    _, imp1 = _import(client, sid, {"file": ("ventes.csv", _csv(3), "text/csv")})
    assert imp1.status_code == 200, imp1.text
    _, imp2 = _import(client, sid, {"file": ("ventes.csv", _csv(5), "text/csv")})
    assert imp2.status_code == 200, imp2.text
    listing = client.get(f"/api/spaces/{sid}/versions")
    assert listing.status_code == 200
    doc = listing.json()
    _no_internal_paths(doc)
    assert doc["status"] == "versioned" and len(doc["versions"]) == 2 and doc["view_consistent"]
    current = doc["current"]
    old = next(v for v in doc["versions"] if not v["current"])
    assert old["can_restore"] and old["integrity"] == "ok" and old["sources"][0]["name"] == "ventes.csv"
    assert doc["model_status"]["state"] == "no_model" and doc["events"][0]["type"] == "import"
    detail = client.get(f"/api/spaces/{sid}/versions/{old['dataset_version_id']}").json()
    _no_internal_paths(detail)
    assert detail["diff_from_current"]["from"] == current and detail["integrity"] == "ok"
    assert client.get(f"/api/spaces/{sid}/versions/dsv-{'0' * 24}").status_code == 404
    assert client.get(f"/api/spaces/{sid}/versions/..%2F..%2Fsecret").status_code == 404

    target = old["dataset_version_id"]
    url = f"/api/spaces/{sid}/versions/{target}/activate"
    refused = client.post(url, json={"expected_current": current})              # sans confirmation
    assert refused.status_code == 422 and refused.json()["detail"]["code"] == "confirmation_required"
    stale = client.post(url, json={"expected_current": target, "confirm": True})  # vue périmée
    assert stale.status_code == 409 and stale.json()["detail"]["code"] == "stale_current"
    done = client.post(url, json={"expected_current": current, "confirm": True})
    assert done.status_code == 200, done.text
    assert done.json()["activated"] == target and done.json()["previous"] == current
    again = client.get(f"/api/spaces/{sid}/versions").json()
    assert again["current"] == target and again["events"][0]["type"] == "rollback"
    assert client.get(f"/api/spaces/{sid}").status_code == 200                   # vues lisibles
    retention = client.get(f"/api/spaces/{sid}/versions/retention").json()
    assert retention["dry_run"] and retention["deleted"] == []
    _no_internal_paths(retention)


def _viewer_client(security_account, org, email):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    token, _ = auth.create_invitation(admin, org, email, "viewer")
    auth.accept_invitation(token, "Lecteur L06", "viewer passphrase for L06 tests")
    browser = TestClient(app)
    r = browser.post("/api/auth/login", json={"email": email, "password": "viewer passphrase for L06 tests"})
    assert r.status_code == 200, r.text
    browser.headers.update({"X-CSRF-Token": browser.cookies.get("horizon_csrf")})
    return browser


def test_viewer_can_read_versions_but_not_restore(client, security_account):
    org = security_account["organization_id"]
    sid = _space(client, org, "L06 lecteur")
    _import(client, sid, {"file": ("ventes.csv", _csv(3), "text/csv")})
    _import(client, sid, {"file": ("ventes.csv", _csv(4), "text/csv")})
    viewer = _viewer_client(security_account, org, "l06-viewer@example.invalid")
    doc = viewer.get(f"/api/spaces/{sid}/versions")
    assert doc.status_code == 200
    old = next(v for v in doc.json()["versions"] if not v["current"])["dataset_version_id"]
    denied = viewer.post(f"/api/spaces/{sid}/versions/{old}/activate",
                         json={"expected_current": doc.json()["current"], "confirm": True})
    assert denied.status_code == 403
    assert client.get(f"/api/spaces/{sid}/versions").json()["current"] == doc.json()["current"]


def test_BV_versions_of_another_organization_are_invisible(client, security_account):
    from src.security import auth
    from src.workspace.store import create_workspace
    other = auth.create_organization("Synthetic L06 Tenant B")
    ws = create_workspace("L06 autre organisation")
    auth.create_workspace_binding(ws.slug, other, security_account["user_id"])
    vid = "dsv-" + "a" * 24
    assert client.get(f"/api/spaces/{ws.slug}/versions").status_code == 404
    assert client.get(f"/api/spaces/{ws.slug}/versions/{vid}").status_code == 404
    assert client.get(f"/api/spaces/{ws.slug}/versions/retention").status_code == 404
    r = client.post(f"/api/spaces/{ws.slug}/versions/{vid}/activate", json={"confirm": True})
    assert r.status_code == 404


def test_BI_zip_originals_are_preserved_byte_for_byte(client, security_account):
    from src.workspace import versions
    from src.workspace.store import get_workspace
    sid = _space(client, security_account["organization_id"], "L06 zip")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("ventes_2024.csv", _csv(3, days=120, start="2024-01-01"))
        zf.writestr("ventes_2024_suite.csv", _csv(3, days=120, start="2024-05-01"))
    archive = buffer.getvalue()
    u, imp = _import(client, sid, {"files": ("historique.zip", archive, "application/zip")})
    assert imp.status_code == 200, imp.text
    ws = get_workspace(sid)
    manifest = json.loads((ws.path / "imports" / ws.meta["import_id"] / "manifest.json").read_text(encoding="utf-8"))
    (raw,) = manifest["raw_sources"]
    assert raw["name"] == "historique.zip" and raw["kind"] == "archive"
    assert (ws.path / versions.blob_relative(raw["sha256"])).read_bytes() == archive
    assert len(manifest["logical_sources"]) == 2                     # fichiers extraits de l'archive
    assert manifest["assembled_input"] is not None                     # table assemblée : jamais « brute »


def test_BT_quota_is_checked_before_publication(client, security_account, monkeypatch):
    from src.security import auth
    from src.workspace.store import get_workspace
    org = security_account["organization_id"]
    sid = _space(client, org, "L06 quota")
    up = client.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes.csv", _csv(3), "text/csv")})
    assert up.status_code == 200
    u = up.json()
    monkeypatch.setenv("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES", str(auth.organization_storage_usage(org) + 10))
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                         "missing_days": "zero", "holidays": "none"})
    assert imp.status_code == 413 and imp.json()["detail"]["code"] == "storage_quota"
    ws = get_workspace(sid)
    assert not (ws.path / "datasets").exists() and not (ws.path / "data" / "sources" / "checksums.json").exists()


def test_BR_upload_during_training_is_isolated_and_publication_refused(client, security_account):
    from src.workspace.jobs import workspace_operation_lock
    from src.workspace.store import get_workspace
    sid = _space(client, security_account["organization_id"], "L06 pendant entrainement")
    _, imp = _import(client, sid, {"file": ("ventes.csv", _csv(3), "text/csv")})
    assert imp.status_code == 200
    ws = get_workspace(sid)
    before = client.get(f"/api/spaces/{sid}/versions").json()["current"]
    with workspace_operation_lock(ws.config_path, blocking=False):           # « entraînement » en cours
        up = client.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes.csv", _csv(9), "text/csv")})
        assert up.status_code == 200, up.text
        u = up.json()
        imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": u["mapping"],
                                                             "missing_days": "zero", "holidays": "none"})
        assert imp.status_code == 409 and isinstance(imp.json()["detail"], str)   # refus dû au verrou
        listing = client.get(f"/api/spaces/{sid}/versions").json()
        old = listing["versions"][0]["dataset_version_id"]
        act = client.post(f"/api/spaces/{sid}/versions/{old}/activate", json={"confirm": True})
        assert act.status_code == 409
    assert client.get(f"/api/spaces/{sid}/versions").json()["current"] == before
    body = {"upload_id": u["upload_id"], "mapping": u["mapping"], "missing_days": "zero", "holidays": "none"}
    imp = client.post(f"/api/spaces/{sid}/import", json=body)
    assert imp.status_code == 409 and imp.json()["detail"]["code"] == "import_mode_required"   # L07 : décision
    imp = client.post(f"/api/spaces/{sid}/import", json={**body, "mode": "replace", "confirm": True,
                                                         "plan": imp.json()["detail"]["plan"]})
    assert imp.status_code == 200, imp.text                                    # après : publication possible
