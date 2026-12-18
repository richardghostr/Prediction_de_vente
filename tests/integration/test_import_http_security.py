from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import threading
import zipfile

import pandas as pd
import pytest


@pytest.fixture

def http_client(monkeypatch, tmp_path, authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app

    monkeypatch.setenv("WORKSPACES_DIR", str(tmp_path / "workspaces"))
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "0")
    monkeypatch.setenv("HORIZON_WARMUP", "0")
    service.invalidate()
    return authenticated_client_factory(app)


def _create_space(client, organization_id, name):
    response = client.post("/api/spaces", json={"name": name, "organization_id": organization_id})
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _sales_table():
    dates = pd.date_range("2024-01-01", periods=210, freq="D")
    return pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Magasin": "A",
        "Article": "P1",
        "Qte": [1 + index % 5 for index in range(len(dates))],
        "Prix": 10.0,
    })


def _import_upload(client, space, filename, payload, content_type):
    uploaded = client.post(
        f"/api/spaces/{space}/upload",
        files={"file": (filename, payload, content_type)},
    )
    assert uploaded.status_code == 200, uploaded.text
    upload = uploaded.json()
    if filename.lower().endswith((".xlsx", ".zip")):
        mapping = upload["mapping"]
    else:
        mapping = dict(upload["mapping"], date="Date", product_id="Article", quantity="Qte")
    imported = client.post(f"/api/spaces/{space}/import", json={
        "upload_id": upload["upload_id"],
        "mapping": mapping,
        "missing_days": "zero",
        "holidays": "none",
    })
    assert imported.status_code == 200, imported.text
    assert imported.json()["stats"]["n_series"] > 0
    return upload, imported.json()


def _snapshot_files(root: Path):
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*")) if path.is_file()
    }


@pytest.mark.parametrize("kind", ["xlsx", "zip"])
def test_authenticated_http_import_accepts_xlsx_and_zip(kind, http_client, security_account):
    table = _sales_table()
    if kind == "xlsx":
        buffer = io.BytesIO()
        table.to_excel(buffer, index=False)
        filename, payload, content_type = "ventes.xlsx", buffer.getvalue(), (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
    else:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("ventes.csv", table.to_csv(index=False))
        filename, payload, content_type = "ventes.zip", buffer.getvalue(), "application/zip"

    space = _create_space(http_client, security_account["organization_id"], f"HTTP {kind.upper()} import")
    upload, result = _import_upload(http_client, space, filename, payload, content_type)

    from src.workspace.store import get_workspace

    workspace = get_workspace(space)
    # M03-L06 : l'original reçu (classeur ou archive) est conservé octet pour octet dans le stockage brut
    import json
    from src.workspace import versions
    manifest = json.loads((workspace.path / "imports" / workspace.meta["import_id"] / "manifest.json")
                          .read_text(encoding="utf-8"))
    (original,) = manifest["raw_sources"]
    assert original["name"] == filename and original["sha256"] == hashlib.sha256(payload).hexdigest()
    assert (workspace.path / versions.blob_relative(original["sha256"])).read_bytes() == payload
    assert result["stats"]["n_series"] == 1
    assert upload["rows"] == len(table)


def test_http_rejects_nominal_upload_body_limit_without_allocating_large_body(
    http_client, security_account, monkeypatch,
):
    from src.serve import web

    space = _create_space(http_client, security_account["organization_id"], "Nominal upload boundary")
    nominal_limit = 16 * 1024 * 1024
    monkeypatch.setattr(web, "MAX_UPLOAD", nominal_limit)
    declared_bytes = nominal_limit + 16 * 1024 * 1024 + 1
    response = http_client.post(
        f"/api/spaces/{space}/upload",
        content=b"{}",
        headers={
            "Content-Type": "application/json",
            "Content-Length": str(declared_bytes),
        },
    )

    assert response.status_code == 413, response.text
    assert "16 Mio" in response.json()["detail"]
    assert "métadonnées multipart comprises" in response.json()["detail"]
    assert http_client.get("/health/live").status_code == 200


def test_http_organization_quota_rejection_preserves_workspace_and_api(
    http_client, security_account, monkeypatch,
):
    from src.security import auth
    from src.workspace.store import get_workspace

    space = _create_space(http_client, security_account["organization_id"], "Organization quota boundary")
    workspace = get_workspace(space)
    original = b"Date,Magasin,Article,Qte\n2024-01-01,A,P1,1\n"
    usage = auth.organization_storage_usage(security_account["organization_id"])
    monkeypatch.setenv("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES", str(usage + len(original) - 1))
    before = _snapshot_files(workspace.path)

    rejected = http_client.post(
        f"/api/spaces/{space}/upload",
        files={"file": ("ventes.csv", original, "text/csv")},
    )

    assert rejected.status_code == 413
    assert rejected.json()["detail"] == "Quota de stockage de l'organisation dépassé."
    assert _snapshot_files(workspace.path) == before
    assert http_client.get("/health/live").status_code == 200


def test_http_cumulative_zip_rejection_cleans_staging_and_preserves_imported_data(
    http_client, security_account, monkeypatch,
):
    from src.workspace import assemble
    from src.workspace.store import get_workspace

    space = _create_space(http_client, security_account["organization_id"], "Cumulative archive boundary")
    baseline = _sales_table().to_csv(index=False).encode("utf-8")
    _import_upload(http_client, space, "ventes.csv", baseline, "text/csv")
    workspace = get_workspace(space)
    before = _snapshot_files(workspace.path)
    monkeypatch.setenv("HORIZON_MAX_UNZIPPED_ARCHIVE_BYTES", "64")
    monkeypatch.setattr(assemble, "MAX_UNZIPPED", 64)

    archives = []
    for member, payload in (("a.csv", b"a,b\n" + b"x" * 35), ("b.csv", b"a,b\n" + b"y" * 35)):
        archive_buffer = io.BytesIO()
        with zipfile.ZipFile(archive_buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(member, payload)
        archives.append(archive_buffer.getvalue())
    rejected = http_client.post(
        f"/api/spaces/{space}/upload",
        files=[
            ("files", ("first.zip", archives[0], "application/zip")),
            ("files", ("second.zip", archives[1], "application/zip")),
        ],
    )

    assert rejected.status_code == 422, rejected.text
    assert "dépasse la limite cumulée de 64 octets décompressés" in rejected.json()["detail"]
    pending = workspace.path / "upload" / "_pending"
    assert not pending.exists() or not list(pending.iterdir())
    assert _snapshot_files(workspace.path) == before
    assert http_client.get("/health/live").status_code == 200


def test_http_import_slot_serializes_concurrent_requests_and_keeps_api_live(
    http_client, security_account, authenticated_client_factory, monkeypatch,
):
    """M03-L08 (ING-17) : avant L08, la seconde demande était refusée (409) et devait réessayer au hasard. Elle
    attend désormais son tour dans la file d'imports : jamais deux traitements lourds simultanés, attente
    visible, puis traitement. L'API reste disponible pendant l'attente."""
    import time

    from src.serve import web
    from src.serve.api import app

    space = _create_space(http_client, security_account["organization_id"], "Concurrent HTTP import Alpha")
    other_space = _create_space(http_client, security_account["organization_id"], "Concurrent HTTP import Beta")
    other_client = authenticated_client_factory(app)
    original = web._bounded_import
    entered = threading.Event()
    release = threading.Event()
    active, peak = [0], [0]
    guard = threading.Lock()

    def delayed_import(operation, payload, *args, **kwargs):
        with guard:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        try:
            if operation == "preview":
                entered.set()
                if not release.wait(timeout=10):
                    raise TimeoutError("test import did not release the host slot")
            return original(operation, payload, *args, **kwargs)
        finally:
            with guard:
                active[0] -= 1

    monkeypatch.setattr(web, "_bounded_import", delayed_import)
    payload_a = b"Date,Magasin,Article,Qte\n2024-01-01,A,P1,1\n"
    payload_b = b"Date,Magasin,Article,Qte\n2024-01-02,B,P2,2\n"
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(
            http_client.post,
            f"/api/spaces/{space}/upload",
            files={"file": ("first.csv", payload_a, "text/csv")},
        )
        assert entered.wait(timeout=5), "the first HTTP upload never occupied the import slot"
        second = pool.submit(
            other_client.post,
            f"/api/spaces/{other_space}/upload",
            files={"file": ("second.csv", payload_b, "text/csv")},
        )
        try:
            waiting = []
            for _ in range(100):                                  # la seconde demande attend, visible
                waiting = [t for t in http_client.get("/api/imports/queue").json()["tickets"]
                           if t["state"] == "queued" and t["workspace"] == other_space]
                if waiting:
                    break
                time.sleep(0.05)
            assert waiting and waiting[0]["position"] == 1
            assert not second.done()
            assert http_client.get("/health/live").status_code == 200
        finally:
            release.set()
        accepted = first.result(timeout=30)
        served = second.result(timeout=60)

    assert accepted.status_code == 200, accepted.text
    assert served.status_code == 200, served.text
    assert peak[0] == 1                                           # jamais deux traitements simultanés
    states = {t["workspace"]: t["state"] for t in http_client.get("/api/imports/queue").json()["tickets"]}
    assert states[space] == states[other_space] == "succeeded"
    assert http_client.get("/health/live").status_code == 200
