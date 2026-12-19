"""M03-L09 — limites de taille du parcours guidé (constat du benchmark : dépôt plafonné à 2 Mio).

Le dépôt guidé (`POST /api/spaces/{space}/imports`) doit avoir EXACTEMENT la limite de `/upload` ; toutes les
autres routes de l'import (correspondance, contrôle, décisions, publication…) gardent la limite JSON de 2 Mio.
Aucun plafond n'est relevé : pour tester « à la limite » et « limite + 1 octet » sans envoyer 256 Mio, le
plafond de dépôt est ABAISSÉ à 3 Mio dans ces tests (supérieur à 2 Mio, pour couvrir la bande 2-3 Mio).
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.security.middleware import MAX_JSON_BODY, _request_limit

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MIB = 1024 * 1024
TEST_CAP = 3 * MIB


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


@pytest.fixture
def capped(monkeypatch):
    from src.serve import web
    assert web.MAX_UPLOAD >= TEST_CAP                      # on abaisse, jamais on ne relève
    monkeypatch.setattr(web, "MAX_UPLOAD", TEST_CAP)
    return TEST_CAP


def _space(client, org, name):
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def csv_of_size(size: int, start="2024-01-01", end="2024-12-31") -> bytes:
    """CSV de ventes valide d'EXACTEMENT `size` octets (dernière note complétée)."""
    head = "Date,Magasin,Article,Quantité,Note\n".encode("utf-8")
    out, used = [head], len(head)
    for d in pd.date_range(start, end):
        for s in range(40):
            for p in range(20):
                row = f"{d:%Y-%m-%d},M{s:02d},A{p:02d},{(d.dayofyear + s + p) % 9 + 1},\n".encode()
                if used + len(row) + 64 > size:
                    pad = size - used - len(row)
                    out.append(row[:-1] + b"x" * pad + b"\n")
                    data = b"".join(out)
                    assert len(data) == size
                    return data
                out.append(row)
                used += len(row)
    raise AssertionError("taille demandée trop grande pour le générateur")


def _pending(sid):
    from src.workspace.store import get_workspace
    p = get_workspace(sid).path / "upload" / "_pending"
    return sorted(x.name for x in p.iterdir()) if p.is_dir() else []


def _last_import(client, sid):
    return client.get(f"/api/spaces/{sid}/imports").json()["imports"][0]


def test_only_the_guided_deposit_route_gets_the_upload_limit():
    from src.serve.web import MAX_UPLOAD
    upload = _request_limit("/api/spaces/s1/upload")
    assert _request_limit("/api/spaces/s1/imports") == upload == MAX_UPLOAD + 16 * MIB
    for path in ("/api/spaces/s1/imports/abc/mapping", "/api/spaces/s1/imports/abc/check",
                 "/api/spaces/s1/imports/abc/publish", "/api/spaces/s1/imports/abc/assembly",
                 "/api/spaces/s1/imports/abc/rollback", "/api/spaces/s1/imports/abc",
                 "/api/spaces/s1/imports/", "/api/spaces/s1/training-consent", "/api/spaces/s1/import",
                 "/api/spaces/s1/imports/x/imports/y", "/api/spaces/a/b/imports", "/api/imports/queue",
                 "/api/spaces/s1/assemble"):
        assert _request_limit(path) == MAX_JSON_BODY, path


@pytest.mark.parametrize("size, accepted", [
    (1 * MIB, True),                      # sous 2 Mio
    (MAX_JSON_BODY + 300_000, True),      # au-delà de 2 Mio, sous le plafond de dépôt
    (TEST_CAP, True),                     # exactement au plafond
    (TEST_CAP + 1, False),                # un octet de trop
])
def test_guided_deposit_size_boundaries(client, security_account, capped, size, accepted):
    sid = _space(client, security_account["organization_id"], f"L09 limite {size}")
    data = csv_of_size(size)
    r = client.post(f"/api/spaces/{sid}/imports", files={"file": ("ventes.csv", data, "text/csv")})
    if accepted:
        assert r.status_code == 201, r.text[:300]
        assert r.json()["import"]["state"] in ("profiled", "mapping_pending")
        assert r.json()["upload"]["rows"] == data.count(b"\n") - 1
    else:
        assert r.status_code == 413, r.text[:300]
        assert "limite autorisée" in r.json()["detail"]
        assert _last_import(client, sid)["state"] == "rejected"
        assert _pending(sid) == []                                     # rien gardé


def test_guided_multipart_deposit_of_several_files_above_2_mib(client, security_account, capped):
    sid = _space(client, security_account["organization_id"], "L09 limite multi")
    first, second = csv_of_size(1_200_000, "2024-01-01", "2024-06-30"), csv_of_size(1_200_000, "2024-07-01", "2024-12-31")
    assert len(first) + len(second) > MAX_JSON_BODY
    r = client.post(f"/api/spaces/{sid}/imports", files=[("files", ("s1.csv", first, "text/csv")),
                                                         ("files", ("s2.csv", second, "text/csv"))])
    assert r.status_code == 201, r.text[:300]
    assert r.json()["import"]["kind"] == "bundle" and len(r.json()["upload"]["assembly"]["tables"]) == 2
    third = csv_of_size(1_000_000, "2025-01-01", "2025-03-31")         # 3,4 Mio au total > plafond de 3 Mio
    over = client.post(f"/api/spaces/{sid}/imports", files=[("files", ("s1.csv", first, "text/csv")),
                                                            ("files", ("s2.csv", second, "text/csv")),
                                                            ("files", ("s3.csv", third, "text/csv"))])
    assert over.status_code == 413, over.text[:300]


def test_organization_quota_still_refuses_a_guided_deposit(client, security_account, capped, monkeypatch):
    from src.security import auth
    org = security_account["organization_id"]
    sid = _space(client, org, "L09 limite quota")
    monkeypatch.setenv("HORIZON_MAX_ORGANIZATION_STORAGE_BYTES", str(auth.organization_storage_usage(org) + 100_000))
    r = client.post(f"/api/spaces/{sid}/imports", files={"file": ("q.csv", csv_of_size(MAX_JSON_BODY + 1), "text/csv")})
    assert r.status_code == 413 and r.json()["detail"] == "Quota de stockage de l'organisation dépassé."
    assert _last_import(client, sid)["state"] == "rejected" and _pending(sid) == []


def test_json_steps_keep_the_2_mib_limit_and_leave_the_import_untouched(client, security_account):
    sid = _space(client, security_account["organization_id"], "L09 limite json")
    d = client.post(f"/api/spaces/{sid}/imports", files={"file": ("v.csv", csv_of_size(400_000), "text/csv")})
    assert d.status_code == 201, d.text[:300]
    iid, before = d.json()["import"]["id"], d.json()["import"]
    pad = "x" * (MAX_JSON_BODY + 1)
    for step in ("mapping", "assembly", "check", "publish", "rollback"):
        r = client.post(f"/api/spaces/{sid}/imports/{iid}/{step}", json={"conventions": {"k": pad}, "pad": pad})
        assert r.status_code == 413, (step, r.status_code)
        assert "2 Mio" in r.json()["detail"]
    r = client.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": pad, "confirm": True})
    assert r.status_code == 413
    after = client.get(f"/api/spaces/{sid}/imports/{iid}").json()["import"]
    assert (after["state"], after["revision"]) == (before["state"], before["revision"])
