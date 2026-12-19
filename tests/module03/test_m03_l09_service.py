"""M03-L09 — service d'ingestion indépendant du transport HTTP (ING-23), aperçu sans publication, ING-26.

Données exclusivement synthétiques ; une racine d'espaces par test.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pandas as pd
import pytest
from fastapi import HTTPException
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)

from src.ingestion import service
from src.serve import web
from src.workspace import plan as plans
from src.workspace import versions

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
ROOT = Path(__file__).resolve().parents[2]
HTTP_MODULES = ("fastapi", "starlette", "src.serve")


def sales_csv(start="2024-01-01", end="2024-07-31", bump=0) -> str:
    rows = ["Date;Magasin;Article;Qte"]
    for d in pd.date_range(start, end):
        for s in ("M1", "007"):
            for p in ("A1", "00042"):
                q = (d.dayofyear * 7 + sum(map(ord, s)) * 3 + sum(map(ord, p))) % 9 + 1 + bump
                rows.append(f"{d:%Y-%m-%d};{s};{p};{q}")
    return "\n".join(rows) + "\n"


def run_child(code: str, ws_root: Path) -> dict:
    env = {**os.environ, "WORKSPACES_DIR": str(ws_root), "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run([sys.executable, "-X", "utf8", "-"], input=textwrap.dedent(code), cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8", timeout=600, check=False)
    assert proc.returncode == 0, proc.stderr[-3000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_service_module_imports_no_http_framework(tmp_path):
    out = run_child("""
        import json, sys
        import src.ingestion.service, src.ingestion.imports, src.workspace.import_worker
        print(json.dumps(sorted(m for m in sys.modules if m.split(".")[0] in ("fastapi", "starlette")
                                or m.startswith("src.serve"))))
    """, tmp_path)
    assert out == []


def test_worker_runs_every_import_operation_without_the_http_modules(tmp_path):
    """Aperçu, assemblage, aperçu de publication (check) et import, exécutés par le dispatch du worker dans un
    processus neuf : aucun module HTTP (FastAPI, Starlette, src.serve) n'est jamais chargé."""
    single, first, second = sales_csv(), sales_csv("2024-01-01", "2024-04-30"), sales_csv("2024-05-01", "2024-07-31")
    out = run_child(f"""
        import json, sys, uuid
        from pathlib import Path
        from src.workspace.store import create_workspace
        from src.workspace.import_worker import dispatch
        from src.workspace import versions
        ws = create_workspace("Isolation worker")
        pending = ws.path / "upload" / "_pending"
        pending.mkdir(parents=True, exist_ok=True)
        uid = uuid.uuid4().hex
        path = pending / f"{{uid}}__ventes.csv"
        path.write_text({single!r}, encoding="utf-8")
        preview = dispatch("preview", {{"path": str(path), "memory": {{}}, "memory_hints": []}})
        body = {{"upload_id": uid, "mapping": preview["mapping"], "missing_days": "zero", "holidays": "none"}}
        base = {{"workspace_slug": ws.slug, "workspace_path": str(ws.path), "body": body,
                 "organization_id": "org-test", "user_id": "u-test"}}
        check = dispatch("check", base)
        unpublished = versions.read_current(ws.path) is None and path.exists()
        done = dispatch("import", {{**base, "body": {{**body, "plan": check["plan"]}}}})
        bundle_id = uuid.uuid4().hex
        src = pending / bundle_id / "originaux"
        src.mkdir(parents=True)
        (src / "000000_janvier.csv").write_text({first!r}, encoding="utf-8")
        (src / "000001_mai.csv").write_text({second!r}, encoding="utf-8")
        (pending / bundle_id / "sources.json").write_text(json.dumps([
            {{"name": "janvier.csv", "stored": "000000_janvier.csv"}},
            {{"name": "mai.csv", "stored": "000001_mai.csv"}}]), encoding="utf-8")
        assembled = dispatch("assemble", {{"pending_dir": str(pending), "upload_id": bundle_id, "memory": {{}},
                                          "memory_hints": [], "workspace_slug": ws.slug,
                                          "organization_id": "org-test"}})
        loaded = sorted(m for m in sys.modules if m.split(".")[0] in ("fastapi", "starlette")
                        or m.startswith("src.serve"))
        print(json.dumps({{"rows": preview["rows"], "check": check["outcome"], "would": check["would"],
                          "unpublished": unpublished, "outcome": done["outcome"],
                          "version": done["dataset_version_id"], "assembled_rows": assembled["rows"],
                          "loaded": loaded}}))
    """, tmp_path)
    assert out["loaded"] == []
    assert out["rows"] == 213 * 4
    assert (out["check"], out["would"], out["unpublished"]) == ("preview", "initial", True)
    assert out["outcome"] == "initial" and out["version"]
    assert out["assembled_rows"] == 213 * 4


def _deposit(ws, text: str) -> str:
    uid = uuid.uuid4().hex
    pending = ws.path / "upload" / "_pending"
    pending.mkdir(parents=True, exist_ok=True)
    path = pending / f"{uid}__ventes.csv"
    path.write_text(text, encoding="utf-8")
    profile, preview = service._preview_csv(path, 200, "ventes.csv")
    service._propose_for_upload(path, profile, preview, {"memory": {}, "memory_hints": []})
    return uid


@pytest.fixture(name="ws")
def fixture_ws(new_ws):
    return new_ws("L09 service")


BODY = {"mapping": {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
                    "price": None, "on_promo": None, "stock": None}, "missing_days": "zero", "holidays": "none"}


def test_dry_run_publishes_nothing_and_its_plan_binds_the_publication(ws):
    uid = _deposit(ws, sales_csv())
    body = service.ImportBody(upload_id=uid, **BODY)
    preview = service._import_workspace(ws, ws.slug, body, dry_run=True)
    assert preview["outcome"] == "preview" and preview["would"] == "initial"
    assert preview["rows"] == 213 * 4 and preview["period"] == ["2024-01-01", "2024-07-31"]
    assert versions.read_current(ws.path) is None                     # rien de publié
    assert (ws.path / "upload" / "_pending").glob(f"{uid}__*")         # dépôt conservé
    assert json.dumps(preview, allow_nan=False)                             # réponse strictement JSON

    done = service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=uid, plan=preview["plan"],
                                                                             **BODY))
    assert done["outcome"] == "initial"

    # un aperçu périmé (la version active a changé depuis) ne peut pas être publié
    uid2 = _deposit(ws, sales_csv("2024-08-01", "2024-09-30"))
    stale = service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=uid2, **BODY), dry_run=True)
    assert stale["would"] == "published" and stale["mode"] == "append"
    uid3 = _deposit(ws, sales_csv("2024-10-01", "2024-10-31"))
    service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=uid3, **BODY))
    with pytest.raises(service.IngestionError) as refused:
        service._import_workspace(ws, ws.slug,
                                  service.ImportBody(upload_id=uid2, plan=stale["plan"], **BODY))
    assert refused.value.status_code == 409 and refused.value.detail["code"] == "plan_stale"


def test_identical_dry_run_announces_no_new_version(ws):
    text = sales_csv()
    service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=_deposit(ws, text), **BODY))
    before = versions.read_current(ws.path)["dataset_version_id"]
    audit_before = (ws.path / "datasets" / "audit.jsonl").read_text(encoding="utf-8")
    again = service._import_workspace(ws, ws.slug,
                                      service.ImportBody(upload_id=_deposit(ws, text), **BODY), dry_run=True)
    assert (again["would"], again["mode"], again["applied"]) == ("unchanged", None, None)
    assert versions.read_current(ws.path)["dataset_version_id"] == before
    assert (ws.path / "datasets" / "audit.jsonl").read_text(encoding="utf-8") == audit_before   # rien d'écrit


def test_http_facades_keep_the_previous_responses(ws):
    with pytest.raises(HTTPException) as bad:
        web._pending(ws, "pas-un-identifiant")
    assert bad.value.status_code == 400
    with pytest.raises(HTTPException) as missing:
        web._pending(ws, "0" * 32)
    assert missing.value.status_code == 404
    with pytest.raises(service.IngestionError) as direct:
        service._pending(ws, "0" * 32)
    assert direct.value.status_code == 404 and "déposez" in str(direct.value)


@pytest.mark.parametrize("error, code", [(ValueError("dates illisibles"), "future_plan_unreadable"),
                                         (RuntimeError("panne"), "future_plan_failed")])
def test_unreadable_future_plan_is_reported_and_traced_not_ignored(ws, monkeypatch, error, code):
    """ING-26 : un plan de promotions à venir illisible n'est plus ignoré en silence. L'import reste publié
    (anomalie à signaler), la réponse le dit, le journal d'audit le trace, sans aucune donnée."""
    service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=_deposit(ws, sales_csv()),
                                                                      **BODY))
    bundle = ws.path / "upload" / "_pending" / uuid.uuid4().hex
    (bundle / "originaux").mkdir(parents=True)
    (bundle / "originaux" / "000000_promos.csv").write_text("Date;Article;Promo\n2024-09-01;A1;1\n", encoding="utf-8")
    (bundle / "sources.json").write_text(json.dumps([{"name": "promos.csv", "stored": "000000_promos.csv"}]),
                                         encoding="utf-8")

    def broken(*_a, **_k):
        raise error
    monkeypatch.setattr(plans, "from_tables", broken)
    plan, issue = service._plan_from_bundle(ws, ws.slug, bundle)
    assert plan is None and issue["code"] == code and issue["severity"] == "warning"
    assert "PAS" in issue["message"] and "importées" in issue["message"]
    assert "dates illisibles" not in issue["message"] and "panne" not in issue["message"]    # aucun détail brut
    events = [json.loads(x) for x in (ws.path / "datasets" / "audit.jsonl").read_text(encoding="utf-8").splitlines()]
    traced = [e for e in events if e.get("type") == "future_plan_ignored"]
    assert traced and traced[-1]["code"] == code and traced[-1]["error"] == type(error).__name__


def test_no_future_plan_means_no_diagnostic(ws):
    bundle = ws.path / "upload" / "_pending" / uuid.uuid4().hex
    assert service._plan_from_bundle(ws, ws.slug, bundle) == (None, None)


# --- ING-29 : mémoire des correspondances (ancienne `mapping_memory.json` et mémoire SQLite) ----------------

def test_legacy_memory_write_is_atomic_and_an_interruption_keeps_the_old_file(ws, monkeypatch):
    path = ws.path / service.MEMORY_FILE
    assert service._learn(ws, [("Qte", "quantity")]) is True
    before = path.read_bytes()

    def crash(src, dst):
        raise OSError("coupure simulée")
    monkeypatch.setattr(service.os, "replace", crash)
    with pytest.raises(OSError):
        service._learn(ws, [("Magasin", "store_id")])
    monkeypatch.undo()
    assert path.read_bytes() == before                                   # ancien fichier entier
    assert not [p for p in ws.path.iterdir() if p.name.endswith(".tmp")]  # aucun reste temporaire
    assert service._learn(ws, [("Qte", "quantity")]) is False            # déjà appris : rien de réécrit


def test_legacy_memory_concurrent_learning_loses_nothing(ws):
    from concurrent.futures import ThreadPoolExecutor
    columns = [f"Colonne {i}" for i in range(24)]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda c: service._learn(ws, [(c, "quantity")]), columns))
    mem = json.loads((ws.path / service.MEMORY_FILE).read_text(encoding="utf-8"))
    assert len(mem) == len(columns) and set(mem.values()) == {"quantity"}


def test_unreadable_legacy_memory_is_kept_never_overwritten(ws):
    path = ws.path / service.MEMORY_FILE
    path.write_bytes(b'{"qte": "quantity", tronqu')
    assert service._memory(ws) == {}
    assert service._learn(ws, [("Magasin", "store_id")]) is False
    assert path.read_bytes() == b'{"qte": "quantity", tronqu'


def test_legacy_memory_lock_held_elsewhere_learns_nothing(ws, monkeypatch):
    from src.workspace.import_queue import _try_lock
    monkeypatch.setattr(service, "MEMORY_LOCK_TIMEOUT", 0.2)
    with _try_lock(ws.path / service.MEMORY_LOCK) as held:
        assert held is not None
        assert service._learn(ws, [("Qte", "quantity")]) is False
    assert not (ws.path / service.MEMORY_FILE).exists()


def test_memory_learns_only_after_publication_and_stays_in_its_organization(ws):
    from src.ingestion import memory as mapping_memory
    org, other = "org-l09-a", "org-l09-b"
    uid = _deposit(ws, sales_csv())
    preview = service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=uid, **BODY),
                                        organization_id=org, dry_run=True)
    assert preview["outcome"] == "preview"
    assert mapping_memory.entries(org, ws.slug) == []                    # aperçu (puis abandon) : rien appris
    short = _deposit(ws, sales_csv("2024-01-01", "2024-01-20"))
    with pytest.raises(service.IngestionError):                          # import refusé : rien appris
        service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=short, **BODY), organization_id=org)
    assert mapping_memory.entries(org, ws.slug) == []
    service._import_workspace(ws, ws.slug, service.ImportBody(upload_id=uid, plan=preview["plan"], **BODY),
                              organization_id=org)
    learned = {e["key"]: e["field"] for e in mapping_memory.entries(org, ws.slug)}
    assert learned and set(learned.values()) >= {"date", "store_id", "product_id", "quantity"}
    assert mapping_memory.entries(other, ws.slug) == []                  # autre organisation : rien de visible
    assert mapping_memory.hints(other, ws.slug) == []
    assert not (ws.path / service.MEMORY_FILE).exists()                  # chemin M03-L03 : pas d'ancien fichier
