"""M03-L06 — stockage versionné, lignée, retour arrière, publication atomique, sauvegarde.

Reproduit les quatre constats de la revue L05 et couvre les scénarios BG à BY, l'injection de panne aux
étapes 1 à 12 de la publication, la concurrence et la sauvegarde/restauration. Les résultats attendus
sont établis indépendamment du code testé : octets envoyés, empreintes SHA-256 recalculées ici avec
hashlib, contenus des découpages relus depuis les CSV, dates et valeurs choisies par le test.
Données exclusivement synthétiques ; chaque test a sa propre racine d'espaces (fixture `ws_root`).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import pandas as pd
import pytest
import yaml
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)

from src.config import ROOT, load_config
from src.workspace import dataset_ops, publish, versions
from src.workspace import ingest as ingest_module
from src.workspace import settings as user_settings
from src.workspace.ingest import ingest, set_exclusions
from src.workspace.store import Workspace, get_workspace

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")
MAPPING = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
           "price": None, "on_promo": None, "stock": None}
SKIP = {"runs", "reports", "jobs"}
RESIDUES = (".import-staging", ".import-backup", ".import-journal.json")


# --------------------------------------------------------------------------- outils (référence indépendante)
def frame(start="2024-01-01", days=200, qty=3, stores=("M1", "M2")) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days).strftime("%Y-%m-%d")
    return pd.concat([pd.DataFrame({"Date": dates, "Magasin": s, "Article": p, "Qte": str(qty)})
                      for s in stores for p in ("A1", "A2")], ignore_index=True)


def csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def do_import(ws, df=None, name="ventes.csv", data=None, **kw):
    df = frame() if df is None else df
    data = csv(df) if data is None else data
    # M03-L07 : ces tests L06 publient à chaque dépôt l'historique COMPLET (sémantique « le fichier devient
    # l'historique »). Depuis L07 ce remplacement n'est plus jamais silencieux : il est demandé explicitement
    # et confirmé (mode « replace »). Les ajouts/corrections sont couverts par tests/module03/test_m03_l07_*.
    kw.setdefault("mode", "replace")
    kw.setdefault("confirm", True)
    return ingest(ws, df, MAPPING, upload_name=name, upload_bytes=data, missing_days="zero", holidays="none",
                  **kw)


def snapshot(ws) -> dict:
    return {p.relative_to(ws.path).as_posix(): p.read_bytes() for p in sorted(ws.path.rglob("*"))
            if p.is_file() and p.relative_to(ws.path).parts[0] not in SKIP}


def residues(ws) -> list:
    return [n for n in RESIDUES if (ws.path / n).exists()]


def pointer(ws) -> str:
    return json.loads((ws.path / "datasets" / "current.json").read_text(encoding="utf-8"))["dataset_version_id"]


def assert_consistent(ws, vid=None):
    """Toutes les vues décrivent la version active : découpages, empreintes, rapports, métadonnées."""
    assert residues(ws) == []
    vid = vid or pointer(ws)
    assert pointer(ws) == vid and ws.meta["dataset_version_id"] == vid
    manifest = json.loads((ws.path / "datasets" / vid / "manifest.json").read_text(encoding="utf-8"))
    cfg = load_config(ws.config_path)
    sums = json.loads((cfg.data.sources_dir / "checksums.json").read_text(encoding="utf-8"))
    for split in ("train", "validation", "test"):
        view = cfg.data.source_path(split).read_bytes()
        stored = gzip.decompress((ws.path / "datasets" / vid / "splits" / f"{split}.csv.gz").read_bytes())
        assert view == stored and sums[f"{split}.csv"] == sha(view)
        assert (cfg.data.original_dir / f"{split}.csv").read_bytes() == view
    for name in versions.REPORT_FILES:
        rel = f"metadata/{name}"
        if rel in manifest["files"]:
            assert (ws.path / name).read_bytes() == versions.read_version_file(ws.path, vid, rel)
    assert versions.lineage(ws.path)["view_consistent"] is True


def make_writable(path: Path):
    os.chmod(path, stat.S_IREAD | stat.S_IWRITE)


# =========================================================================== constats de la revue L05
def test_finding_1_mixed_read_is_observable_raw_but_refused_by_stable_read(new_ws, monkeypatch):
    """Constat 1 reproduit : pendant la bascule, une lecture SANS protection voit des sources nouvelles avec
    l'ancien pointeur (mélange). La lecture protégée (`stable_read`) refuse explicitement."""
    ws = new_ws("Constat 1")
    do_import(ws)
    v1 = pointer(ws)
    seen = {}
    real = publish._replace

    def observe(a, b):
        real(a, b)
        if Path(b) == ws.path / "data" / "sources" and "raw" not in seen:
            sums = json.loads((ws.path / "data" / "sources" / "checksums.json").read_text(encoding="utf-8"))
            seen["raw"] = (pointer(ws), sums["train.csv"])
            with pytest.raises(versions.PublicationInProgress):
                versions.stable_read(ws.path, lambda: pointer(ws), attempts=2, pause=0.001)
            seen["refused"] = True
    with pytest.MonkeyPatch.context() as m:
        m.setattr(publish, "_replace", observe)
        do_import(ws, frame(qty=5))
    old_pointer, new_train_sha = seen["raw"]
    v1_manifest = versions.load_manifest(ws.path, v1)
    assert old_pointer == v1 and new_train_sha != v1_manifest["splits"]["train"]["content_sha256"]  # mélange
    assert seen["refused"]
    assert_consistent(ws)


def test_finding_2_files_are_identified_by_content_not_by_cleaned_name(new_ws):
    """Constat 2 : « a b.csv » et « a_b.csv » donnaient le même nom nettoyé (upload/a_b.csv écrasé). Les
    octets exacts de chacun sont désormais conservés et adressés par leur contenu."""
    ws = new_ws("Constat 2")
    first, second = frame(qty=3), frame(qty=4)
    r1 = do_import(ws, first, name="a b.csv")
    r2 = do_import(ws, second, name="a_b.csv")
    for result, df, name in ((r1, first, "a b.csv"), (r2, second, "a_b.csv")):
        doc = json.loads((ws.path / "imports" / result["import_id"] / "manifest.json").read_text(encoding="utf-8"))
        (src,) = doc["raw_sources"]
        assert src["name"] == name and src["sha256"] == sha(csv(df))
        assert (ws.path / versions.blob_relative(src["sha256"])).read_bytes() == csv(df)
    assert r1["dataset_version_id"] != r2["dataset_version_id"]


def test_finding_3_queued_job_is_pinned_and_refused_when_version_changes(new_ws, ws_root):
    """Constat 3 : la file ne référençait aucune version et ignorait l'empreinte des références
    @workspace/ au moment du claim. La tâche porte maintenant sa version ; un changement est refusé."""
    from src.workspace.queue import TrainingQueue
    ws = new_ws("Constat 3")
    do_import(ws)
    v1 = pointer(ws)
    queue = TrainingQueue(ws_root / ".training-queue.sqlite")
    job = queue.enqueue(ws.path, ws.config_path)
    assert queue.get(job)["dataset_version_id"] == v1
    do_import(ws, frame(qty=6))                 # nouvelle publication pendant l'attente (garde contournée)
    assert queue.claim(1) is None
    status = queue.get(job)
    assert status["state"] == "failed" and status["step"] == "version de données modifiée"
    assert "relancez" in status["error"]


def test_finding_3b_workspace_reference_fingerprint_is_checked_at_claim(new_ws, ws_root):
    from src.workspace.queue import TrainingQueue
    ws = new_ws("Empreinte claim")
    do_import(ws)
    queue = TrainingQueue(ws_root / ".training-queue.sqlite")
    job = queue.enqueue(ws.path, ws.config_path)
    user_settings.write(ws, {"excluded_series": [{"store_id": "M1", "product_id": "A1"}],
                                  "unreliable_periods": []}, actor="test")
    assert queue.claim(1) is None
    assert queue.get(job)["state"] == "interrupted"


def test_finding_4_all_artifacts_of_an_import_belong_to_the_same_version(new_ws):
    """Constat 4 : les sources d'un dépôt multiple étaient déplacées APRÈS la publication. Désormais tout
    (sources brutes, manifeste d'import, version, rapports, métadonnées) est publié dans la même
    transaction et restauré ensemble."""
    ws = new_ws("Constat 4")
    r1 = do_import(ws, sources_meta={"raw": ["ventes.csv"], "findings": [], "tables": []})
    v1 = r1["dataset_version_id"]
    assert ws.meta["sources"] == {"raw": ["ventes.csv"], "findings": [], "tables": []}
    snapshot_meta = json.loads(versions.read_version_file(ws.path, v1, "metadata/workspace_meta.json"))
    assert snapshot_meta["sources"] == ws.meta["sources"] and snapshot_meta["import_id"] == r1["import_id"]
    r2 = do_import(ws, frame(qty=7))
    assert ws.meta.get("sources") is None and ws.meta["import_id"] == r2["import_id"]
    dataset_ops.activate(ws, v1, actor="test")
    assert ws.meta["sources"] == snapshot_meta["sources"] and ws.meta["import_id"] == r1["import_id"]
    assert_consistent(ws, v1)
    assert not (ws.path / "upload" / "sources").exists()


# =========================================================================== scénarios BG à BY
def test_BG_identical_files_with_different_names_share_one_blob_and_one_version(new_ws):
    ws = new_ws("BG")
    df = frame()
    r1 = do_import(ws, df, name="janvier.csv", mode="auto")
    r2 = do_import(ws, df, name="copie de janvier.csv", mode="auto")
    assert r2["dataset_version_id"] == r1["dataset_version_id"] and r2["version_reused"] is True
    assert len(versions.version_ids(ws.path)) == 1
    blobs = [p for p in (ws.path / "raw").rglob("*") if p.is_file()]
    assert len(blobs) == 1 and blobs[0].read_bytes() == csv(df)
    first = json.loads((ws.path / "imports" / r1["import_id"] / "manifest.json").read_text(encoding="utf-8"))
    assert first["raw_sources"][0]["name"] == "janvier.csv"
    # M03-L07 : le second dépôt n'a aucun effet métier (outcome « unchanged ») : ni version, ni import publié,
    # ni copie du fichier ; il reste tracé, avec son nom affiché, par un événement d'audit borné.
    assert r2["outcome"] == "unchanged" and not (ws.path / "imports" / r2["import_id"]).exists()
    event = versions.audit_events(ws.path)[-1]
    assert event["type"] == "reimport_unchanged" and event["file"] == "copie de janvier.csv"


def test_BH_same_name_different_contents_are_both_preserved(new_ws):
    ws = new_ws("BH")
    a, b = frame(qty=3), frame(qty=8)
    do_import(ws, a)
    do_import(ws, b)
    stored = {p.read_bytes() for p in (ws.path / "raw").rglob("*") if p.is_file()}
    assert stored == {csv(a), csv(b)}
    assert len(versions.version_ids(ws.path)) == 2


def test_BJ_several_versions_of_one_history_and_reimport_reuses_the_version(new_ws):
    ws = new_ws("BJ")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    v2 = do_import(ws, frame(qty=4))["dataset_version_id"]
    again = do_import(ws, frame(qty=3))
    assert again["dataset_version_id"] == v1 and again["version_reused"]
    assert sorted(versions.version_ids(ws.path)) == sorted({v1, v2}) and pointer(ws) == v1
    assert_consistent(ws, v1)
    assert [e["dataset_version_id"] for e in versions.audit_events(ws.path)] == [v1, v2, v1]
    d = versions.diff(ws.path, v1, v2)
    assert d["from"] == v1 and d["to"] == v2 and len(d["sources_added"]) == 1


def _fake_run(ws, run_id: str, vid, production=True):
    run = ws.path / "runs" / run_id
    run.mkdir(parents=True)
    doc = {"run_id": run_id, "stage": "production", "selected": "naive"}
    if vid is not ...:
        doc["dataset_version_id"] = vid
    (run / "run.json").write_text(json.dumps(doc), encoding="utf-8")
    if production:
        (run / "model_production.pkl").write_bytes(b"synthetic")


def test_BK_BS_old_version_referenced_by_a_model_is_protected_from_retention(new_ws):
    ws = new_ws("BK")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    _fake_run(ws, "20240101-000000", v1)
    for q in (4, 5, 6):
        do_import(ws, frame(qty=q))
    before = sorted(versions.version_ids(ws.path))
    report = versions.retention_report(ws.path, keep=1)
    rows = {r["dataset_version_id"]: r for r in report["versions"]}
    assert rows[v1]["protected_reasons"] == ["referenced_by_model"] and not rows[v1]["candidate"]
    assert sum(r["candidate"] for r in rows.values()) == 2           # ni active, ni récente, ni utilisée
    assert report["dry_run"] and report["deleted"] == [] and sorted(versions.version_ids(ws.path)) == before
    listed = versions.list_versions(ws.path)
    item = next(v for v in listed["versions"] if v["dataset_version_id"] == v1)
    assert item["models"] == ["20240101-000000"] and item["can_restore"]
    assert dataset_ops.model_status(ws.path)["state"] == "different"


def test_BL_rollback_keeps_user_settings(new_ws):
    ws = new_ws("BL")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    do_import(ws, frame(qty=4))
    set_exclusions(ws, ["M2 / A2"])
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["seed"] = 11                                                    # réglage de modèle (module 04)
    ws.config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    result = dataset_ops.activate(ws, v1, actor="test")
    assert result["activated"] == v1 and result["previous"] != v1
    cfg = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    keys = lambda items: [(i["store_id"], i["product_id"]) for i in items]  # noqa: E731
    assert keys(cfg["data"]["excluded_series"]) == [("M2", "A2")]
    assert cfg["seed"] == 11
    assert keys(user_settings.read(ws.path)["excluded_series"]) == [("M2", "A2")]
    assert_consistent(ws, v1)
    assert versions.audit_events(ws.path)[-1]["type"] == "rollback"


def _strip_l06(ws):
    """Espace « antérieur à L06 » : on retire tout ce que L06 ajoute (lignée incomplète)."""
    for name in ("datasets", "raw", "imports"):
        publish._rmtree(ws.path / name)
    (ws.path / "settings.yaml").unlink()
    meta = ws.meta
    for key in ("dataset_version_id", "import_id", "upload_kind"):
        meta.pop(key, None)
    ws.meta_path.write_text(json.dumps(meta), encoding="utf-8")


def test_BM_historical_workspace_is_initialized_idempotently_without_inventing_lineage(new_ws):
    ws = new_ws("BM")
    do_import(ws)
    _strip_l06(ws)
    _fake_run(ws, "20230101-000000", ...)                              # modèle ancien, sans version
    before = snapshot(ws)
    assert versions.lineage(ws.path)["status"] == "unversioned"
    assert versions.require_consistent(ws.path) is None
    vid = dataset_ops.initialize_historical(ws, actor="test")
    assert dataset_ops.initialize_historical(ws, actor="test") == vid    # idempotent
    assert len(versions.audit_events(ws.path)) == 1
    item = versions.describe(ws.path, vid)
    assert item["kind"] == "historical" and item["lineage_note"]
    for name, data in before.items():                                    # vues existantes inchangées
        if name not in ("workspace.json", "pipeline.yaml"):
            assert (ws.path / name).read_bytes() == data, name
    assert dataset_ops.model_status(ws.path)["state"] == "unknown"
    assert versions.list_versions(ws.path)["historical_models"] == ["20230101-000000"]
    run = json.loads((ws.path / "runs" / "20230101-000000" / "run.json").read_text(encoding="utf-8"))
    assert "dataset_version_id" not in run                               # jamais attribuée après coup
    new = do_import(ws, frame(qty=9))
    assert sorted(versions.version_ids(ws.path)) == sorted({vid, new["dataset_version_id"]})
    dataset_ops.activate(ws, vid, actor="test")                          # l'historique reste restaurable
    assert_consistent(ws, vid)


def test_BM_first_import_into_an_old_workspace_initializes_history_automatically(new_ws):
    ws = new_ws("BM auto")
    do_import(ws)
    _strip_l06(ws)
    r = do_import(ws, frame(qty=4))
    kinds = sorted(versions.describe(ws.path, v)["kind"] for v in versions.version_ids(ws.path))
    assert kinds == ["historical", "import"] and pointer(ws) == r["dataset_version_id"]


_KILL = r"""
import os, sys
from pathlib import Path
from src.workspace import dataset_ops, publish
from src.workspace.store import Workspace
slug, path, vid, mode, n = sys.argv[1:6]
n = int(n)
if mode == "replace":
    calls = []
    real = publish._replace
    def crash(a, b):
        calls.append(1)
        if len(calls) == n:
            os._exit(3)
        return real(a, b)
    publish._replace = crash
else:
    publish._cleanup = lambda *a: os._exit(3)
dataset_ops.activate(Workspace(slug, Path(path)), vid, actor="kill-test")
"""


def _kill_activate(ws, vid, mode, n=0):
    return subprocess.run([sys.executable, "-c", _KILL, ws.slug, str(ws.path), vid, mode, str(n)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180).returncode


@pytest.mark.parametrize("crash_at", [1, 3, 8])
def test_BN_hard_kill_before_activation_restores_previous_version(new_ws, crash_at):
    ws = new_ws("BN")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    v2 = do_import(ws, frame(qty=4))["dataset_version_id"]
    before = snapshot(ws)
    assert _kill_activate(ws, v1, "replace", crash_at) == 3
    get_workspace(ws.slug)                                              # redémarrage : premier accès
    assert snapshot(ws) == before and pointer(ws) == v2
    assert_consistent(ws, v2)


def test_BO_hard_kill_after_activation_rolls_forward(new_ws):
    ws = new_ws("BO")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    do_import(ws, frame(qty=4))
    assert _kill_activate(ws, v1, "after-commit") == 3
    get_workspace(ws.slug)
    assert_consistent(ws, v1)
    assert versions.recover_audit(ws.path) is True                       # événement complété après coup
    assert versions.audit_events(ws.path)[-1]["dataset_version_id"] == v1


def test_BP_concurrent_reader_never_returns_a_mixed_state(new_ws):
    """Lecteur concurrent : données, métadonnées et rapport lus successivement dans une même opération."""
    ws = new_ws("BP")
    do_import(ws, frame(qty=3))
    stop = threading.Event()
    observed, refused, errors = [], [0], []

    def read_all():
        cur = pointer(ws)
        meta = json.loads((ws.path / "workspace.json").read_text(encoding="utf-8"))
        sums = json.loads((ws.path / "data" / "sources" / "checksums.json").read_text(encoding="utf-8"))
        report = (ws.path / "data_quality.json").read_bytes()
        return cur, meta["dataset_version_id"], sums["train.csv"], report

    def reader():
        while not stop.is_set():
            try:
                observed.append(versions.stable_read(ws.path, read_all, attempts=50, pause=0.002))
            except versions.PublicationInProgress:
                refused[0] += 1
            except Exception as exc:  # noqa: BLE001
                errors.append(repr(exc))

    thread = threading.Thread(target=reader)
    thread.start()
    try:
        for q in (4, 5, 6, 3):
            do_import(ws, frame(qty=q))
    finally:
        stop.set()
        thread.join()
    assert errors == [] and observed
    for cur, meta_vid, train_sha, report in observed:
        manifest = versions.load_manifest(ws.path, cur)
        assert meta_vid == cur
        assert train_sha == manifest["splits"]["train"]["content_sha256"]
        assert report == versions.read_version_file(ws.path, cur, "metadata/data_quality.json")


def test_BP_http_reads_are_retried_or_refused_during_publication(new_ws):
    """Middleware : une réponse construite pendant un changement de génération n'est jamais envoyée."""
    import asyncio
    from src.serve.stable_reads import StableReadMiddleware
    ws = new_ws("BP http")
    do_import(ws)
    calls = []

    async def app(scope, receive, send):
        calls.append(1)
        if len(calls) == 1:                                     # une publication aboutit pendant la lecture
            meta = ws.meta
            meta["touched"] = True
            ws.meta_path.write_text(json.dumps(meta), encoding="utf-8")
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": str(len(calls)).encode()})

    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": "http", "method": "GET", "path": f"/api/spaces/{ws.slug}/dashboard"}
    asyncio.run(StableReadMiddleware(app)(scope, receive, send))
    assert len(calls) == 2 and sent[-1]["body"] == b"2"                 # seule la 2e lecture est envoyée
    # publication en cours (journal présent, verrou tenu par l'éditeur) : refus explicite et temporaire
    sent.clear()
    (ws.path / publish.JOURNAL).write_text(json.dumps({"version": 1, "id": "x", "state": "publishing",
                                                       "components": []}), encoding="utf-8")
    with publish.publication_lock(ws.path):
        asyncio.run(StableReadMiddleware(app)(scope, receive, send))
    assert sent[0]["status"] == 503 and b"publication_in_progress" in sent[1]["body"]
    get_workspace(ws.slug)                                              # éditeur parti : remise en état
    assert not (ws.path / publish.JOURNAL).exists()


def test_BQ_BR_publication_is_refused_while_the_workspace_is_busy(new_ws):
    """Un entraînement tient le verrou d'opération : un retour arrière (ou import) par la route est refusé ;
    la préparation isolée reste possible (vérifié par l'API)."""
    from fastapi import HTTPException
    from src.serve import web
    from src.workspace.jobs import workspace_operation_lock
    ws = new_ws("BR")
    do_import(ws)
    request = type("R", (), {})()
    request.state = type("S", (), {})()
    with workspace_operation_lock(ws.config_path, blocking=False):
        gen = web._require_training_idle.__wrapped__ if hasattr(web._require_training_idle, "__wrapped__") \
            else web._require_training_idle
        with pytest.raises(HTTPException) as err:
            # autorisation court-circuitée : seul le contrôle de concurrence est testé ici
            original = web._authorize_workspace_request
            web._authorize_workspace_request = lambda *a, **k: None
            try:
                next(gen(ws.slug, request))
            finally:
                web._authorize_workspace_request = original
        assert err.value.status_code == 409


def test_BT_storage_full_or_quota_refuses_before_publication(new_ws, monkeypatch):
    ws = new_ws("BT")
    do_import(ws)
    before = snapshot(ws)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(versions.shutil, "disk_usage", lambda p: type("U", (), {"free": 1024})())
        with pytest.raises(versions.VersionError) as err:
            do_import(ws, frame(qty=4))
    assert err.value.code == "storage_full"
    assert snapshot(ws) == before and residues(ws) == []

    class Quota(RuntimeError):
        pass

    def refuse(needed):
        assert needed > 0
        raise Quota("quota")
    with pytest.raises(Quota):
        do_import(ws, frame(qty=4), storage_check=refuse)
    assert snapshot(ws) == before and residues(ws) == []


def test_BU_corrupted_version_or_missing_blob_is_detected_and_never_activated(new_ws):
    ws = new_ws("BU")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    v2 = do_import(ws, frame(qty=4))["dataset_version_id"]
    target = ws.path / "datasets" / v1 / "splits" / "train.csv.gz"
    make_writable(target)
    data = bytearray(target.read_bytes())
    data[-5] ^= 0xFF
    target.write_bytes(bytes(data))
    assert any(p["code"] for p in versions.verify_version(ws.path, v1))
    before = snapshot(ws)
    with pytest.raises(versions.VersionError) as err:
        dataset_ops.activate(ws, v1, actor="test")
    assert err.value.code == "version_corrupted" and snapshot(ws) == before and pointer(ws) == v2
    item = next(v for v in versions.list_versions(ws.path, deep=True)["versions"] if v["dataset_version_id"] == v1)
    assert item["integrity"] == "corrupted" and not item["can_restore"]
    # blob brut manquant
    blob = next((ws.path / "raw").rglob(sorted(versions.version_blobs(versions.load_manifest(ws.path, v2)))[0]))
    make_writable(blob)
    blob.unlink()
    assert any("raw" in p["code"] or "blob" in p["code"] for p in versions.verify_version(ws.path, v2))


def test_BU_unreadable_pointer_refuses_training_and_never_guesses(new_ws):
    from src.workspace import jobs
    ws = new_ws("BU pointeur")
    do_import(ws)
    (ws.path / "datasets" / "current.json").write_text("{ pas du json", encoding="utf-8")
    assert versions.lineage(ws.path)["status"] == "corrupted"
    with pytest.raises(versions.VersionError):
        versions.require_consistent(ws.path)
    with pytest.raises(versions.VersionError):
        jobs._pinned_version(ws.config_path)


def test_BU_links_are_refused(new_ws, tmp_path):
    ws = new_ws("Liens")
    do_import(ws)
    outside = tmp_path / "dehors"
    outside.mkdir()
    link = ws.path / "datasets" / "lien"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except OSError:
        # Windows sans privilège de lien symbolique : une jonction (aucun privilège requis) est testée
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    with pytest.raises(versions.VersionError):
        versions.safe_path(ws.path, "datasets/lien/x")
    from src.workspace import backup
    with pytest.raises(backup.BackupError) as err:                     # la sauvegarde refuse aussi
        backup.create_backup(ws.path.parent, tmp_path / "sauvegarde")
    assert err.value.code == "link_refused"
    os.rmdir(link) if os.name == "nt" else link.unlink()


def test_BX_stale_rollback_after_concurrent_change_is_refused(new_ws):
    ws = new_ws("BX")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    v2 = do_import(ws, frame(qty=4))["dataset_version_id"]
    seen_by_user = pointer(ws)
    v3 = do_import(ws, frame(qty=5))["dataset_version_id"]               # changement concurrent
    with pytest.raises(versions.VersionError) as err:
        dataset_ops.activate(ws, v1, actor="test", expected_current=seen_by_user)
    assert err.value.code == "stale_current" and pointer(ws) == v3 and seen_by_user == v2
    with pytest.raises(versions.VersionError) as err:
        dataset_ops.activate(ws, v3, actor="test")
    assert err.value.code == "already_active"


def test_BY_large_integers_beyond_2_53_get_distinct_fingerprints():
    """Référence indépendante : 2**53 et 2**53+1 sont distincts en entier mais égaux en float64."""
    from src.ingestion.ids import canonical_fingerprint, canonical_fingerprint_v1
    big = 2 ** 53
    assert float(big) == float(big + 1)                                  # la cause du risque
    a = pd.DataFrame({"date": ["2024-01-01"], "quantity": [big]})
    b = pd.DataFrame({"date": ["2024-01-01"], "quantity": [big + 1]})
    assert canonical_fingerprint_v1(a) == canonical_fingerprint_v1(b)    # v1 : collision reproduite
    assert canonical_fingerprint(a) != canonical_fingerprint(b)          # v2 : exact
    one = pd.DataFrame({"date": ["2024-01-01"], "quantity": [1]})
    one_f = pd.DataFrame({"date": ["2024-01-01"], "quantity": [1.0]})
    assert canonical_fingerprint(one) == canonical_fingerprint(one_f)    # même valeur, même empreinte
    base = {"data": {"fingerprint": canonical_fingerprint(a)}}
    other = {"data": {"fingerprint": canonical_fingerprint(b)}}
    assert versions.compute_identity(base)[0] != versions.compute_identity(other)[0]


# =========================================================================== injection de panne (étapes 1-12)
def _boom(*a, **k):
    raise OSError("panne injectée")


def _wrap_then_fail(real):
    def wrapper(*a, **k):
        real(*a, **k)
        raise OSError("panne injectée après l'étape")
    return wrapper


STEPS = {
    1: ("raw", lambda m: m.setattr(versions, "stage_blob", _boom)),
    2: ("fingerprint", lambda m: m.setattr(versions, "compute_identity", _boom)),
    3: ("manifest", lambda m: m.setattr(versions, "canonical_json", _boom)),
    4: ("normalized", lambda m: m.setattr(versions, "gzip_bytes", _boom)),
    5: ("reports", lambda m: m.setattr(ingest_module, "_set_aside_csv", _boom)),
    6: ("checksums", lambda m: m.setattr(ingest_module, "verify_checksums", _boom)),
    7: ("finalize", lambda m: m.setattr(versions, "write_version", _wrap_then_fail(versions.write_version))),
    8: ("pointer", lambda m: m.setattr(versions, "write_pointer", _boom)),
}


@pytest.mark.parametrize("step", sorted(STEPS))
def test_fault_injection_before_publication_leaves_previous_version_intact(new_ws, monkeypatch, step):
    ws = new_ws(f"Panne {step}")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    before = snapshot(ws)
    with pytest.MonkeyPatch.context() as m:
        STEPS[step][1](m)
        with pytest.raises(Exception):
            do_import(ws, frame(qty=4))
    assert snapshot(ws) == before and residues(ws) == []
    assert_consistent(ws, v1)
    assert versions.version_ids(ws.path) == [v1]                          # aucune version à moitié visible


def test_fault_step_9_compat_views_rename_failure_rolls_back(new_ws, monkeypatch):
    ws = new_ws("Panne 9")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    before = snapshot(ws)
    real = publish._replace

    failed = []

    def fail_on_views(a, b):
        if Path(b) == ws.path / "data" / "sources" and not failed:
            failed.append(1)
            raise OSError("panne sur les vues")
        return real(a, b)
    with pytest.MonkeyPatch.context() as m:
        m.setattr(publish, "_replace", fail_on_views)
        with pytest.raises((publish.PublishError, OSError)):
            do_import(ws, frame(qty=4))
    assert snapshot(ws) == before
    assert_consistent(ws, v1)


def test_fault_step_10_cleanup_failure_after_commit_rolls_forward(new_ws, monkeypatch):
    ws = new_ws("Panne 10")
    do_import(ws, frame(qty=3))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(publish, "_cleanup", _boom)
        result = do_import(ws, frame(qty=4))
    assert (ws.path / publish.JOURNAL).exists()                          # validé, nettoyage inachevé
    get_workspace(ws.slug)
    assert_consistent(ws, result["dataset_version_id"])


def test_fault_step_11_job_metadata_write_failure_changes_no_data(new_ws, monkeypatch):
    from src.workspace import jobs
    ws = new_ws("Panne 11")
    v1 = do_import(ws)["dataset_version_id"]
    before = snapshot(ws)
    with pytest.MonkeyPatch.context() as m:
        m.setenv("HORIZON_ENFORCE_TRAINING_CONTEXT", "0")
        m.setenv("HORIZON_ENV", "test")
        m.setattr(jobs, "_write", _boom)
        with pytest.raises((OSError, RuntimeError)):
            jobs.start_job(ws.config_path)
    assert snapshot(ws) == before and pointer(ws) == v1
    assert not (ws.path / "runs").exists() or not any((ws.path / "runs").iterdir())


_CRASH_IMPORT = r"""
import os, sys
from pathlib import Path
import pandas as pd
from src.workspace import publish
from src.workspace.ingest import ingest
from src.workspace.store import Workspace
slug, path, csv_path, n = sys.argv[1:5]
calls = []
real = publish._replace
def crash(a, b):
    calls.append(1)
    if len(calls) == int(n):
        os._exit(3)
    return real(a, b)
publish._replace = crash
ingest(Workspace(slug, Path(path)), pd.read_csv(csv_path, dtype=str),
       {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
        "price": None, "on_promo": None, "stock": None},
       upload_name="ventes.csv", upload_path=Path(csv_path), missing_days="zero", holidays="none",
       mode="replace", confirm=True)
"""


@pytest.mark.parametrize("crash_at", [2, 5, 9, 14, 18])
def test_fault_step_12_hard_kill_then_restart_recovers_a_whole_version(new_ws, tmp_path, crash_at):
    ws = new_ws("Panne 12")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    before = snapshot(ws)
    path = tmp_path / "nouveau.csv"
    path.write_bytes(csv(frame(qty=4)))
    code = subprocess.run([sys.executable, "-c", _CRASH_IMPORT, ws.slug, str(ws.path), str(path), str(crash_at)],
                          cwd=str(ROOT), capture_output=True, text=True, timeout=180).returncode
    get_workspace(ws.slug)
    if code == 3:
        assert snapshot(ws) == before
        assert_consistent(ws, v1)
    else:                                                    # moins de renommages que prévu : import complet
        assert code == 0
        assert_consistent(ws)


# =========================================================================== concurrence
def test_two_simultaneous_publications_are_serialized(new_ws):
    ws = new_ws("Deux publications")
    do_import(ws)
    errors = []

    def run(q):
        try:
            do_import(Workspace(ws.slug, ws.path), frame(qty=q))
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))
    threads = [threading.Thread(target=run, args=(q,)) for q in (4, 5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(versions.version_ids(ws.path)) == 3
    assert_consistent(ws)
    assert [e["type"] for e in versions.audit_events(ws.path)].count("import") == 3


def test_rollback_concurrent_with_import_is_serialized(new_ws):
    ws = new_ws("Retour et import")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    do_import(ws, frame(qty=4))
    errors = []

    def rollback():
        try:
            dataset_ops.activate(Workspace(ws.slug, ws.path), v1, actor="t")
        except versions.VersionError as exc:
            errors.append(exc.code)
    t1 = threading.Thread(target=rollback)
    t2 = threading.Thread(target=lambda: do_import(Workspace(ws.slug, ws.path), frame(qty=5)))
    t1.start(), t2.start()
    t1.join(), t2.join()
    assert set(errors) <= {"already_active"}
    assert_consistent(ws)


def test_retention_inventory_during_publication_never_deletes(new_ws):
    ws = new_ws("Nettoyage concurrent")
    do_import(ws)
    reports = []
    t = threading.Thread(target=lambda: [reports.append(versions.retention_report(ws.path, keep=1))
                                         for _ in range(5)])
    t.start()
    for q in (4, 5):
        do_import(ws, frame(qty=q))
    t.join()
    assert all(r["deleted"] == [] and r["dry_run"] for r in reports)
    assert len(versions.version_ids(ws.path)) == 3


def test_worker_rejects_a_changed_version_under_its_lock(new_ws):
    from src.workspace import jobs
    ws = new_ws("Worker")
    v1 = do_import(ws)["dataset_version_id"]
    jobs._check_dataset_version(ws.config_path, v1)                       # inchangée : accepté
    do_import(ws, frame(qty=4))
    with pytest.raises(RuntimeError, match="version des données a changé"):
        jobs._check_dataset_version(ws.config_path, v1)
    with pytest.raises(RuntimeError, match="version des données a changé"):
        jobs._check_dataset_version(ws.config_path, "")                  # soumis non versionné


def test_resume_of_a_run_bound_to_another_version_is_refused(new_ws):
    from src.pipeline import run_pipeline
    ws = new_ws("Reprise")
    v1 = do_import(ws)["dataset_version_id"]
    _fake_run(ws, "20240202-000000", v1, production=False)
    (ws.path / "runs" / "20240202-000000" / "selection.json").write_text("{}", encoding="utf-8")
    do_import(ws, frame(qty=4))
    with pytest.raises(versions.VersionError) as err:
        run_pipeline(load_config(ws.config_path), resume="20240202-000000", _managed=True)
    assert err.value.code == "dataset_version_changed"
    versions.require_run_version(ws.config_path, {"run_id": "old"})        # ancien run : historique, accepté


def test_legacy_v1_fingerprint_of_an_old_job_is_still_accepted(new_ws, ws_root):
    from src.workspace.queue import TrainingQueue
    ws = new_ws("Empreinte v1")
    do_import(ws)
    queue = TrainingQueue(ws_root / ".training-queue.sqlite")
    v1_print = queue.input_fingerprint(ws.config_path, legacy=True)
    v2_print = queue.input_fingerprint(ws.config_path)
    assert v1_print != v2_print
    assert queue.fingerprint_matches(ws.config_path, v1_print) and queue.fingerprint_matches(ws.config_path, v2_print)
    import sqlite3
    job = queue.enqueue(ws.path, ws.config_path)
    with sqlite3.connect(queue.path) as db:                             # tâche « d'avant L06 »
        db.execute("UPDATE training_queue SET input_fingerprint=?, dataset_version_id=NULL WHERE id=?",
                   (v1_print, job))
    claimed = queue.claim(1)
    assert claimed and claimed["id"] == job and claimed["dataset_version_id"] is None


# =========================================================================== entraînement lié à une version
def test_training_is_bound_to_its_version_and_stays_bound_after_a_new_version(new_ws):
    from src.models.train import fit_production
    from src.pipeline import run_pipeline
    ws = new_ws("Lignée entraînement")
    v1 = do_import(ws, frame(days=400))["dataset_version_id"]
    cfg = load_config(ws.config_path)
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["candidates"] = ["naive", "seasonal_naive"]                      # entraînement synthétique court
    ws.config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    cfg = load_config(ws.config_path)
    run_id = run_pipeline(cfg, _managed=True)
    run = json.loads((ws.path / "runs" / run_id / "run.json").read_text(encoding="utf-8"))
    assert run["dataset_version_id"] == v1 and run["data_lineage"]["status"] == "versioned"
    assert run["data_lineage"]["manifest_sha256"] == versions.manifest_sha(ws.path, v1)
    assert run["config_sha256"]
    assert run["data_lineage"]["identity_sha256"] == versions.load_manifest(ws.path, v1)["identity"]["sha256"]
    metrics = json.loads((cfg.reports_dir / run_id / "metrics_test.json").read_text(encoding="utf-8"))
    assert metrics["dataset_version_id"] == v1                           # rapport de test lié à la version
    assert dataset_ops.model_status(ws.path)["state"] == "aligned"
    v2 = do_import(ws, frame(days=400, qty=5))["dataset_version_id"]
    run = json.loads((ws.path / "runs" / run_id / "run.json").read_text(encoding="utf-8"))
    assert run["dataset_version_id"] == v1                               # reste lié à sa version d'origine
    status = dataset_ops.model_status(ws.path)
    assert status == {"state": "different", "run_id": run_id, "model_dataset_version_id": v1,
                      "dataset_version_id": v2}
    with pytest.raises(versions.VersionError):
        fit_production(load_config(ws.config_path), run_id)
    production = (ws.path / "runs" / run_id / "model_production.pkl").read_bytes()
    dataset_ops.activate(ws, v1, actor="test")                           # retour à v1 : modèle inchangé
    assert (ws.path / "runs" / run_id / "model_production.pkl").read_bytes() == production
    assert dataset_ops.model_status(ws.path)["state"] == "aligned"


# =========================================================================== sauvegarde / restauration
def _wal_queue(ws_root, ws):
    from src.workspace.queue import TrainingQueue
    queue = TrainingQueue(ws_root / ".training-queue.sqlite")
    return queue, queue.enqueue(ws.path, ws.config_path)


def test_BW_backup_and_restore_on_a_new_path(new_ws, ws_root, tmp_path):
    from src.workspace import backup
    ws = new_ws("BW")
    v1 = do_import(ws, frame(qty=3))["dataset_version_id"]
    v2 = do_import(ws, frame(qty=4))["dataset_version_id"]
    set_exclusions(ws, ["M1 / A1"])
    _fake_run(ws, "20240303-000000", v1)
    queue, job = _wal_queue(ws_root, ws)
    import sqlite3
    hold = sqlite3.connect(ws_root / ".training-queue.sqlite")           # lecteur ouvert : WAL non vidé
    hold.execute("SELECT COUNT(*) FROM training_queue").fetchone()
    try:
        summary = backup.create_backup(ws_root, tmp_path / "sauvegarde")
    finally:
        hold.close()
    assert summary["workspaces"] == 1 and ".training-queue.sqlite" in summary["databases"]
    assert backup.verify_backup(tmp_path / "sauvegarde") == []
    restored = tmp_path / "ailleurs" / "espaces"
    report = backup.restore_backup(tmp_path / "sauvegarde", restored)
    assert report["workspaces"] == [{"slug": ws.slug, "dataset_version_id": v2, "versions": 2}]
    copy = restored / ws.slug
    for vid in (v1, v2):
        assert versions.verify_version(copy, vid) == []
    assert versions.lineage(copy)["view_consistent"]
    assert [(i["store_id"], i["product_id"]) for i in user_settings.read(copy)["excluded_series"]] == [("M1", "A1")]
    with sqlite3.connect(restored / ".training-queue.sqlite") as db:
        assert db.execute("SELECT dataset_version_id FROM training_queue WHERE id=?", (job,)).fetchone()[0] == v2
    assert (copy / "runs" / "20240303-000000" / "model_production.pkl").read_bytes() == b"synthetic"
    # refus : destination non vide, sauvegarde altérée
    with pytest.raises(backup.BackupError) as err:
        backup.restore_backup(tmp_path / "sauvegarde", restored)
    assert err.value.code == "destination_not_empty"
    victim = next((tmp_path / "sauvegarde" / "workspaces").rglob("checksums.json"))
    victim.write_text("{}", encoding="utf-8")
    with pytest.raises(backup.BackupError) as err:
        backup.restore_backup(tmp_path / "sauvegarde", tmp_path / "autre")
    assert err.value.code == "backup_invalid" and not (tmp_path / "autre").exists() or \
        not any((tmp_path / "autre").iterdir())


def test_backup_during_publication_is_consistent(new_ws, ws_root, tmp_path):
    from src.workspace import backup
    ws = new_ws("Sauvegarde concurrente")
    do_import(ws)
    t = threading.Thread(target=lambda: [do_import(Workspace(ws.slug, ws.path), frame(qty=q)) for q in (4, 5, 6)])
    t.start()
    backup.create_backup(ws_root, tmp_path / "s")
    t.join()
    report = backup.restore_backup(tmp_path / "s", tmp_path / "r")
    copy = tmp_path / "r" / ws.slug
    assert versions.lineage(copy)["view_consistent"] and report["workspaces"][0]["dataset_version_id"]
    assert not (copy / publish.JOURNAL).exists() and not (copy / publish.STAGING_DIR).exists()


def test_backup_refuses_a_destination_inside_the_workspaces(new_ws, ws_root):
    from src.workspace import backup
    new_ws("Dest")
    with pytest.raises(backup.BackupError):
        backup.create_backup(ws_root, ws_root / "sauvegarde")
