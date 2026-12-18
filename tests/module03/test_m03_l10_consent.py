"""M03-L10 — autorisation d'entraînement : politique unique « required », transition des espaces antérieurs, pannes
du registre, contrôle à la demande ET au démarrage effectif (D75).

Données synthétiques, espaces neufs (copies d'« anciens espaces » reconstruites ici). Aucun entraînement réel :
le lancement est remplacé par un enregistreur (l'entraînement réel est couvert par la recette L10-I).
"""
from __future__ import annotations

import json
import shutil

import pytest

from test_m03_l09_api import _space, publish, sales, through_check

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


@pytest.fixture(scope="module")
def client(authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


@pytest.fixture
def launched(monkeypatch):
    from src.serve import web
    calls = []
    monkeypatch.setattr(web, "_persistent_queue", lambda: None)
    monkeypatch.setattr(web, "start_job", lambda *a, **k: calls.append(k.get("job_id")) or "job-l10")
    return calls


def _ws(sid):
    from src.workspace.store import get_workspace
    return get_workspace(sid)


def _registry(sid):
    return _ws(sid).path / "training_consent.json"


def _status(client, sid):
    r = client.get(f"/api/spaces/{sid}/training-consent")
    assert r.status_code == 200, r.text
    return r.json()


def _grant(client, sid, vid):
    return client.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": vid, "confirm": True})


def _train(client, sid):
    return client.post(f"/api/spaces/{sid}/train")


def _code(r):
    return r.json()["detail"]["code"]


def _published(client, org, name):
    sid = _space(client, org, name)
    imp, _ = through_check(client, sid, "v1.csv", sales("2024-01-01", "2024-07-31"))
    assert publish(client, sid, imp).status_code == 200
    return sid, _status(client, sid)["dataset_version_id"]


def _old_route(client, sid, data):
    up = client.post(f"/api/spaces/{sid}/upload", files={"file": ("v.csv", data, "text/csv")}).json()
    r = client.post(f"/api/spaces/{sid}/import", json={"upload_id": up["upload_id"], "mapping": up["mapping"],
                                                      "missing_days": "zero", "holidays": "none"})
    assert r.status_code == 200, r.text
    return r.json()


# --- 1, 12, 13 : absence du registre = aucune autorisation (jamais un retour à « legacy ») -----------------------

def test_deleted_registry_never_reactivates_a_permissive_policy(client, security_account, launched):
    sid, vid = _published(client, security_account["organization_id"], "L10 registre supprime")
    assert _grant(client, sid, vid).status_code == 200
    assert _train(client, sid).status_code == 202 and len(launched) == 1
    _registry(sid).unlink()                     # suppression accidentelle / sauvegarde restaurée sans le registre
    st = _status(client, sid)
    assert (st["policy"], st["registry"], st["granted"]) == ("required", "absent", False)
    r = _train(client, sid)
    assert r.status_code == 409 and _code(r) == "training_consent_required" and len(launched) == 1
    assert _grant(client, sid, vid).status_code == 200 and _train(client, sid).status_code == 202


def test_space_fed_only_by_the_old_routes_needs_consent_before_its_next_training(client, security_account, launched):
    """Espace « antérieur » (anciennes routes, jamais passé par le parcours guidé) : il ne s'entraîne plus sans
    autorisation explicite ; rien n'est inventé ni réinitialisé (réglages, données)."""
    sid = _space(client, security_account["organization_id"], "L10 ancien espace")
    _old_route(client, sid, sales("2024-01-01", "2024-07-31"))
    ws = _ws(sid)
    settings_before = (ws.path / "settings.yaml").read_bytes() if (ws.path / "settings.yaml").is_file() else None
    st = _status(client, sid)
    assert (st["registry"], st["granted"], st["needs_initialization"]) == ("absent", False, False)
    r = _train(client, sid)
    assert r.status_code == 409 and _code(r) == "training_consent_required" and launched == []
    assert r.json()["detail"]["dataset_version_id"] == st["dataset_version_id"]
    assert not _registry(sid).exists()                                   # un refus n'écrit rien
    assert _grant(client, sid, st["dataset_version_id"]).status_code == 200
    assert _train(client, sid).status_code == 202 and len(launched) == 1
    after = (ws.path / "settings.yaml").read_bytes() if (ws.path / "settings.yaml").is_file() else None
    assert after == settings_before


def test_pre_versioning_space_gets_a_traced_historical_version_only_on_explicit_consent(client, security_account,
                                                                                      launched):
    """Espace antérieur à L06 (aucune version) : la demande d'autorisation crée une version « historique » qui
    décrit les données actuelles, tracée dans l'audit ; données, réglages et anciens modèles inchangés ; aucune
    version n'est attribuée après coup à l'ancien modèle."""
    from src.workspace import dataset_ops, publish as pub, versions
    sid = _space(client, security_account["organization_id"], "L10 espace sans version")
    _old_route(client, sid, sales("2024-01-01", "2024-07-31"))
    ws = _ws(sid)
    for name in ("datasets", "raw", "imports"):
        pub._rmtree(ws.path / name)
    meta = ws.meta
    for key in ("dataset_version_id", "import_id", "upload_kind"):
        meta.pop(key, None)
    ws.meta_path.write_text(json.dumps(meta), encoding="utf-8")
    run = ws.path / "runs" / "20240101-ancien"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"stage": "done"}), encoding="utf-8")
    (run / "model_production.pkl").write_bytes(b"modele synthetique")
    assert versions.lineage(ws.path)["status"] == "unversioned"
    watched = [p for p in ws.path.rglob("*") if p.is_file() and p.parts[len(ws.path.parts)] in
               ("data", "runs", "settings.yaml")] + [ws.path / "settings.yaml"]
    before = {p: p.read_bytes() for p in watched if p.is_file()}
    st = _status(client, sid)
    assert (st["dataset_version_id"], st["granted"], st["needs_initialization"]) == (None, False, True)
    r = _train(client, sid)
    assert r.status_code == 409 and _code(r) == "training_consent_required"
    assert r.json()["detail"]["needs_initialization"] is True and launched == []
    assert versions.lineage(ws.path)["status"] == "unversioned"              # un refus ne crée rien
    bare = client.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": None, "confirm": True})
    assert bare.status_code == 422                                           # jamais d'initialisation implicite
    ok = client.post(f"/api/spaces/{sid}/training-consent",
                     json={"dataset_version_id": None, "confirm": True, "initialize_historical": True})
    assert ok.status_code == 200 and ok.json()["granted"] is True, ok.text
    vid = ok.json()["dataset_version_id"]
    assert versions.describe(ws.path, vid)["kind"] == "historical"
    types = [e["type"] for e in versions.audit_events(ws.path)]
    assert types[-2:] == ["historical_initialization", "training_consent_granted"]
    for p, data in before.items():
        assert p.read_bytes() == data, p
    assert "dataset_version_id" not in json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert dataset_ops.model_status(ws.path)["state"] == "unknown"
    again = client.post(f"/api/spaces/{sid}/training-consent",                # plus rien à initialiser
                        json={"dataset_version_id": None, "confirm": True, "initialize_historical": True})
    assert again.status_code == 422
    assert _train(client, sid).status_code == 202 and len(launched) == 1


# --- 2, 3, 4 : registre corrompu, schéma inconnu, entrée mal formée ------------------------------------------

@pytest.mark.parametrize("content,reason", [
    (b"{pas du json", "format"),
    (b"[]", "format"),
    (json.dumps({"schema": 2, "policy": "required", "grants": []}).encode(), "schema"),
    (json.dumps({"schema": 1, "policy": "legacy", "grants": []}).encode(), "structure"),
    (json.dumps({"schema": 1, "policy": "required"}).encode(), "structure"),
])
def test_unreadable_registry_blocks_training_and_a_new_consent_repairs_it_keeping_a_copy(
        client, security_account, launched, content, reason):
    from src.workspace import training_consent, versions
    sid, vid = _published(client, security_account["organization_id"], f"L10 registre {reason}")
    _registry(sid).write_bytes(content)
    r = _train(client, sid)
    assert r.status_code == 409 and _code(r) == "consent_unreadable" and r.json()["detail"]["reason"] == reason
    st = _status(client, sid)
    assert (st["registry"], st["granted"]) == ("unreadable", False)
    assert launched == []
    assert _grant(client, sid, vid).status_code == 200
    (kept,) = training_consent.kept_copies(_ws(sid).path)
    assert (_ws(sid).path / kept).read_bytes() == content                    # jamais effacé
    assert versions.audit_events(_ws(sid).path)[-1]["replaced_unreadable"] == kept
    assert _train(client, sid).status_code == 202


# --- 4 à 8 : correspondance stricte ; l'affichage ne dit jamais « autorisé » quand le contrôle refuse ----------

@pytest.mark.parametrize("change", ["organization", "workspace", "version", "missing_workspace", "not_a_string",
                                    "not_a_dict", "valid"])
def test_status_and_training_check_use_the_same_matching_rule(client, security_account, launched, change):
    sid, vid = _published(client, security_account["organization_id"], f"L10 correspondance {change}")
    assert _grant(client, sid, vid).status_code == 200
    doc = json.loads(_registry(sid).read_text(encoding="utf-8"))
    g = doc["grants"][0]
    if change == "organization":
        g["organization_id"] = "org-autre"
    elif change == "workspace":
        g["workspace"] = "autre-espace"
    elif change == "version":
        g["dataset_version_id"] = "dsv-autre"
    elif change == "missing_workspace":
        del g["workspace"]
    elif change == "not_a_string":
        g["dataset_version_id"] = [vid]
    elif change == "not_a_dict":
        doc["grants"][0] = vid
    _registry(sid).write_text(json.dumps(doc), encoding="utf-8")
    shown = _status(client, sid)["granted"]
    r = _train(client, sid)
    assert shown is (change == "valid")
    assert (r.status_code == 202) is shown, r.text
    if not shown:
        assert _code(r) == "training_consent_required"


# --- 9, 10, 11 : changement de version, publication interrompue, restauration --------------------------------

def test_consent_for_a_version_that_changed_meanwhile_is_refused(client, security_account, launched):
    sid, v1 = _published(client, security_account["organization_id"], "L10 version changee")
    imp, _ = through_check(client, sid, "v2.csv", sales("2024-08-01", "2024-08-31"))
    assert publish(client, sid, imp).status_code == 200                       # publiée après l'affichage de v1
    r = _grant(client, sid, v1)
    assert r.status_code == 409 and _code(r) == "dataset_version_changed"
    assert _train(client, sid).status_code == 409 and launched == []


def test_interrupted_publication_keeps_the_previous_version_and_its_consent(client, security_account, launched,
                                                                            monkeypatch):
    from src.serve import web
    sid, v1 = _published(client, security_account["organization_id"], "L10 publication interrompue")
    assert _grant(client, sid, v1).status_code == 200
    registry = _registry(sid).read_bytes()
    imp, _ = through_check(client, sid, "v2.csv", sales("2024-08-01", "2024-08-31"))

    real = web._run_step

    def crash(request, space, ws, iid, op, payload, *a, **k):     # le worker s'arrête pendant la publication
        if op == "import":
            raise RuntimeError("panne simulée pendant la publication")
        return real(request, space, ws, iid, op, payload, *a, **k)
    monkeypatch.setattr(web, "_run_step", crash)
    with pytest.raises(RuntimeError):                                          # erreur 500 côté serveur
        publish(client, sid, imp)
    monkeypatch.setattr(web, "_run_step", real)
    st = _status(client, sid)
    assert (st["dataset_version_id"], st["granted"]) == (v1, True)
    assert _registry(sid).read_bytes() == registry
    assert _train(client, sid).status_code == 202 and len(launched) == 1


def test_restoring_an_older_version_uses_the_consent_given_for_that_exact_version(client, security_account,
                                                                                  launched):
    sid, v1 = _published(client, security_account["organization_id"], "L10 restauration")
    assert _grant(client, sid, v1).status_code == 200
    imp, _ = through_check(client, sid, "v2.csv", sales("2024-08-01", "2024-08-31"))
    assert publish(client, sid, imp).status_code == 200
    assert _train(client, sid).status_code == 409                             # v2 jamais autorisée
    back = client.post(f"/api/spaces/{sid}/versions/{v1}/activate", json={"confirm": True})
    assert back.status_code == 200, back.text
    st = _status(client, sid)
    assert (st["dataset_version_id"], st["granted"]) == (v1, True)            # mêmes données, même autorisation
    assert _train(client, sid).status_code == 202 and len(launched) == 1


# --- 14 : tâche déjà en file, puis l'autorisation disparaît -> refus au démarrage effectif --------------------

@pytest.mark.parametrize("damage", ["deleted", "corrupted", "other_version"])
def test_queued_training_is_refused_at_start_when_consent_no_longer_holds(client, security_account, monkeypatch,
                                                                         tmp_path, damage):
    from src.serve import web
    from src.workspace import jobs, queue_worker
    from src.workspace.queue import TrainingQueue
    sid, vid = _published(client, security_account["organization_id"], f"L10 file {damage}")
    assert _grant(client, sid, vid).status_code == 200
    queue = TrainingQueue(tmp_path / "training-queue.sqlite", max_pending=2)
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setattr(jobs, "persistent_queue", lambda: queue)
    monkeypatch.setattr(web, "persistent_queue", lambda: queue)
    r = _train(client, sid)
    assert r.status_code == 202, r.text
    job = queue.claim(1, "w-l10")
    assert job is not None and job["dataset_version_id"] == vid
    if damage == "deleted":
        _registry(sid).unlink()
    elif damage == "corrupted":
        _registry(sid).write_bytes(b"\x00\x01")
    else:
        doc = json.loads(_registry(sid).read_text(encoding="utf-8"))
        doc["grants"][0]["dataset_version_id"] = "dsv-autre"
        _registry(sid).write_text(json.dumps(doc), encoding="utf-8")
    started = []
    monkeypatch.setattr(jobs, "start_job_with_process", lambda *a, **k: started.append(a) or (_ for _ in ()).throw(
        AssertionError("aucun processus ne doit démarrer")))
    with pytest.raises(RuntimeError):
        queue_worker.execute_training(job, queue.path)
    assert started == []


def test_queued_training_with_valid_consent_starts(client, security_account, monkeypatch, tmp_path):
    from src.serve import web
    from src.workspace import jobs, queue_worker
    from src.workspace.queue import TrainingQueue
    sid, vid = _published(client, security_account["organization_id"], "L10 file valide")
    assert _grant(client, sid, vid).status_code == 200
    queue = TrainingQueue(tmp_path / "training-queue.sqlite", max_pending=2)
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setattr(jobs, "persistent_queue", lambda: queue)
    monkeypatch.setattr(web, "persistent_queue", lambda: queue)
    assert _train(client, sid).status_code == 202
    job = queue.claim(1, "w-l10")

    class Stop(Exception):
        pass

    def start(*a, **k):
        raise Stop()
    monkeypatch.setattr(jobs, "start_job_with_process", start)
    with pytest.raises(Stop):                                                  # le contrôle est passé
        queue_worker.execute_training(job, queue.path)


def test_refused_training_changes_nothing_in_the_space(client, security_account, launched):
    """Le contrôle d'autorisation précède toute mise à jour de configuration ou de réglages."""
    sid, _vid = _published(client, security_account["organization_id"], "L10 refus sans effet")
    ws = _ws(sid)
    before = {p: p.read_bytes() for p in ws.path.iterdir() if p.is_file() and p.suffix in (".yaml", ".json")}
    assert _train(client, sid).status_code == 409
    after = {p: p.read_bytes() for p in ws.path.iterdir() if p.is_file() and p.suffix in (".yaml", ".json")}
    assert after == before


def test_backup_copy_without_registry_is_refused(client, security_account, launched, tmp_path):
    """Copie d'espace (comme une sauvegarde restaurée) sans le registre : aucune autorisation n'est reprise."""
    sid, vid = _published(client, security_account["organization_id"], "L10 sauvegarde")
    assert _grant(client, sid, vid).status_code == 200
    saved = tmp_path / "copie.json"
    shutil.copy2(_registry(sid), saved)
    _registry(sid).unlink()
    assert _train(client, sid).status_code == 409
    shutil.copy2(saved, _registry(sid))                                       # registre d'origine remis
    assert _train(client, sid).status_code == 202
