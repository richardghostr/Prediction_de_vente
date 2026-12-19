"""M03-L05 — publication d'un assemblage : plan vérifié par le serveur, rapport manquant / corrompu / périmé
(BC), autre organisation (BD), interruption (BE), ancien espace avec exclusions et changement de clé (BF),
lecteur legacy, correspondance fixée par le serveur, assemblages concurrents, qualité L04 sur toutes les sources."""
from __future__ import annotations

import json
import uuid

import pandas as pd
import pytest
import yaml
from fastapi import HTTPException
from m03_assembly_synth import ASSEMBLY_COMPANIES
from m03_fixtures import fixture_new_ws, fixture_ws_root  # noqa: F401 (fixtures)
from m03_synth import csv_bytes, days

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


def _deposit(ws, files):
    """Dépôt de plusieurs fichiers tel que `POST /upload` le prépare (originaux + manifeste)."""
    d = ws.path / "upload" / "_pending"
    uid = uuid.uuid4().hex
    src = d / uid / "originaux"
    src.mkdir(parents=True)
    manifest = []
    for i, (name, data) in enumerate(files.items()):
        stored = f"{i:06d}_{name.replace('/', '_')}"
        (src / stored).write_bytes(data)
        manifest.append({"name": name, "stored": stored})
    (d / uid / "sources.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d, uid


def _assemble(ws, files=None, overrides=None, uid=None, org=None):
    from src.serve import web
    if uid is None:
        d, uid = _deposit(ws, files)
    else:
        d = ws.path / "upload" / "_pending"
    res = web._run_assembly(d, uid, overrides or {}, None, workspace=ws.slug, organization_id=org)
    return uid, res


def _import(ws, uid, mapping=None, org=None, **kw):
    from src.serve import web
    table = ws.path / "upload" / "_pending" / f"{uid}__assemblage.csv"
    cols = table.read_text(encoding="utf-8").splitlines()[0].split(",")
    m = mapping if mapping is not None else {f: (f if f in cols else None) for f in web.FIELDS}
    body = web.ImportBody(upload_id=uid, mapping=m, holidays="none", **kw)
    return web._import_workspace(ws, ws.slug, body, organization_id=org)


def _published(ws) -> bool:
    return (ws.path / "data" / "original" / "train.csv").exists()


def _code(exc):
    return exc.value.detail.get("code") if isinstance(exc.value.detail, dict) else None


def _simple(n=150, store="M1", qty=3, start="2024-01-01", product="P1"):
    return csv_bytes(["date", "magasin", "produit", "qte"], [[d, store, product, qty] for d in days(n, start)])


TWO = {"a.csv": _simple(), "b.csv": _simple(store="M2", qty=4)}


def test_assembled_import_publishes_plan_report_and_set_aside(new_ws):
    ws = new_ws("L05 publication")
    uid, res = _assemble(ws, TWO)
    assert res["assembly"]["plan"]["fingerprint"] and not res["assembly"]["blocking"]
    out = _import(ws, uid)
    assert _published(ws) and out["stats"]
    doc = json.loads((ws.path / "assembly.json").read_text(encoding="utf-8"))
    assert doc["kind"] == "assembly" and doc["conservation"]["complete"]
    assert doc["plan"]["fingerprint"] == res["assembly"]["plan"]["fingerprint"]
    dq = json.loads((ws.path / "data_quality.json").read_text(encoding="utf-8"))
    assert dq["assembly"]["rows_in"] == 300 and dq["assembly"]["conservation_complete"]
    train = pd.read_csv(ws.path / "data" / "original" / "train.csv")
    assert "_source" not in train.columns and "_record" not in train.columns   # provenance non publiée en données


@pytest.mark.parametrize("damage", ["deleted", "corrupted", "tampered", "csv_changed", "source_changed",
                                    "rules_changed"])
def test_bc_missing_corrupt_or_stale_report_blocks_publication(new_ws, damage):
    from src.ingestion.assembly import plan as asm_plan
    ws = new_ws(f"BC {damage}")
    uid, _ = _assemble(ws, TWO)
    bundle = ws.path / "upload" / "_pending" / uid
    report = bundle / "report.json"
    if damage == "deleted":
        report.unlink()
    elif damage == "corrupted":
        report.write_text("{corrompu", encoding="utf-8")
    elif damage == "tampered":
        rep = json.loads(report.read_text(encoding="utf-8"))
        rep["plan"]["decisions"] = {"sales_overlap:0000000000": "keep_all"}
        report.write_text(json.dumps(rep), encoding="utf-8")
    elif damage == "csv_changed":
        p = ws.path / "upload" / "_pending" / f"{uid}__assemblage.csv"
        p.write_text(p.read_text(encoding="utf-8").replace(",3.0,", ",30.0,", 1), encoding="utf-8")
    elif damage == "source_changed":
        f = next((bundle / "originaux").iterdir())
        f.write_bytes(f.read_bytes() + b"2024-06-01,M1,P1,999\n")
    elif damage == "rules_changed":
        rep = json.loads(report.read_text(encoding="utf-8"))
        body = {k: v for k, v in rep["plan"].items() if k != "fingerprint"}
        body["rules_version"] = "m03-l05.0"
        import hashlib
        body["fingerprint"] = hashlib.sha256(asm_plan.canonical(body)).hexdigest()
        rep["plan"] = body
        report.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid)
    assert exc.value.status_code == 422
    assert _code(exc) in {"assembly_report_missing", "assembly_report_invalid", "assembly_stale"}
    assert not _published(ws)


def test_bc_open_question_blocks_and_legacy_reader_does_not_bypass(new_ws, monkeypatch):
    ws = new_ws("BC question")
    c = ASSEMBLY_COMPANIES["AU"]()
    uid, res = _assemble(ws, c.files)
    assert res["assembly"]["blocking"]
    for legacy in (False, True):
        if legacy:
            monkeypatch.setenv("HORIZON_INGESTION_READER", "legacy")
        with pytest.raises(HTTPException) as exc:
            _import(ws, uid)
        assert _code(exc) == "confirmation_required" and exc.value.detail["questions"]
        assert not _published(ws)


def test_legacy_reader_also_refuses_a_corrupt_report(new_ws, monkeypatch):
    ws = new_ws("BC legacy")
    uid, _ = _assemble(ws, TWO)
    (ws.path / "upload" / "_pending" / uid / "report.json").write_text("[]", encoding="utf-8")
    monkeypatch.setenv("HORIZON_INGESTION_READER", "legacy")
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid)
    assert _code(exc) == "assembly_report_invalid" and not _published(ws)


def test_decision_then_publication_uses_exactly_the_validated_plan(new_ws):
    ws = new_ws("AU décision")
    c = ASSEMBLY_COMPANIES["AU"]()
    uid, res = _assemble(ws, c.files)
    q = next(q for q in res["assembly"]["questions"] if q.get("kind") == "sales_overlap")
    uid, res = _assemble(ws, overrides={"decisions": {q["id"]: "keep_all"}}, uid=uid)
    assert not res["assembly"]["blocking"]
    _import(ws, uid)
    allrows = pd.concat(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv") for s in ("train", "validation", "test"))
    assert allrows["quantity"].sum() == c.expected["keep_all"]
    doc = json.loads((ws.path / "assembly.json").read_text(encoding="utf-8"))
    assert doc["decisions"] == {q["id"]: "keep_all"}


def test_assembled_mapping_is_fixed_by_the_server(new_ws):
    ws = new_ws("mapping fixe")
    uid, _ = _assemble(ws, TWO)
    bad = {"date": "date", "product_id": "store_id", "quantity": "quantity", "store_id": None}
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid, mapping=bad)
    assert _code(exc) == "invalid_mapping" and not _published(ws)
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid, mapping={"date": "_source", "product_id": "product_id", "quantity": "quantity"})
    assert _code(exc) == "invalid_mapping"


def test_bd_plan_of_another_workspace_or_organization_is_refused(new_ws):
    import shutil
    a, b = new_ws("BD org A"), new_ws("BD org B")
    uid, _ = _assemble(a, TWO, org="org-a")
    with pytest.raises(HTTPException) as exc:                 # même espace, autre organisation
        _import(a, uid, org="org-b")
    assert _code(exc) == "assembly_report_invalid"
    src = a.path / "upload" / "_pending"
    dst = b.path / "upload" / "_pending"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / uid, dst / uid)
    shutil.copyfile(src / f"{uid}__assemblage.csv", dst / f"{uid}__assemblage.csv")
    with pytest.raises(HTTPException) as exc:                 # dépôt recopié dans un autre espace
        _import(b, uid, org="org-a")
    assert _code(exc) == "assembly_report_invalid" and not _published(b)


def test_be_interruption_during_publication_keeps_previous_state(new_ws, monkeypatch):
    from src.workspace import ingest as ing
    ws = new_ws("BE")
    uid, _ = _assemble(ws, TWO)
    _import(ws, uid)
    before = (ws.path / "data" / "original" / "train.csv").read_bytes()
    doc_before = (ws.path / "assembly.json").read_bytes()
    uid2, _ = _assemble(ws, {"a.csv": _simple(qty=7), "b.csv": _simple(store="M2", qty=8)})

    def boom(*a, **k):
        raise OSError("panne simulée pendant la publication")
    monkeypatch.setattr(ing, "import_sources", boom)
    with pytest.raises(Exception):
        _import(ws, uid2)
    assert (ws.path / "data" / "original" / "train.csv").read_bytes() == before
    assert (ws.path / "assembly.json").read_bytes() == doc_before
    assert (ws.path / "upload" / "_pending" / uid2 / "report.json").exists()   # dépôt gardé : on peut réessayer


def test_two_concurrent_assemblies_cannot_mix_table_and_plan(new_ws):
    ws = new_ws("concurrence")
    c = ASSEMBLY_COMPANIES["AU"]()
    uid, res = _assemble(ws, c.files)
    q = next(q for q in res["assembly"]["questions"] if q.get("kind") == "sales_overlap")
    _assemble(ws, overrides={"decisions": {q["id"]: "keep_all"}}, uid=uid)
    pending = ws.path / "upload" / "_pending"
    report_keep_all = (pending / uid / "report.json").read_text(encoding="utf-8")
    t1 = next(o["value"] for o in q["options"] if "export_t1" in o["label"])
    _assemble(ws, overrides={"decisions": {q["id"]: t1}}, uid=uid)     # second assemblage : autre table
    (pending / uid / "report.json").write_text(report_keep_all, encoding="utf-8")   # plan de l'autre
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid)
    assert _code(exc) == "assembly_report_invalid" and not _published(ws)


def test_bb_invalid_rows_reach_the_quality_report_with_provenance(new_ws):
    ws = new_ws("BB")
    c = ASSEMBLY_COMPANIES["BB"]()
    uid, _ = _assemble(ws, c.files)
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid)
    det = exc.value.detail
    assert det["code"] == "quality_decisions_required"
    rules = {a["rule_id"] for a in det["report"]["anomalies"]}
    assert det["report"]["counts"]["received"] == c.expected["rows"]
    assert {"returns.cancelled_lines", "lines.test_orders"} <= rules, rules
    assert not _published(ws)
    pending = [a for a in det["report"]["anomalies"] if a["id"] in det["report"]["pending"]]
    assert pending
    _import(ws, uid, quality_decisions={a["id"]: "exclude" for a in pending})
    q = (ws.path / "quarantine.csv").read_text(encoding="utf-8-sig")
    assert "_source" in q.splitlines()[0] and "ventes_a.csv" in q
    dq = json.loads((ws.path / "data_quality.json").read_text(encoding="utf-8"))
    assert dq["counts"]["received"] == c.expected["rows"]
    assert dq["counts"]["quarantined"] >= 3                                  # date, produit, quantité


def _old_workspace(ws, store="Boutique", products=("Lait entier", "P2")):
    from src.workspace import ingest as ing
    rows = [[d, store, p, 3] for d in days(150) for p in products]
    raw = pd.read_csv(pd.io.common.BytesIO(csv_bytes(["date", "magasin", "produit", "qte"], rows)), dtype=str)
    ing.ingest(ws, raw, {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"},
               holidays="none")
    return ing


def test_bf_old_workspace_exclusions_follow_a_demonstrated_key_change(new_ws):
    ws = new_ws("BF reporté")
    ing = _old_workspace(ws)
    ing.set_exclusions(ws, ["Boutique / Lait entier"])
    ing.set_unreliable(ws, [{"store_id": "Boutique", "product_id": "P2", "start": "2024-02-01", "end": "2024-02-05"}])
    files = {"ventes.csv": csv_bytes(["date", "produit", "qte"], [[d, p, 3] for d in days(150) for p in ("L1", "P2")]),
             "articles.csv": csv_bytes(["produit", "libelle"], [["L1", "Lait entier"], ["P2", "Beurre"]])}
    uid, res = _assemble(ws, files)
    assert not res["assembly"]["blocking"]
    before = ws.config_path.read_bytes()
    # L07 : aucune série commune sur la même période (codes renommés ?) → décision explicite
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid)
    assert exc.value.status_code == 409 and _code(exc) == "series_unrelated"
    assert exc.value.detail["allowed_modes"] == ["append", "replace"]
    plan = exc.value.detail["plan"]
    # magasin unique → magasin unique : seulement PROPOSÉ (L07, constat 4), confirmé par l'utilisateur
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid, mode="replace", confirm=True, plan=plan)
    assert exc.value.status_code == 409 and _code(exc) == "reimport_risk"
    assert exc.value.detail["problems"][0]["proposal"] == {"store_id": "__single__", "product_id": "L1"}
    assert ws.config_path.read_bytes() == before
    out = _import(ws, uid, mode="replace", confirm=True, plan=plan,
                  identity_links={"stores": {"Boutique": "__single__"}})
    cfg = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))["data"]
    assert [(e["store_id"], e["product_id"]) for e in cfg["excluded_series"]] == [("__single__", "L1")]
    assert cfg["unreliable_periods"][0]["store_id"] == "__single__"
    assert any("reportée" in n for n in out["notes"])


def test_bf_settings_without_demonstrated_correspondence_refuse_publication(new_ws):
    ws = new_ws("BF refus")
    ing = _old_workspace(ws, products=("Lait entier", "P2"))
    ing.set_exclusions(ws, ["Boutique / Lait entier"])
    before = ws.config_path.read_bytes()
    files = {"ventes.csv": csv_bytes(["date", "produit", "qte"], [[d, p, 3] for d in days(150) for p in ("X9", "P2")])}
    uid, _ = _assemble(ws, files)
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid)
    assert exc.value.status_code == 409 and _code(exc) == "series_unrelated"        # L07 : décision d'abord
    plan = exc.value.detail["plan"]
    with pytest.raises(HTTPException) as exc:
        _import(ws, uid, mode="replace", confirm=True, plan=plan)
    assert exc.value.status_code == 409 and _code(exc) == "reimport_risk"
    assert exc.value.detail["problems"][0]["series"] == "Boutique / Lait entier"
    assert ws.config_path.read_bytes() == before                       # rien réinitialisé


def test_single_file_import_resets_assembly_documents(new_ws):
    from src.workspace import ingest as ing
    ws = new_ws("fichier seul après assemblage")
    uid, _ = _assemble(ws, TWO)
    _import(ws, uid)
    raw = pd.read_csv(pd.io.common.BytesIO(_simple()), dtype=str)
    # L07 : un fichier SOUS-ENSEMBLE (M1 seul) ne retire jamais M2 implicitement ; le remplacement est explicite
    ing.ingest(ws, raw, {"date": "date", "store_id": "magasin", "product_id": "produit", "quantity": "qte"},
               holidays="none", mode="replace", confirm=True)
    doc = json.loads((ws.path / "assembly.json").read_text(encoding="utf-8"))
    assert doc["kind"] == "single_file"
    assert json.loads((ws.path / "labels.json").read_text(encoding="utf-8")) == {"products": {}, "stores": {}}
