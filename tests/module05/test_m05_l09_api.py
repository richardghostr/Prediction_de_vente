"""M05-L09-B — API d'inventaire et recommandations versionnées (`/api/spaces/{space}/inventory/...`).

Données synthétiques seulement (graine fixe, aucune graine réservée). Un seul entraînement léger (modèles sans état,
horizon 42) pour tout le module. Vérifie : protections M02 (rôles, organisations, CSRF), import idempotent et
traçable, saisie manuelle, réglages versionnés, recommandations immuables et périmées, simulation sans écriture,
export confiné (STK-09), isolation des caches. Les valeurs attendues sont écrites ici, jamais lues dans le moteur.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

H = 42
STORES = ("M1", "M2")
PRODUCTS = ("007", "A2")            # zéros initiaux conservés
START, DAYS = pd.Timestamp("2024-01-01"), 196
SEED = 20261227                     # graine de test (hors graines réservées M04/M05)
PASS = "member passphrase for M05 L09 tests"


# ------------------------------------------------------------------------------------------------ outils
def _member(security_account, org, email, role):
    from fastapi.testclient import TestClient
    from src.security import auth
    from src.serve.api import app
    admin = auth.Principal(security_account["user_id"], security_account["email"], "QA", True)
    token, _ = auth.create_invitation(admin, org, email, role)
    auth.accept_invitation(token, f"Membre {role}", PASS)
    browser = TestClient(app)
    r = browser.post("/api/auth/login", json={"email": email, "password": PASS})
    assert r.status_code == 200, r.text
    browser.headers.update({"X-CSRF-Token": browser.cookies.get("horizon_csrf")})
    return browser


def _sales() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for s in STORES:
        for p in PRODUCTS:
            base = 6 if p == "007" else 3
            for d in pd.date_range(START, periods=DAYS):
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p,
                             "Quantite": str(int(rng.poisson(base * (1.3 if d.dayofweek >= 4 else 1.0)))),
                             "Unite": "piece"})
    return pd.DataFrame(rows)


def _trained_space(client, org, name):
    """Espace créé par HTTP, ventes importées par M03 (`ingest`), autorisation, entraînement léger M04."""
    import yaml
    from src.workspace import training_consent as TC
    from src.workspace import versions as V
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.jobs import job_status, jobs_dir, run_job
    from src.workspace.store import get_workspace
    r = client.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    ws = get_workspace(sid)
    raw = _sales()
    m = suggest_mapping(list(raw.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    ingest(ws, raw, m, missing_days="unknown")
    vid = (V.read_current(ws.path) or {}).get("dataset_version_id")
    TC.grant(ws.path, dataset_version_id=vid, current_version=vid, organization_id=org, workspace=ws.slug,
             actor="test")
    cp = Path(ws.config_path)
    doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
    keep = ("naive", "seasonal_naive", "weekday_mean")
    doc["models"] = {k: v for k, v in (doc.get("models") or {}).items() if k in keep}
    sel = doc.setdefault("selection", {})
    sel["complexity_order"] = [x for x in sel.get("complexity_order") or [] if x in keep]
    doc.setdefault("forecast", {})["horizon"] = H
    doc.setdefault("features", {})["lags"] = [H, H + 7, H + 14, H + 21]
    cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    jid = "test-m05-l09"
    (jobs_dir(cp) / f"{jid}.json").write_text(json.dumps(
        {"id": jid, "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat(),
         "dataset_version_id": vid}), encoding="utf-8")
    run_job(cp, jid)
    st = job_status(cp)
    assert st.get("state") == "done", st
    return sid


def _csv(rows) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False, sep=";").encode("utf-8")


def _import(client, sid, kind, rows, known_at="2024-07-14T08:00:00", name=None):
    r = client.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": kind},
                    files={"file": (name or f"{kind}.csv", _csv(rows), "text/csv")})
    assert r.status_code == 200, r.text
    p = r.json()
    mapping = {c: c for c in p["columns"]}          # colonnes nommées comme le contrat
    return client.post(f"/api/spaces/{sid}/inventory/imports/publish",
                       json={"upload_id": p["upload_id"], "mapping": mapping, "constants": {}, "known_at": known_at})


def _tree_digest(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


LAST = (START + pd.Timedelta(days=DAYS - 1))
EFF = LAST.strftime("%Y-%m-%d")                   # relevé du dernier jour de ventes
SETTINGS = {"review": "periodique", "review_weekday": 0, "review_period_days": 7, "stock_mode": "ventes_perdues",
            "refit_every_days": 28}


@pytest.fixture(scope="module")
def env(authenticated_client_factory, security_account):
    from src.security import auth
    from src.serve.api import app
    client = authenticated_client_factory(app)
    org = security_account["organization_id"]
    sid = _trained_space(client, org, "M05 L09 stocks")
    other_org = auth.create_organization("M05 L09 autre organisation")
    return {"client": client, "sid": sid, "org": org, "other_org": other_org, "security": security_account}


@pytest.fixture(scope="module")
def stocked(env):
    """Réglages déclarés + relevés, délais, contraintes et commandes importés par HTTP."""
    c, sid = env["client"], env["sid"]
    known = LAST.strftime("%Y-%m-%dT21:00:00")
    assert c.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS).status_code == 200
    snaps = [{"effective_date": EFF, "store_id": s, "product_id": p, "measure": "disponible",
              "quantity": "40" if p == "007" else "3", "unit": "piece", "source": "caisse"}
             for s in STORES for p in PRODUCTS]
    r = _import(c, sid, "stock_snapshot", snaps, known_at=known)
    assert r.status_code == 200 and r.json()["status"] == "importe", r.text
    leads = [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "nominal_days": "3"}
             for p in PRODUCTS]
    assert _import(c, sid, "lead_time", leads, known_at=known).status_code == 200
    cons = [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "unit": "piece", "pack_size": "6",
             "min_order_quantity": "", "order_multiple": "", "max_order_quantity": ""} for p in PRODUCTS]
    assert _import(c, sid, "order_constraint", cons, known_at=known).status_code == 200
    sets = [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": v}
            for p in PRODUCTS for k, v in (("convention_delai", "jours_calendaires"), ("commandes_ouvertes", "aucune"),
                                           ("nature_unite", "denombrable"))]
    r = _import(c, sid, "item_setting", sets, known_at=known)
    assert r.status_code == 200 and r.json()["accepted"] == len(sets), r.text
    return env


# ------------------------------------------------------------------------------------------------ sécurité
def test_viewer_reads_but_cannot_write_simulate_or_export(env, stocked):
    sid = env["sid"]
    viewer = _member(env["security"], env["org"], "viewer-m05l09@example.invalid", "viewer")
    assert viewer.get(f"/api/spaces/{sid}/inventory/summary").status_code == 200
    assert viewer.get(f"/api/spaces/{sid}/inventory/items").status_code == 200
    denied = [
        viewer.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS),
        viewer.post(f"/api/spaces/{sid}/inventory/entries", json={"table": "stock_snapshot", "values": {}}),
        viewer.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": "stock_snapshot"},
                    files={"file": ("x.csv", b"a;b\n1;2\n", "text/csv")}),
        viewer.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}),
        viewer.post(f"/api/spaces/{sid}/inventory/simulate", json={"store": "M1", "product": "007"}),
        viewer.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": "inventaire"}),
    ]
    assert [r.status_code for r in denied] == [403] * len(denied)


def test_other_organization_sees_nothing(env, stocked):
    sid = env["sid"]
    outsider = _member(env["security"], env["other_org"], "analyst-other-m05l09@example.invalid", "analyst")
    for path in ("summary", "items", "items/M1/007", "suppliers", "readiness", "settings", "imports",
                 "recommendations", "export.csv"):
        assert outsider.get(f"/api/spaces/{sid}/inventory/{path}").status_code == 404, path
    assert outsider.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS).status_code == 404


def test_csrf_required_for_writes(env, stocked):
    from fastapi.testclient import TestClient
    from src.serve.api import app
    c = TestClient(app)
    r = c.post("/api/auth/login", json={"email": env["security"]["email"], "password": env["security"]["password"]})
    assert r.status_code == 200
    r = c.put(f"/api/spaces/{env['sid']}/inventory/settings", json=SETTINGS)       # sans jeton CSRF
    assert r.status_code == 403


def test_interface_cannot_impose_level_quantile_or_quantity(env, stocked):
    c, sid = env["client"], env["sid"]
    bad = dict(SETTINGS, service_level=0.99)
    r = c.put(f"/api/spaces/{sid}/inventory/settings", json=bad)
    assert r.status_code == 422, r.text
    r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"level": "A", "quantity": 999})
    assert r.status_code in (200, 409, 422)
    if r.status_code == 200:                         # champs inconnus ignorés : aucune A ni quantité imposée
        from src.inventory import recommend as R
        from src.workspace.store import get_workspace
        doc = R.load(get_workspace(sid).path, r.json()["set_id"])
        assert all((x.get("quantities") or {}).get("proposal") != 999 for x in doc["recommendations"])


# ------------------------------------------------------------------------------------------------ import et saisie
def test_import_is_idempotent_traceable_and_preserves_identifiers(env, stocked):
    c, sid = env["client"], env["sid"]
    snaps = [{"effective_date": EFF, "store_id": s, "product_id": p, "measure": "disponible",
              "quantity": "40" if p == "007" else "3", "unit": "piece", "source": "caisse"}
             for s in STORES for p in PRODUCTS]
    again = _import(c, sid, "stock_snapshot", snaps, known_at=LAST.strftime("%Y-%m-%dT21:00:00"))
    assert again.status_code == 200 and again.json()["status"] == "deja_importe", again.text
    items = c.get(f"/api/spaces/{sid}/inventory/items", params={"q": "007"}).json()
    assert {r["product_id"] for r in items["rows"]} == {"007"}
    j = c.get(f"/api/spaces/{sid}/inventory/imports").json()
    assert any(x["action"] == "import" and x["table"] == "stock_snapshot" for x in j["journal"])
    assert all(x.get("by") for x in j["journal"])


def test_sales_file_is_not_an_inventory_and_unknown_table_refused(env, stocked):
    c, sid = env["client"], env["sid"]
    r = c.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": "ventes"},
               files={"file": ("v.csv", b"Date;Magasin;Produit;Quantite\n2024-01-01;M1;007;3\n", "text/csv")})
    assert r.status_code == 422
    r = c.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": "stock_snapshot"},
               files={"file": ("v.csv", b"Date;Magasin;Produit;Quantite\n2024-01-01;M1;007;3\n", "text/csv")})
    assert r.status_code == 200
    p = r.json()
    # aucune colonne « Quantite » de ventes n'est publiée comme relevé sans déclaration explicite des champs requis
    pub = c.post(f"/api/spaces/{sid}/inventory/imports/publish",
                 json={"upload_id": p["upload_id"], "mapping": {}, "constants": {}, "known_at": None})
    assert pub.status_code in (409, 422), pub.text


def test_manual_entry_is_new_dated_information(env, stocked):
    c, sid = env["client"], env["sid"]
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={"table": "stock_snapshot", "values": {
        "store_id": "M2", "product_id": "A2", "measure": "reserve", "quantity": "1", "unit": "piece"}})
    assert r.status_code == 422                     # date d'effet obligatoire
    entry = {"table": "stock_snapshot", "reason": "inventaire tournant",
             "values": {"effective_date": EFF, "store_id": "M2", "product_id": "A2", "measure": "reserve",
                        "quantity": "1", "unit": "piece"}}
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json=entry)
    assert r.status_code == 200, r.text
    j = c.get(f"/api/spaces/{sid}/inventory/imports").json()
    e = next(x for x in j["journal"] if x["action"] == "saisie")
    assert e["origin"] == "saisie" and e["by"] and e["reason"] == "inventaire tournant"
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={"table": "stock_snapshot", "values": {
        "effective_date": EFF, "store_id": "M2", "product_id": "A2", "measure": "reserve", "quantity": "1",
        "unit": "piece", "known_at": "2020-01-01"}})
    assert r.status_code == 422                     # la date de connaissance n'est jamais fournie par le client


# ------------------------------------------------------------------------------------------------ recommandations
@pytest.fixture(scope="module")
def computed(stocked):
    c, sid = stocked["client"], stocked["sid"]
    r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    assert r.status_code == 200, r.text
    head = r.json()
    assert "recommendations" not in head             # l'en-tête seul ; le jeu complet est relu, immuable
    from src.inventory import recommend as R
    from src.workspace.store import get_workspace
    doc = R.load(get_workspace(sid).path, head["set_id"])
    assert {k: v for k, v in doc.items() if k != "recommendations"} == head
    return {**stocked, "set": doc}


REQUIRED = {"store_id", "product_id", "unit", "level", "level_text", "situation", "situation_text", "reasons",
            "series_key", "digest"}
HEAD = {"organization_id", "workspace", "set_id", "decision_date", "dataset_version_id", "inventory_version",
        "run_id", "active_model", "fingerprint", "settings_revision"}


def test_recommendation_set_is_complete_and_immutable(computed):
    c, sid = computed["client"], computed["sid"]
    s = computed["set"]
    assert HEAD <= set(s), HEAD - set(s)
    assert s["organization_id"] == computed["org"]
    recs = s["recommendations"]
    assert {(r["store_id"], r["product_id"]) for r in recs} == {(a, b) for a in STORES for b in PRODUCTS}
    for r in recs:
        assert REQUIRED <= set(r), REQUIRED - set(r)
        assert r["level"] in ("A", "B", "C")
        if r["level"] != "A":
            assert r["situation"] != "proposition_calculee"
        q = r.get("quantities")
        if q and q.get("proposal") is not None and q.get("step"):
            assert abs(q["proposal"] / q["step"] - round(q["proposal"] / q["step"])) < 1e-9
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    p = Path(ws.path) / "inventory" / "recommendations" / f"{s['set_id']}.json"
    before = p.read_bytes()
    c.get(f"/api/spaces/{sid}/inventory/summary")
    c.get(f"/api/spaces/{sid}/inventory/items/M1/007")
    assert p.read_bytes() == before


def test_simulation_never_writes(computed):
    c, sid = computed["client"], computed["sid"]
    from src.workspace.store import get_workspace
    root = Path(get_workspace(sid).path)
    before = _tree_digest(root / "inventory")
    scenario = {"store": "M1", "product": "007", "quantity": 30, "lead_days": 3, "receipt_delay_days": 2,
                "pack_size": 6, "minimum_stock": 5}
    r = c.post(f"/api/spaces/{sid}/inventory/simulate", json=scenario)
    if r.status_code == 409:                        # projection indisponible : motif explicite, aucune écriture
        assert r.json()["detail"]["code"] in ("projection_indisponible",)
    else:
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["hypotheses"] and "commande hypothétique de 30" in " ".join(d["hypotheses"])
        assert d["cost"]["status"] == "inconnu" and d["cost"]["purchase"] is None
    assert _tree_digest(root / "inventory") == before


def test_export_is_confined_and_formula_safe(computed):
    c, sid = computed["client"], computed["sid"]
    r = c.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": "recommandations"})
    assert r.status_code == 200
    text = r.content.decode("utf-8-sig")
    assert "pas un bon de commande" in text
    lines = [x.split(";") for x in text.splitlines()[1:-1]]
    for cells in lines:
        level, proposal = cells[3], cells[6]
        if level != "A":
            assert proposal == ""                  # aucune quantité exportée pour une proposition non qualifiée
    assert not any(x[:1] in ("=", "+", "-", "@") for row in lines for x in row if x)


def test_new_information_makes_set_stale_and_refused(computed, monkeypatch):
    from src.inventory import recommend as R
    # L10-A (D-M05-89) : sans « aujourd'hui » = date de décision, un jeu sur données de 2024 est historique
    monkeypatch.setattr(R, "_today", lambda: (LAST + pd.Timedelta(days=1)).date())
    c, sid = computed["client"], computed["sid"]
    s = computed["set"]
    r0 = s["recommendations"][0]
    ok = c.post(f"/api/spaces/{sid}/inventory/recommendations/verify",
                json={"set_id": s["set_id"], "series_key": r0["series_key"], "digest": r0["digest"]})
    assert ok.status_code == 200, ok.text
    bad = c.post(f"/api/spaces/{sid}/inventory/recommendations/verify",
                 json={"set_id": s["set_id"], "series_key": r0["series_key"], "digest": "0" * 16})
    assert bad.status_code == 409
    r = c.post(f"/api/spaces/{sid}/inventory/entries", json={"table": "stock_snapshot", "values": {
        "effective_date": EFF, "store_id": "M1", "product_id": "A2", "measure": "en_transit", "quantity": "2",
        "unit": "piece"}})
    assert r.status_code == 200, r.text
    st = c.post(f"/api/spaces/{sid}/inventory/recommendations/verify",
                json={"set_id": s["set_id"], "series_key": r0["series_key"], "digest": r0["digest"]})
    assert st.status_code == 409 and st.json()["detail"]["code"] == "recommandation_perimee"
    summ = c.get(f"/api/spaces/{sid}/inventory/summary").json()
    assert summ["recommendations"]["stale"]["stale"] is True
    # le jeu passé reste consultable, inchangé
    old = c.get(f"/api/spaces/{sid}/inventory/recommendations", params={"set_id": s["set_id"]}).json()
    assert old["set"]["fingerprint"] == s["fingerprint"]


def test_concurrent_compute_and_publication_lock_are_refused(computed):
    c, sid = computed["client"], computed["sid"]
    from src.serve import inventory_api as IA
    from src.workspace.publish import publication_lock
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    lock = IA._compute_locks.setdefault(ws.slug, __import__("threading").Lock())
    assert lock.acquire(blocking=False)
    try:
        r = c.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
        assert r.status_code == 409 and r.json()["detail"]["code"] == "calcul_en_cours"
    finally:
        lock.release()
    with publication_lock(ws.path, blocking=False) as acquired:
        assert acquired
        r = c.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS)
        assert r.status_code == 409


def test_cache_keys_are_per_organization(computed):
    from src.inventory import views as V
    c, sid = computed["client"], computed["sid"]
    c.get(f"/api/spaces/{sid}/inventory/summary")
    keys = list(V._cache)
    assert keys and all(k[0] == computed["org"] for k in keys if k[1] == sid)


def test_unknown_is_never_zero(computed):
    c, sid = computed["client"], computed["sid"]
    s = c.get(f"/api/spaces/{sid}/inventory/summary").json()
    ind = {k["key"]: k for k in s["indicators"]}
    assert ind["peremption"]["value"] is None and ind["peremption"]["unavailable"]
    assert ind["retard"]["value"] is None and ind["retard"]["unavailable"]
    sup = c.get(f"/api/spaces/{sid}/inventory/suppliers").json()
    f1 = next(x for x in sup["suppliers"] if x["supplier_id"] == "F1")
    assert f1["open_lines"] is None and f1["observed_lead"]["n"] == 0
