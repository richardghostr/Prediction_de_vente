"""Application web : routes `/api` (parcours d'import complet, tableau de bord,
prévisions, simulation, performance) et service de l'interface (`/`).

Les JSON renvoyés doivent être valides (aucun NaN), les espaces isolés, et
l'espace de démonstration en lecture seule.
"""
import json
import math

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def client(trained_run, authenticated_client_factory):
    from src.serve import service
    from src.serve.api import app
    service.invalidate()
    return authenticated_client_factory(app)


def _no_nan(obj):
    if isinstance(obj, dict):
        return all(_no_nan(v) for v in obj.values())
    if isinstance(obj, list):
        return all(_no_nan(v) for v in obj)
    return not (isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)))


def test_health_endpoints_detect_dispatcher_and_build_incompatibility(client, monkeypatch, tmp_path):
    from src.workspace import jobs
    from src.workspace.queue import TrainingQueue, WORKER_PROTOCOL_VERSION
    from src.workspace.runtime import runtime_build_id

    workspaces_root = tmp_path / "workspaces"
    monkeypatch.setenv("WORKSPACES_DIR", str(workspaces_root))
    queue = TrainingQueue(workspaces_root / ".training-queue.sqlite")
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setattr(jobs, "persistent_queue", lambda: queue)

    assert client.get("/health/live").json() == {"status": "ok"}
    unavailable = client.get("/health/ready")
    assert unavailable.status_code == 503
    assert unavailable.json()["detail"] == {"status": "not_ready"}

    build_id = runtime_build_id()
    queue.heartbeat_dispatcher(
        "worker-health", 123, protocol=WORKER_PROTOCOL_VERSION, build_id=build_id
    )
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}
    assert set(ready.json()) == {"status"}

    queue.heartbeat_dispatcher(
        "worker-health", 123, protocol=WORKER_PROTOCOL_VERSION, build_id="different-build"
    )
    mismatch = client.get("/health/ready")
    assert mismatch.status_code == 503
    assert mismatch.json()["detail"] == {"status": "not_ready"}

    queue.heartbeat_dispatcher("worker-health", 123, protocol=2, build_id=build_id)
    protocol_mismatch = client.get("/health/ready")
    assert protocol_mismatch.status_code == 503
    assert protocol_mismatch.json()["detail"] == {"status": "not_ready"}

    queue.heartbeat_dispatcher(
        "worker-health", 123, protocol=WORKER_PROTOCOL_VERSION, build_id=build_id,
        persistent_mode=True,
    )
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "0")
    mode_mismatch = client.get("/health/ready")
    assert mode_mismatch.status_code == 503
    assert mode_mismatch.json()["detail"] == {"status": "not_ready"}


@pytest.fixture(scope="module")
def company(client, panel_factory, security_account):
    """Espace créé, alimenté et entraîné uniquement via l'API web (sauf la tâche,
    exécutée dans ce processus au lieu d'un sous-processus)."""
    from src.workspace.jobs import jobs_dir, run_job
    from src.workspace.store import get_workspace

    p = panel_factory(seed=5)
    p = p[p["quantity"] > 0]
    csv = pd.DataFrame({"Jour": p["date"].dt.strftime("%d/%m/%Y"), "Magasin": p["store_id"],
                        "Article": p["product_id"], "Qte": p["quantity"].astype(int),
                        "Prix": p["price"].map(lambda x: f"{x:.2f}".replace(".", ",")),
                        "Promo": p["on_promo"].astype(int)}).to_csv(sep=";", index=False).encode()

    r = client.post("/api/spaces", json={
        "name": "Supérette Web", "organization_id": security_account["organization_id"],
    })
    assert r.status_code == 201
    sid = r.json()["id"]
    up = client.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes caisse.csv", csv, "text/csv")})
    assert up.status_code == 200, up.text
    u = up.json()
    mapping = dict(u["mapping"], date="Jour", product_id="Article", quantity="Qte")
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": mapping,
                                                         "missing_days": "zero", "holidays": "FR"})
    assert imp.status_code == 200, imp.text
    ws = get_workspace(sid)
    jid = "web-job"
    (jobs_dir(ws.config_path) / f"{jid}.json").write_text(json.dumps(
        {"id": jid, "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat()}))
    run_job(ws.config_path, jid)
    return sid, u, imp.json()


def test_index_and_assets_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "/assets/js/boot.js" in r.text
    for path in ("/assets/app.css", "/assets/shell.css", "/assets/js/boot.js", "/assets/js/app.js",
                 "/assets/js/nav.js", "/assets/js/views/dashboard.js", "/assets/js/views/events.js",
                 "/assets/js/views/fill.js", "/assets/fonts/inter-latin.woff2", "/assets/vendor/echarts.min.js",
                 "/favicon.svg"):
        assert client.get(path).status_code == 200, path


def test_summary_lists_stores_of_this_space_only(client, company):
    # M06-L02 (UX-20, V-ISO-02) : le périmètre magasin est tiré du résumé de l'espace, jamais d'une liste globale.
    s = client.get(f"/api/spaces/{company[0]}").json()
    assert s["n_stores"] == len(s["stores"]) > 1
    assert s["stores"] == sorted(s["stores"]) and len(set(s["stores"])) == len(s["stores"])
    assert len(s["stores"]) <= 2000


def test_spaces_and_errors(client):
    ids = [s["id"] for s in client.get("/api/spaces").json()]
    assert ids[0] == "demo"
    assert client.get("/api/spaces/inexistant").status_code == 404
    assert client.post("/api/spaces/demo/upload", files={"file": ("a.csv", b"a,b\n1,2\n")}).status_code == 404
    assert client.put("/api/spaces/demo/exclusions", json={"keys": []}).status_code == 404


def test_upload_detects_columns_and_separator(company):
    _, u, _ = company
    assert u["columns"] == ["Jour", "Magasin", "Article", "Qte", "Prix", "Promo"]
    assert u["mapping"]["store_id"] == "Magasin" and u["mapping"]["price"] == "Prix"
    assert u["rows"] > 1000 and len(u["preview"]) == 8
    assert {f["key"] for f in u["fields"] if f["required"]} == {"date", "product_id", "quantity"}


def test_upload_rejects_unreadable_files(client, company):
    """Excel est accepté ; un classeur illisible ou un fichier qui n'est pas un tableau est refusé, expliqué."""
    sid, _, _ = company
    bad = client.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes.xlsx", b"PK")})
    assert bad.status_code == 422 and "illisible" in bad.json()["detail"]
    pdf = client.post(f"/api/spaces/{sid}/upload", files={"file": ("notice.pdf", b"%PDF")})
    assert pdf.status_code == 422 and "pas un tableau" in pdf.json()["detail"]


def test_import_result(company):
    _, _, imp = company
    assert imp["stats"]["n_series"] == 5 and imp["corrupted"] == ["S2 / P2"]
    assert imp["plan"]["profile"].startswith("moyen")


def test_quality_and_exclusions_roundtrip(client, company):
    sid, _, _ = company
    q = client.get(f"/api/spaces/{sid}/quality").json()
    assert q["editable"] and len(q["rows"]) == 5 and _no_nan(q)
    assert client.put(f"/api/spaces/{sid}/exclusions", json={"keys": ["S2 / P2"]}).json()["excluded"] == ["S2 / P2"]
    assert client.get(f"/api/spaces/{sid}").json()["excluded"] == ["S2 / P2"]


@pytest.mark.parametrize("space", ["demo", "company"])
def test_dashboard_and_forecasts(client, company, space):
    sid = company[0] if space == "company" else space
    d = client.get(f"/api/spaces/{sid}/dashboard?horizon=7")
    assert d.status_code == 200, d.text
    d = d.json()
    assert _no_nan(d) and d["kpi"]["units"] > 0 and len(d["total"]["forecast"]) == 7
    # M04-L09 (ML-37) : fourchette du total étalonnée sur l'agrégat, ou null + motif (jamais tirée du test)
    assert all(lo <= y <= hi if lo is not None and hi is not None else d["total"]["band_motif"]
               for _, y, lo, hi in d["total"]["forecast"])
    f = client.get(f"/api/spaces/{sid}/forecasts?horizon=14").json()
    assert _no_nan(f) and f["horizon"] == 14 and all(len(r["spark_fc"]) == 14 for r in f["rows"])
    assert {r["reliability"] for r in f["rows"]} <= {"bonne", "moyenne", "faible", "inconnue"}
    perf = client.get(f"/api/spaces/{sid}/performance")
    assert perf.status_code == 200 and _no_nan(perf.json())
    assert set(perf.json()["run"]["periods"]) == {"train", "validation", "test"}


def test_hierarchical_totals_stay_within_each_space(client, company):
    """M04-L08 (ML-09) : dans chaque espace, total entreprise = somme de SES séries (bottom-up) ; deux espaces
    ne partagent ni séries ni totaux."""
    units = {}
    for sid in ("demo", company[0]):
        d = client.get(f"/api/spaces/{sid}/dashboard?horizon=14").json()
        f = client.get(f"/api/spaces/{sid}/forecasts?horizon=14").json()
        assert _no_nan(d) and _no_nan(f)
        # valeurs publiées arrondies à 3 décimales (`service._f`) : écart borné par l'arrondi de chaque ligne
        assert d["kpi"]["units"] == pytest.approx(sum(r["forecast"] for r in f["rows"]), abs=5e-4 * len(f["rows"]))
        days = d["total"]["forecast"]
        assert sum(x for _, x, *_ in days) == pytest.approx(d["kpi"]["units"], abs=5e-4 * len(days))
        units[sid] = d["kpi"]["units"]
    assert units["demo"] != pytest.approx(units[company[0]])


def test_csv_export_is_french_excel_friendly(client, company):
    sid, _, _ = company
    r = client.get(f"/api/spaces/{sid}/forecasts.csv?horizon=7")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    lines = r.content.decode("utf-8-sig").splitlines()
    assert lines[0].startswith("date;store_id;product_id;h;quantite_prevue;mediane;bas_80;haut_80;bas_95;haut_95;"
                               "fourchette")
    assert len(lines) == 1 + 7 * 4                 # S2 / P2 en quarantaine : non prévue


def test_series_detail_and_simulation(client, company):
    sid, _, _ = company
    s = client.get(f"/api/spaces/{sid}/series", params={"store": "S1", "product": "P1", "horizon": 7}).json()
    assert len(s["forecast"]) == 7 and _no_nan(s)
    assert all(r["lo"] <= r["y"] <= r["hi"] for r in s["forecast"])
    plan = [{"date": r["date"], "price": r["price"], "on_promo": 1} for r in s["forecast"]]
    sim = client.post(f"/api/spaces/{sid}/simulate", json={"store": "S1", "product": "P1", "horizon": 7, "plan": plan})
    assert sim.status_code == 200, sim.text
    body = sim.json()
    base, promo = sum(r["y"] for r in s["forecast"]), sum(r["y"] for r in body["forecast"])
    # M04-L07 : aucun modèle privilégié ; l'effet d'un plan n'existe que si le modèle retenu lit les variables
    # planifiées — sinon la prévision est inchangée et l'application le dit (jamais un « effet nul » muet).
    selected = client.get(f"/api/spaces/{sid}/performance").json()["run"]["selected"]
    assert body["plan_used"] is (selected in ("lightgbm", "xgboost", "ensemble")) and s["plan_used"] is None
    if body["plan_used"]:
        assert promo > base                           # effet promo appris sur le panel synthétique
    else:
        assert promo == base and any("n'utilise pas les promotions" in w for w in body["warnings"])
    bad = client.post(f"/api/spaces/{sid}/simulate",
                      json={"store": "S1", "product": "P1", "plan": [{"date": "x", "price": -1}]})
    assert bad.status_code == 422
    assert client.get(f"/api/spaces/{sid}/series", params={"store": "S9", "product": "P1"}).status_code == 404


def test_bands_cover_test_errors(client, trained_run):
    """Contrôle de construction : les bornes sont les quantiles 10/90 % des erreurs
    du test, donc ~80 % des réels du test y tombent (couverture « en échantillon »,
    pas une preuve de couverture sur l'avenir)."""
    from src.serve import service
    ctx = service.get_ctx("demo")
    b = service.bands(ctx)
    run = service.get_run(ctx)[1]
    df = pd.read_csv(ctx.cfg.reports_dir / run["run_id"] / "test_predictions.csv")
    df = df[(df["model"] == run["selected"]) & df["y_true"].notna()]
    lo = df["series_key"].map(lambda k: b["series"][k][0])
    hi = df["series_key"].map(lambda k: b["series"][k][1])
    cover = ((df["y_true"] >= df["y_pred"] + lo) & (df["y_true"] <= df["y_pred"] + hi)).mean()
    assert 0.7 <= cover <= 0.9 and np.isfinite(cover)


def test_multi_file_upload_assembles_and_imports(client, panel_factory, security_account):
    """Ventes en deux fichiers + stock séparé, déposés ensemble : assemblage, correction, import.
    Les fichiers d'origine sont conservés tels quels dans l'espace."""
    from src.workspace.store import get_workspace
    p = panel_factory(seed=6)
    p = p[p["quantity"] > 0]
    sales = pd.DataFrame({"Date": p["date"].dt.strftime("%Y-%m-%d"), "Magasin": p["store_id"],
                          "Article": p["product_id"], "Quantité": p["quantity"].astype(int)})
    cut = sales["Date"].sort_values().iloc[len(sales) // 2]
    stock = sales[["Date", "Magasin", "Article"]].assign(Stock=5).to_csv(index=False).encode()
    files = [("files", ("ventes_1.csv", sales[sales["Date"] <= cut].to_csv(index=False).encode(), "text/csv")),
             ("files", ("ventes_2.csv", sales[sales["Date"] > cut].to_csv(index=False).encode(), "text/csv")),
             ("files", ("stock_magasins.csv", stock, "text/csv"))]
    sid = client.post("/api/spaces", json={
        "name": "Multi fichiers", "organization_id": security_account["organization_id"],
    }).json()["id"]
    up = client.post(f"/api/spaces/{sid}/upload", files=files)
    assert up.status_code == 200, up.text
    u = up.json()
    assert _no_nan(u)
    roles = {t["name"]: t["role"] for t in u["assembly"]["tables"]}
    assert roles == {"stock_magasins.csv": "stock", "ventes_1.csv": "sales", "ventes_2.csv": "sales"}
    assert u["rows"] == len(sales) and u["mapping"]["stock"] == "stock"

    stock_id = next(t["id"] for t in u["assembly"]["tables"] if t["role"] == "stock")
    again = client.post(f"/api/spaces/{sid}/assemble",
                        json={"upload_id": u["upload_id"], "overrides": {"roles": {stock_id: "other"}}})
    assert again.status_code == 200 and "stock" not in again.json()["columns"]
    bad = client.post(f"/api/spaces/{sid}/assemble",
                      json={"upload_id": u["upload_id"], "overrides": {"roles": {stock_id: "pirate"}}})
    assert bad.status_code == 422

    latest = again.json()                     # l'interface importe toujours le dernier assemblage
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": u["upload_id"], "mapping": latest["mapping"],
                                                         "missing_days": "zero", "holidays": "none"})
    assert imp.status_code == 200, imp.text
    meta = get_workspace(sid).meta
    # M03-L06 : originaux conservés octet pour octet dans le stockage brut, publiés avec la version
    from src.workspace import versions
    ws_path = get_workspace(sid).path
    manifest = json.loads((ws_path / "imports" / meta["import_id"] / "manifest.json").read_text(encoding="utf-8"))
    kept = {s["name"]: s for s in manifest["raw_sources"]}
    assert set(kept) == {"ventes_1.csv", "ventes_2.csv", "stock_magasins.csv"} and meta["stats"]["n_series"] > 0
    sent = {name: payload for _, (name, payload, _) in files}
    for name, src in kept.items():
        assert versions.verify_blob(ws_path, src["sha256"]) is None
        assert (ws_path / versions.blob_relative(src["sha256"])).read_bytes() == sent[name]
    assert manifest["assembled_input"]["note"].startswith("table assemblée")
    assert not (ws_path / "upload" / "sources").exists()
    assert client.get(f"/api/spaces/{sid}").json()["sources"]["tables"]


def test_no_sales_is_explained_and_correctable(client, security_account):
    """Aucun fichier de ventes reconnu : 422 structuré (ce qui a été trouvé, dépôt gardé), l'utilisateur
    désigne la quantité ; sa correction est retenue pour le dépôt suivant de la même entreprise."""
    days = pd.date_range("2024-01-01", periods=200).strftime("%Y-%m-%d")
    journal = pd.DataFrame({"Horodatage": np.repeat(days, 3), "Ref": ["A1", "B2", "C3"] * 200,
                            "Mesure": np.round(np.random.default_rng(1).uniform(1, 9, 600), 1)})
    files = [("files", ("journal.csv", journal.to_csv(index=False).encode(), "text/csv")),
             ("files", ("articles.csv", b"Ref,Nom\nA1,Pain\nB2,Lait\nC3,Oeufs\n", "text/csv"))]
    sid = client.post("/api/spaces", json={
        "name": "Sans ventes", "organization_id": security_account["organization_id"],
    }).json()["id"]
    r = client.post(f"/api/spaces/{sid}/upload", files=files)
    assert r.status_code == 422
    d = r.json()["detail"]
    assert d["code"] == "no_sales" and "Aucun fichier de ventes" in d["message"]
    tables = {t["name"]: t for t in d["assembly"]["tables"]}
    assert set(tables) == {"journal.csv", "articles.csv"} and d["assembly"]["roles"]["sales"]

    tid = tables["journal.csv"]["id"]
    fixed = client.post(f"/api/spaces/{sid}/assemble", json={"upload_id": d["upload_id"], "overrides": {
        "roles": {tid: "sales"}, "columns": {tid: {"quantity": "Mesure"}}}})
    assert fixed.status_code == 200, fixed.text
    assert fixed.json()["rows"] == 600

    # M03-L03 : une correction n'est retenue qu'après PUBLICATION de l'import, jamais à la simple correction
    early = client.post(f"/api/spaces/{sid}/upload", files=files)
    assert early.status_code == 422 and early.json()["detail"]["code"] == "no_sales"
    up = fixed.json()
    imp = client.post(f"/api/spaces/{sid}/import", json={"upload_id": up["upload_id"], "mapping": up["mapping"],
                                                          "missing_days": "zero", "holidays": "none"})
    assert imp.status_code == 200, imp.text

    again = client.post(f"/api/spaces/{sid}/upload", files=files)        # « Mesure » est désormais connue
    assert again.status_code == 200, again.text
    sales = next(t for t in again.json()["assembly"]["tables"] if t["name"] == "journal.csv")
    assert sales["role"] == "sales" and sales["used"]["quantity"] == "Mesure" and sales["confidence"]["quantity"] == 1


def test_upload_has_no_practical_file_count_limit(client, company, monkeypatch):
    """Plus de 1 000 fichiers envoyés directement (limite par défaut de Starlette) ; seul le volume est limité."""
    from src.serve import web
    sid, _, _ = company
    days = pd.date_range("2023-01-01", periods=1200)
    files = [("files", (f"ventes_{d:%Y-%m-%d}.csv", f"Date,Article,Qte\n{d:%Y-%m-%d},P1,{1 + i % 5}\n".encode(),
                        "text/csv")) for i, d in enumerate(days)]
    up = client.post(f"/api/spaces/{sid}/upload", files=files)
    assert up.status_code == 200, up.text[:300]
    assert up.json()["rows"] == 1200 and len(up.json()["assembly"]["tables"]) == 1200
    monkeypatch.setattr(web, "MAX_UPLOAD", 1024 ** 2)
    oversized_files = [
        ("files", (f"large_{i}.csv", b"date,product,quantity\n" + b"x" * 4096, "text/csv"))
        for i in range(300)
    ]
    big = client.post(f"/api/spaces/{sid}/upload", files=oversized_files)
    assert big.status_code == 413 and "1 Mio" in big.json()["detail"]


def _grant_training_consent(client, sid):
    """M03-L10 : tout nouvel entraînement exige l'autorisation explicite de la version active (ou, pour un espace
    antérieur sans version, la création tracée d'une version historique)."""
    st = client.get(f"/api/spaces/{sid}/training-consent").json()
    body = ({"dataset_version_id": st["dataset_version_id"], "confirm": True} if st["dataset_version_id"]
            else {"dataset_version_id": None, "confirm": True, "initialize_historical": True})
    r = client.post(f"/api/spaces/{sid}/training-consent", json=body)
    assert r.status_code == 200 and r.json()["granted"] is True, r.text


def test_persistent_training_status_cancel_and_mutation_guard(client, company, monkeypatch, tmp_path):
    from src.serve import web
    from src.workspace import jobs
    from src.workspace.queue import TrainingQueue
    from src.workspace.store import get_workspace

    sid, _, _ = company
    workspace = get_workspace(sid)
    queue = TrainingQueue(tmp_path / "training-queue.sqlite", max_pending=2)
    monkeypatch.setenv("HORIZON_PERSISTENT_QUEUE", "1")
    monkeypatch.setattr(jobs, "persistent_queue", lambda: queue)
    monkeypatch.setattr(web, "persistent_queue", lambda: queue)

    _grant_training_consent(client, sid)
    submitted = client.post(f"/api/spaces/{sid}/train")
    assert submitted.status_code == 202, submitted.text
    job_id = submitted.json()["id"]
    status = client.get(f"/api/spaces/{sid}/job").json()
    assert status["id"] == job_id and status["state"] == "queued" and status["cancelable"]
    assert "token" not in status and "config" not in status
    summary = client.get(f"/api/spaces/{sid}").json()
    assert summary["job"]["id"] == job_id and summary["job"]["state"] == "queued"

    update = client.put(f"/api/spaces/{sid}/exclusions", json={"keys": []})
    assert update.status_code == 409
    # M03-L06 : préparer un import pendant un entraînement est possible (dépôt isolé, rien n'est publié) ;
    # la publication, elle, reste refusée tant que l'entraînement n'est pas terminé.
    upload = client.post(f"/api/spaces/{sid}/upload", files={"file": ("later.csv", b"date,quantity\\n2024-01-01,1\\n")})
    assert upload.status_code == 200, upload.text
    publish = client.post(f"/api/spaces/{sid}/import", json={
        "upload_id": upload.json()["upload_id"], "mapping": {"date": "date", "quantity": "quantity"},
        "missing_days": "zero", "holidays": "none"})
    assert publish.status_code == 409
    delete = client.delete(f"/api/spaces/{sid}")
    assert delete.status_code == 409
    assert workspace.meta_path.exists()

    cancelled = client.post(f"/api/spaces/{sid}/job/cancel")
    assert cancelled.status_code == 200 and cancelled.json() == {"id": job_id, "state": "cancelled"}
    status = client.get(f"/api/spaces/{sid}/job").json()
    assert status["id"] == job_id and status["state"] == "cancelled" and not status["cancelable"]

    running_id = queue.enqueue(workspace.path, workspace.config_path)
    running = queue.claim(1)
    assert running["id"] == running_id
    assert queue.transition(running_id, running["token"], "running")
    assert queue.worker_started(running_id, running["token"], 1, "test-worker")
    requested = client.post(f"/api/spaces/{sid}/job/cancel")
    assert requested.status_code == 200
    assert requested.json() == {"id": running_id, "state": "cancelling"}
    status = client.get(f"/api/spaces/{sid}/job").json()
    assert status["state"] == "cancelling" and not status["cancelable"]
    assert queue.transition(running_id, running["token"], "cancelled", step="annulé")

    publishing_id = queue.enqueue(workspace.path, workspace.config_path)
    publishing = queue.claim(1)
    assert publishing["id"] == publishing_id
    assert queue.transition(publishing_id, publishing["token"], "running")
    from src.workspace.queue import PUBLICATION_STEP
    assert queue.begin_publication(publishing_id, publishing["token"])
    rejected = client.post(f"/api/spaces/{sid}/job/cancel")
    assert rejected.status_code == 409
    assert queue.latest(workspace.path)["step"] == PUBLICATION_STEP


def test_store_search_covers_every_store_beyond_the_summary_cap(client, company, monkeypatch):
    # M06-L03 : le résumé borne la liste ; la recherche porte sur TOUS les magasins de l'espace, jamais au-delà
    from src.serve import service
    sid = company[0]
    full = client.get(f"/api/spaces/{sid}/stores?limit=200").json()
    assert full["n_stores"] == full["n_matches"] == len(full["stores"]) > 1 and full["partial"] is False
    monkeypatch.setattr(service, "STORES_MAX", 1)
    service.invalidate()
    s = client.get(f"/api/spaces/{sid}").json()
    assert len(s["stores"]) == 1 < s["n_stores"]                      # liste tronquée, jamais présentée complète
    last = full["stores"][-1]
    hit = client.get(f"/api/spaces/{sid}/stores", params={"q": last}).json()
    assert last in hit["stores"] and hit["exact"] is True             # retrouvé au-delà de la limite
    one = client.get(f"/api/spaces/{sid}/stores", params={"limit": 1}).json()
    assert one["partial"] is True and len(one["stores"]) == 1
    none = client.get(f"/api/spaces/{sid}/stores", params={"q": "<script>"}).json()
    assert none["stores"] == [] and none["exact"] is False
    assert client.get(f"/api/spaces/{sid}/stores", params={"q": "x" * 121}).status_code == 422
    assert client.get(f"/api/spaces/{sid}/stores", params={"limit": 0}).status_code == 422


def test_freshness_is_computed_by_the_server(client, company, monkeypatch):
    # M06-L03 (UX-18) : âge des données à la date de référence du serveur, jamais celle du navigateur
    from src.serve import service
    sid = company[0]
    end = client.get(f"/api/spaces/{sid}").json()["data_end"]
    import datetime as dt
    last = dt.date.fromisoformat(end)
    monkeypatch.setenv("HORIZON_ENV", "test")
    for days, status in ((1, "a_jour"), (5, "a_completer"), (40, "ancienne")):
        monkeypatch.setenv("HORIZON_TODAY", (last + dt.timedelta(days=days)).isoformat())
        f = client.get(f"/api/spaces/{sid}").json()["freshness"]
        assert f["reference"] == "serveur" and f["age_days"] == days and f["status"] == status
        assert f["forecast_start"] == (last + dt.timedelta(days=1)).isoformat()
        assert f["model_lag_days"] is not None and f["model_lag_days"] >= 0
    # en production, HORIZON_TODAY est ignoré
    monkeypatch.setenv("HORIZON_ENV", "production")
    f = client.get(f"/api/spaces/{sid}").json()["freshness"]
    assert f["reference_date"] == dt.date.today().isoformat()
    assert client.get("/api/spaces/demo").json()["freshness"]["status"] in ("sans_donnees", "a_jour", "a_completer", "ancienne")
