"""Audit automatique d'interface M06-L04 (accessibilité et responsive), autonome, pour la CI et le poste local.

  python tests/e2e/run_ui_audit.py [--rapide] [--out rapport.json] [--keep]

1. Dossier temporaire marqué `.horizon-owner.json` (kind « qa-run ») : espaces, base de sécurité, configuration.
   Rien n'est lu ni écrit dans `workspaces/`, `models/` ou `reports/`.
2. Comptes synthétiques (administrateur et lecteur) aux mots de passe aléatoires, écrits seulement dans ce dossier.
3. uvicorn et le worker de file, isolés, sur un port libre ; un jeu de ventes synthétique léger (graine d'interface
   6401, aucune graine scientifique) importé par le parcours guidé, puis entraîné par la vraie file.
   M06-L05 : inventaire synthétique déclaré puis calcul des recommandations (vraie chaîne M05), pour auditer
   l'espace Approvisionner (file, fiche, projection, simulateur, formulaire de décision).
4. Contrôles négatifs (page de défauts volontaires : chaque règle doit sonner), puis audit de l'application
   (`a11y_m06_l04.mjs`) sur l'espace entraîné et sur un espace vide.
5. Arrêt des processus lancés (et d'eux seuls), suppression du dossier sauf `--keep`. Code de sortie non nul si
   un contrôle échoue.
Navigateur : Edge (Windows) ou Chrome/Chromium (Linux), choisi par `tests/e2e/cdp.mjs` (`HORIZON_BROWSER`).
"""
import io
import json
import os
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
LAST_DAY = "2025-08-22"          # dernier jour de ventes ; « aujourd'hui » du serveur = lendemain (données à jour)
TODAY = "2025-08-23"


def _user(auth, email, name, password):
    user = str(uuid.uuid4())
    now = time.time()
    with auth.connection(write=True) as db:
        db.execute("INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) "
                   "VALUES(?,?,?,?,?,?,?)", (user, auth.normalize_email(email), name, auth.hash_password(password),
                                             "active", now, now))
    return user


def prepare(creds_path: Path) -> None:
    """Exécuté dans un sous-processus qui porte l'environnement isolé (la base de sécurité est lue à l'import)."""
    sys.path.insert(0, str(ROOT))
    from src.security import auth
    auth.initialize_database()
    pw = {k: secrets.token_urlsafe(24) for k in ("a", "v")}
    ua = auth.create_initial_platform_admin("audit-a@example.invalid", "Synthetic Audit A", pw["a"])
    org = auth.create_organization("Synthetic Audit Org")
    auth.add_membership(ua, org, "org_admin")
    uv = _user(auth, "audit-v@example.invalid", "Synthetic Audit Viewer", pw["v"])
    auth.add_membership(uv, org, "viewer")
    creds_path.write_text(json.dumps({t: {"email": f"audit-{t}@example.invalid", "password": pw[t], "org": org}
                                      for t in ("a", "v")}), encoding="utf-8")


def frame(seed: int = 6401):
    """Deux magasins, quatre produits (dont un au kilo), prix connus, 150 jours ; aucune donnée personnelle."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2025-03-26", LAST_DAY):
        for s in ("M1", "M2"):
            for p, unit, base in (("LAIT-001", "pièce", 9), ("YAOURT", "pièce", 6), ("PAIN", "pièce", 12), ("FROM-KG", "kg", 4)):
                lam = base * (1.35 if d.dayofweek >= 5 else 1.0) * (1.15 if s == "M2" else 1.0)
                q = float(rng.poisson(lam)) if unit == "pièce" else round(float(rng.gamma(4, lam / 4)), 2)
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": q, "Unité": unit,
                             "Prix": {"LAIT-001": 1.2, "YAOURT": 0.8, "PAIN": 1.1, "FROM-KG": 14.5}[p]})
    return pd.DataFrame(rows)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_http(base: str, timeout: float = 90) -> None:
    import httpx
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            httpx.get(f"{base}/health/live", timeout=3)
            return
        except httpx.HTTPError:
            time.sleep(0.5)
    raise RuntimeError("le serveur isolé ne répond pas")


def client(base: str, cred: dict):
    import httpx
    c = httpx.Client(base_url=base, timeout=300)
    r = c.post("/api/auth/login", json={"email": cred["email"], "password": cred["password"]})
    r.raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def guided_import(a, sid: str, df) -> None:
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    d = a.post(f"/api/spaces/{sid}/imports", files={"file": ("ventes.csv", buf, "text/csv")})
    assert d.status_code == 201, d.text[:400]
    imp, up = d.json()["import"], d.json()["upload"]
    m = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping", json={"mapping": up["mapping"], "revision": imp["revision"]})
    assert m.status_code == 200, m.text[:400]
    c = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/check",
               json={"missing_days": "zero", "holidays": "none", "revision": m.json()["import"]["revision"]})
    assert c.status_code == 200, c.text[:400]
    imp, chk = c.json()["import"], c.json()["check"]
    p = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/publish", json={"plan": chk["plan"], "confirm": True, "revision": imp["revision"]})
    assert p.status_code == 200, p.text[:400]


def train(a, sid: str, timeout: float = 1200) -> str:
    vid = a.get(f"/api/spaces/{sid}/versions").json().get("current")
    a.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": vid, "confirm": True}).raise_for_status()
    r = a.post(f"/api/spaces/{sid}/train")
    assert r.status_code == 202, r.text[:300]
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = a.get(f"/api/spaces/{sid}/job").json()
        if st.get("state") in ("done", "failed", "cancelled", "interrupted"):
            return st["state"] + (f" : {st.get('error')}" if st.get("error") else "")
        time.sleep(3)
    return "délai dépassé"


def _publish_inv(a, sid: str, kind: str, rows: list, known_at: str) -> dict:
    import pandas as pd
    data = pd.DataFrame(rows).to_csv(index=False, sep=";").encode("utf-8")
    r = a.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": kind},
               files={"file": (f"{kind}.csv", data, "text/csv")})
    assert r.status_code == 200, f"{kind} (aperçu) : {r.status_code} {r.text[:300]}"
    p = r.json()
    r = a.post(f"/api/spaces/{sid}/inventory/imports/publish",
               json={"upload_id": p["upload_id"], "mapping": {c: c for c in p["columns"]}, "constants": {}, "known_at": known_at})
    assert r.status_code == 200, f"{kind} (publication) : {r.status_code} {r.text[:300]}"
    return r.json()


def catalog_setup(a, sid: str) -> dict:
    """M06-L09-BIS : petit référentiel produits publié par la vraie chaîne (dépôt, aperçu, publication) ; FROM-KG reste
    volontairement non classé. Tout refus fait échouer l'audit."""
    text = ("Code produit;Libellé;Rayon;Famille;Marque\n"
            "LAIT-001;Lait demi-écrémé 1 L;Crèmerie;Laits;Marque A\n"
            "YAOURT;Yaourt nature x4;Crèmerie;Ultra-frais;Marque B\n"
            "PAIN;Baguette tradition;Boulangerie;Pains;Marque C\n")
    r = a.post(f"/api/spaces/{sid}/catalog/imports", files={"file": ("referentiel.csv", text.encode("utf-8"), "text/csv")})
    assert r.status_code == 200, r.text[:300]
    up = r.json()
    m = {"product_id": "Code produit", "label": "Libellé", "aisle": "Rayon", "family": "Famille", "brand": "Marque"}
    pv = a.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview", json={"mapping": m, "intent": "update"})
    assert pv.status_code == 200, pv.text[:300]
    r = a.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/publish",
               json={"mapping": m, "intent": "update", "token": pv.json()["token"]})
    assert r.status_code == 200, r.text[:300]
    return {"references": pv.json()["summary"]["references_after"]}


def stock_setup(a, sid: str) -> dict:
    """M06-L05 : inventaire synthétique déclaré (relevés, délais, réglages, calendrier, une commande en retard, un lot),
    puis calcul des recommandations par la vraie chaîne M05. Unités identiques à celles des ventes ; M2 / FROM-KG reste
    volontairement sans relevé (« information manquante »). Tout refus fait échouer l'audit (jamais silencieux)."""
    import pandas as pd
    end = pd.Timestamp(LAST_DAY)
    eff, known = LAST_DAY, f"{LAST_DAY}T21:00:00"
    settings = {"review": "periodique", "review_weekday": int(pd.Timestamp(TODAY).dayofweek), "review_period_days": 7,
                "stock_mode": "ventes_perdues", "refit_every_days": 28}
    r = a.put(f"/api/spaces/{sid}/inventory/settings", json=settings)
    assert r.status_code == 200, r.text[:300]
    prods = {"LAIT-001": "pièce", "YAOURT": "pièce", "PAIN": "pièce", "FROM-KG": "kg"}
    qty = {"LAIT-001": "40", "YAOURT": "0", "PAIN": "25", "FROM-KG": "6,5"}
    snaps = [{"effective_date": eff, "store_id": st, "product_id": p, "measure": "final", "quantity": qty[p], "unit": u,
              "source": "inventaire"} for st in ("M1", "M2") for p, u in prods.items() if not (st == "M2" and p == "FROM-KG")]
    snaps += [dict(x, measure="reserve", quantity="0") for x in snaps]
    _publish_inv(a, sid, "stock_snapshot", snaps, known)
    _publish_inv(a, sid, "lead_time", [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p,
                                         "nominal_days": "3"} for p in prods], known)
    sets = []
    for p in prods:
        sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": v}
                 for k, v in (("aucun_minimum", "oui"), ("aucun_multiple", "oui"), ("aucun_plafond", "oui"),
                              ("convention_delai", "jours_calendaires"),
                              ("nature_unite", "divisible" if p == "FROM-KG" else "denombrable"))]
    _publish_inv(a, sid, "item_setting", sets, "2024-01-01T08:00:00")
    cal = []
    for d in pd.date_range(end - pd.Timedelta(days=14), end + pd.Timedelta(days=70)):
        for st in ("M1", "M2"):
            cal.append({"effective_date": str(d.date()), "kind": "ouverture", "store_id": st, "supplier_id": "", "day_status": "ouvert"})
            cal.append({"effective_date": str(d.date()), "kind": "livraison", "store_id": st, "supplier_id": "F1",
                        "day_status": "ouvert" if d.dayofweek < 6 else "ferme"})
    _publish_inv(a, sid, "calendar", cal, "2024-01-01T08:00:00")
    od = str((end - pd.Timedelta(days=8)).date())
    _publish_inv(a, sid, "purchase_order_line", [{"order_id": "CMD-A1", "line_id": "1", "supplier_id": "F1", "store_id": "M1",
                                                  "product_id": "YAOURT", "ordered_quantity": "24", "cancelled_quantity": "0",
                                                  "unit": "pièce", "order_date": od, "status": "ouverte", "source": "erp",
                                                  "expected_receipt_date": str((end - pd.Timedelta(days=2)).date()),
                                                  "effective_date": od}], known)
    _publish_inv(a, sid, "perishability", [{"effective_date": eff, "store_id": "M1", "product_id": "PAIN", "lot_id": "L1",
                                            "expiry_date": str((end + pd.Timedelta(days=2)).date()), "lot_quantity": "10",
                                            "unit": "pièce", "shelf_life_days": "3"}], known)
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    assert r.status_code == 200, r.text[:400]
    return {"set_id": r.json().get("set_id"), "references": len(snaps) // 2}


def stop(proc) -> None:
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(10)


def remove_tree(path: Path) -> None:
    """Supprime le dossier temporaire de l'audit, y compris les blobs bruts en lecture seule (L06) ; le marqueur
    `.horizon-owner.json` est retiré en dernier, pour qu'un échec laisse un dossier encore identifiable."""
    for p in sorted(path.rglob("*"), key=lambda x: len(x.parts), reverse=True):
        if p.name == ".horizon-owner.json" and p.parent == path:
            continue
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD | (stat.S_IEXEC if p.is_dir() else 0))
        p.rmdir() if p.is_dir() else p.unlink()
    (path / ".horizon-owner.json").unlink()
    path.rmdir()


def main() -> int:
    quick = "--rapide" in sys.argv
    keep = "--keep" in sys.argv
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    tmp = Path(tempfile.mkdtemp(prefix="horizon-qa-ui-audit-"))
    (tmp / ".horizon-owner.json").write_text(
        '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    ws = tmp / "ws"
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {**os.environ, "WORKSPACES_DIR": str(ws), "HORIZON_SECURITY_DB": str(ws / ".horizon-security.sqlite"),
           "PIPELINE_CONFIG": str(tmp / "pipeline.yaml"), "HORIZON_TODAY": TODAY, "HORIZON_ENV": "development",
           "HORIZON_COOKIE_SECURE": "0", "HORIZON_WARMUP": "0", "HORIZON_ALLOWED_HOSTS": "127.0.0.1,localhost",
           "HORIZON_MAX_WORKERS": "1", "HORIZON_NUMERIC_THREADS": "1", "HORIZON_PERSISTENT_QUEUE": "1",
           "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    creds = tmp / "creds.json"
    timings = {}
    server = worker = None
    code = 1
    t0 = time.time()
    try:
        ws.mkdir()
        shutil.copyfile(ROOT / "configs" / "pipeline.yaml", tmp / "pipeline.yaml")
        subprocess.run([sys.executable, __file__, "--prepare", str(creds)], env=env, cwd=ROOT, check=True)
        log = open(tmp / "server.log", "wb")
        server = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serve.api:app", "--host", "127.0.0.1",
                                   "--port", str(port)], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        worker = subprocess.Popen([sys.executable, "-m", "src.workspace.queue_worker"], env=env, cwd=ROOT,
                                  stdout=log, stderr=subprocess.STDOUT)
        wait_http(base)
        cred = json.loads(creds.read_text(encoding="utf-8"))
        a = client(base, cred["a"])
        sid = a.post("/api/spaces", json={"name": "Audit L04 supermarché", "organization_id": cred["a"]["org"]}).json()["id"]
        empty = a.post("/api/spaces", json={"name": "Audit L04 vide", "organization_id": cred["a"]["org"]}).json()["id"]
        guided_import(a, sid, frame())
        timings["préparation"] = round(time.time() - t0, 1)
        t1 = time.time()
        state = train(a, sid)
        timings["entraînement"] = round(time.time() - t1, 1)
        print(f"entraînement : {state} ({timings['entraînement']} s)", flush=True)
        if not state.startswith("done"):
            raise RuntimeError(f"entraînement synthétique : {state}")
        t3 = time.time()
        inv = stock_setup(a, sid)
        timings["inventaire"] = round(time.time() - t3, 1)
        print(f"inventaire synthétique : {inv} ({timings['inventaire']} s)", flush=True)
        print(f"référentiel produits synthétique : {catalog_setup(a, sid)}", flush=True)
        node = shutil.which("node") or "node"
        t2 = time.time()
        neg = subprocess.run([node, str(HERE / "a11y_m06_l04.mjs"), "--negatif", str(tmp / "negatif.json")], cwd=ROOT)
        args = [node, str(HERE / "a11y_m06_l04.mjs"), str(port), str(creds), sid, str(tmp / "audit.json"), "--vide", empty]
        app = subprocess.run(args + (["--rapide"] if quick else []), cwd=ROOT)
        timings["audit"] = round(time.time() - t2, 1)
        code = 0 if neg.returncode == 0 and app.returncode == 0 else 1
        report = {"negatif": json.loads((tmp / "negatif.json").read_text(encoding="utf-8")),
                  "application": json.loads((tmp / "audit.json").read_text(encoding="utf-8")),
                  "durees_s": timings, "total_s": round(time.time() - t0, 1)}
        if out:
            out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps({"code": code, "durees_s": timings, "total_s": report["total_s"],
                          "negatif": f"{report['negatif']['ok']}/{report['negatif']['total']}",
                          "application": f"{report['application']['ok']}/{report['application']['total']}",
                          "constats": report["application"]["findings_by_rule"]}, ensure_ascii=False), flush=True)
    finally:
        stop(worker)
        stop(server)
        if server is not None:
            log.close()
        if code and not keep:
            print(f"échec : dossier conservé pour diagnostic : {tmp}")
            keep = True
        if code and (tmp / "server.log").exists():
            sys.stdout.write((tmp / "server.log").read_text(encoding="utf-8", errors="backslashreplace")[-4000:])
        if not keep:
            remove_tree(tmp)
        else:
            print(f"dossier conservé : {tmp}")
    return code


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--prepare":
        prepare(Path(sys.argv[2]))
        raise SystemExit(0)
    raise SystemExit(main())
