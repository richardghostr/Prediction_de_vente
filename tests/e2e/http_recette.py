"""Recette HTTP M03-L03 et L04 (mapping adaptatif, mémoire par organisation, décisions de qualité,
quarantaine) sur un uvicorn isolé.

  python http_recette.py prepare        -> comptes synthétiques : A (org_admin org A), V (viewer org A),
                                           B (org_admin org B) dans WORKSPACES_DIR
  python http_recette.py run PORT       -> scénarios HTTP, résultat JSON sur la sortie standard

À lancer depuis la racine du dépôt, WORKSPACES_DIR pointant vers l'espace QA synthétique.
"""
import json
import os
import secrets
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), "tests", "module03"))
HERE = Path(__file__).resolve().parent
# identifiants synthétiques générés à la volée, jamais dans le dépôt
CREDS = Path(os.environ.get("HORIZON_RECETTE_CREDS") or (Path(tempfile.gettempdir()) / "horizon_recette_creds.json"))


def _user(auth, email, name, password):
    user = str(uuid.uuid4())
    now = time.time()
    with auth.connection(write=True) as db:
        db.execute("INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) "
                   "VALUES(?,?,?,?,?,?,?)", (user, auth.normalize_email(email), name, auth.hash_password(password),
                                             "active", now, now))
    return user


def prepare():
    from src.security import auth
    auth.initialize_database()
    out = {}
    pw = {k: secrets.token_urlsafe(32) for k in ("a", "v", "b")}
    ua = auth.create_initial_platform_admin("l03-a@example.invalid", "Synthetic L03 A", pw["a"])
    org_a = auth.create_organization("Synthetic L03 Org A")
    auth.add_membership(ua, org_a, "org_admin")
    uv = _user(auth, "l03-v@example.invalid", "Synthetic L03 Viewer", pw["v"])
    auth.add_membership(uv, org_a, "viewer")
    ub = _user(auth, "l03-b@example.invalid", "Synthetic L03 B", pw["b"])
    org_b = auth.create_organization("Synthetic L03 Org B")
    auth.add_membership(ub, org_b, "org_admin")
    for tag, org in (("a", org_a), ("v", org_a), ("b", org_b)):
        out[tag] = {"email": f"l03-{tag}@example.invalid", "password": pw[tag], "org": org}
    CREDS.write_text(json.dumps(out), encoding="utf-8")
    print("prepared")


def client(port, tag):
    creds = json.loads(CREDS.read_text(encoding="utf-8"))[tag]
    c = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300)
    r = c.post("/api/auth/login", json={"email": creds["email"], "password": creds["password"]})
    r.raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c, creds


def run(port):
    from m03_synth import csv_bytes, days
    from src.workspace.store import get_workspace
    results = []

    def check(name, ok, detail=""):
        results.append({"check": name, "ok": bool(ok), "detail": str(detail)[:300]})

    a, ca = client(port, "a")
    v, _cv = client(port, "v")
    b, cb = client(port, "b")
    r = a.post("/api/spaces", json={"name": "Recette L03 A", "organization_id": ca["org"]})
    check("A : création de l'espace", r.status_code == 201, r.status_code)
    space = r.json()["id"]
    ws = get_workspace(space)
    r = b.post("/api/spaces", json={"name": "Recette L03 B", "organization_id": cb["org"]})
    space_b = r.json()["id"]
    # M03-L10 : mémoire de correspondances CONTRÔLÉE (recette indépendante de l'ordre d'exécution : une autre
    # recette a pu apprendre des correspondances dans ces organisations synthétiques)
    for who, sp in ((a, space), (b, space_b)):
        r = who.post(f"/api/spaces/{sp}/mapping-memory/forget", json={"scope": "organization"})
        check("Mémoire d'organisation remise à zéro (recette indépendante de l'ordre)", r.status_code == 200,
              r.text[:120])

    def upload(name, data, who=a, sp=None):
        return who.post(f"/api/spaces/{sp or space}/upload", files={"file": (name, data, "text/csv")})

    def do_import(up, mapping=None, who=a, sp=None, **extra):
        body = {"upload_id": up["upload_id"], "mapping": mapping if mapping is not None else up["mapping"],
                "holidays": "none", **extra}
        return who.post(f"/api/spaces/{sp or space}/import", json=body)

    def memory(who=a, sp=None):
        r = who.get(f"/api/spaces/{sp or space}/mapping-memory")
        return r.status_code, (r.json() if r.status_code == 200 else None)

    def entries(who=a, sp=None):
        st, body = memory(who, sp)
        if st != 200:
            return []
        return body.get("entries") or []

    n = 200
    d = days(n)
    # 1. proposition explicable dans l'aperçu (anglais), sans score chiffré ni valeur
    rows = [[x, f"SKU-{i % 3}", "Store 7", (i % 7) + 1, "4.50", f"{((i % 7) + 1) * 4.5:.2f}"] for i, x in enumerate(d)]
    r = upload("sales_en.csv", csv_bytes(["Date", "SKU", "Store", "Units", "Unit Price", "Sales Amount"], rows))
    up = r.json()
    p = up.get("mapping_proposal") or {}
    check("aperçu : mapping_proposal présent", r.status_code == 200 and bool(p.get("fields")), r.status_code)
    check("aperçu : quantité = Units, jamais Sales Amount", up.get("mapping", {}).get("quantity") == "Units",
          up.get("mapping"))
    blob = json.dumps(p)
    check("aperçu : aucun score chiffré exposé", '"score"' not in blob, [k for k in p.get("fields", {})])
    check("aperçu : niveaux et raisons", all(f.get("level") and f.get("reasons") for f in p["fields"].values()))
    check("aperçu : relation quantité × prix expliquée", any("×" in t or "x" in t for t in p.get("relations", [])),
          p.get("relations"))
    check("dépôt : rien appris avant publication", entries() == [], entries())

    # 2. refus d'intégrité : quantité ← colonne de dates
    bad = dict(up["mapping"], quantity="Date")
    r = do_import(up, {k: v for k, v in bad.items() if k in ("date", "product_id", "quantity", "store_id")} |
                  {"date": "Date"})
    check("refus : quantité ← dates (422 invalid_mapping)", r.status_code == 422 and
          r.json()["detail"].get("code") == "invalid_mapping", r.text[:200])
    check("refus : mémoire inchangée", entries() == [], entries())

    # 3. confirmation : chiffre d'affaires seul, question puis import avec réponse
    rows = [[x, f"P{i % 2}", f"{(i % 50) * 3.25 + 10:.2f}"] for i, x in enumerate(d)]
    r = upload("ca.csv", csv_bytes(["Date", "Produit", "Chiffre d'affaires"], rows))
    upq = r.json()
    qs = [q["id"] for q in upq["mapping_proposal"]["questions"]]
    check("CA seul : quantité non proposée, question posée", upq["mapping"].get("quantity") in (None, "")
          and "role:quantity" in qs, (upq["mapping"], qs))
    m = {"date": "Date", "product_id": "Produit", "quantity": "Chiffre d'affaires"}
    r = do_import(upq, m)
    det = r.json().get("detail", {}) if r.status_code == 422 else {}
    check("CA seul : import refusé sans confirmation (confirmation_required)",
          r.status_code == 422 and det.get("code") == "confirmation_required" and
          any(q["id"].startswith("role:quantity:") for q in det.get("questions", [])), r.text[:200])
    check("CA seul : mémoire inchangée après refus", entries() == [], entries())
    r = do_import(upq, m, conventions={"role:quantity:c2": "maybe"})
    check("réponse de rôle inattendue refusée", r.status_code == 422, r.text[:150])

    # 4. correction manuelle sur un nom muet, puis apprentissage après succès seulement
    rows = [[x, f"A{i % 4:03d}", (i % 9) + 1] for i, x in enumerate(d)]
    data1 = csv_bytes(["Jour", "Article", "Mesure"], rows)
    r = upload("muet.csv", data1)
    up1 = r.json()
    lvl = up1["mapping_proposal"]["fields"].get("quantity", {}).get("level")
    check("nom muet : quantité au mieux « faible »", lvl in (None, "faible"), lvl)
    r = do_import(up1, {"date": "Jour", "product_id": "Article", "quantity": "Mesure"})
    check("correction manuelle : import abouti", r.status_code == 200, r.text[:200])
    check("correction manuelle : empreinte de MappingSpec renvoyée", r.status_code == 200 and
          len(r.json().get("mapping_fingerprint") or "") == 64, r.json().get("mapping_fingerprint")
          if r.status_code == 200 else None)
    meta = json.loads((ws.path / "workspace.json").read_text(encoding="utf-8"))
    check("MappingSpec enregistrée dans l'espace", (meta.get("mapping_spec") or {}).get("spec_version") == "1.0",
          list((meta.get("mapping_spec") or {}).keys())[:6])
    learned = {(e["header"], e["field"]) for e in entries()}
    check("après publication : « Mesure » → quantité mémorisée", ("Mesure", "quantity") in learned, learned)

    # 5. réimport : suggestion issue de la mémoire
    r = upload("muet2.csv", data1)
    up2 = r.json()
    f = up2["mapping_proposal"]["fields"].get("quantity", {})
    check("réimport : quantité ← Mesure depuis la mémoire", f.get("column") == "Mesure" and f.get("origin") == "memory", f)

    # 6. fichier au contenu modifié : mémoire ignorée et signalée
    rows = [[x, f"A{i % 4:03d}", f"{(i % 9) + 1.25:.2f}", (i % 5) + 1] for i, x in enumerate(d)]
    r = upload("modifie.csv", csv_bytes(["Jour", "Article", "Mesure", "Qté"], rows))
    up3 = r.json()
    f = up3["mapping_proposal"]["fields"].get("quantity", {})
    ignored = [x.get("column") for x in up3["mapping_proposal"]["memory"].get("ignored", [])]
    check("contenu modifié : souvenir non appliqué, signalé", f.get("column") == "Qté" and "Mesure" in ignored,
          (f.get("column"), ignored))

    # 7. proposition obsolète (fichier remplacé après l'aperçu) et profil expiré
    pend = ws.path / "upload" / "_pending"
    target = next(pend.glob(f"{up2['upload_id']}__*"))
    target.write_bytes(data1.replace(b",A000,", b",A999,", 1))
    r = do_import(up2, {"date": "Jour", "product_id": "Article", "quantity": "Mesure"})
    check("fichier modifié après l'aperçu : refus", r.status_code == 422, r.text[:200])
    r = upload("expire.csv", data1)
    up4 = r.json()
    for x in pend.glob(f"{up4['upload_id']}*.json"):
        x.unlink()
    r = do_import(up4, {"date": "Jour", "product_id": "Article", "quantity": "Mesure"})
    # profil et proposition absents : le serveur relit le fichier lui-même (rien n'est repris du client)
    check("profil / proposition expirés : recalculés côté serveur, import contrôlé",
          r.status_code == 200 or (r.status_code == 422 and "detail" in r.json()), (r.status_code, r.text[:160]))
    r = upload("obsolete.csv", data1)
    up5 = r.json()
    mp = pend / f"{up5['upload_id']}.mapping.json"
    rec = json.loads(mp.read_text(encoding="utf-8"))
    rec["file_sha256"] = "0" * 64
    mp.write_text(json.dumps(rec), encoding="utf-8")
    r = do_import(up5, {"date": "Jour", "product_id": "Article", "quantity": "Mesure"})
    check("proposition d'un autre fichier : refus", r.status_code == 422, r.text[:160])

    # 8. viewer : lecture seule
    st, _ = memory(v)
    check("viewer : lecture de la mémoire autorisée", st == 200, st)
    r = upload("viewer.csv", data1, who=v)
    check("viewer : dépôt refusé", r.status_code == 403, r.status_code)
    r = v.post(f"/api/spaces/{space}/import", json={"upload_id": up1["upload_id"], "mapping": {}, "holidays": "none"})
    check("viewer : import refusé", r.status_code == 403, r.status_code)
    r = v.post(f"/api/spaces/{space}/mapping-memory/forget", json={"scope": "workspace"})
    check("viewer : oubli refusé", r.status_code == 403, r.status_code)

    # 9. isolation : B, mêmes en-têtes, autre sens ; aucun accès à la mémoire de A
    r = upload("muet.csv", data1, who=b, sp=space_b)
    upb = r.json()
    f = upb["mapping_proposal"]["fields"].get("quantity", {})
    check("isolation : B ne reçoit pas le souvenir de A", f.get("origin") != "memory", f)
    st, _ = memory(b, space)
    check("isolation : B ne lit pas la mémoire de l'espace de A", st in (403, 404), st)
    r = b.post(f"/api/spaces/{space}/mapping-memory/forget", json={"scope": "organization"})
    check("isolation : B ne peut rien oublier chez A", r.status_code in (403, 404), r.status_code)
    r = do_import(upb, {"date": "Jour", "product_id": "Article", "stock": "Mesure", "quantity": None},
                  who=b, sp=space_b)
    check("B : import refusé sans quantité (champ obligatoire)", r.status_code == 422, r.text[:160])
    st, body = memory(b, space_b)
    check("B : mémoire vide après refus", st == 200 and not body.get("entries"), body)
    check("A : mémoire intacte", ("Mesure", "quantity") in {(e["header"], e["field"]) for e in entries()})

    # 10. oubli par org_admin
    r = a.post(f"/api/spaces/{space}/mapping-memory/forget", json={"scope": "organization"})
    check("org_admin : oubli de la portée organisation", r.status_code == 200, r.text[:160])
    r = a.post(f"/api/spaces/{space}/mapping-memory/forget", json={"scope": "workspace"})
    check("org_admin : oubli de la portée espace", r.status_code == 200, r.text[:160])
    check("après oubli : mémoire vide", entries() == [], entries())
    legacy = ws.path / "mapping_memory.json"
    check("ancienne mémoire JSON non créée ni modifiée", not legacy.exists(), legacy.exists())
    # 11. M03-L04 : diagnostic qualité, décisions validées par le serveur, rapport et quarantaine
    rows = [[x, "P1", 3] for x in days(160)]
    rows[40] = ["pas une date", '=HYPERLINK("http://exemple.invalid")', 2]
    upq = upload("qualite.csv", csv_bytes(["date", "produit", "qte"], rows)).json()
    mq = {"date": "date", "product_id": "produit", "quantity": "qte"}
    r = do_import(upq, mq)
    det = r.json().get("detail") if r.status_code == 422 else {}
    det = det if isinstance(det, dict) else {}
    check("L04 : ligne en quarantaine → 422 quality_decisions_required, rien publié",
          r.status_code == 422 and det.get("code") == "quality_decisions_required", r.text[:200])
    rep = det.get("report") or {}
    cnt = rep.get("counts") or {}
    check("L04 : rapport cohérent (reçues = acceptées + quarantaine + exclues)",
          cnt.get("received") == 160 and cnt.get("quarantined") == 1
          and cnt.get("accepted", 0) + cnt.get("quarantined", 0) + cnt.get("excluded", 0) == 160, cnt)
    check("L04 : aucun score global ni probabilité", '"score"' not in json.dumps(rep) and "%" not in
          json.dumps([a.get("options") for a in rep.get("anomalies", [])]), sorted(rep)[:12])
    pending = rep.get("pending") or ["?"]
    r = do_import(upq, mq, quality_decisions={"quarantine.rows:0123456789": "exclude"})
    code = (r.json().get("detail") or {}).get("code") if r.status_code == 422 else None
    check("L04 : décision forgée par le client refusée", r.status_code == 422 and code == "invalid_quality_decision",
          r.text[:200])
    r = do_import(upq, mq, quality_decisions={pending[0]: "keep"})
    check("L04 : option non proposée refusée", r.status_code == 422, r.text[:200])
    r = do_import(upq, mq, quality_decisions={pending[0]: "exclude"})
    d07 = (r.json().get("detail") or {}) if r.status_code == 409 else {}
    check("L07 : fichier sans rapport avec l'espace → décision demandée, rien publié",
          d07.get("code") == "series_unrelated" and d07.get("allowed_modes") == ["append", "replace"], r.text[:200])
    r = do_import(upq, mq, quality_decisions={pending[0]: "exclude"}, mode="replace", confirm=True,
                  plan=d07.get("plan"))
    check("L04 : import publié après décision explicite", r.status_code == 200, r.text[:200])
    r = a.get(f"/api/spaces/{space}/data-quality")
    dq = r.json() if r.status_code == 200 else {}
    check("L04 : rapport publié (lecture)", r.status_code == 200 and dq.get("counts", {}).get("quarantined") == 1
          and dq.get("policy", {}).get("missing_days") == "unknown", r.status_code)
    r = a.get(f"/api/spaces/{space}/quarantine.csv")
    check("L04 : export de quarantaine protégé contre les formules", r.status_code == 200
          and "'=HYPERLINK" in r.text and ";=HYPERLINK" not in r.text, r.text[:160])
    r = v.get(f"/api/spaces/{space}/data-quality")
    check("L04 : viewer lit le rapport", r.status_code == 200, r.status_code)
    r = v.get(f"/api/spaces/{space}/quarantine.csv")
    check("L04 : viewer ne peut pas exporter la quarantaine", r.status_code == 403, r.status_code)
    r = b.get(f"/api/spaces/{space}/quarantine.csv")
    check("L04 : autre organisation sans accès à la quarantaine", r.status_code in (403, 404), r.status_code)
    # 12. M03-L05 : assemblage de plusieurs fichiers — recouvrement contradictoire, décision serveur, plan
    from m03_assembly_synth import ASSEMBLY_COMPANIES
    r = a.post("/api/spaces", json={"name": "Recette L05", "organization_id": ca["org"]})
    s5 = r.json()["id"]
    au = ASSEMBLY_COMPANIES["AU"]()
    files = [("files", (n, data, "text/csv")) for n, data in au.files.items()]
    files.append(("files", ("articles.csv", csv_bytes(["produit", "libelle"], [["P1", "Savon"]]), "text/csv")))
    r = a.post(f"/api/spaces/{s5}/upload", files=files)
    up5 = r.json() if r.status_code == 200 else {}
    asm5 = up5.get("assembly") or {}
    ov = next((q for q in asm5.get("questions", []) if q.get("kind") == "sales_overlap"), {})
    check("L05 : recouvrement → question bloquante, sans réponse par défaut",
          r.status_code == 200 and ov.get("blocking") and ov.get("value") is None and ov.get("id") in asm5.get("blocking", []),
          r.text[:200])
    check("L05 : quantités de chaque fichier montrées avant décision",
          {k: int(float(v["quantity"])) for k, v in (ov.get("details") or {}).get("per_file", {}).items()}
          == {"export_t1.csv": au.expected["qa_common"], "export_t2.csv": au.expected["qb_common"]}, ov.get("details"))
    check("L05 : identifiant gardé, libellé pour l'affichage seulement",
          set(r["product_id"] for r in up5.get("preview", [])) <= {"P1"}, up5.get("preview", [])[:2])
    r = do_import(up5, sp=s5)
    det = r.json().get("detail") if r.status_code == 422 else {}
    check("L05 : import refusé tant que la question est ouverte (rien publié)",
          r.status_code == 422 and isinstance(det, dict) and det.get("code") == "confirmation_required"
          and not (get_workspace(s5).path / "data" / "original" / "train.csv").exists(), r.text[:200])
    body = {"upload_id": up5.get("upload_id"), "overrides": {"decisions": {ov.get("id", "x"): "keep_last"}}}
    r = a.post(f"/api/spaces/{s5}/assemble", json=body)
    check("L05 : option non proposée refusée par le serveur", r.status_code == 422, r.text[:200])
    body["overrides"]["decisions"] = {ov.get("id", "x"): "keep_all"}
    r = v.post(f"/api/spaces/{s5}/assemble", json=body)
    check("L05 : viewer ne peut pas décider", r.status_code == 403, r.status_code)
    r = b.post(f"/api/spaces/{s5}/assemble", json=body)
    check("L05 : autre organisation ne peut pas décider", r.status_code in (403, 404), r.status_code)
    r = a.post(f"/api/spaces/{s5}/assemble", json=body)
    up5 = r.json() if r.status_code == 200 else {}
    check("L05 : décision appliquée, plus de question bloquante",
          r.status_code == 200 and not (up5.get("assembly") or {}).get("blocking"), r.text[:200])
    pend = get_workspace(s5).path / "upload" / "_pending" / up5.get("upload_id", "x") / "report.json"
    saved = pend.read_bytes() if pend.exists() else b""
    pend.write_text("{corrompu", encoding="utf-8") if pend.exists() else None
    r = do_import(up5, sp=s5)
    check("L05 : rapport d'assemblage corrompu → publication refusée", r.status_code == 422
          and (r.json().get("detail") or {}).get("code") == "assembly_report_invalid", r.text[:200])
    if saved:
        pend.write_bytes(saved)
    r = do_import(up5, sp=s5)
    check("L05 : publication du plan validé", r.status_code == 200, r.text[:200])
    r = a.get(f"/api/spaces/{s5}/assembly")
    doc = r.json() if r.status_code == 200 else {}
    check("L05 : rapport d'assemblage publié (plan, conservation complète, décision)",
          r.status_code == 200 and doc.get("conservation", {}).get("complete")
          and doc.get("decisions") == {ov.get("id"): "keep_all"} and doc.get("labels", {}).get("products") == 1,
          r.text[:200])
    r = v.get(f"/api/spaces/{s5}/assembly")
    check("L05 : viewer lit le rapport d'assemblage", r.status_code == 200, r.status_code)
    r = b.get(f"/api/spaces/{s5}/assembly")
    check("L05 : autre organisation sans accès au rapport d'assemblage", r.status_code in (403, 404), r.status_code)
    _recette_l06(a, v, b, ca, s5, au, check)
    _recette_l07(a, v, b, ca, check)
    _recette_l08(a, b, ca, cb, check)
    _recette_l10(a, v, b, ca, cb, check)
    print(json.dumps({"space": space, "space_b": space_b, "passed": sum(x["ok"] for x in results),
                      "total": len(results), "results": results}, ensure_ascii=False, indent=1))


def _recette_l06(a, v, b, ca, s5, au, check):
    """M03-L06 : versions, sources brutes, retour arrière, contrôles d'accès, entraînement lié à une version."""
    import hashlib
    import pandas as pd
    from src.workspace import versions
    from src.workspace.jobs import workspace_operation_lock
    from src.workspace.store import get_workspace

    def no_paths(doc):
        text = json.dumps(doc, ensure_ascii=False)
        return ":\\\\" not in text and "workspaces" not in text and "raw/" not in text

    # sources brutes d'un dépôt multiple : publiées avec la version, octet pour octet
    r = a.get(f"/api/spaces/{s5}/versions")
    doc = r.json() if r.status_code == 200 else {}
    ws5 = get_workspace(s5)
    names = sorted(s["name"] for s in (doc.get("versions") or [{}])[0].get("sources", []))
    check("L06 : assemblage → 1 version active, sources nommées", r.status_code == 200 and doc.get("status") ==
          "versioned" and len(doc.get("versions", [])) == 1 and set(au.files) <= set(names), names)
    stored = {}
    manifest = json.loads((ws5.path / "imports" / ws5.meta.get("import_id", "x") / "manifest.json")
                          .read_text(encoding="utf-8")) if ws5.meta.get("import_id") else {}
    for src in manifest.get("raw_sources", []):
        stored[src["name"]] = (ws5.path / versions.blob_relative(src["sha256"])).read_bytes()
    check("L06 : originaux conservés octet pour octet",
          all(stored.get(n) == data for n, data in au.files.items()), sorted(stored))
    check("L06 : aucun déplacement hors transaction (upload/sources absent)",
          not (ws5.path / "upload" / "sources").exists())
    check("L06 : aucune donnée interne exposée", no_paths(doc), "")

    # deux versions, retour arrière, contrôles
    r = a.post("/api/spaces", json={"name": "Recette L06", "organization_id": ca["org"]})
    s6 = r.json()["id"]
    dates = pd.date_range("2024-01-01", periods=240).strftime("%Y-%m-%d")

    def sales(q):
        df = pd.concat([pd.DataFrame({"Date": dates, "Magasin": m, "Article": p, "Quantité": q})
                        for m in ("M1", "M2") for p in ("A1", "A2")], ignore_index=True)
        return df.to_csv(index=False).encode("utf-8")

    def imp(data):
        u = a.post(f"/api/spaces/{s6}/upload", files={"file": ("ventes.csv", data, "text/csv")}).json()
        body = {"upload_id": u["upload_id"], "mapping": u["mapping"], "missing_days": "zero", "holidays": "none"}
        r = a.post(f"/api/spaces/{s6}/import", json=body)
        if r.status_code == 409 and (r.json().get("detail") or {}).get("code") == "import_mode_required":
            # M03-L07 : même période, autres ventes → remplacement explicite, confirmé sur le plan reçu
            r = a.post(f"/api/spaces/{s6}/import", json={**body, "mode": "replace", "confirm": True,
                                                         "plan": r.json()["detail"]["plan"]})
        return r
    first, second = sales(3), sales(5)
    check("L06 : import 1", imp(first).status_code == 200)
    v1 = a.get(f"/api/spaces/{s6}/versions").json()["current"]
    # entraînement lié à la version 1 (M03-L10 : autorisation explicite exigée d'abord)
    r = a.post(f"/api/spaces/{s6}/train")
    check("L10 : entraînement refusé sans autorisation de la version", r.status_code == 409, r.text[:160])
    a.post(f"/api/spaces/{s6}/training-consent", json={"dataset_version_id": v1, "confirm": True})
    r = a.post(f"/api/spaces/{s6}/train")
    check("L06 : entraînement demandé", r.status_code == 202, r.text[:200])
    deadline = time.time() + 900
    state = None
    while time.time() < deadline:
        state = a.get(f"/api/spaces/{s6}/job").json().get("state")
        if state in ("done", "failed", "cancelled", "interrupted"):
            break
        time.sleep(3)
    runs = sorted((get_workspace(s6).path / "runs").glob("*/run.json"))
    run = json.loads(runs[-1].read_text(encoding="utf-8")) if runs else {}
    check("L06 : entraînement terminé et lié à la version 1", state == "done" and run.get("dataset_version_id") == v1,
          f"{state} {run.get('dataset_version_id')} {v1}")
    st = a.get(f"/api/spaces/{s6}/versions").json().get("model_status", {})
    check("L06 : modèle aligné sur la version active", st.get("state") == "aligned", st)
    check("L06 : import 2", imp(second).status_code == 200)
    doc = a.get(f"/api/spaces/{s6}/versions").json()
    v2 = doc["current"]
    run = json.loads(runs[-1].read_text(encoding="utf-8")) if runs else {}
    check("L06 : deux versions, le premier modèle reste lié à v1",
          len(doc["versions"]) == 2 and v2 != v1 and run.get("dataset_version_id") == v1
          and doc["model_status"]["state"] == "different", doc.get("model_status"))
    old = next(x for x in doc["versions"] if not x["current"])
    check("L06 : version 1 liée au modèle et restaurable", old["models"] and old["can_restore"], old.get("models"))
    check("L06 : empreinte des octets déposés", hashlib.sha256(first).hexdigest() in
          {s["sha256"] for s in old["sources"]}, old["sources"])
    url = f"/api/spaces/{s6}/versions/{v1}/activate"
    r = v.post(url, json={"expected_current": v2, "confirm": True})
    check("L06 : viewer lit les versions, ne restaure pas",
          v.get(f"/api/spaces/{s6}/versions").status_code == 200 and r.status_code == 403, r.status_code)
    r = b.get(f"/api/spaces/{s6}/versions")
    check("L06 : autre organisation sans accès aux versions", r.status_code in (403, 404), r.status_code)
    r = b.post(url, json={"expected_current": v2, "confirm": True})
    check("L06 : autre organisation ne restaure pas", r.status_code in (403, 404), r.status_code)
    r = a.post(url, json={"expected_current": v2})
    check("L06 : confirmation exigée", r.status_code == 422, r.text[:160])
    r = a.post(url, json={"expected_current": v1, "confirm": True})
    check("L06 : version active périmée refusée", r.status_code == 409 and
          (r.json().get("detail") or {}).get("code") == "stale_current", r.text[:160])
    ws6 = get_workspace(s6)
    with workspace_operation_lock(ws6.config_path, blocking=False):          # opération active simulée
        r = a.post(url, json={"expected_current": v2, "confirm": True})
        busy_act = r.status_code
        u = a.post(f"/api/spaces/{s6}/upload", files={"file": ("ventes.csv", sales(7), "text/csv")})
        r2 = a.post(f"/api/spaces/{s6}/import", json={"upload_id": u.json().get("upload_id"),
                                                      "mapping": u.json().get("mapping"), "holidays": "none"})
    check("L06 : pendant une opération : préparation possible, publication et retour arrière refusés",
          busy_act == 409 and u.status_code == 200 and r2.status_code == 409, f"{busy_act} {u.status_code} {r2.status_code}")
    production = (runs[-1].parent / "model_production.pkl").read_bytes() if runs else b""
    r = a.post(url, json={"expected_current": v2, "confirm": True})
    res = r.json() if r.status_code == 200 else {}
    check("L06 : retour arrière confirmé", r.status_code == 200 and res.get("activated") == v1
          and res.get("previous") == v2, r.text[:200])
    check("L06 : modèle de production inchangé, de nouveau aligné",
          runs and (runs[-1].parent / "model_production.pkl").read_bytes() == production
          and res.get("model_status", {}).get("state") == "aligned", res.get("model_status"))
    doc = a.get(f"/api/spaces/{s6}/versions").json()
    check("L06 : audit du retour arrière, vues concordantes", doc["events"][0]["type"] == "rollback"
          and doc["view_consistent"] and doc["current"] == v1, doc["events"][:2])
    r = a.get(f"/api/spaces/{s6}/dashboard")
    check("L06 : tableau de bord lisible après retour arrière", r.status_code == 200, r.status_code)
    r = a.get(f"/api/spaces/{s6}/versions/retention")
    ret = r.json() if r.status_code == 200 else {}
    check("L06 : rétention en simulation, rien supprimé", ret.get("dry_run") and ret.get("deleted") == []
          and len(versions.version_ids(ws6.path)) == 2, ret.get("deleted"))


def _recette_l07(a, v, b, ca, check):
    """M03-L07 : scénario H par HTTP (import, ajout, correction confirmée, réimport ancien renommé/réordonné),
    plan lié à l'état vu, droits, entraînement après ajout. Valeurs attendues calculées ici."""
    import pandas as pd
    from src.workspace.store import get_workspace

    def qty(d, s, p, bump=0):
        return (d.dayofyear * 5 + sum(map(ord, s)) + 2 * sum(map(ord, p))) % 7 + 1 + bump

    def sales(start, end, bump=0):
        return pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p,
                              "Quantité": qty(d, s, p, bump)}
                             for d in pd.date_range(start, end) for s in ("M1", "M2") for p in ("A1", "A2")])

    r = a.post("/api/spaces", json={"name": "Recette L07 H", "organization_id": ca["org"]})
    sh = r.json()["id"]

    def upload(name, df, who=a):
        u = who.post(f"/api/spaces/{sh}/upload", files={"file": (name, df.to_csv(index=False).encode("utf-8"),
                                                                 "text/csv")})
        if u.status_code != 200:
            return None, u
        j = u.json()
        return {"upload_id": j["upload_id"], "mapping": j["mapping"], "missing_days": "zero",
                "holidays": "none"}, u

    def imp(body, who=a, **extra):
        return who.post(f"/api/spaces/{sh}/import", json={**body, **extra})

    def total():
        ws = get_workspace(sh)
        return float(sum(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")["quantity"].sum()
                         for s in ("train", "validation", "test")))

    def detail(r):
        return (r.json().get("detail") or {}) if r.status_code in (409, 422) else {}
    h1, h2 = sales("2024-01-01", "2024-06-30"), sales("2024-07-01", "2024-12-31")
    fix = sales("2024-10-01", "2024-12-31", bump=2)
    r1 = imp(upload("janvier-juin.csv", h1)[0])
    check("L07 H1 : import janvier–juin", r1.status_code == 200 and r1.json().get("outcome") == "initial",
          r1.text[:160])
    r2 = imp(upload("juillet-decembre.csv", h2)[0])
    j2 = r2.json() if r2.status_code == 200 else {}
    check("L07 H2 : juillet–décembre ajouté automatiquement (append)", j2.get("mode") == "append"
          and j2.get("fingerprints") == {"identical": 24, "changed": 0, "new": 24, "removed": 0}, r2.text[:200])
    check("L07 H2 : total = H1 + H2 (aucun doublon)", total() == float(h1["Quantité"].sum() + h2["Quantité"].sum()),
          total())
    # entraînement sur la version 2 (validation ML, sans refonte)
    v2 = j2.get("dataset_version_id")
    a.post(f"/api/spaces/{sh}/training-consent", json={"dataset_version_id": v2, "confirm": True})
    r = a.post(f"/api/spaces/{sh}/train")
    deadline, state = time.time() + 900, None
    while r.status_code == 202 and time.time() < deadline:
        state = a.get(f"/api/spaces/{sh}/job").json().get("state")
        if state in ("done", "failed", "cancelled", "interrupted"):
            break
        time.sleep(3)
    runs = sorted((get_workspace(sh).path / "runs").glob("*/run.json"))
    run = json.loads(runs[-1].read_text(encoding="utf-8")) if runs else {}
    check("L07 ML : entraînement après ajout, lié à la version 2", state == "done"
          and run.get("dataset_version_id") == v2, f"{state} {run.get('dataset_version_id')}")
    body, _ = upload("correction-oct-dec.csv", fix)
    pre = imp(body)
    d = detail(pre)
    check("L07 H3 : correction → aperçu et décision demandée, rien publié", pre.status_code == 409
          and d.get("code") == "import_mode_required" and d.get("allowed_modes") == ["correction", "replace"]
          and a.get(f"/api/spaces/{sh}/versions").json()["current"] == v2, pre.text[:200])
    months = {m["month"]: m for m in (d.get("delta") or {}).get("months", [])}
    check("L07 H3 : avant/après exacts sur octobre", months.get("2024-10", {}).get("quantity_after", 0)
          - months.get("2024-10", {}).get("quantity_before", 0) == 2 * 31 * 4, months.get("2024-10"))
    check("L07 : aperçu sans chemin interne ni empreinte", "workspaces" not in pre.text and ":\\\\" not in pre.text
          and "sha256" not in pre.text, "")
    r = imp(body, mode="correction")
    check("L07 : correction sans confirmation refusée (plan_required)", r.status_code == 422
          and detail(r).get("code") == "plan_required", r.text[:160])
    r = imp(body, mode="correction", confirm=True, plan="0" * 40, correction=d.get("proposed_scope"))
    check("L07 : plan forgé refusé (plan_stale)", r.status_code == 409 and detail(r).get("code") == "plan_stale",
          r.text[:160])
    r = imp(body, who=v, mode="correction", confirm=True, plan=d.get("plan"), correction=d.get("proposed_scope"))
    check("L07 : viewer ne peut pas corriger", r.status_code == 403, r.status_code)
    r = b.post(f"/api/spaces/{sh}/import", json={**body, "mode": "correction", "confirm": True,
                                                 "plan": d.get("plan"), "correction": d.get("proposed_scope")})
    check("L07 : autre organisation ne peut pas corriger", r.status_code in (403, 404), r.status_code)
    r3 = imp(body, mode="correction", confirm=True, plan=d.get("plan"), correction=d.get("proposed_scope"))
    j3 = r3.json() if r3.status_code == 200 else {}
    check("L07 H3 : correction confirmée, 12 séries-mois modifiées, 36 inchangées", j3.get("mode") == "correction"
          and j3.get("fingerprints") == {"identical": 36, "changed": 12, "new": 0, "removed": 0}, r3.text[:200])
    st = a.get(f"/api/spaces/{sh}/versions").json().get("model_status", {})
    check("L07 ML : modèle signalé comme lié à une version antérieure", st.get("state") == "different"
          and st.get("model_dataset_version_id") == v2, st)
    old = h2.sample(frac=1, random_state=4)[["Quantité", "Article", "Magasin", "Date"]]
    r4 = imp(upload("ancien export (2).csv", old)[0])
    doc = a.get(f"/api/spaces/{sh}/versions").json()
    check("L07 H4 : ancienne source renommée/réordonnée → déjà importée, correction conservée",
          r4.status_code == 200 and r4.json().get("outcome") == "already_imported"
          and len(doc["versions"]) == 3 and doc["current"] == j3.get("dataset_version_id"), r4.text[:200])
    check("L07 H : total final = H1 + H2 + correction", total() == float(h1["Quantité"].sum() + h2["Quantité"].sum()
                                                                     + 2 * len(fix)), total())



def _recette_l08(a, b, ca, cb, check):
    """M03-L08 : file d'imports sur un vrai serveur (deux organisations au même moment), réimport identique,
    caractères invisibles refusés, identifiants exacts. Valeurs attendues calculées ici."""
    from concurrent.futures import ThreadPoolExecutor

    import pandas as pd
    from src.workspace.store import get_workspace

    def sales(start, end, stores=("M1", "007"), products=("A1", "00042")):
        return pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p,
                              "Quantité": (d.dayofyear + len(s) * 3 + len(p)) % 7 + 1}
                             for d in pd.date_range(start, end) for s in stores for p in products])

    def space(who, org, name):
        return who.post("/api/spaces", json={"name": name, "organization_id": org}).json()["id"]

    def upload(who, sid, name, data):
        return who.post(f"/api/spaces/{sid}/upload", files={"file": (name, data, "text/csv")})

    def deposit(who, sid, name, df):
        u = upload(who, sid, name, df.to_csv(index=False).encode("utf-8"))
        if u.status_code != 200:
            return u
        j = u.json()
        return who.post(f"/api/spaces/{sid}/import", json={"upload_id": j["upload_id"], "mapping": j["mapping"],
                                                           "missing_days": "zero", "holidays": "none"})

    def published(sid):
        ws = get_workspace(sid)
        return pd.concat([pd.read_csv(ws.path / "data" / "original" / f"{s}.csv",
                                      dtype={"store_id": str, "product_id": str})
                          for s in ("train", "validation", "test")], ignore_index=True)

    big_stores = tuple(f"S{i:03d}" for i in range(20))
    big_products = tuple(f"P{i:04d}" for i in range(6))
    da = sales("2022-01-01", "2024-12-31", big_stores, big_products)          # 131 520 lignes
    db = sales("2023-01-01", "2024-12-31", big_stores[:10], big_products)     # 43 800 lignes
    sa, sb = space(a, ca["org"], "Recette L08 A"), space(b, cb["org"], "Recette L08 B")
    with ThreadPoolExecutor(max_workers=2) as pool:
        fa = pool.submit(deposit, a, sa, "a.csv", da)
        fb = pool.submit(deposit, b, sb, "b.csv", db)
        ra, rb = fa.result(), fb.result()
    check("L08 : deux organisations importent au même moment, aucune ne reçoit 409",
          ra.status_code == 200 and rb.status_code == 200, f"{ra.status_code} {rb.status_code} {rb.text[:120]}")
    qa, qb = a.get("/api/imports/queue"), b.get("/api/imports/queue")
    ta = [t for t in qa.json().get("tickets", []) if t["workspace"] == sa]
    tb = [t for t in qb.json().get("tickets", []) if t["workspace"] == sb]
    runs = sorted((t["started"], t["finished"]) for t in ta + tb if t["started"] and t["finished"])
    overlap = any(runs[i + 1][0] < runs[i][1] for i in range(len(runs) - 1))
    check("L08 : traitements jamais simultanés (capacité 1), attente et traitement mesurés séparément",
          len(runs) == len(ta + tb) >= 4 and not overlap
          and all(t["wait_seconds"] is not None and t["run_seconds"] is not None for t in ta + tb), runs)
    check("L08 : chaque organisation ne voit que ses tickets",
          all(t["workspace"] != sb for t in qa.json()["tickets"]) and all(t["workspace"] != sa for t in qb.json()["tickets"]),
          "")
    lim = qa.json().get("limits", {})
    check("L08 : limites par défaut (1 traitement, file ≤ 24) et aucun chemin interne",
          lim.get("concurrency") == 1 and lim.get("queue_max") <= 24 and "workspaces" not in qa.text
          and ":\\\\" not in qa.text, lim)
    pa, pb = published(sa), published(sb)
    check("L08 : totaux publiés exacts pour les deux organisations",
          int(pa["quantity"].sum()) == int(da["Quantité"].sum()) and int(pb["quantity"].sum()) == int(db["Quantité"].sum())
          and len(pa.groupby(["store_id", "product_id"])) == 120 and len(pb.groupby(["store_id", "product_id"])) == 60,
          (pa["quantity"].sum(), da["Quantité"].sum()))
    before = a.get(f"/api/spaces/{sa}/versions").json()
    r = deposit(a, sa, "a (copie).csv", da.sample(frac=1, random_state=8)[["Quantité", "Article", "Date", "Magasin"]])
    after = a.get(f"/api/spaces/{sa}/versions").json()
    check("L08 : même contenu redéposé → aucune nouvelle version",
          r.status_code == 200 and r.json().get("outcome") == "unchanged" and after["current"] == before["current"]
          and len(after["versions"]) == len(before["versions"]), r.text[:200])

    sc = space(a, ca["org"], "Recette L08 caractères")
    body = "Date,Magasin,Article,Quantité\n" + "".join(f"2024-01-{d:02d},M1,A1,{d}\n" for d in range(1, 29))
    r = upload(a, sc, "nul.csv", (body + "2024-01-29,M1\x00,A1,3\n").encode("utf-8"))
    check("L08 : octet nul refusé à l'aperçu avec sa ligne", r.status_code in (400, 413, 422)
          and "nul" in r.text and "ligne" in r.text, r.text[:200])
    ok = sales("2024-01-01", "2024-06-30")
    bad = pd.concat([ok, pd.DataFrame([{"Date": "2024-07-01", "Magasin": "M1\x1f", "Article": "A1", "Quantité": 3}])])
    r = deposit(a, sc, "controle.csv", bad)
    check("L08 : caractère de contrôle invisible dans un identifiant → refus explicite, rien publié",
          r.status_code in (400, 422) and "contrôle invisible" in r.text
          and a.get(f"/api/spaces/{sc}/versions").json().get("current") is None, r.text[:200])
    r = deposit(a, sc, "exacts.csv", ok)
    pub = published(sc) if r.status_code == 200 else pd.DataFrame(columns=["store_id", "product_id"])
    check("L08 : zéros initiaux publiés exactement (007, 00042)", r.status_code == 200
          and set(pub["store_id"]) == {"M1", "007"} and set(pub["product_id"]) == {"A1", "00042"}, r.text[:200])


def _recette_l10(a, v, b, ca, cb, check):
    """M03-L10 : routes guidées /imports appelées directement (CSV, XLSX, ZIP, plusieurs fichiers, ajout,
    réimport identique, retour arrière, abandon, refus contrôlés) puis parcours Data -> ML complet avec un
    entraînement réel, autorisation par version et conservation des réglages."""
    import io
    import zipfile
    import pandas as pd
    from src.workspace import versions
    from src.workspace.store import get_workspace

    def qty(d, s, p):
        return (d.dayofyear * 5 + sum(map(ord, s)) + 2 * sum(map(ord, p))) % 7 + 1

    def frame(start, end):
        return pd.DataFrame([{"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": qty(d, s, p)}
                             for d in pd.date_range(start, end) for s in ("M1", "M2") for p in ("A1", "A2")])

    def csv(df):
        return df.to_csv(index=False).encode("utf-8")

    def xlsx(df):
        buf = io.BytesIO()
        df.to_excel(buf, index=False, sheet_name="Ventes")
        return buf.getvalue()

    def zipped(files):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for n, d in files.items():
                z.writestr(n, d)
        return buf.getvalue()

    def space(name):
        r = a.post("/api/spaces", json={"name": name, "organization_id": ca["org"]})
        return r.json()["id"]

    def current(sid):
        return a.get(f"/api/spaces/{sid}/versions").json().get("current")

    def qsum(sid):
        ws = get_workspace(sid)
        return float(sum(pd.read_csv(ws.path / "data" / "original" / f"{s}.csv")["quantity"].sum()
                         for s in ("train", "validation", "test")))

    def guided(sid, files, who=a):
        """Dépôt -> correspondance -> contrôle ; rend (import, contrôle) ou (réponse en échec, None)."""
        multipart = ([("files", f) for f in files] if len(files) > 1 else {"file": files[0]})
        d = who.post(f"/api/spaces/{sid}/imports", files=multipart)
        if d.status_code != 201:
            return d, None
        imp, up = d.json()["import"], d.json()["upload"]
        if imp["state"] == "mapping_pending" and up.get("assembly"):
            r = who.post(f"/api/spaces/{sid}/imports/{imp['id']}/assembly",
                         json={"overrides": {}, "revision": imp["revision"]})
            if r.status_code != 200:
                return r, None
            imp, up = r.json()["import"], r.json().get("upload", up)
        m = who.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping",
                     json={"mapping": up["mapping"], "revision": imp["revision"]})
        if m.status_code != 200:
            return m, None
        c = who.post(f"/api/spaces/{sid}/imports/{imp['id']}/check",
                     json={"missing_days": "zero", "holidays": "none", "revision": m.json()["import"]["revision"]})
        if c.status_code != 200:
            return c, None
        return c.json()["import"], c.json()["check"]

    def publish(sid, imp, chk, who=a):
        return who.post(f"/api/spaces/{sid}/imports/{imp['id']}/publish",
                        json={"plan": chk["plan"], "confirm": True, "revision": imp["revision"]})

    # --- (i) routes guidées, formats -------------------------------------------------------------------
    sg = space("Recette L10 guide")
    base = frame("2024-01-01", "2024-07-31")
    imp, chk = guided(sg, [("ventes.csv", csv(base), "text/csv")])
    ok = chk is not None and chk.get("status") == "ready"
    check("L10 guidé CSV : dépôt, correspondance, contrôle prêt", ok, getattr(imp, "text", imp)[:200]
          if not ok else chk.get("would"))
    check("L10 guidé : le contrôle ne publie rien", current(sg) is None, current(sg))
    if ok:
        r = a.post(f"/api/spaces/{sg}/imports/{imp['id']}/publish",
                   json={"plan": "0" * 40, "confirm": True, "revision": imp["revision"]})
        check("L10 guidé : jeton de récapitulatif forgé refusé (plan_mismatch)", r.status_code == 409
              and r.json()["detail"]["code"] == "plan_mismatch", r.text[:160])
        r = publish(sg, imp, chk)
        check("L10 guidé CSV : publication, quantités exactes", r.status_code == 200
              and qsum(sg) == float(base["Quantité"].sum()), r.text[:160])
        r2 = publish(sg, imp, chk)
        check("L10 guidé : second clic sur Publier refusé (invalid_state)", r2.status_code == 409
              and r2.json()["detail"]["code"] == "invalid_state", r2.text[:160])
    hist = a.get(f"/api/spaces/{sg}/imports")
    check("L10 guidé : historique des imports", hist.status_code == 200 and hist.json()["imports"]
          and hist.json()["imports"][0]["state"] == "published", hist.text[:160])
    # ajout d'une période, réimport identique, retour arrière
    v1 = current(sg)
    aug = frame("2024-08-01", "2024-08-31")
    imp2, chk2 = guided(sg, [("aout.csv", csv(aug), "text/csv")])
    check("L10 guidé : ajout d'août annoncé (append)", chk2 is not None and chk2.get("mode") == "append",
          chk2 and chk2.get("mode"))
    if chk2:
        r = publish(sg, imp2, chk2)
        check("L10 guidé : ajout publié, total = juillet + août", r.status_code == 200
              and qsum(sg) == float(base["Quantité"].sum() + aug["Quantité"].sum()), r.text[:160])
    imp3, chk3 = guided(sg, [("aout-bis.csv", csv(aug.sample(frac=1, random_state=4)), "text/csv")])
    check("L10 guidé : réimport identique annoncé, aucune version créée", chk3 is not None
          and chk3.get("would") == "unchanged", chk3 and chk3.get("would"))
    n_before = len(a.get(f"/api/spaces/{sg}/versions").json()["versions"])
    if chk3:
        publish(sg, imp3, chk3)
    check("L10 guidé : nombre de versions inchangé", len(a.get(f"/api/spaces/{sg}/versions").json()["versions"])
          == n_before, n_before)
    if chk2:
        detail = a.get(f"/api/spaces/{sg}/imports/{imp2['id']}").json()["import"]
        r = a.post(f"/api/spaces/{sg}/imports/{imp2['id']}/rollback", json={"confirm": True,
                                                                              "revision": detail["revision"]})
        check("L10 guidé : retour arrière de l'ajout, version 1 active", r.status_code == 200 and current(sg) == v1,
              r.text[:160])
    # abandon et refus contrôlés
    d = a.post(f"/api/spaces/{sg}/imports", files={"file": ("x.csv", csv(aug), "text/csv")}).json()["import"]
    r = a.post(f"/api/spaces/{sg}/imports/{d['id']}/publish", json={"plan": "0" * 40, "confirm": True,
                                                                     "revision": d["revision"]})
    check("L10 guidé : étape sautée (publication sans contrôle) refusée", r.status_code == 409, r.text[:160])
    r = a.post(f"/api/spaces/{sg}/imports/{d['id']}/mapping", content=b'{"mapping": "' + b"x" * (3 << 20) + b'"}',
               headers={"content-type": "application/json"})
    check("L10 guidé : requête JSON > 2 Mio refusée (413)", r.status_code == 413, r.status_code)
    check("L10 guidé : lecteur ne peut pas déposer (403)", v.post(f"/api/spaces/{sg}/imports", files={
        "file": ("x.csv", csv(aug), "text/csv")}).status_code == 403)
    check("L10 guidé : autre organisation ne voit pas l'import (404)",
          b.get(f"/api/spaces/{sg}/imports/{d['id']}").status_code == 404)
    r = a.delete(f"/api/spaces/{sg}/imports/{d['id']}", params={"revision": d["revision"]})
    check("L10 guidé : abandon, version active intacte", r.status_code == 200
          and r.json()["import"]["state"] == "abandoned" and current(sg) == v1, r.text[:160])
    # XLSX, ZIP, plusieurs fichiers
    for label, files in (("XLSX", [("ventes.xlsx", xlsx(base),
                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")]),
                         ("ZIP", [("ventes.zip", zipped({"ventes.csv": csv(base)}), "application/zip")]),
                         ("plusieurs fichiers", [("s1.csv", csv(frame("2024-01-01", "2024-04-30")), "text/csv"),
                                                 ("s2.csv", csv(frame("2024-05-01", "2024-07-31")), "text/csv")])):
        sid = space(f"Recette L10 {label}")
        imp, chk = guided(sid, files)
        ok = chk is not None and chk.get("status") == "ready"
        r = publish(sid, imp, chk) if ok else None
        check(f"L10 guidé {label} : publié, quantités exactes", ok and r.status_code == 200
              and qsum(sid) == float(base["Quantité"].sum()), getattr(imp, "text", "")[:200] if not ok else
              (r.text[:160] if r is not None else ""))

    # --- (ii) Data -> ML : entraînement réel, autorisation par version ------------------------------
    sm = space("Recette L10 ML")
    imp, chk = guided(sm, [("ventes.csv", csv(frame("2023-01-01", "2024-06-30")), "text/csv")])
    r = publish(sm, imp, chk) if chk else None
    check("L10 ML 1-3 : espace, import guidé, contrôle et publication", r is not None and r.status_code == 200
          and r.json()["training_consent"]["granted"] is False, r.text[:200] if r is not None else imp)
    v1 = current(sm)
    r = a.post(f"/api/spaces/{sm}/train")
    check("L10 ML 4-5 : entraînement sans autorisation refusé", r.status_code == 409
          and r.json()["detail"]["code"] == "training_consent_required", r.text[:160])
    r = a.put(f"/api/spaces/{sm}/exclusions", json={"keys": ["M2 / A2"]})
    check("L10 ML : sélection personnalisée enregistrée (série exclue)", r.status_code == 200, r.text[:160])
    r = a.post(f"/api/spaces/{sm}/training-consent", json={"dataset_version_id": v1, "confirm": True})
    check("L10 ML 6 : autorisation explicite pour la version publiée", r.status_code == 200
          and r.json()["granted"] is True, r.text[:160])
    r = a.post(f"/api/spaces/{sm}/train")
    check("L10 ML 7 : entraînement mis en file", r.status_code == 202, r.text[:160])
    deadline, state = time.time() + 1200, None
    while r.status_code == 202 and time.time() < deadline:
        state = a.get(f"/api/spaces/{sm}/job").json().get("state")
        if state in ("done", "failed", "cancelled", "interrupted"):
            break
        time.sleep(3)
    runs = sorted((get_workspace(sm).path / "runs").glob("*/run.json"))
    run = json.loads(runs[-1].read_text(encoding="utf-8")) if runs else {}
    check("L10 ML 8-9 : entraînement réel terminé, modèle publié et lié à la version autorisée",
          state == "done" and run.get("dataset_version_id") == v1, f"{state} {run.get('dataset_version_id')}")
    dash = a.get(f"/api/spaces/{sm}/dashboard")
    fc = a.get(f"/api/spaces/{sm}/forecasts")
    check("L10 ML 10 : prévisions générées", dash.status_code == 200 and fc.status_code == 200
          and len(fc.text) > 200, f"{dash.status_code} {fc.status_code}")
    perf = a.get(f"/api/spaces/{sm}/performance")
    check("L10 ML 11 : rapports disponibles (performance, qualité)", perf.status_code == 200
          and a.get(f"/api/spaces/{sm}/quality").status_code == 200, perf.status_code)
    imp, chk = guided(sm, [("juillet.csv", csv(frame("2024-07-01", "2024-07-31")), "text/csv")])
    r = publish(sm, imp, chk) if chk else None
    v2 = current(sm)
    check("L10 ML 12 : nouvelle période importée (nouvelle version)", r is not None and r.status_code == 200
          and v2 != v1 and chk.get("mode") == "append", r.text[:160] if r is not None else imp)
    st = a.get(f"/api/spaces/{sm}/versions").json()
    check("L10 ML 13 : modèle précédent toujours consultable, lié à v1",
          a.get(f"/api/spaces/{sm}/dashboard").status_code == 200 and st["model_status"]["state"] == "different"
          and any(x.get("models") for x in st["versions"] if not x.get("current")), st.get("model_status"))
    cs = a.get(f"/api/spaces/{sm}/training-consent").json()
    r = a.post(f"/api/spaces/{sm}/train")
    check("L10 ML 14 : la nouvelle version exige une autorisation distincte", cs["dataset_version_id"] == v2
          and cs["granted"] is False and r.status_code == 409, r.text[:160])
    q = a.get(f"/api/spaces/{sm}/quality").json()
    check("L10 ML : sélection personnalisée conservée après le nouvel import", "M2 / A2" in (q.get("excluded") or []),
          q.get("excluded"))
    check("L10 ML : un refus d'entraînement n'a rien écrit dans l'audit des versions",
          [e["type"] for e in versions.audit_events(get_workspace(sm).path)].count("training_consent_granted") == 1)


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        run(int(sys.argv[2]))
