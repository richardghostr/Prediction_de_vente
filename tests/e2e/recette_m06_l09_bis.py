"""Recette HTTP M06-L09-BIS (référentiel produits et classifications), sur l'instance QA isolée (jamais l'installation
personnelle). Données synthétiques : le référentiel est GÉNÉRÉ à partir des codes vendus de l'espace de recette (graine
d'interface 6409, hors graines réservées). Aucun entraînement, aucun calcul de recommandation.

Parité : la publication ne change ni la version des ventes (M03), ni les prévisions servies (M04), ni les
recommandations et le journal (M05), ni les nombres des analyses.

  python tests/e2e/recette_m06_l09_bis.py <port> <creds.json> <espace> <rapport.json> [--tag b1]
"""
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import httpx

PORT, CREDS, SPACE, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "b1"
BASE = f"http://127.0.0.1:{PORT}"
SEED = 6409
creds = json.loads(CREDS.read_text(encoding="utf-8"))
steps = []
TREE = {"Produits frais": {"Crèmerie": ["Yaourts", "Laits", "Fromages"], "Boucherie": ["Volaille", "Bœuf"]},
        "Épicerie": {"Épicerie sucrée": ["Biscuits", "Cafés"], "Épicerie salée": ["Pâtes", "Conserves"]},
        "Boissons": {"Eaux": ["Eaux plates", "Eaux gazeuses"], "Jus": ["Jus d'orange"]},
        "Droguerie": {"Entretien": ["Éponges", "Lessives"]}}
BRANDS = ["Laiterie du Val", "Maison Kora", "Ñandú & Fils", "Marque distributeur"]


def client(email=None, password=None):
    c = httpx.Client(base_url=BASE, timeout=300)
    if email:
        r = c.post("/api/auth/login", json={"email": email, "password": password})
        r.raise_for_status()
        c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def step(label, ok, detail=""):
    steps.append({"etape": len(steps) + 1, "label": label, "ok": bool(ok),
                  "detail": detail if isinstance(detail, (dict, list)) else str(detail)[:400]})
    print(("OK " if ok else "KO ") + f"{len(steps):02d} {label}" + (f" — {str(detail)[:180]}" if detail != "" else ""))


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def no_label(o):
    if isinstance(o, dict):
        return {k: no_label(v) for k, v in o.items() if k != "label"}
    if isinstance(o, list):
        return [no_label(v) for v in o]
    return o


def snapshot(c, sid):
    """Lectures M03 / M04 / M05 / journal / analyses (sans libellés) : leur empreinte doit être inchangée."""
    out = {}
    s = c.get(f"/api/spaces/{sid}")
    out["m03_version"] = s.json().get("dataset_version_id") or digest(s.json().get("summary", s.json()))
    for name, path in (("m04_previsions", f"/api/spaces/{sid}/forecasts?horizon=28"),
                       ("m05_recommandations", f"/api/spaces/{sid}/inventory/recommendations"),
                       ("m05_journal", f"/api/spaces/{sid}/inventory/journal")):
        r = c.get(path)
        out[name] = f"{r.status_code}:{digest(no_label(r.json())) if r.status_code == 200 else ''}"
    a = c.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", "measure": "quantity", "size": 200}).json()
    out["analyses"] = digest(no_label({k: a[k] for k in ("kpis", "perimeter", "contributions", "timeseries", "table")}))
    out["dataset_version_id"] = a["dataset_version_id"]
    return out


def all_codes(c, sid):
    codes, page = [], 1
    while True:
        r = c.get(f"/api/spaces/{sid}/catalog", params={"page": page, "size": 200, "status": "all"}).json()
        codes += [x["product_id"] for x in r["rows"] if x["sold"]]
        if page >= r["pages"]:
            return codes, r
        page += 1


def referential(codes):
    rng = random.Random(SEED)
    lines = ["Code article;Désignation;Univers;Rayon;Famille;Marque"]
    flat = [(d, a, f) for d, ais in TREE.items() for a, fams in ais.items() for f in fams]
    chosen = {}
    for code in codes:
        if rng.random() < 0.12:                  # ~12 % des produits vendus restent non classés
            continue
        d, a, f = flat[rng.randrange(len(flat))]
        chosen[code] = (d, a, f)
        lines.append(f"{code};Article {code} — {f.lower()} ({TAG});{d};{a};{f};{BRANDS[rng.randrange(len(BRANDS))]}")
    lines.append("NV-001;Produit jamais vendu;Épicerie;Épicerie salée;Pâtes;Maison Kora")
    lines.append("NV-002;=HYPERLINK(\"x\");Droguerie;Entretien;Éponges;+cmd")
    return "\n".join(lines) + "\n", chosen


def main():
    a = client(creds["a"]["email"], creds["a"]["password"])
    sid = SPACE
    codes, first = all_codes(a, sid)
    step("liste initiale : codes vendus lus (pagination serveur, 200 par page)", len(codes) > 0,
         {"codes_vendus": len(codes), "version": first["version"]})
    s1, s2 = snapshot(a, sid), snapshot(a, sid)
    step("lectures M03/M04/M05/journal/analyses stables entre deux lectures", s1 == s2, s1)
    text, chosen = referential(codes)
    # 1. fichier
    r = a.post(f"/api/spaces/{sid}/catalog/imports", files={"file": (f"referentiel_{TAG}.csv", io.BytesIO(text.encode()), "text/csv")})
    up = r.json()
    props = {p["field"]: p["column"] for p in up.get("proposals", [])}
    step("1. dépôt : colonnes proposées en mots, jamais appliquées d'office", r.status_code == 200 and props.get("product_id") == "Code article"
         and props.get("label") == "Désignation" and props.get("aisle") == "Rayon" and props.get("department") == "Univers", props)
    mapping = {"product_id": "Code article", "label": "Désignation", "department": "Univers", "aisle": "Rayon",
               "family": "Famille", "brand": "Marque"}
    # 2-4. association, vérification, aperçu
    r = a.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview", json={"mapping": mapping, "intent": "update"})
    pv = r.json()
    step("2-4. vérification et aperçu recalculés par le serveur", r.status_code == 200 and pv["blocking"] == 0
         and pv["summary"]["matched_sales"] == len(chosen) and pv["summary"]["not_in_sales"] == 2,
         {k: pv["summary"][k] for k in ("matched_sales", "not_in_sales", "sold_unclassified_after", "added")})
    # 5. publication
    r = a.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/publish",
               json={"mapping": mapping, "intent": "update", "token": pv["token"]})
    v1 = r.json().get("version", {}).get("id") if r.status_code == 200 else None
    step("5. publication explicite : version créée", r.status_code == 200 and r.json()["status"] == "publie", v1)
    after = snapshot(a, sid)
    step("PARITÉ : ventes M03, prévisions M04, recommandations et journal M05, nombres des analyses inchangés", after == s1,
         {"avant": s1, "apres": after})
    # analyses par classification
    base = a.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", "size": 200}).json()
    tot = next(k for k in base["kpis"] if k["id"] == "quantity")["current"]["value"]
    dims = base["data"]["categories"]
    ok_part, parts = True, {}
    for d in ("department", "aisle", "family", "brand"):
        t = a.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", "dimension": d, "size": 200}).json()
        s = sum(x["current"] or 0 for x in t["table"]["rows"])
        parts[d] = [round(s, 6), t["table"]["total"], t["data"]["classification"]["id"] == v1]
        ok_part &= abs(s - tot) <= 1e-6 * max(1, abs(tot)) and t["contributions"]["reconciled"] and parts[d][2]
    step("analyses : chaque classification partitionne le total (non classés compris), version nommée", ok_part and dims == ["department", "aisle", "family", "brand"],
         {"total": tot, "par_dimension": parts})
    aisle = a.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", "dimension": "aisle", "size": 200}).json()
    top = next(x for x in aisle["table"]["rows"] if x["key"] != "__non_classe__")
    fam = a.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", "dimension": "family", "cat_aisle": top["key"], "size": 200}).json()
    step("navigation agrégé → détail : rayon → familles (somme = rayon)",
         abs(sum(x["current"] or 0 for x in fam["table"]["rows"]) - top["current"]) < 1e-6,
         {"rayon": top["key"], "valeur": top["current"], "familles": len(fam["table"]["rows"])})
    # reclassification : la variation suit le produit (même version sur les deux périodes)
    moved = next(c for c in sorted(chosen) if chosen[c][2] != "Cafés")
    old_fam = chosen[moved][2]
    prod = a.get(f"/api/spaces/{sid}/analytics/sales", params={"period": "last28", "dimension": "product", "tq": moved, "size": 200}).json()
    pdelta = next(x for x in prod["table"]["rows"] if x["key"] == moved)["variation"]["abs"] or 0.0

    def fam_delta(version=None):
        p = {"period": "last28", "dimension": "family", "size": 200}
        if version:
            p["catalog_version"] = version
        t = a.get(f"/api/spaces/{sid}/analytics/sales", params=p).json()
        return {x["key"]: (x["variation"]["abs"] if x["variation"] and x["variation"]["abs"] is not None else 0.0) for x in t["table"]["rows"]}
    d1 = fam_delta()
    up2 = a.post(f"/api/spaces/{sid}/catalog/imports", files={"file": ("reclassement.csv", io.BytesIO(f"Code article;Famille\n{moved};Cafés\n".encode()), "text/csv")}).json()
    pv2 = a.post(f"/api/spaces/{sid}/catalog/imports/{up2['upload_id']}/preview", json={"mapping": {"product_id": "Code article", "family": "Famille"}}).json()
    r = a.post(f"/api/spaces/{sid}/catalog/imports/{up2['upload_id']}/publish", json={"mapping": {"product_id": "Code article", "family": "Famille"}, "token": pv2["token"]})
    v2 = r.json()["version"]["id"]
    d2 = fam_delta()
    d1b = fam_delta(v1)
    ok_move = (abs((d2.get("Cafés", 0) - d1.get("Cafés", 0)) - pdelta) < 1e-6
               and abs((d1.get(old_fam, 0) - d2.get(old_fam, 0)) - pdelta) < 1e-6 and d1b == d1)
    step("reclassification A → B : l'écart du produit passe de A à B, aucune variation créée ; ancienne version relisible à l'identique",
         ok_move and pv2["summary"]["reclassified"] == 1, {"produit": moved, "de": old_fam, "vers": "Cafés", "ecart_produit": pdelta})
    # rôles et isolation
    v = client(creds["v"]["email"], creds["v"]["password"])
    rv = [v.get(f"/api/spaces/{sid}/catalog").status_code, v.get(f"/api/spaces/{sid}/catalog/export.csv").status_code,
          v.post(f"/api/spaces/{sid}/catalog/imports", files={"file": ("x.csv", io.BytesIO(b"Code\nA\n"), "text/csv")}).status_code,
          v.post(f"/api/spaces/{sid}/catalog/versions/{v1}/reactivate", json={"expected_current": v2}).status_code]
    b = client(creds["b"]["email"], creds["b"]["password"])
    rb = [b.get(f"/api/spaces/{sid}/catalog").status_code, b.get(f"/api/spaces/{sid}/catalog/product", params={"code": moved}).status_code,
          b.get(f"/api/spaces/{sid}/analytics/sales", params={"dimension": "family"}).status_code]
    step("rôles : lecteur lit, n'exporte pas, n'importe pas, ne réactive pas ; autre organisation : 404", rv == [200, 403, 403, 403] and rb == [404, 404, 404],
         {"lecteur": rv, "autre_organisation": rb})
    raw = client()
    raw.post("/api/auth/login", json={"email": creds["a"]["email"], "password": creds["a"]["password"]})
    rc = raw.post(f"/api/spaces/{sid}/catalog/versions/{v1}/reactivate", json={"expected_current": v2}).status_code
    step("CSRF exigé sur une écriture du référentiel", rc == 403, rc)
    # export protégé et reproductible
    e1 = a.get(f"/api/spaces/{sid}/catalog/export.csv", params={"version": v1})
    e2 = a.get(f"/api/spaces/{sid}/catalog/export.csv", params={"version": v1})
    ok_e = e1.status_code == 200 and e1.text == e2.text and "'=HYPERLINK" in e1.text and ";'+cmd" in e1.text
    step("export : reproductible octet pour octet, formules neutralisées, codes tels quels", ok_e, {"octets": len(e1.content)})
    ax = a.get(f"/api/spaces/{sid}/analytics/sales/export.csv", params={"dimension": "family", "catalog_version": v1})
    step("export d'analyse : version du référentiel nommée", ax.status_code == 200 and v1 in ax.text)
    # fiche produit : aucune écriture, aucun calcul (empreintes M04/M05 inchangées après consultation)
    fiche = a.get(f"/api/spaces/{sid}/catalog/product", params={"code": moved}).json()
    # historique relatif : l'espace peut porter des versions antérieures (recettes précédentes) ; les deux dernières
    # valeurs sont l'ancienne famille puis « Cafés »
    hist = [(h["values"] or {}).get("family") for h in fiche["history"]]
    step("fiche produit : identité, classification, magasins, historique (ancienne famille → Cafés), liens sans calcul",
         fiche["reference"]["family"] == "Cafés" and hist[-2:] == [old_fam, "Cafés"] and fiche["stores"] and snapshot(a, sid) == s1,
         {"magasins": len(fiche["stores"]), "historique": len(fiche["history"])})
    # aperçu périmé, réactivation, historique
    up3 = a.post(f"/api/spaces/{sid}/catalog/imports", files={"file": ("x.csv", io.BytesIO(f"Code article;Marque\n{moved};Autre\n".encode()), "text/csv")}).json()
    pv3 = a.post(f"/api/spaces/{sid}/catalog/imports/{up3['upload_id']}/preview", json={"mapping": {"product_id": "Code article", "brand": "Marque"}}).json()
    r = a.post(f"/api/spaces/{sid}/catalog/versions/{v1}/reactivate", json={"expected_current": v2})
    v3 = r.json().get("version", {}).get("id")
    r2 = a.post(f"/api/spaces/{sid}/catalog/imports/{up3['upload_id']}/publish", json={"mapping": {"product_id": "Code article", "brand": "Marque"}, "token": pv3["token"]})
    h = a.get(f"/api/spaces/{sid}/catalog/history").json()
    step("réactivation = nouvelle version (contenu de v1) ; aperçu antérieur refusé (409 aperçu périmé) ; historique complet",
         r.status_code == 200 and r2.status_code == 409 and r2.json()["detail"]["code"] == "apercu_perime"
         and [x["id"] for x in h["versions"]][:3] == [v3, v2, v1] and fam_delta() == d1,
         {"versions": len(h["versions"])})
    step("PARITÉ finale M03/M04/M05/journal/analyses", snapshot(a, sid) == s1)
    rep = {"tag": TAG, "espace": sid, "etapes": steps, "ok": sum(s["ok"] for s in steps), "total": len(steps)}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{rep['ok']}/{rep['total']} étapes")
    return 0 if rep["ok"] == rep["total"] else 1


if __name__ == "__main__":
    sys.exit(main())
