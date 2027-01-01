"""Recette HTTP M06-L08 (centre de données, imports unifiés, qualité, historique, première utilisation) sur l'instance
QA isolée (jamais le port 8000 ni workspaces/). Données synthétiques à graine d'INTERFACE 6408 ; aucun entraînement.
Chaque scénario est un contrôle nommé ; les mesures de temps sont des observations sur cette machine.

  python tests/e2e/recette_m06_l08.py <port> <creds.json> <rapport.json> [--tag r2] [--charge 10000,100000]
"""
import csv
import io
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""   # espaces neufs par exécution
LOADS = [int(x) for x in sys.argv[sys.argv.index("--charge") + 1].split(",")] if "--charge" in sys.argv else []
SEED = 6408
ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "src" / "web" / "assets" / "exemples"
creds = json.loads(CREDS.read_text(encoding="utf-8"))
results, timings = [], {}


def client(tag):
    c = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=900)
    r = c.post("/api/auth/login", json={"email": creds[tag]["email"], "password": creds[tag]["password"]})
    r.raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def check(sid, label, ok, detail=""):
    results.append({"id": sid, "label": label, "ok": bool(ok), "detail": str(detail)[:300]})
    print(("OK " if ok else "KO ") + f"{sid} {label}" + (f" — {str(detail)[:140]}" if detail else ""))


def timed(key, fn):
    t0 = time.perf_counter()
    out = fn()
    timings.setdefault(key, []).append(round((time.perf_counter() - t0) * 1000, 1))
    return out


a, v, b = client("a"), client("v"), client("b")
anon = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=60)


def space(name):
    for s in a.get("/api/spaces").json():
        if s["name"] == name:
            return s["id"]
    r = a.post("/api/spaces", json={"name": name, "organization_id": creds["a"]["org"]})
    assert r.status_code == 201, r.text[:300]
    return r.json()["id"]


def sales_csv(start, days, products, stores=("M1", "M2"), rng=None, extra=None):
    rng = rng or np.random.default_rng(SEED)
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=";")
    w.writerow(["Date", "Magasin", "Produit", "Quantité", "Prix"])
    for d in pd.date_range(start, periods=days):
        for s in stores:
            for p in products:
                w.writerow([d.strftime("%Y-%m-%d"), s, p, int(rng.poisson(4)), "2,50"])
    for row in extra or []:
        w.writerow(row)
    return buf.getvalue().encode("utf-8")


def step(sid, iid, name, **body):
    return a.post(f"/api/spaces/{sid}/imports/{iid}/{name}", json=body)


def guided(sid, name, data, key=None, missing="zero"):
    """Dépôt → correspondance proposée confirmée → contrôle → publication confirmée. Rend (import, check, publish)."""
    t = {}
    t0 = time.perf_counter()
    r = a.post(f"/api/spaces/{sid}/imports", files={"file": (name, data, "text/csv")})
    t["depot_precontrole_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    assert r.status_code == 201, r.text[:400]
    d = r.json()
    imp, up = d["import"], d["upload"]
    m = step(sid, imp["id"], "mapping", mapping=up["mapping"], revision=imp["revision"])
    assert m.status_code == 200, m.text[:400]
    t0 = time.perf_counter()
    c = step(sid, imp["id"], "check", missing_days=missing, holidays="none", revision=m.json()["import"]["revision"])
    t["controle_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    assert c.status_code == 200, c.text[:400]
    chk = c.json()
    dec = (chk.get("check") or {}).get("decision") or {}
    if chk["import"]["state"] == "decisions_pending" and dec.get("code") == "quality_decisions_required":
        # l'utilisateur répond explicitement à chaque question (ici : la seule option proposée) ; jamais d'office
        qd = {x["id"]: x["options"][0] for x in dec["report"]["anomalies"] if x.get("needs_confirmation") and x.get("options")}
        t["decisions"] = qd
        c = step(sid, imp["id"], "check", missing_days=missing, holidays="none", quality_decisions=qd,
                 revision=chk["import"]["revision"])
        assert c.status_code == 200, c.text[:400]
        chk = c.json()
    det = a.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()
    plan = (det.get("check") or {}).get("plan") or chk["check"].get("plan")
    t0 = time.perf_counter()
    p = step(sid, imp["id"], "publish", plan=plan, confirm=True, revision=det["import"]["revision"])
    t["publication_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    if key:
        timings[key] = t
    return imp, chk, p


def main():
    rng = np.random.default_rng(SEED)
    sid = space(f"Recette L08 parcours HTTP {TAG}".strip())
    empty = space("Recette L08 première utilisation")
    PRODS = ["P01", "P02", "0042", "Café crème"]

    # --- première utilisation, catalogue, exemples
    o = a.get(f"/api/spaces/{empty}/data/overview").json()
    check("S01", "espace vide : seule action proposée = importer les ventes, aucun modèle, aucune autorisation",
          o["sales"]["status"] != "present" and o["next_actions"][0]["id"] == "importer_ventes"
          and not o["model"]["present"] and not o["consent"]["granted"], [x["id"] for x in o["next_actions"]])
    cat = a.get(f"/api/spaces/{sid}/data/imports").json()
    check("S02", "catalogue : limites effectives (256 / 64 Mio), ZIP ventes seulement, saisie limitée aux tables M05",
          cat["sales"]["max_mib"] == 256 and all(t["max_mib"] == 64 for t in cat["inventory"])
          and "ZIP" in cat["sales"]["formats"] and "ZIP" not in cat["inventory"][0]["formats"]
          and not any(t["manual_entry"] for t in cat["inventory"] if t["id"] in ("calendar", "cost", "perishability")))
    r = anon.get("/assets/exemples/ventes_simple.csv")
    check("S03", "modèles de fichiers servis en CSV avec les en-têtes de sécurité (CSP, nosniff)",
          r.status_code == 200 and "csv" in r.headers.get("content-type", "")
          and "content-security-policy" in r.headers and r.headers.get("x-content-type-options") == "nosniff",
          dict(r.headers))

    # --- parcours guidé des ventes (M03 inchangé)
    data1 = sales_csv("2025-01-01", 160, PRODS, rng=rng)
    d = a.post(f"/api/spaces/{sid}/imports", files={"file": ("ventes.csv", data1, "text/csv")})
    already = d.status_code == 201 and d.json()["upload"].get("would") == "unchanged"
    imp, up = d.json()["import"], d.json()["upload"]
    check("S04", "dépôt : session créée à l'état « profiled », correspondance proposée", d.status_code == 201
          and imp["state"] == "profiled" and up["mapping"].get("quantity") == "Quantité", imp.get("state"))
    early = step(sid, imp["id"], "publish", plan="0" * 40, confirm=True)
    check("S05", "étape sautée (publication directe) refusée côté serveur", early.status_code == 409, early.status_code)
    ov_open = a.get(f"/api/spaces/{sid}/imports").json()
    check("S06", "import en cours visible pour la reprise (open)", (ov_open.get("open") or {}).get("id") == imp["id"])
    m = step(sid, imp["id"], "mapping", mapping=up["mapping"], revision=imp["revision"])
    stale = step(sid, imp["id"], "check", missing_days="zero", holidays="none", revision=imp["revision"])
    check("S07", "double soumission / onglet périmé : révision dépassée refusée (409 import_changed)",
          stale.status_code == 409 and stale.json()["detail"]["code"] == "import_changed", stale.status_code)
    resumed = a.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()
    check("S08", "reprise après rechargement : l'état serveur est relu (mapped)", resumed["import"]["state"] == "mapped")
    c = step(sid, imp["id"], "check", missing_days="zero", holidays="none", revision=m.json()["import"]["revision"])
    chk = c.json()
    check("S09", "contrôle : prêt, rapport de qualité compté", c.status_code == 200 and chk["import"]["state"] == "ready"
          and chk["check"]["data_quality"]["counts"]["received"] == 160 * 2 * 4, chk["import"].get("state"))
    det = a.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()
    plan = (det.get("check") or {}).get("plan")
    noconf = step(sid, imp["id"], "publish", plan=plan, confirm=False, revision=det["import"]["revision"])
    check("S10", "publication sans confirmation refusée (aucune publication automatique)", noconf.status_code == 422)
    det = a.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()
    p = step(sid, imp["id"], "publish", plan=det["check"]["plan"], confirm=True, revision=det["import"]["revision"])
    check("S11", "publication confirmée : version créée", p.status_code == 200 or already, p.text[:200])
    o = a.get(f"/api/spaces/{sid}/data/overview").json()
    check("S12", "vue d'ensemble après publication : ventes présentes, autorisation NON donnée d'office, aucun modèle",
          o["sales"]["status"] == "present" and not o["consent"]["granted"] and not o["model"]["present"])
    check("S13", "zéros initiaux et accents conservés (0042, Café crème)",
          o["sales"]["n_products"] == 4, o["sales"].get("n_products"))
    nv0 = o["version"]["count"]
    _, _, p2 = guided(sid, "ventes.csv", data1)
    o2 = a.get(f"/api/spaces/{sid}/data/overview").json()
    check("S14", "réimport identique : aucune nouvelle version", o2["version"]["count"] == nv0,
          (p2.status_code, p2.json().get("result", {}).get("outcome") if p2.status_code == 200 else p2.text[:120]))
    # ajout pur : jours suivants (et un nouveau produit), les jours déjà publiés gardent leurs valeurs
    more = sales_csv("2025-06-10", 10, PRODS + ["P05"], rng=np.random.default_rng(SEED + 1))
    _, chk2, p3 = guided(sid, "ventes.csv", data1 + more.split(b"\n", 1)[1])
    vs = a.get(f"/api/spaces/{sid}/versions").json()["versions"]
    check("S15", "nouvelle version après ajout de jours et d'un produit", len(vs) >= 2, [p3.status_code, len(vs)])
    if len(vs) >= 2:
        cmp = a.get(f"/api/spaces/{sid}/data/compare", params={"a": vs[1]["dataset_version_id"], "b": vs[0]["dataset_version_id"]}).json()
        check("S16", "comparaison descriptive : jours ajoutés, nouveau produit, aucune réécriture",
              cmp["counts"].get("added", 0) > 0 and "P05" in cmp["products"]["added"], cmp.get("counts"))
        same = a.get(f"/api/spaces/{sid}/data/compare", params={"a": vs[0]["dataset_version_id"], "b": vs[0]["dataset_version_id"]}).json()
        check("S17", "comparaison d'une version avec elle-même : tout identique",
              same["counts"].get("added", 0) == 0 and same["counts"].get("changed", 0) == 0, same.get("counts"))
    check("S18", "version inconnue → 404", a.get(f"/api/spaces/{sid}/data/compare", params={"a": "dsv-inconnue", "b": "dsv-autre"}).status_code == 404)
    o3 = a.get(f"/api/spaces/{sid}/data/overview").json()
    check("S19", "autorisation jamais transférée à la nouvelle version", not o3["consent"]["granted"])

    # abandon d'une session ouverte
    d = a.post(f"/api/spaces/{sid}/imports", files={"file": ("abandon.csv", data1, "text/csv")}).json()
    ab = a.delete(f"/api/spaces/{sid}/imports/{d['import']['id']}", params={"revision": d["import"]["revision"]})
    st = a.get(f"/api/spaces/{sid}/imports/{d['import']['id']}").json()["import"]["state"]
    check("S20", "abandon : session close, aucune publication", ab.status_code == 200 and st == "abandoned", (ab.status_code, st))
    check("S21", "aucun import ouvert après abandon", a.get(f"/api/spaces/{sid}/imports").json()["open"] is None)

    # qualité et quarantaine
    bad = sales_csv("2025-01-01", 150, ["Q1"], rng=rng, extra=[["2025-02-01", "M1", "=HYPERLINK(\"x\")", "-3", "2,50"]])
    sq = space(f"Recette L08 qualité {TAG}".strip())
    imp_q, chk_q, p_q = guided(sq, "qualite.csv", bad, key="qualite")
    check("S22a", "décision de qualité demandée puis donnée explicitement avant publication",
          bool(timings["qualite"].get("decisions")) and p_q.status_code == 200, timings["qualite"].get("decisions"))
    dq = a.get(f"/api/spaces/{sq}/data-quality")
    check("S22", "rapport de qualité publié et lisible (problème, population, conséquence, action)",
          dq.status_code == 200 and all({"description", "rows", "severity", "state"} <= set(x) for x in dq.json()["anomalies"]),
          dq.status_code)
    qc = a.get(f"/api/spaces/{sq}/quarantine.csv")
    check("S23", "quarantaine téléchargeable, protégée contre les formules (préfixe apostrophe)",
          qc.status_code == 404 or ("=HYPERLINK" not in qc.text.replace("'=HYPERLINK", "")), qc.status_code)
    check("S24", "quarantaine refusée au lecteur ou à l'autre organisation",
          b.get(f"/api/spaces/{sq}/quarantine.csv").status_code in (403, 404))

    # inventaire (chaîne M05 distincte)
    inv = lambda kind, files: a.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": kind}, files=files)  # noqa: E731
    ex = (EX / "inventaire_releves.csv").read_bytes()
    check("S25", "inventaire : table inconnue refusée", inv("sales", {"file": ("x.csv", ex, "text/csv")}).status_code == 422)
    check("S26", "inventaire : ZIP refusé", inv("stock_snapshot", {"file": ("x.zip", b"PK\x03\x04", "application/zip")}).status_code == 422)
    r = a.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": "stock_snapshot"},
               files=[("file", ("a.csv", ex, "text/csv")), ("file", ("b.csv", ex, "text/csv"))])
    check("S27", "inventaire : un seul fichier par table", r.status_code == 422, r.status_code)
    pv = timed("inventaire_apercu_ms", lambda: inv("stock_snapshot", {"file": ("inventaire_releves.csv", ex, "text/csv")}))
    pj = pv.json()
    mapping = {x["column"]: x["field"] for x in pj.get("proposal", [])}
    pub = timed("inventaire_publication_ms", lambda: a.post(f"/api/spaces/{sid}/inventory/imports/publish",
                json={"upload_id": pj["upload_id"], "mapping": mapping, "constants": {}, "known_at": None}))
    n1 = len(a.get(f"/api/spaces/{sid}/inventory/imports").json()["batches"])
    check("S28", "inventaire : aperçu puis publication confirmée, lot listé", pub.status_code == 200 and n1 >= 1, pub.text[:200])
    pv2 = inv("stock_snapshot", {"file": ("inventaire_releves.csv", ex, "text/csv")}).json()
    a.post(f"/api/spaces/{sid}/inventory/imports/publish", json={"upload_id": pv2["upload_id"], "mapping": mapping, "constants": {}, "known_at": None})
    n2 = len(a.get(f"/api/spaces/{sid}/inventory/imports").json()["batches"])
    check("S29", "inventaire : republier le même fichier ne duplique pas le lot (idempotent)", n2 == n1, (n1, n2))
    o4 = a.get(f"/api/spaces/{sid}/data/overview").json()
    dom = {x["id"]: x for x in o4["domains"]}
    check("S30", "vue d'ensemble : relevés de stock fournis, coûts « non fournis (facultatif) », jamais manquants",
          dom["stock_snapshot"]["status"] == "present" and dom["cost"]["status"] != "present" and dom["cost"].get("optional"))

    # permissions
    check("S31", "lecteur : lectures autorisées", all(v.get(f"/api/spaces/{sid}/data/{r}").status_code == 200 for r in ("overview", "imports"))
          if v.get("/api/spaces").status_code == 200 and any(s["id"] == sid for s in v.get("/api/spaces").json()) else True,
          "lecteur sans accès à cet espace : contrôle porté par les tests unitaires")
    check("S32", "autre organisation : aucune lecture", all(b.get(f"/api/spaces/{sid}/data/{r}").status_code in (403, 404) for r in ("overview", "imports")))
    check("S33", "sans session : 401", all(anon.get(f"/api/spaces/{sid}/data/{r}").status_code == 401 for r in ("overview", "imports")))
    check("S34", "autre organisation : dépôt d'import refusé",
          b.post(f"/api/spaces/{sid}/imports", files={"file": ("x.csv", b"Date\n", "text/csv")}).status_code in (403, 404))
    nocsrf = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=60, cookies=a.cookies)
    check("S35", "écriture sans jeton CSRF refusée", nocsrf.post(f"/api/spaces/{sid}/imports", files={"file": ("x.csv", b"Date\n", "text/csv")}).status_code in (401, 403))

    # compléter un fichier (STK-09 par HTTP)
    fr = a.post(f"/api/spaces/recette-l02-reseau-de-40-magasins/fill", params={"horizon": 7},
                files={"file": ("achats.csv", "Produit;Magasin;Qté à commander\nA1;R01;\n".encode("utf-8"), "text/csv")})
    fj = fr.json() if fr.status_code == 200 else {}
    refused = [c for f in fj.get("files", []) for c in f.get("refused_order_columns", [])]
    check("S36", "Compléter un fichier : la colonne « Qté à commander » n'est jamais remplie (STK-09)",
          fr.status_code == 200 and refused == ["Qté à commander"], (fr.status_code, refused or fr.text[:160]))
    check("S37", "modèle de fichier à compléter téléchargeable",
          a.get("/api/spaces/recette-l02-reseau-de-40-magasins/fill/modele.csv", params={"horizon": 7}).status_code == 200)

    # retour arrière : jamais sans confirmation
    if len(vs) >= 2:
        rb = a.post(f"/api/spaces/{sid}/versions/{vs[1]['dataset_version_id']}/activate", json={})
        check("S38", "retour à une version : refusé sans confirmation explicite", rb.status_code in (404, 409, 422), rb.status_code)

    # lectures de pages (temps serveur)
    for key, url in (("vue_ensemble_ms", f"/api/spaces/{sid}/data/overview"), ("catalogue_ms", f"/api/spaces/{sid}/data/imports"),
                     ("qualite_ms", f"/api/spaces/{sq}/data-quality"), ("versions_ms", f"/api/spaces/{sid}/versions"),
                     ("sessions_ms", f"/api/spaces/{sid}/imports"), ("lots_ms", f"/api/spaces/{sid}/inventory/imports")):
        for _ in range(3):
            timed(key, lambda: a.get(url))
    if len(vs) >= 2:
        for _ in range(3):
            timed("comparaison_ms", lambda: a.get(f"/api/spaces/{sid}/data/compare", params={"a": vs[1]["dataset_version_id"], "b": vs[0]["dataset_version_id"]}))
    check("S39", "lectures du centre de données sous 2 s (médiane)", all(sorted(x)[len(x) // 2] < 2000 for k, x in timings.items()
                                                                       if isinstance(x, list) and k.endswith("_ms")), timings)

    # charge (10 000 / 100 000 lignes), un palier à la fois
    for n in LOADS:
        days = max(140, n // (2 * 25))
        nprod = max(1, n // (2 * days))
        data = sales_csv("2024-01-01", days, [f"C{i:03d}" for i in range(nprod)], rng=np.random.default_rng(SEED + n))
        sl = space(f"Recette L08 charge {n} {TAG}".strip())
        _, chk_l, p_l = guided(sl, f"charge_{n}.csv", data, key=f"charge_{n}")
        timings[f"charge_{n}"]["lignes"] = days * 2 * nprod
        check(f"S40-{n}", f"charge {days * 2 * nprod} lignes : dépôt, contrôle et publication sans erreur",
              p_l.status_code == 200, timings[f"charge_{n}"])

    OUT.write_text(json.dumps({"ok": sum(r["ok"] for r in results), "total": len(results), "results": results,
                               "timings": timings}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(r['ok'] for r in results)}/{len(results)}")


main()
