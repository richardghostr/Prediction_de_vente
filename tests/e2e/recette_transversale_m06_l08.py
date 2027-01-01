"""Recette transversale M06-L08 (§19) : de l'espace vide à la fiche de stock, sur l'instance QA isolée, avec UN
entraînement réel borné (worker de file requis). Rien n'est forcé : le modèle retenu et les niveaux de recommandation
(A/B/C) sont ceux que produisent M04 et M05 inchangés ; la recette les rapporte tels quels. Graine d'interface 6408.

  python tests/e2e/recette_transversale_m06_l08.py <port> <creds.json> <rapport.json> [--tag t1]
"""
import csv
import io
import json
import sys
import time
from collections import Counter
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "t1"
ROOT = Path(__file__).resolve().parents[2]
EX = ROOT / "src" / "web" / "assets" / "exemples"
creds = json.loads(CREDS.read_text(encoding="utf-8"))
steps = []
a = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=900)
a.post("/api/auth/login", json={"email": creds["a"]["email"], "password": creds["a"]["password"]}).raise_for_status()
a.headers["X-CSRF-Token"] = a.cookies.get("horizon_csrf")


def step(n, label, ok, detail=""):
    steps.append({"etape": n, "label": label, "ok": bool(ok), "detail": detail if isinstance(detail, (dict, list)) else str(detail)[:400]})
    print(("OK " if ok else "KO ") + f"{n:02d} {label}" + (f" — {str(detail)[:160]}" if detail != "" else ""))


def imp_step(sid, iid, name, **body):
    return a.post(f"/api/spaces/{sid}/imports/{iid}/{name}", json=body)


def guided(sid, name, data):
    d = a.post(f"/api/spaces/{sid}/imports", files={"file": (name, data, "text/csv")})
    assert d.status_code == 201, d.text[:300]
    imp, up = d.json()["import"], d.json()["upload"]
    m = imp_step(sid, imp["id"], "mapping", mapping=up["mapping"], revision=imp["revision"])
    c = imp_step(sid, imp["id"], "check", missing_days="unknown", holidays="none", revision=m.json()["import"]["revision"])
    chk = c.json()
    det = a.get(f"/api/spaces/{sid}/imports/{imp['id']}").json()
    p = imp_step(sid, imp["id"], "publish", plan=det["check"]["plan"], confirm=True, revision=det["import"]["revision"])
    return up, chk, p


def main():
    name = f"Recette L08 transversale {TAG}"
    r = a.post("/api/spaces", json={"name": name, "organization_id": creds["a"]["org"]})
    step(1, "création d'un espace neuf", r.status_code == 201, r.status_code)
    sid = r.json()["id"]
    o = a.get(f"/api/spaces/{sid}/data/overview").json()
    step(2, "première utilisation : aucune donnée, action unique « importer les ventes »",
         o["sales"]["status"] != "present" and o["next_actions"][0]["id"] == "importer_ventes")
    demo = a.get("/assets/exemples/ventes_demo_200_jours.csv")
    step(3, "modèle de fichier de démonstration téléchargé", demo.status_code == 200 and b"date" in demo.content[:40].lower(), len(demo.content))
    up, chk, p = guided(sid, "ventes_demo_200_jours.csv", demo.content)
    step(4, "dépôt : colonnes reconnues (date, produit, quantité)",
         all(up["mapping"].get(k) for k in ("date", "product_id", "quantity")), {k: up["mapping"].get(k) for k in ("date", "product_id", "quantity", "store_id", "price")})
    step(5, "contrôle : rapport de qualité compté, aucune décision prise d'office",
         chk["check"].get("data_quality", {}).get("counts", {}).get("received", 0) > 0, chk["import"]["state"])
    step(6, "publication confirmée", p.status_code == 200, p.status_code)
    o = a.get(f"/api/spaces/{sid}/data/overview").json()
    step(7, "vue d'ensemble : ventes présentes, autorisation non donnée, aucun modèle",
         o["sales"]["status"] == "present" and not o["consent"]["granted"] and not o["model"]["present"],
         {"series": o["sales"]["n_series"], "periode": o["sales"]["period"]})
    an = a.get(f"/api/spaces/{sid}/analytics/sales")
    step(8, "analyses des ventes lisibles sur la nouvelle version", an.status_code == 200, an.status_code)
    tr = a.post(f"/api/spaces/{sid}/train")
    step(9, "entraînement refusé sans autorisation", tr.status_code in (403, 409, 422), tr.status_code)
    vid = o["version"]["active"]
    g = a.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": vid, "confirm": True})
    step(10, "autorisation explicite pour CETTE version", g.status_code == 200, g.status_code)
    t0 = time.time()
    tr = a.post(f"/api/spaces/{sid}/train")
    ok = tr.status_code == 202
    state = None
    while ok and time.time() - t0 < 1500:
        j = a.get(f"/api/spaces/{sid}/job")
        state = (j.json() or {}).get("state") if j.status_code == 200 else None
        if state in ("done", "succeeded", "failed", "cancelled", "error"):
            break
        time.sleep(5)
    o = a.get(f"/api/spaces/{sid}/data/overview").json()
    step(11, "entraînement réel borné terminé (file + worker)", o["model"]["present"],
         {"etat": state, "duree_s": round(time.time() - t0), "modele": o["model"].get("selected")})
    fo = a.get(f"/api/spaces/{sid}/forecasts/overview", params={"horizon": 14})
    ctx = fo.json().get("context", {}) if fo.status_code == 200 else {}
    step(12, "prévisions servies à 14 jours ; horizon d'entraînement publié, abstentions rapportées",
         fo.status_code == 200 and ctx.get("evaluated_horizon") is not None,
         {"horizon_entrainement": ctx.get("evaluated_horizon"), "abstentions": len(fo.json().get("abstained") or []) if fo.status_code == 200 else None})
    for kind, f in (("stock_snapshot", "inventaire_releves.csv"), ("purchase_order_line", "commandes_fournisseur.csv"),
                    ("lead_time", "delais_fournisseur.csv"), ("order_constraint", "contraintes_commande.csv")):
        pv = a.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": kind},
                    files={"file": (f, (EX / f).read_bytes(), "text/csv")})
        if pv.status_code == 200:
            pj = pv.json()
            a.post(f"/api/spaces/{sid}/inventory/imports/publish", json={"upload_id": pj["upload_id"],
                   "mapping": {x["column"]: x["field"] for x in pj.get("proposal", [])}, "constants": {}, "known_at": None})
    batches = a.get(f"/api/spaces/{sid}/inventory/imports").json().get("batches", [])
    step(13, "informations de stock importées par la chaîne M05 (aperçu puis publication)", len(batches) >= 3,
         Counter(b["table"] for b in batches))
    refused = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    # réglages de commande déclarés explicitement (aucun réglage n'est supposé par M05)
    st = a.put(f"/api/spaces/{sid}/inventory/settings", json={"review": "continue", "stock_mode": "ventes_perdues",
                                                               "review_weekday": None, "review_period_days": None})
    rc = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    rec = a.get(f"/api/spaces/{sid}/inventory/recommendations")
    its = a.get(f"/api/spaces/{sid}/inventory/items", params={"size": 200})
    items = its.json().get("rows", []) if its.status_code == 200 else []
    levels = Counter(str(x.get("level")) for x in items)
    step(14, "recommandations calculées sur demande explicite ; niveaux rapportés tels quels (aucun A forcé)",
         refused.status_code == 409 and st.status_code == 200 and rc.status_code in (200, 202) and rec.status_code == 200,
         {"sans_reglages": refused.status_code, "reglages": st.status_code, "calcul": rc.status_code, "niveaux": dict(levels), "n": len(items)})
    first = items[:1]
    if first:
        s, pr = first[0]["store_id"], first[0]["product_id"]
        card = a.get(f"/api/spaces/{sid}/inventory/items/{s}/{pr}")
        step(15, "fiche de stock lisible (lien de retour porté par l'URL)", card.status_code == 200, f"{s}|{pr}")
    else:
        step(15, "fiche de stock lisible", False, its.status_code)
    fr = a.post(f"/api/spaces/{sid}/fill", params={"horizon": 7},
                files={"file": ("achats.csv", "Produit;Magasin;Commande\nP01;M1;\n".encode("utf-8"), "text/csv")})
    refused = [c for f in (fr.json().get("files", []) if fr.status_code == 200 else []) for c in f.get("refused_order_columns", [])]
    step(16, "Compléter un fichier : colonne « Commande » jamais remplie (STK-09)", refused == ["Commande"], (fr.status_code, refused))
    body = demo.content.decode("utf-8-sig").splitlines()
    head, last = body[0], body[-1].split(";")
    more = [head] + body[1:]
    d0 = pd.Timestamp(last[0])
    for k in range(1, 4):
        for line in body[-8:]:
            c = line.split(";")
            c[0] = (d0 + pd.Timedelta(days=k)).strftime("%Y-%m-%d")
            more.append(";".join(c))
    _, _, p2 = guided(sid, "ventes_demo_200_jours.csv", ("\n".join(more) + "\n").encode("utf-8"))
    o2 = a.get(f"/api/spaces/{sid}/data/overview").json()
    step(17, "nouvelle version : autorisation redemandée, modèle signalé sur une version antérieure, historique conservé",
         p2.status_code == 200 and not o2["consent"]["granted"] and o2["version"]["model"]["state"] == "different"
         and o2["version"]["count"] >= 2, {"publication": p2.status_code, "modele": o2["version"]["model"], "versions": o2["version"]["count"]})
    OUT.write_text(json.dumps({"ok": sum(s["ok"] for s in steps), "total": len(steps), "espace": sid, "etapes": steps},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(s['ok'] for s in steps)}/{len(steps)}")


main()
