"""Préparation des scénarios synthétiques de la recette M06-L07 (univers Prévoir) sur l'instance QA isolée (jamais
le port 8000 ni workspaces/). Idempotent : un espace qui a déjà des données n'est ni recréé ni réimporté. Données
fabriquées par une graine fixe d'INTERFACE (6407, hors des graines scientifiques réservées ou consommées), aucune
donnée personnelle. Rien n'est forcé côté modèle : le modèle retenu, les replis et les abstentions sont ceux que
produit le moteur M04 inchangé, et la recette les rapporte tels quels.

  python tests/e2e/setup_m06_l07.py <port> <creds.json> [--train]

Espace « Recette L07 promotions et replis » (organisation A) :
  - M1, M2 × P1..P4 du 2025-02-01 au 2025-08-21, colonne Promotion (jours de promotion avec hausse des ventes) ;
  - P5 dans M1 seulement depuis le 2025-08-12 (historique court : repli attendu) ;
  - P6 complet dans M1, dans M2 seulement depuis le 2025-08-19 (même produit dans un autre magasin) ;
  - P7 dans M2 seulement, deux jours sans vente (aucune référence : abstention possible) ;
`--train` : autorise puis lance l'entraînement (worker de file requis), puis dépose un plan de promotions pour
P1 et P2 sur des jours à venir.
"""
import io
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PORT, CREDS = sys.argv[1], Path(sys.argv[2])
TRAIN = "--train" in sys.argv
SEED = 6407
NAME = "Recette L07 promotions et replis"
creds = json.loads(CREDS.read_text(encoding="utf-8"))


def client(tag):
    c = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=300)
    r = c.post("/api/auth/login", json={"email": creds[tag]["email"], "password": creds[tag]["password"]})
    r.raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


a = client("a")


def space(name):
    for s in a.get("/api/spaces").json():
        if s["name"] == name:
            return s["id"]
    r = a.post("/api/spaces", json={"name": name, "organization_id": creds["a"]["org"]})
    assert r.status_code == 201, r.text[:300]
    return r.json()["id"]


def guided(sid, df):
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    d = a.post(f"/api/spaces/{sid}/imports", files={"file": ("ventes.csv", buf, "text/csv")})
    assert d.status_code == 201, d.text[:400]
    imp, up = d.json()["import"], d.json()["upload"]
    m = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping", json={"mapping": up["mapping"], "revision": imp["revision"]})
    assert m.status_code == 200, m.text[:400]
    body = {"missing_days": "unknown", "holidays": "none", "revision": m.json()["import"]["revision"]}
    c = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/check", json=body)
    if c.status_code != 200:
        return {"status": c.status_code, "detail": c.json().get("detail"), "mapping": up["mapping"]}
    imp, chk = c.json()["import"], c.json()["check"]
    p = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/publish", json={"plan": chk["plan"], "confirm": True, "revision": imp["revision"]})
    assert p.status_code == 200, p.text[:400]
    return {"status": 200, "mapping": up["mapping"]}


def train(sid):
    vid = a.get(f"/api/spaces/{sid}/versions").json().get("current")
    a.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": vid, "confirm": True})
    r = a.post(f"/api/spaces/{sid}/train")
    if r.status_code != 202:
        return f"refus {r.status_code} {r.text[:200]}"
    t0 = time.time()
    while time.time() - t0 < 1500:
        st = a.get(f"/api/spaces/{sid}/job").json()
        if st.get("state") in ("done", "failed", "cancelled", "interrupted"):
            return st.get("state") + (f" : {st.get('error')}" if st.get("error") else "")
        time.sleep(4)
    return "délai dépassé"


def frame():
    rng = np.random.default_rng(SEED)
    rows = []
    days = pd.date_range("2025-02-01", "2025-08-21")

    def add(d, s, p, base, promo_rate=0.0):
        promo = int(promo_rate > 0 and rng.random() < promo_rate)
        lam = base * (1 + 0.35 * (d.dayofweek >= 5)) * (1.8 if promo else 1.0)
        rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": int(rng.poisson(lam)),
                     "Promotion": promo, "Unité": "pièce"})
    for d in days:
        for s in ("M1", "M2"):
            for p, base in (("P1", 9), ("P2", 6), ("P3", 4), ("P4", 12)):
                add(d, s, p, base, promo_rate=0.12 if p != "P4" else 0.0)
        if d >= pd.Timestamp("2025-08-12"):
            add(d, "M1", "P5", 5)
        add(d, "M1", "P6", 7)
        if d >= pd.Timestamp("2025-08-19"):
            add(d, "M2", "P6", 7)
        if d >= pd.Timestamp("2025-08-20"):
            rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": "M2", "Article": "P7", "Quantité": 0,
                         "Promotion": 0, "Unité": "pièce"})
    return pd.DataFrame(rows)


out = {}
sid = space(NAME)
if not a.get(f"/api/spaces/{sid}").json().get("has_data"):
    out["import"] = guided(sid, frame())
out["space"] = sid
if TRAIN:
    s = a.get(f"/api/spaces/{sid}").json()
    out["train"] = "déjà entraîné" if s.get("run") else train(sid)
    print("entraînement :", out["train"], flush=True)
    plan = a.get(f"/api/spaces/{sid}/plan").json()
    out["plannable"] = plan.get("plannable")
    if not plan.get("sources") and "on_promo" in (plan.get("plannable") or []):
        csv = "produit;magasin;debut;fin;promotion\nP1;M1;25/08/2025;28/08/2025;oui\nP2;;30/08/2025;01/09/2025;oui\n"
        r = a.post(f"/api/spaces/{sid}/plan", files={"file": ("plan.csv", io.BytesIO(("\ufeff" + csv).encode("utf-8")), "text/csv")})
        out["plan"] = {"status": r.status_code, "applied": (r.json().get("plan") or {}).get("applied") if r.status_code == 200 else r.text[:300]}
    ov = a.get(f"/api/spaces/{sid}/forecasts/overview", params={"horizon": 14}).json()
    out["observed"] = {"model": ov["context"]["model"]["selected"], "promotions_used": ov["context"]["plan"]["promotions_used"],
                       "series": ov["kpis"]["series"], "abstained": [x["key"] for x in ov.get("abstained", [])],
                       "review": {g["id"]: g["count"] for g in ov["review"]["groups"]}, "events": len(ov.get("events") or [])}
print(json.dumps(out, ensure_ascii=False, indent=1))
