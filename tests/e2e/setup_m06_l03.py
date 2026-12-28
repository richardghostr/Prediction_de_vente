"""Préparation des scénarios synthétiques de la recette M06-L03 sur l'instance QA isolée (jamais le port 8000 ni
workspaces/). Idempotent : un espace qui a déjà des données n'est ni recréé ni réimporté. Données fabriquées par
des graines fixes d'interface (aucune graine scientifique réservée), aucune donnée personnelle.

  python tests/e2e/setup_m06_l03.py <port> <creds.json> [--train]

Espaces créés dans l'organisation A :
  - « Recette L03 historique court » (12 jours)                        -> scénario 4
  - « Recette L03 importé sans entraînement » (90 jours)                -> scénario 3
  - « Recette L03 deux devises » (EUR et XOF, un magasin chacun)        -> scénarios 8 et 10 (modèle obsolète)
  - « Recette L03 intermittents » (ventes rares, longue absence finale) -> scénario 12
  - nom long Unicode et caractères spéciaux (scénario 14)
Organisation C sans espace et son administrateur (scénario 1) : écrits directement dans la base de sécurité QA
(HORIZON_SECURITY_DB doit désigner la base QA).
`--train` : autorise puis lance les entraînements (un à la fois ; worker de file requis), puis ajoute des ventes
récentes à « deux devises » sans réentraîner (modèle obsolète).
"""
import io
import json
import os
import secrets
import sys
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PORT, CREDS = sys.argv[1], Path(sys.argv[2])
TRAIN = "--train" in sys.argv
creds = json.loads(CREDS.read_text(encoding="utf-8"))
UNICODE_NAME = "Boulangerie « Les Délices de l’Étang » — Zoé & Søn, Ærø, 東京店 <b>test</b>"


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


def has_data(sid):
    return a.get(f"/api/spaces/{sid}").json().get("has_data")


def guided(sid, df, mode=None):
    buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
    d = a.post(f"/api/spaces/{sid}/imports", files={"file": ("ventes.csv", buf, "text/csv")})
    assert d.status_code == 201, d.text[:400]
    imp, up = d.json()["import"], d.json()["upload"]
    m = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping", json={"mapping": up["mapping"], "revision": imp["revision"]})
    assert m.status_code == 200, m.text[:400]
    body = {"missing_days": "zero", "holidays": "none", "revision": m.json()["import"]["revision"]}
    if mode:
        body["mode"] = mode
    c = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/check", json=body)
    if c.status_code != 200:
        return {"status": c.status_code, "detail": c.json().get("detail")}

    imp, chk = c.json()["import"], c.json()["check"]
    p = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/publish", json={"plan": chk["plan"], "confirm": True, "revision": imp["revision"]})
    assert p.status_code == 200, p.text[:400]
    return {"status": 200}


def train(sid):
    vid = a.get(f"/api/spaces/{sid}/versions").json().get("current")
    a.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": vid, "confirm": True})
    r = a.post(f"/api/spaces/{sid}/train")
    if r.status_code != 202:
        return f"refus {r.status_code} {r.text[:200]}"
    t0 = time.time()
    while time.time() - t0 < 900:
        st = a.get(f"/api/spaces/{sid}/job").json()
        if st.get("state") in ("done", "failed", "cancelled", "interrupted"):
            return st.get("state") + (f" : {st.get('error')}" if st.get("error") else "")
        time.sleep(3)
    return "délai dépassé"


def frame(start, end, stores, products, seed, unit="pièce", price=None, currency=None, rate=None, gap_from=None):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range(start, end):
        for s in stores:
            for p in products:
                lam = 6 + 3 * (d.dayofweek >= 5)
                q = int(rng.poisson(lam)) if rate is None else (int(rng.poisson(4)) if rng.random() < rate else 0)
                if gap_from is not None and p == products[-1] and d >= pd.Timestamp(gap_from):
                    q = 0
                row = {"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": q, "Unité": unit}
                if price is not None:
                    row["Prix"] = price
                if currency is not None:
                    row["Devise"] = currency[s] if isinstance(currency, dict) else currency
                rows.append(row)
    return pd.DataFrame(rows)


out = {}
sc = space("Recette L03 historique court")
if not has_data(sc):          # refusé au contrôle (moins de 140 jours) : l'espace reste sans données, refus expliqué
    out["court"] = guided(sc, frame("2025-08-10", "2025-08-21", ["M1"], ["P1", "P2"], 6301))
sn = space("Recette L03 importé sans entraînement")
if not has_data(sn):
    guided(sn, frame("2025-03-01", "2025-08-17", ["M1", "M2"], ["P1", "P2"], 6302))
sd = space("Recette L03 deux devises")
if not has_data(sd):
    guided(sd, frame("2025-03-01", "2025-08-10", ["PARIS", "DAKAR"], ["P1", "P2"], 6303, price=2.5,
                     currency={"PARIS": "EUR", "DAKAR": "XOF"}))
si = space("Recette L03 intermittents")
if not has_data(si):
    guided(si, frame("2025-02-01", "2025-08-21", ["M1"], ["R1", "R2", "R3"], 6304, rate=0.2, gap_from="2025-06-20"))
su = space(UNICODE_NAME)
if not has_data(su):
    guided(su, frame("2025-04-01", "2025-08-21", ["Saint-Étienne-du-Rouvray Centre Commercial", "東京駅"],
                     ["Pain <script>alert(1)</script> complet", "Café crème « extra » — nom de produit très long pour éprouver les tableaux"], 6305))
out["spaces"] = {"court": sc, "sans_entrainement": sn, "devises": sd, "intermittents": si, "unicode": su}

# Organisation C sans espace (scénario 1) : base de sécurité QA uniquement
db = os.environ.get("HORIZON_SECURITY_DB", "")
assert "Horizon-QA" in db, "HORIZON_SECURITY_DB doit désigner la base QA"
if "e" not in creds:
    from src.security import auth
    org = auth.create_organization("Synthetic L03 Org C (sans espace)")
    pw = secrets.token_urlsafe(18)
    uid, now = str(uuid.uuid4()), time.time()
    with auth.connection(write=True) as con:
        con.execute("INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) VALUES(?,?,?,?,?,?,?)",
                    (uid, "l03-e@example.invalid", "Synthetic L03 E", auth.hash_password(pw), "active", now, now))
    auth.add_membership(uid, org, "org_admin")
    creds["e"] = {"email": "l03-e@example.invalid", "password": pw, "org": org}
    tmp = CREDS.with_suffix(".tmp")
    tmp.write_text(json.dumps(creds, indent=1), encoding="utf-8")
    os.replace(tmp, CREDS)

if TRAIN:
    out["train"] = {}
    for key, sid in (("devises", sd), ("intermittents", si), ("unicode", su)):
        if a.get(f"/api/spaces/{sid}").json().get("run"):
            out["train"][key] = "déjà entraîné"
            continue
        out["train"][key] = train(sid)
        print(key, out["train"][key], flush=True)
    # modèle obsolète : ventes récentes ajoutées APRÈS l'entraînement, sans réentraîner
    s = a.get(f"/api/spaces/{sd}").json()
    if s.get("data_end") == "2025-08-10":
        guided(sd, frame("2025-08-11", "2025-08-20", ["PARIS", "DAKAR"], ["P1", "P2"], 6306, price=2.5,
                         currency={"PARIS": "EUR", "DAKAR": "XOF"}), mode="append")
    out["devises_freshness"] = a.get(f"/api/spaces/{sd}").json().get("freshness")
print(json.dumps(out, ensure_ascii=False, indent=1))
