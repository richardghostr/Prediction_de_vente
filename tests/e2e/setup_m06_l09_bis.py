"""Préparation QA M06-L09-BIS : publie par HTTP (parcours réel en cinq étapes) un référentiel SYNTHÉTIQUE de N
références dans un espace de recette de l'instance isolée. Les codes vendus de l'espace sont classés à 95 % ; le reste
du volume est fait de références jamais vendues (graine d'interface 6409). Jamais sur l'installation personnelle.

  python tests/e2e/setup_m06_l09_bis.py <port> <creds.json> <espace> <N>
"""
import io
import json
import random
import sys
from pathlib import Path

import httpx

PORT, CREDS, SPACE, N = sys.argv[1], Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
creds = json.loads(CREDS.read_text(encoding="utf-8"))
c = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=600)
c.post("/api/auth/login", json={"email": creds["a"]["email"], "password": creds["a"]["password"]}).raise_for_status()
c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
sold, page = [], 1
while True:
    r = c.get(f"/api/spaces/{SPACE}/catalog", params={"page": page, "size": 200, "status": "all"}).json()
    sold += [x["product_id"] for x in r["rows"] if x["sold"]]
    if page >= r["pages"]:
        break
    page += 1
rng = random.Random(6409)
deps = ["Produits frais", "Épicerie", "Boissons", "Droguerie", "Hygiène", "Surgelés"]
lines = ["Code produit;Libellé;Département;Rayon;Famille;Sous-famille;Marque"]
codes = [s for s in sold if rng.random() < 0.95] + [f"R{i:06d}" for i in range(max(0, N - len(sold)))]
for code in codes[:N]:
    d = rng.randrange(len(deps))
    a = d * 4 + rng.randrange(4)
    f = a * 5 + rng.randrange(5)
    lines.append(f"{code};Article {code} — gamme {f % 13};{deps[d]};Rayon {a:02d};Famille {f:03d};Sous-famille {f * 2 + rng.randrange(2):03d};Marque {rng.randrange(250):03d}")
text = "\n".join(lines) + "\n"
_r = c.post(f"/api/spaces/{SPACE}/catalog/imports", files={"file": ("referentiel_volume.csv", io.BytesIO(text.encode()), "text/csv")})
if _r.status_code != 200:
    sys.exit(f"dépôt refusé : {_r.status_code} {_r.text[:400]}")
up = _r.json()
m = {"product_id": "Code produit", "label": "Libellé", "department": "Département", "aisle": "Rayon", "family": "Famille",
     "subfamily": "Sous-famille", "brand": "Marque"}
pv = c.post(f"/api/spaces/{SPACE}/catalog/imports/{up['upload_id']}/preview", json={"mapping": m, "intent": "replace"}).json()
r = c.post(f"/api/spaces/{SPACE}/catalog/imports/{up['upload_id']}/publish",
           json={"mapping": m, "intent": "replace", "token": pv["token"], "confirm_replace": True, "confirm_massive": True})
print(r.status_code, json.dumps({k: pv["summary"][k] for k in ("references_after", "matched_sales", "sold_unclassified_after")}))
