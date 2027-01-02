"""Préparation des scénarios synthétiques de la recette M06-L08 (centre de données) sur l'instance QA isolée (jamais
le port 8000 ni workspaces/). Idempotent : un espace déjà préparé n'est pas réimporté. Graine d'INTERFACE 6408 (hors
des graines scientifiques réservées ou consommées), aucune donnée personnelle, aucun entraînement.

  python tests/e2e/setup_m06_l08.py <port> <creds.json>          (variables de qa_env : même WORKSPACES_DIR)

  - « Recette L08 première utilisation » : espace vide (première utilisation) ;
  - « Recette L08 centre de données » : ventes M1, M2 × P01..P06 du 2025-02-01 au 2025-08-15 (version 1), puis
    ajout du 2025-08-16 au 2025-08-20 et d'un produit P07 (version 2) ; lots d'inventaire publiés depuis les
    modèles de fichiers de `src/web/assets/exemples/` par les routes M05 existantes (aperçu puis publication).
"""
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PORT, CREDS = sys.argv[1], Path(sys.argv[2])
SEED = 6408
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
EX = ROOT / "src" / "web" / "assets" / "exemples"
creds = json.loads(CREDS.read_text(encoding="utf-8"))
a = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=300)
a.post("/api/auth/login", json={"email": creds["a"]["email"], "password": creds["a"]["password"]}).raise_for_status()
a.headers["X-CSRF-Token"] = a.cookies.get("horizon_csrf")


def space(name):
    for s in a.get("/api/spaces").json():
        if s["name"] == name:
            return s["id"]
    r = a.post("/api/spaces", json={"name": name, "organization_id": creds["a"]["org"]})
    assert r.status_code == 201, r.text[:300]
    return r.json()["id"]


def sales(start, end, products, rng):
    rows = []
    for d in pd.date_range(start, end):
        for s in ("M1", "M2"):
            for p in products:
                base = 3 + int(p[1:]) % 4
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p,
                             "Quantite": str(int(rng.poisson(base * (1.3 if d.dayofweek >= 5 else 1.0)))),
                             "Prix": f"{1.5 + int(p[1:]) * 0.25:.2f}"})
    return pd.DataFrame(rows)


def main():
    out = {"empty": space("Recette L08 première utilisation")}
    sid = space("Recette L08 centre de données")
    out["center"] = sid
    ov = a.get(f"/api/spaces/{sid}/data/overview").json()
    if ov["sales"]["status"] != "present":
        from src.workspace.ingest import ingest, suggest_mapping
        from src.workspace.store import get_workspace
        rng = np.random.default_rng(SEED)
        prods = [f"P{i:02d}" for i in range(1, 7)]
        v1 = sales("2025-02-01", "2025-08-15", prods, rng)
        m = suggest_mapping(list(v1.columns))
        m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite", price="Prix")
        ws = get_workspace(sid)
        ingest(ws, v1, m, missing_days="unknown")
        v2 = pd.concat([v1, sales("2025-08-16", "2025-08-20", prods + ["P07"], rng)], ignore_index=True)
        ingest(ws, v2, m, missing_days="unknown")
    batches = a.get(f"/api/spaces/{sid}/inventory/imports").json().get("batches", [])
    if not batches:
        for kind, fname in (("stock_snapshot", "inventaire_releves.csv"), ("purchase_order_line", "commandes_fournisseur.csv"),
                            ("lead_time", "delais_fournisseur.csv")):
            r = a.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": kind},
                       files={"file": (fname, (EX / fname).read_bytes(), "text/csv")})
            assert r.status_code == 200, (kind, r.status_code, r.text[:400])
            p = r.json()
            mapping = {x["column"]: x["field"] for x in p.get("proposal", p.get("mapping", []))} \
                if isinstance(p.get("proposal", p.get("mapping")), list) else (p.get("mapping") or {})
            r = a.post(f"/api/spaces/{sid}/inventory/imports/publish",
                       json={"upload_id": p["upload_id"], "mapping": mapping, "constants": {}, "known_at": None})
            assert r.status_code == 200, (kind, r.status_code, r.text[:600])
            print(kind, "publié", r.json().get("rows"), "lignes")
    print(json.dumps(out))


main()
