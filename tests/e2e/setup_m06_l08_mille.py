"""M06-L08-A F : espace synthétique de 1 000 références (125 produits × 8 magasins × 150 jours, graine d'INTERFACE
6408) pour mesurer l'univers Prévoir ; UN entraînement réel borné (worker de file requis), autorisation explicite.
Rien n'est réglé pour accélérer ou améliorer le modèle : configuration par défaut de l'espace.

  python tests/e2e/setup_m06_l08_mille.py <port> <creds.json>      (variables de qa_env : même WORKSPACES_DIR)
"""
import json
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PORT, CREDS = sys.argv[1], Path(sys.argv[2])
creds = json.loads(CREDS.read_text(encoding="utf-8"))
a = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=900)
a.post("/api/auth/login", json={"email": creds["a"]["email"], "password": creds["a"]["password"]}).raise_for_status()
a.headers["X-CSRF-Token"] = a.cookies.get("horizon_csrf")
NAME = "Recette L08 mille references"


def main():
    sid = next((s["id"] for s in a.get("/api/spaces").json() if s["name"] == NAME), None)
    if sid is None:
        r = a.post("/api/spaces", json={"name": NAME, "organization_id": creds["a"]["org"]})
        assert r.status_code == 201, r.text[:300]
        sid = r.json()["id"]
    o = a.get(f"/api/spaces/{sid}/data/overview").json()
    if o["sales"]["status"] != "present":
        from src.workspace.ingest import ingest, suggest_mapping
        from src.workspace.store import get_workspace
        rng = np.random.default_rng(6408)
        days = pd.date_range("2025-03-26", "2025-08-22")
        stores, prods = [f"S{i}" for i in range(1, 9)], [f"R{i:03d}" for i in range(1, 126)]
        base = rng.gamma(2.0, 2.0, size=(len(stores), len(prods)))
        dow = np.array([1.0, 0.9, 0.9, 1.0, 1.1, 1.4, 1.2])
        rows = []
        for d in days:
            lam = base * dow[d.dayofweek]
            q = rng.poisson(lam)
            for i, s in enumerate(stores):
                for j, p in enumerate(prods):
                    rows.append((d.strftime("%Y-%m-%d"), s, p, int(q[i, j])))
        df = pd.DataFrame(rows, columns=["Date", "Magasin", "Produit", "Quantite"]).astype(str)
        m = suggest_mapping(list(df.columns))
        m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
        ingest(get_workspace(sid), df, m, missing_days="unknown")
        o = a.get(f"/api/spaces/{sid}/data/overview").json()
    print("séries", o["sales"]["n_series"], "lignes", o["sales"]["rows"])
    if not o["model"]["present"]:
        g = a.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": o["version"]["active"], "confirm": True})
        assert g.status_code == 200, g.text[:300]
        t0 = time.time()
        r = a.post(f"/api/spaces/{sid}/train")
        assert r.status_code == 202, r.text[:300]
        while time.time() - t0 < 3000:
            st = (a.get(f"/api/spaces/{sid}/job").json() or {}).get("state")
            if st in ("done", "failed", "cancelled", "error"):
                break
            time.sleep(10)
        print("entraînement", st, round(time.time() - t0), "s")
    print(json.dumps({"space": sid}))


main()
