"""Préparation de la recette M06-L06 (analyses des ventes) sur l'instance QA isolée.

Jamais le port 8000 ni `workspaces/`. Idempotent : un espace qui a déjà des données n'est pas réimporté.
Données synthétiques produites par la graine d'interface 6403 (aucune graine scientifique réservée), sans
donnée personnelle. L'import passe par le parcours guidé HTTP (M03), comme un utilisateur.

  python tests/e2e/setup_m06_l06.py <port> <creds.json> <sortie.json>

Espace « Recette L06 analyses » (organisation A), du 2024-01-01 au 2025-08-23 (601 jours), soit deux années
pour les comparaisons N-1 et 364 jours :
  - magasins M1 et M2 en EUR, M3 en XOF : deux devises, jamais additionnées ;
  - produits en pièces, plus FARINE-KG en kg : deux unités ;
  - prix manquants certains jours (prix reportés ou inconnus) ;
  - lignes négatives le même jour (retours, ventes brutes conservées) ;
  - NOUV-01 n'apparaît qu'en juillet 2025 (référence nouvelle) ; FIN-01 s'arrête fin juin 2025 (absente) ;
  - code « 007 » (zéros initiaux) et libellés Unicode.

La sortie JSON donne l'identifiant de l'espace et les totaux recalculés depuis le fichier source pour la
période « 28 derniers jours » et sa référence, afin que la recette les compare à l'écran.
"""
import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
creds = json.loads(CREDS.read_text(encoding="utf-8"))
NAME = "Recette L06 analyses"
SEED = 6403
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-08-23")
PRODUCTS = {"007": ("pièce", 1.25), "PAIN-BLANC": ("pièce", 1.10), "CRÈME-BRÛLÉE": ("pièce", 3.50),
            "FARINE-KG": ("kg", 2.40), "NOUV-01": ("pièce", 5.00), "FIN-01": ("pièce", 2.00)}
CURRENCY = {"M1": "EUR", "M2": "EUR", "M3": "XOF"}
XOF_RATE = 655.957                                   # sert seulement à produire des prix plausibles en XOF


def client(tag):
    c = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=600)
    r = c.post("/api/auth/login", json={"email": creds[tag]["email"], "password": creds[tag]["password"]})
    r.raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for d in pd.date_range(START, END):
        trend = 1.0 + 0.15 * (d - START).days / 365.0
        for s, cur in CURRENCY.items():
            for p, (unit, price) in PRODUCTS.items():
                if p == "NOUV-01" and d < pd.Timestamp("2025-07-01"):
                    continue
                if p == "FIN-01" and d > pd.Timestamp("2025-06-30"):
                    continue
                lam = (5 if unit == "pièce" else 3) * trend * (1.3 if d.dayofweek >= 5 else 1.0)
                q = int(rng.poisson(lam))
                pr = price * (XOF_RATE if cur == "XOF" else 1.0) * (1.05 if d >= pd.Timestamp("2025-08-01") else 1.0)
                price_txt = "" if rng.random() < 0.03 else f"{pr:.2f}"          # 3 % de prix absents
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": q,
                             "Unité": unit, "Prix": price_txt, "Devise": cur})
                if q > 2 and rng.random() < 0.02:                              # retour le même jour
                    rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": -1,
                                 "Unité": unit, "Prix": price_txt, "Devise": cur})
    return pd.DataFrame(rows)


def main():
    a = client("a")
    sid = next((s["id"] for s in a.get("/api/spaces").json() if s["name"] == NAME), None)
    if sid is None:
        r = a.post("/api/spaces", json={"name": NAME, "organization_id": creds["a"]["org"]})
        assert r.status_code == 201, r.text[:300]
        sid = r.json()["id"]
    df = frame()
    if not a.get(f"/api/spaces/{sid}").json().get("has_data"):
        buf = io.BytesIO(df.to_csv(index=False).encode("utf-8"))
        d = a.post(f"/api/spaces/{sid}/imports", files={"file": ("ventes_l06.csv", buf, "text/csv")})
        assert d.status_code == 201, d.text[:400]
        imp, up = d.json()["import"], d.json()["upload"]
        m = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping",
                   json={"mapping": up["mapping"], "revision": imp["revision"]})
        assert m.status_code == 200, m.text[:400]
        body = {"missing_days": "unknown", "holidays": "none", "revision": m.json()["import"]["revision"]}
        c = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/check", json=body)
        if c.status_code == 422 and (c.json().get("detail") or {}).get("code") == "quality_decisions_required":
            det = c.json()["detail"]
            body["quality_decisions"] = {q["id"]: q.get("default") or q["options"][0]
                                         for q in det.get("decisions", det.get("questions", []))}
            c = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/check", json=body)
        assert c.status_code == 200, c.text[:800]
        imp, chk = c.json()["import"], c.json()["check"]
        p = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/publish",
                   json={"plan": chk["plan"], "confirm": True, "revision": imp["revision"]})
        assert p.status_code == 200, p.text[:400]
    # totaux attendus recalculés depuis la source : 28 derniers jours (2025-07-27 → 2025-08-23) et référence
    df["d"] = pd.to_datetime(df["Date"])
    pos = df[df["Quantité"] > 0]

    def tot(s, e, unit="pièce", stores=("M1", "M2")):
        x = pos[(pos["d"] >= s) & (pos["d"] <= e) & (pos["Unité"] == unit) & pos["Magasin"].isin(stores)]
        return int(x["Quantité"].sum())
    exp = {"space": sid, "name": NAME, "seed": SEED,
           "last28": {"start": "2025-07-27", "end": "2025-08-23"},
           "previous": {"start": "2025-06-29", "end": "2025-07-26"},
           "qty_piece_all": tot(pd.Timestamp("2025-07-27"), END, stores=("M1", "M2", "M3")),
           "qty_piece_all_ref": tot(pd.Timestamp("2025-06-29"), pd.Timestamp("2025-07-26"), stores=("M1", "M2", "M3")),
           "qty_kg_all": tot(pd.Timestamp("2025-07-27"), END, unit="kg", stores=("M1", "M2", "M3")),
           "qty_piece_m1": tot(pd.Timestamp("2025-07-27"), END, stores=("M1",))}
    OUT.write_text(json.dumps(exp, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(exp, ensure_ascii=False))


if __name__ == "__main__":
    main()
