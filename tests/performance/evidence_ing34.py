"""Preuve avant/après ING-34 (M03-L08) : identifiants avec caractère nul ou de contrôle (données synthétiques).

Usage : python -X utf8 tests/performance/evidence_ing34.py <racine du checkout à évaluer>
Avant L08 (8ddd3d8) : séries confondues, quantités perdues ou additionnées. Après : refus explicite."""
import json, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
import pandas as pd
from src.workspace import ingest as ing
M = {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Qte",
     "price": None, "on_promo": None, "stock": None}
days = pd.date_range("2024-01-01", "2024-06-30").strftime("%Y-%m-%d")
out = {}
for label, other in (("nul", "M1\x00"), ("unit_sep", "M1\x1f"), ("soh", "M\x011")):
    raw = pd.DataFrame([{"Date": d, "Magasin": s, "Article": "A1", "Qte": q} for d in days
                        for s, q in (("M1", "2"), (other, "3"))])
    try:
        df, rep = ing.normalize(raw, M, "zero")
        out[label] = {"series_in": 2, "series_out": int(df.groupby(["store_id", "product_id"]).ngroups),
                      "distinct_stores_exact": int(df["store_id"].map(repr).nunique()),
                      "qty_in": int(raw["Qte"].astype(int).sum()),
                      "qty_out": float(pd.to_numeric(df["quantity"]).sum()), "notes": len(rep.get("notes", []))}
    except Exception as exc:
        out[label] = {"refused": type(exc).__name__, "message": str(exc)[:160]}
print(json.dumps(out, ensure_ascii=False, indent=1))
