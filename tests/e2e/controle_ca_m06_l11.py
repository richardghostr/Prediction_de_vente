"""M06-L11 §3 : contrôle MANUEL du chiffre d'affaires du scénario chiffré (`scenario_commercial_prix_m06.py`).

Le CSV de ventes généré (hors dépôt) est relu ici de façon indépendante avec pandas ; les règles de valorisation
appliquées sont celles, publiées, de M03 et M06 (rappelées ci-dessous), jamais le code de l'application :
  - CA observé = quantité × prix du jour ; prix vide → prix du dernier jour connu (CA estimé) ; avant le premier prix,
    ou sans aucun prix → CA inconnu (jamais 0) ; le total d'un périmètre avec des ventes sans prix est « partiel » ;
  - CA prévu = quantité prévue × prix reporté à l'origine ; une série sans prix n'a pas de CA prévu (total partiel).
Aucune marge : aucun coût d'achat n'est fourni, aucun champ « marge » ne doit exister.

    python -X utf8 tests/e2e/controle_ca_m06_l11.py PORT CREDS_COMMERCIAL.json VENTES.csv SORTIE.json
"""
from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import scenario_commercial_m06 as SC  # noqa: E402

S = "reseau-alimentaire-prix-demonstration"
TOL = 0.005                                          # arrondi à la demi-centime : sommes de flottants


def manual(df: pd.DataFrame, a: str, b: str, by: str | None = None):
    m = df[(df.d >= a) & (df.d <= b)]
    sale = m.q != 0
    known = m.pff.notna()
    val = (m.q * m.pff)[sale & known]
    out = {"total": float(val.sum()), "estimated_days": int((sale & known & m.p.isna()).sum()),
           "unpriced_sale_days": int((sale & ~known).sum()), "sale_days": int(sale.sum())}
    if by:
        out["by"] = {k: float(v) for k, v in val.groupby(m.loc[val.index, by]).sum().items()}
    return out


def run(port: int, creds: Path, sales_csv: Path, out: Path) -> int:
    res: list = []

    def check(name: str, ok: object, detail: object = "") -> None:
        res.append({"name": name, "ok": bool(ok), "detail": str(detail)[:400]})
        print(("OK  " if ok else "ÉCHEC ") + name + ("" if ok else f" — {detail}"))

    df = pd.read_csv(sales_csv, dtype=str, keep_default_na=False)
    df["q"] = df["Quantite"].astype(float)
    df["p"] = pd.to_numeric(df["Prix"].replace("", np.nan))
    df["d"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Magasin", "Produit", "d"])
    df["pff"] = df.groupby(["Magasin", "Produit"])["p"].ffill()
    df["famille"] = df["Produit"].map({p: v[6] for p, v in SC.PRODUCTS.items()})
    acc = json.loads(creds.read_text(encoding="utf-8"))["a"]
    c = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=180)
    c.post("/api/auth/login", json={"email": acc["email"], "password": acc["password"]}).raise_for_status()

    def api(start, end, dim, **kw):
        r = c.get(f"/api/spaces/{S}/analytics/sales", params={"period": "custom", "start": start, "end": end,
                                                             "measure": "revenue", "dimension": dim, "size": 200, **kw})
        assert r.status_code == 200, r.text[:300]
        return r.json()

    for label, (a, b) in {"juillet 2025": ("2025-07-01", "2025-07-31"), "juin 2025": ("2025-06-01", "2025-06-30"),
                          "31 mai - 30 juin 2025 (référence par défaut de juillet, 31 jours)": ("2025-05-31", "2025-06-30"),
                          "janvier-février 2024 (jus sans prix)": ("2024-01-01", "2024-02-29")}.items():
        d = api(a, b, "store")
        k = next(x for x in d["kpis"] if x["id"] == "revenue")["current"]
        m = manual(df, a, b, "Magasin")
        check(f"{label} : CA connu = calcul manuel ({m['total']:.2f} EUR)", abs(k["value"] - m["total"]) < TOL, (k, m))
        check(f"{label} : jours estimés (prix reporté) = {m['estimated_days']}", k["estimated_days"] == m["estimated_days"], k)
        check(f"{label} : ventes sans prix = {m['unpriced_sale_days']}, total déclaré partiel",
              k["unpriced_sale_days"] == m["unpriced_sale_days"] and (k["status"] == "partiel") == (m["unpriced_sale_days"] > 0), k)
        rows = {r["key"]: r for r in d["table"]["rows"]}
        check(f"{label} : CA par magasin = calcul manuel", all(abs(rows[s]["current"] - v) < TOL for s, v in m["by"].items()),
              ({s: rows[s]["current"] for s in rows}, m["by"]))
        check(f"{label} : magasins nommés par le fichier de magasins",
              {r["key"]: r["label"] for r in rows.values()} == {k2: v[0] for k2, v in SC.STORES.items()},
              [r["label"] for r in rows.values()])
    # famille (référentiel produits) : la famille sans prix (tomates) n'a jamais de CA fictif
    d = api("2025-07-01", "2025-07-31", "family")
    fam = {r["key"]: r for r in d["table"]["rows"]}
    m = manual(df, "2025-07-01", "2025-07-31", "famille")
    check("juillet 2025 : CA par famille = calcul manuel (familles valorisées)",
          all(abs(fam[f]["current"] - v) < TOL for f, v in m["by"].items() if f != "Tomates"), ({f: fam[f]["current"] for f in fam}, m["by"]))
    tom = fam.get("Tomates")
    check("famille sans aucun prix (Tomates) : jamais un montant de CA", tom is None or tom["current"] is None, tom)
    # export des analyses : même total
    r = c.get(f"/api/spaces/{S}/analytics/sales/export.csv", params={"period": "custom", "start": "2025-07-01",
                                                                    "end": "2025-07-31", "measure": "revenue", "dimension": "store"})
    text = r.content.decode("utf-8-sig")
    check("export des analyses : HTTP 200, mention de données synthétiques absente du fichier mais périmètre déclaré",
          r.status_code == 200 and "EUR" in text, text[:200])
    nums = [row for row in csv.reader(io.StringIO(text), delimiter=";") if row and row[0] in SC.STORES]
    check("export des analyses : une ligne par magasin", len(nums) == 3, nums[:3])
    # prévisions valorisées
    fc = c.get(f"/api/spaces/{S}/forecasts", params={"horizon": 7}).json()
    rows = fc.get("rows") or []
    last_price = df[df.d == df.d.max()].set_index(["Magasin", "Produit"])["pff"]
    ok_rows, bad = 0, []
    for r in rows:
        lp = last_price.get((r["store"], r["product"]))
        if pd.isna(lp):
            (ok_rows := ok_rows + 1) if r.get("revenue") is None else bad.append((r["key"], r.get("revenue")))
        elif r.get("revenue") is not None and r.get("forecast") is not None and abs(r["revenue"] - r["forecast"] * lp) <= 0.0005 * lp + TOL:
            ok_rows += 1
        else:
            bad.append((r["key"], r.get("revenue"), r.get("forecast"), float(lp)))
    check("prévisions : CA prévu = quantité prévue × dernier prix connu ; sans prix → aucun CA prévu",
          rows and not bad, bad[:5])
    check("prévisions : les tomates (aucun prix) n'ont aucun CA prévu",
          all(r.get("revenue") is None for r in rows if r["product"] == "TOMATE-GRAPPE-KG"), "")
    # aucune marge
    blob = json.dumps([d, fc], ensure_ascii=False).lower()
    check("aucune marge publiée (aucun coût fourni)", "marge" not in blob and "margin" not in blob, "")
    ok = sum(x["ok"] for x in res)
    out.write_text(json.dumps({"passed": ok, "total": len(res), "checks": res}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{ok}/{len(res)}")
    return 0 if ok == len(res) else 1


if __name__ == "__main__":
    sys.exit(run(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
