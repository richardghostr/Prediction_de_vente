"""M06-L11 §3 : scénario commercial CHIFFRÉ de démonstration, DONNÉES SYNTHÉTIQUES, préparé par les vrais services.

Complète `scenario_commercial_m06.py` (démonstration sans prix, conservée). Même organisation fictive, nouvel espace
« Réseau alimentaire — prix (démonstration) » : trois magasins nommés par un fichier de magasins ASSEMBLÉ par M03
(parcours d'import guidé, deux fichiers), huit produits classés par le référentiel, prix unitaires en EUR déclarés dans
le fichier de ventes, promotions, relevés, commandes ouvertes, réceptions. Cas volontaires, jamais masqués :
  - TOMATE-GRAPPE-KG : aucun prix (chiffre d'affaires impossible, valorisation partielle du périmètre) ;
  - JUS-ORANGE-1L : aucun prix pendant les 60 premiers jours (inconnu, jamais rempli depuis le futur), puis 5 % de
    jours sans prix (reportés par M03 : CA estimé) ;
  - CAFE-MOULU-250 : hausse de prix le 01/03/2025 ; EAU-6X150 : promotions déclarées (prix réduit, ventes accrues) ;
  - CHAMPAGNE-75 : faible rotation ; LAIT-UHT-1L et BAGUETTE-TRAD : forte rotation.
Rien n'est injecté côté résultat : ventes publiées par M03, modèles entraînés par M04 (réglages légers des recettes
M05), recommandations calculées par M05. Graine 60605 (`docs/module_06/GRAINES_RECETTE_M06.md`, démonstration).
Aucune marge n'est produite (aucun coût d'achat fourni).

Prérequis : ceux de `scenario_commercial_m06.py` (serveur QA isolé, `HORIZON_TODAY=2025-08-23`, même dossier).
    python -X utf8 tests/e2e/scenario_commercial_prix_m06.py PORT CREDS_COMMERCIAL.json RESULTAT.json
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import recette_m05_l09 as L9  # noqa: E402
import scenario_commercial_m06 as SC  # noqa: E402

SEED = 60605
NAME = "Réseau alimentaire — prix (démonstration)"
START, END, TODAY = SC.START, SC.END, SC.TODAY
STORES = {"PAR": ("Paris Centre", "Paris", 1.35), "LYO": ("Lyon Part-Dieu", "Lyon", 1.0), "LIL": ("Lille Centre", "Lille", 0.8)}
# code : (ventes moyennes/jour à Lyon, motif, prix EUR ou None, fournisseur)
PRODUCTS = {
    "LAIT-UHT-1L": (38, "regulier", 1.15, "F-LAIT"),
    "BAGUETTE-TRAD": (60, "regulier", 1.30, "F-PAIN"),
    "CAFE-MOULU-250": (9, "regulier", 4.90, "F-EPIC"),
    "COMTE-KG": (4.5, "regulier", 24.90, "F-FROM"),
    "EAU-6X150": (12, "ete", 3.60, "F-BOIS"),
    "JUS-ORANGE-1L": (8, "regulier", 2.45, "F-BOIS"),
    "CHAMPAGNE-75": (0.6, "fetes", 29.90, "F-BOIS"),
    "TOMATE-GRAPPE-KG": (15, "saisonnier", None, "F-PRIM"),
}
CAFE_RISE = pd.Timestamp("2025-03-01")
PROMO_DAYS = 7


def promo_weeks(dates):
    """Une semaine de promotion toutes les 8 semaines, à partir de la 3e (EAU-6X150 seulement)."""
    wk = ((dates - START).days // 7)
    return (wk % 8 == 2) & (wk >= 2)


def sales(rng):
    dates = pd.date_range(START, END)
    promo = promo_weeks(dates)
    rows = []
    for s, (_, _, f) in STORES.items():
        for p, (base, kind, price, _) in PRODUCTS.items():
            v = SC.PRODUCTS[p]
            unit = v[1]
            for i, d in enumerate(dates):
                on = p == "EAU-6X150" and bool(promo[i])
                lam = base * f * SC.DOW[d.dayofweek] * SC.level(kind, d) * (1.5 if on else 1.0)
                q = rng.poisson(lam) if unit == "piece" else round(max(0.0, rng.normal(lam, 0.25 * lam + 0.1)), 2)
                pr = price
                if p == "CAFE-MOULU-250" and d >= CAFE_RISE:
                    pr = 5.20
                if on:
                    pr = round(price * 0.75, 2)
                if p == "JUS-ORANGE-1L" and (i < 60 or rng.random() < 0.05):
                    pr = None
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p, "Designation": v[0],
                             "Quantite": str(q), "Unite": unit, "Prix": "" if pr is None else f"{pr:.2f}",
                             "Devise": "EUR", "Promo": "1" if on else "0"})
    return pd.DataFrame(rows)


def guided(c, sid, files):
    """Dépôt → assemblage → correspondance → contrôle → publication (parcours de l'interface, HTTP)."""
    d = c.post(f"/api/spaces/{sid}/imports", files=[("files", f) for f in files])
    assert d.status_code == 201, d.text[:400]
    imp, up = d.json()["import"], d.json()["upload"]
    steps = {"depot": imp["state"], "assemblage": bool(up.get("assembly"))}
    if imp["state"] == "mapping_pending" and up.get("assembly"):
        r = c.post(f"/api/spaces/{sid}/imports/{imp['id']}/assembly", json={"overrides": {}, "revision": imp["revision"]})
        assert r.status_code == 200, r.text[:600]
        imp, up = r.json()["import"], r.json().get("upload", up)
    m = c.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping", json={"mapping": up["mapping"], "revision": imp["revision"]})
    assert m.status_code == 200, m.text[:600]
    steps["correspondance"] = up["mapping"]
    ck = c.post(f"/api/spaces/{sid}/imports/{imp['id']}/check",
                json={"missing_days": "unknown", "holidays": "none", "revision": m.json()["import"]["revision"]})
    assert ck.status_code == 200, ck.text[:800]
    imp, chk = ck.json()["import"], ck.json()["check"]
    assert chk.get("status") == "ready", json.dumps(chk, ensure_ascii=False)[:1200]
    pub = c.post(f"/api/spaces/{sid}/imports/{imp['id']}/publish", json={"plan": chk["plan"], "confirm": True,
                                                                          "revision": imp["revision"]})
    assert pub.status_code == 200, pub.text[:600]
    steps["publication"] = pub.status_code
    return steps


def train(ws, org):
    """Autorisation d'entraînement de la version publiée et entraînement léger M04 (réglages des recettes M05)."""
    import yaml
    from src.workspace import training_consent as TC
    from src.workspace import versions as V
    from src.workspace.jobs import job_status, jobs_dir, run_job
    vid = (V.read_current(ws.path) or {}).get("dataset_version_id")
    TC.grant(ws.path, dataset_version_id=vid, current_version=vid, organization_id=org, workspace=ws.slug,
             actor="scenario-commercial-prix")
    cp = Path(ws.config_path)
    doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
    keep = ("naive", "seasonal_naive", "weekday_mean")
    doc["models"] = {k: v for k, v in (doc.get("models") or {}).items() if k in keep}
    sel = doc.setdefault("selection", {})
    sel["complexity_order"] = [x for x in sel.get("complexity_order") or [] if x in keep]
    doc.setdefault("forecast", {})["horizon"] = L9.H
    doc.setdefault("features", {})["lags"] = [L9.H, L9.H + 7, L9.H + 14, L9.H + 21]
    cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (jobs_dir(cp) / "recette.json").write_text(json.dumps(
        {"id": "recette", "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat(),
         "dataset_version_id": vid}), encoding="utf-8")
    t0 = time.time()
    run_job(cp, "recette")
    st = job_status(cp)
    return {"etat": st.get("state"), "erreur": st.get("error"), "duree_s": round(time.time() - t0, 1), "version": vid}


def stocks(c, sid, rng):
    eff, known = str(END.date()), f"{END.date()}T21:00:00"
    out = {"reglages": c.put(f"/api/spaces/{sid}/inventory/settings",
                             json=dict(L9.SETTINGS, review_weekday=int(TODAY.dayofweek))).status_code}
    snaps = []
    for s, (_, _, f) in STORES.items():
        for p, (base, *_r) in PRODUCTS.items():
            unit = SC.PRODUCTS[p][1]
            if (s, p) == ("LIL", "CHAMPAGNE-75"):
                continue                                           # aucun relevé : stock inconnu, jamais 0
            q = 0.0 if (s, p) == ("PAR", "CAFE-MOULU-250") else base * f * rng.uniform(0.5, 6.0)
            snaps.append(L9.snap(eff, s, p, f"{q:.1f}" if unit == "kg" else str(int(round(q))), unit))
    out["releves"] = L9.publish(c, sid, "stock_snapshot", snaps, known)[0].status_code
    lead = {"F-LAIT": "2", "F-FROM": "4", "F-PAIN": "1", "F-EPIC": "5", "F-PRIM": "2", "F-BOIS": "6"}
    out["delais"] = L9.publish(c, sid, "lead_time", [{"effective_date": "2024-01-01", "supplier_id": v[3], "product_id": p,
                                                      "nominal_days": lead[v[3]]} for p, v in PRODUCTS.items()], known)[0].status_code
    out["colisages"] = L9.publish(c, sid, "order_constraint", [
        {"effective_date": "2024-01-01", "supplier_id": v[3], "product_id": p, "unit": SC.PRODUCTS[p][1],
         "pack_size": "1" if SC.PRODUCTS[p][1] == "kg" else ("20" if p == "BAGUETTE-TRAD" else "6"),
         "min_order_quantity": "", "order_multiple": "", "max_order_quantity": ""} for p, v in PRODUCTS.items()], known)[0].status_code
    # commandes : une ligne ouverte (LAIT, Lyon), une partiellement reçue avec sa réception (COMTE, Paris)
    orders = [{"effective_date": eff, "order_id": "CMD-2025-0812", "line_id": "1", "supplier_id": "F-LAIT", "store_id": "LYO",
               "product_id": "LAIT-UHT-1L", "ordered_quantity": "120", "cancelled_quantity": "0", "unit": "piece",
               "order_date": "2025-08-20", "expected_receipt_date": "2025-08-25", "status": "ouverte"},
              {"effective_date": eff, "order_id": "CMD-2025-0809", "line_id": "1", "supplier_id": "F-FROM", "store_id": "PAR",
               "product_id": "COMTE-KG", "ordered_quantity": "12", "cancelled_quantity": "0", "unit": "kg",
               "order_date": "2025-08-15", "expected_receipt_date": "2025-08-21", "status": "partiellement_recue"}]
    out["commandes"] = L9.publish(c, sid, "purchase_order_line", orders, known)[0].status_code
    out["receptions"] = L9.publish(c, sid, "receipt", [
        {"effective_date": "2025-08-21", "receipt_id": "REC-2025-0821-1", "order_id": "CMD-2025-0809", "line_id": "1",
         "store_id": "PAR", "product_id": "COMTE-KG", "received_quantity": "8", "unit": "kg"}], known)[0].status_code
    with_orders = {"LAIT-UHT-1L", "COMTE-KG"}
    sets = []
    for p, v in PRODUCTS.items():
        kv = [("aucun_minimum", "oui"), ("aucun_multiple", "oui"), ("aucun_plafond", "oui"),
              ("convention_delai", "jours_calendaires"),
              ("nature_unite", "divisible" if SC.PRODUCTS[p][1] == "kg" else "denombrable")]
        if p not in with_orders:
            kv.append(("commandes_ouvertes", "aucune"))
        sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": val} for k, val in kv]
    out["reglages_article"] = L9.publish(c, sid, "item_setting", sets, "2024-01-01T08:00:00")[0].status_code
    dates = pd.date_range(TODAY, TODAY + pd.Timedelta(days=L9.H))
    nxt = [d for d in dates if promo_weeks(pd.DatetimeIndex([d]))[0]]
    promos = []
    if nxt:
        promos = [{"effective_date": eff, "promotion_id": "PROMO-EAU-RENTREE", "store_id": "", "product_id": "EAU-6X150",
                   "start_date": str(nxt[0].date()), "end_date": str((nxt[0] + pd.Timedelta(days=PROMO_DAYS - 1)).date()),
                   "status": "prevue", "description": "Eau minérale : opération de rentrée"}]
        out["promotions"] = L9.publish(c, sid, "promotion", promos, known)[0].status_code
    return out, snaps, orders, promos


def main(port: int, creds: Path, result: Path):
    from src.workspace.store import get_workspace
    rng = np.random.default_rng(SEED)
    acc = json.loads(creds.read_text(encoding="utf-8"))
    a = SC.login(port, acc["a"]["email"], acc["a"]["password"])
    org = acc["a"]["org"]
    lst = a.get("/api/spaces").json()
    if any(s.get("name") == NAME for s in lst):
        raise SystemExit(f"L'espace « {NAME} » existe déjà : scénario déjà préparé (aucune réécriture).")
    r = a.post("/api/spaces", json={"name": NAME, "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    df = sales(rng)
    shops = "Magasin,Nom magasin,Ville\n" + "".join(f"{k},{v[0]},{v[1]}\n" for k, v in STORES.items())
    res = {"seed": SEED, "today": str(TODAY.date()), "espace": sid, "donnees": "synthétiques", "devise": "EUR",
           "lignes_ventes": len(df)}
    res["import"] = guided(a, sid, [("ventes.csv", io.BytesIO(df.to_csv(index=False).encode("utf-8")), "text/csv"),
                                    ("magasins.csv", io.BytesIO(shops.encode("utf-8")), "text/csv")])
    ws = get_workspace(sid)
    res["entrainement"] = train(ws, org)
    res["referentiel"] = SC.catalog(a, sid, [(p, SC.PRODUCTS[p][0], *SC.PRODUCTS[p][4:8]) for p in PRODUCTS])
    res["stocks"], *_ = stocks(a, sid, rng)
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"background": True})
    res["calcul"] = {"http": r.status_code, "fin": SC.wait_job(a, sid)}
    res["niveaux_publies_par_m05"] = a.get(f"/api/spaces/{sid}/inventory/summary").json().get("levels")
    df.to_csv(result.with_suffix(".ventes.csv"), index=False)        # référence du contrôle manuel (hors dépôt)
    result.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str)[:2000])


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
