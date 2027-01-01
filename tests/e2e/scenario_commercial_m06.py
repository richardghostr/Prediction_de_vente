"""M06-L10-BIS (lot J) : scénario commercial de démonstration, DONNÉES SYNTHÉTIQUES, préparé par les vrais services.

Organisation fictive « Groupe Horizon Distribution (démonstration, données synthétiques) », deux espaces :
  - « Réseau alimentaire » : magasins Paris Centre, Lyon Part-Dieu, Lille Centre ; 13 produits de supermarché cohérents
    (libellés, unités, univers, rayons, familles, marques fictives) ; données de stock, délais, colisages, calendrier ;
  - « Commerce en ligne » : un entrepôt d'expédition, 8 produits, ventes seules (aucune donnée de stock).
Rien n'est fabriqué côté résultat : ventes importées par M03, modèles entraînés par la file M04 (mêmes réglages légers
que les recettes M05), recommandations calculées par le moteur M05 en tâche de fond, référentiel publié par le
parcours d'import. Les observations affichées viennent des services ; aucune n'est choisie pour être favorable.
Générateur : graine 60603 (`docs/module_06/GRAINES_RECETTE_M06.md`, usage de démonstration seulement).

Prérequis : serveur QA isolé lancé avec `HORIZON_ENV=development`, `HORIZON_TODAY=2025-08-23` (lendemain des ventes)
et les MÊMES `WORKSPACES_DIR` / `HORIZON_SECURITY_DB` que ce processus (préparation en processus, comme L09 :
ce processus seul est lancé avec `HORIZON_PERSISTENT_QUEUE=0` et `HORIZON_ENFORCE_TRAINING_CONTEXT=0`).

    python -X utf8 tests/e2e/scenario_commercial_m06.py PORT CREDS_SORTIE.json RESULTAT.json
"""
from __future__ import annotations

import io
import json
import secrets
import sys
import time
import uuid
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import recette_m05_l09 as L9  # noqa: E402

SEED = 60603
START = L9.START                                   # 2024-01-01
DAYS = 600                                         # dernier jour de ventes : 2025-08-22
END = START + pd.Timedelta(days=DAYS - 1)
TODAY = END + pd.Timedelta(days=1)
ORG = "Groupe Horizon Distribution (démonstration, données synthétiques)"
STORES = {"PAR": ("Paris Centre", 1.35), "LYO": ("Lyon Part-Dieu", 1.0), "LIL": ("Lille Centre", 0.8)}
# code : (désignation, unité, ventes moyennes/jour à Lyon, motif, univers, rayon, famille, marque, fournisseur)
PRODUCTS = {
    "LAIT-UHT-1L": ("Lait demi-écrémé UHT 1 L", "piece", 38, "regulier", "Produits frais", "Crèmerie", "Laits", "Laiterie du Val", "F-LAIT"),
    "BEURRE-250": ("Beurre doux 250 g", "piece", 14, "regulier", "Produits frais", "Crèmerie", "Beurres", "Laiterie du Val", "F-LAIT"),
    "YAOURT-NAT-4": ("Yaourt nature 4 × 125 g", "piece", 17, "regulier", "Produits frais", "Crèmerie", "Yaourts", "Laiterie du Val", "F-LAIT"),
    "COMTE-KG": ("Comté AOP 12 mois à la coupe", "kg", 4.5, "regulier", "Produits frais", "Fromagerie", "Fromages à pâte pressée", "Fromagerie des Monts", "F-FROM"),
    "BAGUETTE-TRAD": ("Baguette tradition 250 g", "piece", 60, "regulier", "Boulangerie", "Pains", "Baguettes", "Fournil du Marché", "F-PAIN"),
    "CAFE-MOULU-250": ("Café moulu pur arabica 250 g", "piece", 9, "regulier", "Épicerie", "Épicerie sucrée", "Cafés", "Maison Kora", "F-EPIC"),
    "PATES-PENNE-500": ("Pâtes penne rigate 500 g", "piece", 16, "regulier", "Épicerie", "Épicerie salée", "Pâtes", "Casa Lunaria", "F-EPIC"),
    "RIZ-BASMATI-1KG": ("Riz basmati 1 kg", "piece", 7, "regulier", "Épicerie", "Épicerie salée", "Riz", "Casa Lunaria", "F-EPIC"),
    "POMME-GALA-KG": ("Pommes Gala", "kg", 22, "saisonnier", "Fruits et légumes", "Fruits", "Pommes", "Vergers de l'Aube", "F-PRIM"),
    "TOMATE-GRAPPE-KG": ("Tomates en grappe", "kg", 15, "saisonnier", "Fruits et légumes", "Légumes", "Tomates", "Vergers de l'Aube", "F-PRIM"),
    "EAU-6X150": ("Eau minérale naturelle 6 × 1,5 L", "piece", 12, "ete", "Boissons", "Eaux", "Eaux plates", "Source Belle-Roche", "F-BOIS"),
    "JUS-ORANGE-1L": ("Jus d'orange 100 % pur jus 1 L", "piece", 8, "regulier", "Boissons", "Jus", "Jus de fruits", "Source Belle-Roche", "F-BOIS"),
    "CHAMPAGNE-75": ("Champagne brut 75 cl", "piece", 0.6, "fetes", "Boissons", "Vins et champagnes", "Champagnes", "Maison Aurélien", "F-BOIS"),
}
WEB = {
    "WEB-CAFE-GRAINS-1KG": ("Café en grains 1 kg", "piece", 6, "regulier", "F-EPIC"),
    "WEB-THE-VERT-100": ("Thé vert sencha 100 g", "piece", 3, "regulier", "F-EPIC"),
    "WEB-HUILE-OLIVE-75": ("Huile d'olive vierge extra 75 cl", "piece", 5, "regulier", "F-EPIC"),
    "WEB-MIEL-500": ("Miel de fleurs 500 g", "piece", 2.5, "regulier", "F-EPIC"),
    "WEB-CHOCOLAT-NOIR": ("Chocolat noir 70 % 100 g", "piece", 7, "fetes", "F-EPIC"),
    "WEB-COFFRET-NOEL": ("Coffret gourmand de fin d'année", "piece", 0.4, "fetes", "F-EPIC"),
    "WEB-CAPSULES-50": ("Capsules de café × 50", "piece", 9, "regulier", "F-EPIC"),
    "WEB-INFUSION-20": ("Infusion verveine × 20 sachets", "piece", 1.8, "regulier", "F-EPIC"),
}
DOW = np.array([0.85, 0.9, 0.95, 1.0, 1.15, 1.35, 0.8])     # lundi … dimanche


def level(kind: str, d: pd.Timestamp) -> float:
    doy = d.dayofyear
    if kind == "saisonnier":
        return 1.0 + 0.35 * np.cos(2 * np.pi * (doy - 250) / 365.25)
    if kind == "ete":
        return 1.0 + 0.5 * np.cos(2 * np.pi * (doy - 200) / 365.25)
    if kind == "fetes":
        return 6.0 if (d.month == 12 and d.day >= 10) or (d.month == 12 and d.day == 31) else 1.0
    return 1.0


def frame(rng, rows_spec, days):
    rows = []
    dates = pd.date_range(START, periods=days)
    for store, store_name, code, name, unit, base, kind in rows_spec:
        for d in dates:
            lam = base * DOW[d.dayofweek] * level(kind, d)
            q = rng.poisson(lam) if unit == "piece" else round(max(0.0, rng.normal(lam, 0.25 * lam + 0.1)), 2)
            rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": store, "Nom magasin": store_name, "Produit": code,
                         "Designation": name, "Quantite": str(q), "Unite": unit})
    return pd.DataFrame(rows)


def prepare_space(c, org, name, df):
    """`L9.prepare_space` avec les libellés magasin et produit associés à l'import (même préparation M03/M04).
    Reprise : si l'espace existe déjà dans l'organisation (préparation interrompue), son entraînement de préparation
    est terminé tel quel, sans réimport."""
    from src.workspace import ingest as I
    from src.workspace.jobs import job_status, run_job
    from src.workspace.store import get_workspace
    lst = c.get("/api/spaces").json()
    lst = lst.get("spaces", lst) if isinstance(lst, dict) else lst
    old = next((s for s in lst if s.get("organization_id") == org and s.get("name") == name), None)
    if old:
        ws = get_workspace(old["id"])
        cp = Path(ws.config_path)
        t0 = time.time()
        if (job_status(cp) or {}).get("state") != "done":
            run_job(cp, "recette")
        st = job_status(cp)
        return old["id"], ws, {"etat": st.get("state"), "erreur": st.get("error"), "duree_s": round(time.time() - t0, 1),
                               "reprise": True}
    orig = I.suggest_mapping

    def with_labels(cols):
        m = orig(cols)
        m.update(store_label="Nom magasin", product_label="Designation")
        return m
    I.suggest_mapping = with_labels
    try:
        return L9.prepare_space(c, org, name, df)
    finally:
        I.suggest_mapping = orig


def login(port, email, password):
    c = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=300)
    r = c.post("/api/auth/login", json={"email": email, "password": password})
    r.raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def accounts(creds_out: Path):
    if creds_out.exists():                          # reprise : mêmes comptes fictifs, même organisation
        return json.loads(creds_out.read_text(encoding="utf-8"))
    from src.security import auth
    auth.initialize_database()
    out = {}
    org = auth.create_organization(ORG)
    for tag, email, nm, role in (("a", "direction.demo@example.invalid", "Claire Martin (compte fictif)", "org_admin"),
                                 ("v", "magasin.demo@example.invalid", "Karim Benali (compte fictif)", "viewer")):
        pw = secrets.token_urlsafe(24)
        uid = str(uuid.uuid4())
        now = time.time()
        with auth.connection(write=True) as db:
            db.execute("INSERT INTO users(id,email,display_name,password_hash,status,created_at,updated_at) "
                       "VALUES(?,?,?,?,?,?,?)", (uid, auth.normalize_email(email), nm, auth.hash_password(pw),
                                                 "active", now, now))
        auth.add_membership(uid, org, role)
        out[tag] = {"email": email, "password": pw, "org": org}
    creds_out.write_text(json.dumps(out), encoding="utf-8")
    return out


def catalog(c, sid, items):
    lines = ["Code article;Désignation;Univers;Rayon;Famille;Marque"]
    lines += [";".join(x) for x in items]
    up = c.post(f"/api/spaces/{sid}/catalog/imports",
                files={"file": ("referentiel.csv", io.BytesIO(("\n".join(lines) + "\n").encode()), "text/csv")}).json()
    mapping = {"product_id": "Code article", "label": "Désignation", "department": "Univers", "aisle": "Rayon",
               "family": "Famille", "brand": "Marque"}
    pv = c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/preview",
                json={"mapping": mapping, "intent": "update"}).json()
    r = c.post(f"/api/spaces/{sid}/catalog/imports/{up['upload_id']}/publish",
               json={"mapping": mapping, "intent": "update", "token": pv["token"]})
    return r.status_code, pv.get("blocking")


def stock_data(c, sid, rng):
    eff, known = str(END.date()), f"{END.date()}T21:00:00"
    settings = dict(L9.SETTINGS, review_weekday=int(TODAY.dayofweek))
    out = {"reglages": c.put(f"/api/spaces/{sid}/inventory/settings", json=settings).status_code}
    snaps = []
    for s, (_, f) in STORES.items():
        for p, (_, unit, base, *_rest) in PRODUCTS.items():
            days_cover = rng.uniform(0.3, 6.0)                 # couverture variée : ruptures proches et stocks confortables
            q = base * f * days_cover
            snaps.append(L9.snap(eff, s, p, f"{q:.1f}".replace(".", ",") if unit == "kg" else str(int(round(q))), unit))
    snaps += [dict(x, measure="reserve", quantity="0") for x in snaps]
    out["releves"] = L9.publish(c, sid, "stock_snapshot", snaps, known)[0].status_code
    lead = {"F-LAIT": "2", "F-FROM": "4", "F-PAIN": "1", "F-EPIC": "5", "F-PRIM": "2", "F-BOIS": "6"}
    out["delais"] = L9.publish(c, sid, "lead_time", [{"effective_date": "2024-01-01", "supplier_id": v[8], "product_id": p,
                                                      "nominal_days": lead[v[8]]} for p, v in PRODUCTS.items()], known)[0].status_code
    packs = {"piece": "6", "kg": "1"}
    out["colisages"] = L9.publish(c, sid, "order_constraint", [{"effective_date": "2024-01-01", "supplier_id": v[8], "product_id": p,
                                                                "unit": v[1], "pack_size": packs[v[1]] if p != "BAGUETTE-TRAD" else "20",
                                                                "min_order_quantity": "", "order_multiple": "",
                                                                "max_order_quantity": ""} for p, v in PRODUCTS.items()], known)[0].status_code
    sets = []
    for p, v in PRODUCTS.items():
        sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": val} for k, val in (
            ("aucun_minimum", "oui"), ("aucun_multiple", "oui"), ("aucun_plafond", "oui"),
            ("convention_delai", "jours_calendaires"), ("nature_unite", "divisible" if v[1] == "kg" else "denombrable"),
            ("commandes_ouvertes", "aucune"))]
    out["reglages_article"] = L9.publish(c, sid, "item_setting", sets, "2024-01-01T08:00:00")[0].status_code
    cal = []
    for d in pd.date_range(END - pd.Timedelta(days=14), END + pd.Timedelta(days=70)):
        for s in STORES:
            cal.append({"effective_date": str(d.date()), "kind": "ouverture", "store_id": s, "supplier_id": "",
                        "day_status": "ouvert" if d.dayofweek < 6 or s == "PAR" else "ferme"})
            for f in sorted(lead):
                cal.append({"effective_date": str(d.date()), "kind": "livraison", "store_id": s, "supplier_id": f,
                            "day_status": "ouvert" if d.dayofweek < 5 or f == "F-PAIN" else "ferme"})
    out["calendrier"] = L9.publish(c, sid, "calendar", cal, "2024-01-01T08:00:00")[0].status_code
    lots = [{"effective_date": eff, "store_id": s, "product_id": "YAOURT-NAT-4", "lot_id": f"Y-{s}",
             "expiry_date": str((TODAY + pd.Timedelta(days=4)).date()), "lot_quantity": "12", "unit": "piece",
             "shelf_life_days": "21"} for s in STORES]
    out["peremption"] = L9.publish(c, sid, "perishability", lots, known)[0].status_code
    return out


def wait_job(c, sid, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = c.get(f"/api/spaces/{sid}/inventory/recommendations/job").json()["job"]
        if st and st["state"] != "en_cours":
            return st
        time.sleep(1)
    return {"state": "delai_depasse"}


def main(port: int, creds_out: Path, result_out: Path):
    rng = np.random.default_rng(SEED)
    acc = accounts(creds_out)
    a = login(port, acc["a"]["email"], acc["a"]["password"])
    org = acc["a"]["org"]
    res = {"seed": SEED, "today": str(TODAY.date()), "organisation": ORG, "donnees": "synthétiques", "espaces": {}}
    spec = [(s, nm, p, v[0], v[1], v[2] * f, v[3]) for s, (nm, f) in STORES.items() for p, v in PRODUCTS.items()]
    sid, _, tr = prepare_space(a, org, "Réseau alimentaire", frame(rng, spec, DAYS))
    res["espaces"]["reseau"] = {"id": sid, "entrainement": tr}
    res["espaces"]["reseau"]["referentiel"] = catalog(a, sid, [(p, v[0], v[4], v[5], v[6], v[7]) for p, v in PRODUCTS.items()])
    res["espaces"]["reseau"]["stocks"] = stock_data(a, sid, rng)
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"background": True})
    res["espaces"]["reseau"]["calcul"] = {"http": r.status_code, "fin": wait_job(a, sid)}
    lv = a.get(f"/api/spaces/{sid}/inventory/summary").json().get("levels")
    res["espaces"]["reseau"]["niveaux_publies_par_m05"] = lv
    wspec = [("WEB", "Entrepôt e-commerce", p, v[0], v[1], v[2], v[3]) for p, v in WEB.items()]
    sid2, _, tr2 = prepare_space(a, org, "Commerce en ligne", frame(rng, wspec, DAYS))
    res["espaces"]["en_ligne"] = {"id": sid2, "entrainement": tr2,
                                  "referentiel": catalog(a, sid2, [(p, v[0], "Épicerie fine", "Épicerie en ligne",
                                                                    "Boissons chaudes" if "CAF" in p or "THE" in p or "INFUS" in p else "Gourmandises",
                                                                    "Maison Kora") for p, v in WEB.items()])}
    result_out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str)[:1500])


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
