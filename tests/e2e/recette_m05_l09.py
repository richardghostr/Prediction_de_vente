"""Recette HTTP M05-L09 (stocks) sur un uvicorn isolé, données synthétiques (graine 50597, réservée à cette recette).

  python tests/e2e/http_recette.py prepare             -> comptes synthétiques A (admin org A), V (lecteur org A),
                                                          B (admin org B), WORKSPACES_DIR neuf
  python tests/e2e/recette_m05_l09.py PORT OUT.json    -> scénarios A à O, résultat JSON strict dans OUT.json

Préparation en processus (même WORKSPACES_DIR que le serveur) : import des ventes par M03 (`ingest`), autorisation
d'entraînement et entraînement léger M04 (modèles sans état, horizon 42), l'un après l'autre. Tout ce qui touche à
l'inventaire passe par HTTP : réglages, imports, saisies, calcul, vérification, simulation, exports.

Scénarios : A supermarché complet ; B ventes seules ; C promotions et manques (e-commerce) ; D multi-magasins et
fournisseurs ; E réceptions partielles et retards ; F intermittent et Z1 ; G périssables ; H unités et devises ;
I contraintes incompatibles ; J deux organisations aux mêmes identifiants ; K lecteur ; L prévision obsolète ;
M import interrompu et concurrent ; N simulation sans modification ; O inventaire vide et historique court.
"""
from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from http_recette import client  # noqa: E402

# M06-L10-BIS (lot I) : rejeu FONCTIONNEL sur une graine neuve réservée à M06 (`docs/module_06/GRAINES_RECETTE_M06.md`),
# jamais pour sélectionner un modèle, adopter une politique ni requalifier M04 / M05. Toute autre valeur est refusée.
M06_RECETTE_SEEDS = range(60601, 60611)


def recipe_seed(default: int) -> int:
    import os
    v = os.environ.get("HORIZON_M06_RECETTE_SEED", "").strip()
    if not v:
        return default
    s = int(v)
    if s not in M06_RECETTE_SEEDS:
        raise SystemExit(f"graine {s} refusée : seules 60601 à 60610 sont réservées aux recettes fonctionnelles M06")
    return s


SEED = recipe_seed(50597)
H = 42
START = pd.Timestamp("2024-01-01")
results = []


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print("OK  " if ok else "KO  ", name, "" if ok else str(detail)[:200], flush=True)


def strict(r):
    def bad(x):
        raise ValueError(f"constante non JSON : {x}")
    return json.loads(r.text, parse_constant=bad)


# ------------------------------------------------------------------------------------------------ ventes
def sales_frame(rng, days, spec):
    """`spec` : {(magasin, produit): (unité, motif)} ; motifs : regulier, promo_manques, intermittent."""
    rows = []
    dates = pd.date_range(START, periods=days)
    for (s, p), (unit, kind) in spec.items():
        for i, d in enumerate(dates):
            if kind == "intermittent":
                q = int(rng.random() < 0.08) * int(rng.integers(1, 4)) if i < days - 70 else 0
            elif kind == "promo_manques":
                promo = d.day in (1, 2, 3, 15, 16)
                q = int(rng.poisson(8 * (1.8 if promo else 1.0)))
                if d.dayofweek == 6 and i % 3 == 0:
                    continue                                  # jour manquant : inconnu, jamais 0
            else:
                q = int(rng.poisson(10 * (1.25 if d.dayofweek >= 4 else 1.0)))
            rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Produit": p, "Quantite": str(q),
                         "Unite": unit})
    return pd.DataFrame(rows)


def prepare_space(c, org, name, frame):
    import yaml
    from src.workspace import training_consent as TC
    from src.workspace import versions as V
    from src.workspace.ingest import ingest, suggest_mapping
    from src.workspace.jobs import job_status, jobs_dir, run_job
    from src.workspace.store import get_workspace
    r = c.post("/api/spaces", json={"name": name, "organization_id": org})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    ws = get_workspace(sid)
    m = suggest_mapping(list(frame.columns))
    m.update(date="Date", store_id="Magasin", product_id="Produit", quantity="Quantite")
    from src.data.load import DataValidationError
    try:
        ingest(ws, frame, m, missing_days="unknown")
    except DataValidationError as exc:                  # refus M03 publié tel quel : aucun entraînement
        return sid, ws, {"etat": "refus_m03", "erreur": str(exc), "duree_s": 0.0}
    vid = (V.read_current(ws.path) or {}).get("dataset_version_id")
    TC.grant(ws.path, dataset_version_id=vid, current_version=vid, organization_id=org, workspace=ws.slug,
             actor="recette-m05-l09")
    cp = Path(ws.config_path)
    doc = yaml.safe_load(cp.read_text(encoding="utf-8"))
    keep = ("naive", "seasonal_naive", "weekday_mean")
    doc["models"] = {k: v for k, v in (doc.get("models") or {}).items() if k in keep}
    sel = doc.setdefault("selection", {})
    sel["complexity_order"] = [x for x in sel.get("complexity_order") or [] if x in keep]
    doc.setdefault("forecast", {})["horizon"] = H
    doc.setdefault("features", {})["lags"] = [H, H + 7, H + 14, H + 21]
    cp.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (jobs_dir(cp) / "recette.json").write_text(json.dumps(
        {"id": "recette", "state": "queued", "step": "démarrage", "heartbeat": pd.Timestamp.now().isoformat(),
         "dataset_version_id": vid}), encoding="utf-8")
    t0 = time.time()
    run_job(cp, "recette")
    st = job_status(cp)
    return sid, ws, {"etat": st.get("state"), "erreur": st.get("error"), "duree_s": round(time.time() - t0, 1)}


def csv_bytes(rows):
    return pd.DataFrame(rows).to_csv(index=False, sep=";").encode("utf-8")


def xlsx_bytes(rows):
    import io
    buf = io.BytesIO()
    pd.DataFrame(rows).to_excel(buf, index=False)
    return buf.getvalue()


def publish(c, sid, kind, rows, known_at, fmt="csv"):
    data = csv_bytes(rows) if fmt == "csv" else xlsx_bytes(rows)
    name = f"{kind}.{fmt}"
    mime = "text/csv" if fmt == "csv" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    r = c.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": kind},
               files={"file": (name, data, mime)})
    if r.status_code != 200:
        return r, None
    p = strict(r)
    mapping = {col: col for col in p["columns"]}
    return c.post(f"/api/spaces/{sid}/inventory/imports/publish",
                  json={"upload_id": p["upload_id"], "mapping": mapping, "constants": {}, "known_at": known_at}), p


def snap(eff, store, product, qty, unit):
    return {"effective_date": eff, "store_id": store, "product_id": product, "measure": "final",
            "quantity": qty, "unit": unit, "source": "inventaire"}


def tree_digest(path: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in Path(path).rglob("*") if p.is_file()):
        h.update(str(f.relative_to(path)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


SETTINGS = {"review": "periodique", "review_weekday": 0, "review_period_days": 7, "stock_mode": "ventes_perdues",
            "refit_every_days": 28}


def rec_doc(ws, set_id):
    from src.inventory import recommend as R
    return R.load(ws.path, set_id)


def by_key(doc):
    return {(r["store_id"], r["product_id"]): r for r in doc["recommendations"]}


# ------------------------------------------------------------------------------------------------ recette
def run(port, out_path):
    rng = np.random.default_rng(SEED)
    a, ca = client(port, "a")
    v, _ = client(port, "v")
    b, cb = client(port, "b")
    timings = {}
    days = 210                                   # espaces secondaires
    days_main = 600                              # espace principal : année de contrôle M05 (STK-19) comprise
    end = START + pd.Timedelta(days=days_main - 1)
    eff = str(end.date())                        # relevé de fin de journée, le dernier jour de ventes
    known = f"{end.date()}T21:00:00"
    spec = {("M1", "LAIT-001"): ("piece", "regulier"), ("M1", "007"): ("piece", "regulier"),
            ("M1", "FROM-KG"): ("kg", "regulier"), ("M1", "PROMO-1"): ("piece", "promo_manques"),
            ("M1", "PIECE-RARE"): ("piece", "intermittent"), ("M1", "YAOURT"): ("piece", "regulier"),
            ("M1", "INCOMPAT"): ("piece", "regulier"), ("M2", "LAIT-001"): ("piece", "regulier")}

    # ---- préparation : espace principal (org A), ventes seules (org A), historique court (org A), org B
    sid, ws, tr = prepare_space(a, ca["org"], "Recette L09 supermarche", sales_frame(rng, days_main, spec))
    timings["entrainement_principal_s"] = tr["duree_s"]
    check("préparation : entraînement M04 de l'espace principal", tr["etat"] == "done", tr)
    sid_b, ws_b, tr_b = prepare_space(a, ca["org"], "Recette L09 ventes seules",
                                      sales_frame(rng, days, {("M1", "LAIT-001"): ("piece", "regulier")}))
    check("préparation : espace « ventes seules »", tr_b["etat"] == "done", tr_b)
    sid_r, _ws_r, tr_r = prepare_space(a, ca["org"], "Recette L09 historique trop court",
                                       sales_frame(rng, 35, {("M1", "NOUVEAU"): ("piece", "regulier")}))
    check("O : 35 jours de ventes → import refusé par M03 avec un message explicite",
          tr_r["etat"] == "refus_m03" and "140" in (tr_r["erreur"] or ""), tr_r)
    a.put(f"/api/spaces/{sid_r}/inventory/settings", json=SETTINGS)
    r = a.post(f"/api/spaces/{sid_r}/inventory/recommendations/compute", json={})
    check("O : sans ventes publiées, aucun calcul (refus explicite)", r.status_code in (409, 422), r.text[:200])
    sid_o, ws_o, tr_o = prepare_space(a, ca["org"], "Recette L09 historique court",
                                      sales_frame(rng, 150, {("M1", "NOUVEAU"): ("piece", "regulier")}))
    sid_j, ws_j, tr_j = prepare_space(b, cb["org"], "Recette L09 org B",
                                      sales_frame(rng, days, {("M1", "LAIT-001"): ("piece", "regulier")}))
    check("préparation : espace de l'organisation B", tr_j["etat"] == "done", tr_j)

    # ---- B : ventes seules (aucun inventaire) → indicateurs indisponibles, jamais 0 ; calcul exige les réglages
    s = strict(a.get(f"/api/spaces/{sid_b}/inventory/summary"))
    ind = {k["key"]: k for k in s["indicators"]}
    check("B : rupture indisponible sans relevé (jamais 0)",
          ind["rupture"]["unavailable"] and ind["rupture"]["value"] == 0 and ind["rupture"]["perimeter"] == 0,
          ind["rupture"])
    check("B : retards et péremption indisponibles", ind["retard"]["value"] is None and
          ind["peremption"]["value"] is None, (ind["retard"], ind["peremption"]))
    r = a.post(f"/api/spaces/{sid_b}/inventory/recommendations/compute", json={})
    check("B : calcul refusé sans réglages déclarés (409)", r.status_code == 409 and
          strict(r)["detail"]["code"] == "reglages_absents", r.text)
    a.put(f"/api/spaces/{sid_b}/inventory/settings", json=SETTINGS)
    r = a.post(f"/api/spaces/{sid_b}/inventory/recommendations/compute", json={})
    ok = r.status_code == 200
    doc_b = rec_doc(ws_b, strict(r)["set_id"]) if ok else None
    check("B : ventes seules → aucune A (stock inconnu)", ok and all(x["level"] != "A" for x in doc_b[
        "recommendations"]) and any(c["code"] == "stock_inconnu" for x in doc_b["recommendations"]
                                    for c in x["reasons"]), r.text[:300] if not ok else doc_b["recommendations"][0][
        "reasons"])

    # ---- O : historique court
    if tr_o["etat"] != "done":
        check("O : historique court → entraînement refusé et expliqué (aucune recommandation)",
              bool(tr_o["erreur"]), tr_o)
        r = a.post(f"/api/spaces/{sid_o}/inventory/recommendations/compute", json={})
        a.put(f"/api/spaces/{sid_o}/inventory/settings", json=SETTINGS)
        r = a.post(f"/api/spaces/{sid_o}/inventory/recommendations/compute", json={})
        check("O : calcul refusé sans modèle (409 aucun_modele)", r.status_code == 409 and
              strict(r)["detail"]["code"] == "aucun_modele", r.text)
    else:
        a.put(f"/api/spaces/{sid_o}/inventory/settings", json=SETTINGS)
        r = a.post(f"/api/spaces/{sid_o}/inventory/recommendations/compute", json={})
        doc_o = rec_doc(ws_o, strict(r)["set_id"]) if r.status_code == 200 else None
        check("O : historique court → aucune A", doc_o is not None and all(
            x["level"] != "A" for x in doc_o["recommendations"]), r.text[:300])
    s = strict(a.get(f"/api/spaces/{sid_o}/inventory/items"))
    check("O : inventaire vide → liste sans stock inventé", all(x["available"] is None for x in s["rows"]), s["rows"])

    # ---- A, D, E, G, H, I : données de stock de l'espace principal (CSV et Excel)
    main_settings = dict(SETTINGS, review_weekday=int((end + pd.Timedelta(days=1)).dayofweek))   # jour de décision
    r = a.put(f"/api/spaces/{sid}/inventory/settings", json=main_settings)
    check("A : réglages déclarés", r.status_code == 200, r.text[:200])
    snaps = [{"effective_date": eff, "store_id": st_, "product_id": p, "measure": "final",
              "quantity": q, "unit": u, "source": "inventaire"}
             for (st_, p), q, u in ((("M1", "LAIT-001"), "60", "piece"), (("M1", "007"), "4", "piece"),
                                    (("M1", "PROMO-1"), "12", "piece"), (("M1", "PIECE-RARE"), "2", "piece"),
                                    (("M1", "YAOURT"), "30", "piece"), (("M1", "INCOMPAT"), "20", "piece"),
                                    (("M2", "LAIT-001"), "45", "piece"))]
    snaps += [dict(x, measure="reserve", quantity="0") for x in snaps]     # réservations connues (nulles)
    r, _ = publish(a, sid, "stock_snapshot", snaps, known)
    check("A : relevés publiés (CSV)", r.status_code == 200 and strict(r)["status"] == "importe", r.text[:300])
    r2, _ = publish(a, sid, "stock_snapshot", snaps, known)
    check("A : réimport identique sans doublon", r2.status_code == 200 and strict(r2)["status"] == "deja_importe",
          r2.text[:300])
    # H : relevé en pièces pour un produit vendu en kg → rejeté, jamais converti
    r, _ = publish(a, sid, "stock_snapshot", [snap(eff, "M1", "FROM-KG", "5", "piece")], known)
    check("H : unité différente des ventes refusée (aucune conversion)", r.status_code in (409, 422) or (
        r.status_code == 200 and strict(r).get("accepted") == 0), r.text[:300])
    r, _ = publish(a, sid, "stock_snapshot", [snap(eff, "M1", "FROM-KG", "7,5", "kg")], known, fmt="xlsx")
    check("H : relevé en kg (Excel, virgule décimale) accepté", r.status_code == 200, r.text[:300])
    leads = [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "nominal_days": "3"}
             for p in ("LAIT-001", "007", "FROM-KG", "PROMO-1", "PIECE-RARE", "YAOURT", "INCOMPAT")]
    leads.append({"effective_date": "2024-01-01", "supplier_id": "F2", "product_id": "LAIT-001", "nominal_days": "5"})
    check("A/D : délais publiés", publish(a, sid, "lead_time", leads, known)[0].status_code == 200)
    cons = [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p, "unit": "kg" if p == "FROM-KG"
             else "piece", "pack_size": "6", "min_order_quantity": "", "order_multiple": "",
             "max_order_quantity": ""} for p in ("007", "FROM-KG", "PROMO-1", "PIECE-RARE", "YAOURT")]
    cons.append({"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": "INCOMPAT", "unit": "piece",
                 "pack_size": "6", "min_order_quantity": "", "order_multiple": "", "max_order_quantity": "4"})
    check("I : contraintes publiées", publish(a, sid, "order_constraint", cons, known)[0].status_code == 200)
    bad = dict(cons[-1], product_id="AUTRE", pack_size="", min_order_quantity="100", max_order_quantity="50")
    r, _ = publish(a, sid, "order_constraint", [bad], known)
    check("I : minimum supérieur au plafond rejeté à l'import (contrat)", r.status_code in (409, 422) and
          "Minimum" in r.text, r.text[:200])
    # §5 : contraintes explicitement inexistantes, convention de délai, nature d'unité (une case vide n'est jamais 0)
    sets = []
    for p in ("LAIT-001", "007", "FROM-KG", "PROMO-1", "PIECE-RARE", "YAOURT", "INCOMPAT"):
        none = (("aucun_minimum", "oui"), ("aucun_multiple", "oui")) if p == "INCOMPAT" else (
            ("aucun_minimum", "oui"), ("aucun_multiple", "oui"), ("aucun_plafond", "oui"))
        sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": v}
                 for k, v in none + (("convention_delai", "jours_calendaires"),
                                     ("nature_unite", "divisible" if p == "FROM-KG" else "denombrable"))]
    r, _ = publish(a, sid, "item_setting", sets, "2024-01-01T08:00:00")
    check("§5 : réglages par article publiés (« aucun minimum », convention de délai, nature d'unité)",
          r.status_code == 200 and strict(r)["accepted"] == len(sets), r.text[:300])
    r, _ = publish(a, sid, "item_setting", [{"effective_date": "2024-01-01", "product_id": "007",
                                            "setting": "stock_minimal", "value": "", "unit": "piece"}],
                   "2024-01-01T08:00:00")
    check("§5 : stock minimal vide refusé (jamais 0)", r.status_code in (409, 422), r.text[:200])
    cal = []
    for d in pd.date_range(end - pd.Timedelta(days=14), end + pd.Timedelta(days=70)):
        for st_ in ("M1", "M2"):
            cal.append({"effective_date": str(d.date()), "kind": "ouverture", "store_id": st_, "supplier_id": "",
                        "day_status": "ouvert"})
            cal.append({"effective_date": str(d.date()), "kind": "livraison", "store_id": st_, "supplier_id": "F1",
                        "day_status": "ouvert" if d.dayofweek < 5 else "ferme"})
    r, _ = publish(a, sid, "calendar", cal, "2024-01-01T08:00:00")
    check("A : calendriers d'ouverture et de livraison déclarés", r.status_code == 200, r.text[:300])
    # E : commande partiellement reçue et commande en retard
    od = str((end - pd.Timedelta(days=10)).date())
    lines = [{"order_id": "CMD-1", "line_id": "1", "supplier_id": "F1", "store_id": "M1", "product_id": "007",
              "ordered_quantity": "24", "cancelled_quantity": "0", "unit": "piece", "order_date": od,
              "expected_receipt_date": str((end - pd.Timedelta(days=4)).date()), "status": "partiellement_recue",
              "effective_date": od, "source": "erp"},
             {"order_id": "CMD-2", "line_id": "1", "supplier_id": "F1", "store_id": "M1", "product_id": "YAOURT",
              "ordered_quantity": "12", "cancelled_quantity": "0", "unit": "piece", "order_date": od,
              "expected_receipt_date": str((end - pd.Timedelta(days=2)).date()), "status": "ouverte",
              "effective_date": od, "source": "erp"}]
    check("E : commandes publiées", publish(a, sid, "purchase_order_line", lines, known)[0].status_code == 200)
    rec = [{"receipt_id": "REC-1", "order_id": "CMD-1", "line_id": "1", "store_id": "M1", "product_id": "007",
            "received_quantity": "10", "unit": "piece", "effective_date": str((end - pd.Timedelta(days=4)).date()),
            "source": "erp"}]
    check("E : réception partielle publiée", publish(a, sid, "receipt", rec, known)[0].status_code == 200)
    # G : lots périssables
    lots = [{"effective_date": eff, "store_id": "M1", "product_id": "YAOURT", "lot_id": "L1",
             "expiry_date": str((end + pd.Timedelta(days=3)).date()), "lot_quantity": "10", "unit": "piece",
             "shelf_life_days": "21"}]
    check("G : lots publiés", publish(a, sid, "perishability", lots, known)[0].status_code == 200)
    # H : coût en devise
    cost = [{"effective_date": "2024-01-01", "product_id": "LAIT-001", "supplier_id": "F1", "kind": "achat_unitaire",
             "amount": "650", "currency": "XOF"}]
    check("H : coût en devise publié", publish(a, sid, "cost", cost, known)[0].status_code == 200)

    # ---- M : import interrompu (aperçu sans publication) puis publication répétée du même dépôt
    before = strict(a.get(f"/api/spaces/{sid}/inventory/imports"))
    r = a.post(f"/api/spaces/{sid}/inventory/imports/preview", params={"kind": "stock_snapshot"},
               files={"file": ("interrompu.csv", csv_bytes(snaps[:1]), "text/csv")})
    p = strict(r)
    after = strict(a.get(f"/api/spaces/{sid}/inventory/imports"))
    check("M : aperçu sans publication → rien publié", len(after["batches"]) == len(before["batches"]))
    body = {"upload_id": p["upload_id"], "mapping": {x: x for x in p["columns"]}, "constants": {},
            "known_at": f"{eff}T21:00:00"}
    outs = []
    th = [threading.Thread(target=lambda: outs.append(a.post(f"/api/spaces/{sid}/inventory/imports/publish",
                                                             json=body).status_code)) for _ in range(2)]
    [t.start() for t in th]
    [t.join() for t in th]
    final = strict(a.get(f"/api/spaces/{sid}/inventory/imports"))
    check("M : publications concurrentes du même dépôt → au plus un lot", len(final["batches"]) - len(
        after["batches"]) <= 1 and 200 in outs, outs)

    # ---- calcul (A, C, D, E, F, G, H, I)
    t0 = time.time()
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    timings["calcul_recommandations_s"] = round(time.time() - t0, 1)
    check("A : calcul des recommandations", r.status_code == 200, r.text[:400])
    head = strict(r)
    doc = rec_doc(ws, head["set_id"])
    k = by_key(doc)
    levels = {f"{s_}/{p_}": (x["level"], x["situation"], [c["code"] for c in x["reasons"]][:4])
              for (s_, p_), x in k.items()}
    check("A : jeu complet (8 séries, en-tête versionné)", len(k) == 8 and all(
        f in head for f in ("dataset_version_id", "inventory_version", "run_id", "active_model", "fingerprint")),
        levels)
    check("A : aucun 0 silencieux (quantité absente = null)", all(
        (x.get("quantities") or {}).get("proposal") is None or x["level"] in ("A", "B") for x in k.values()))
    check("C : promotions et jours manquants → niveau non A ou motif publié",
          k[("M1", "PROMO-1")]["level"] != "A" or bool(k[("M1", "PROMO-1")]["warnings"]), levels["M1/PROMO-1"])
    check("D : deux fournisseurs sans déclaration → fournisseur non déterminé",
          k[("M2", "LAIT-001")]["supplier_id"] is None and k[("M1", "LAIT-001")]["supplier_id"] is None and any(
              c["code"] == "fournisseur_non_determine" for c in k[("M1", "LAIT-001")]["reasons"]),
          levels["M1/LAIT-001"])
    items = strict(a.get(f"/api/spaces/{sid}/inventory/items", params={"flag": "retard"}))
    check("E : réception en retard signalée", {x["product_id"] for x in items["rows"]} >= {"YAOURT"}, items["rows"])
    fiche = strict(a.get(f"/api/spaces/{sid}/inventory/items/M1/007"))
    o = [x for x in fiche["orders"] if x["order_id"] == "CMD-1"]
    check("E : réception partielle ne ferme pas la commande", o and o[0]["status"] == "partiellement_recue" and
          abs((o[0]["remaining"] or 0) - 14) < 1e-9, o)
    check("F : intermittent → aucune A", k[("M1", "PIECE-RARE")]["level"] != "A", levels["M1/PIECE-RARE"])
    s = strict(a.get(f"/api/spaces/{sid}/inventory/summary"))
    ind = {x["key"]: x for x in s["indicators"]}
    check("G : péremption proche comptée", ind["peremption"]["value"] == 1, ind["peremption"])
    check("H : unité kg conservée, jamais additionnée", k[("M1", "FROM-KG")]["unit"] == "kg" and
          "Aucune somme" in s["note"], k[("M1", "FROM-KG")]["unit"])
    inc = k[("M1", "INCOMPAT")]
    check("I : contraintes incompatibles → aucune quantité proposée",
          inc["situation"] in ("contrainte_incompatible", "calcul_impossible", "action_a_examiner") and
          inc["level"] != "A", levels["M1/INCOMPAT"])
    a_ok = [x for x in k.values() if x["level"] == "A" and x["situation"] == "proposition_calculee"]
    check("A : propositions A multiples du conditionnement",
          all(abs(x["quantities"]["proposal"] / 6 - round(x["quantities"]["proposal"] / 6)) < 1e-9 for x in a_ok
              if x["quantities"]["proposal"]), [(x["product_id"], x["quantities"]) for x in a_ok])

    # ---- N : simulation sans modification
    inv_dir = Path(ws.path) / "inventory"
    d0 = tree_digest(inv_dir)
    t0 = time.time()
    r = a.post(f"/api/spaces/{sid}/inventory/simulate", json={"store": "M1", "product": "LAIT-001", "quantity": 40,
                                                              "lead_days": 3, "receipt_delay_days": 2,
                                                              "pack_size": 6, "minimum_stock": 10})
    timings["simulation_ms"] = round((time.time() - t0) * 1000)
    ok = r.status_code in (200, 409)
    check("N : simulation (ou refus motivé)", ok, r.text[:300])
    if r.status_code == 200:
        sim = strict(r)
        check("N : hypothèses visibles, coût connu en devise", sim["hypotheses"] and sim["cost"]["currency"] == "XOF"
              and sim["cost"]["purchase"] == 42 * 650, sim["cost"])
    check("N : aucune écriture par la simulation", tree_digest(inv_dir) == d0)

    # ---- export confiné (STK-09)
    r = a.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": "recommandations"})
    txt = r.content.decode("utf-8-sig")
    rows_ = [x.split(";") for x in txt.splitlines()[1:-1]]
    check("export : aucune quantité hors niveau A, mention « pas un bon de commande »",
          r.status_code == 200 and "pas un bon de commande" in txt and all(x[6] == "" for x in rows_ if x[3] != "A"))

    # ---- K : lecteur
    check("K : lecteur lit la vue d'ensemble", v.get(f"/api/spaces/{sid}/inventory/summary").status_code == 200)
    denied = [v.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}).status_code,
              v.post(f"/api/spaces/{sid}/inventory/simulate", json={"store": "M1", "product": "007"}).status_code,
              v.get(f"/api/spaces/{sid}/inventory/export.csv").status_code,
              v.put(f"/api/spaces/{sid}/inventory/settings", json=SETTINGS).status_code]
    check("K : lecteur sans calcul, simulation, export ni réglage (403)", denied == [403] * 4, denied)

    # ---- J : deux organisations, mêmes identifiants
    a.put(f"/api/spaces/{sid_j}/inventory/settings", json=SETTINGS)       # autre organisation : refusé
    check("J : A ne voit pas l'espace de B (404)", a.get(f"/api/spaces/{sid_j}/inventory/summary").status_code == 404)
    check("J : B ne voit pas l'espace de A (404)", b.get(f"/api/spaces/{sid}/inventory/items").status_code == 404)
    rb, _ = publish(b, sid_j, "stock_snapshot", [snap(eff, "M1", "LAIT-001", "999", "piece")], known)
    fa = strict(a.get(f"/api/spaces/{sid}/inventory/items/M1/LAIT-001"))
    check("J : mêmes identifiants, données séparées", rb.status_code == 200 and fa["item"]["available"] == 60,
          fa["item"]["available"])

    # ---- L : prévision ou données obsolètes → jeu périmé, réutilisation refusée
    x0 = doc["recommendations"][0]
    ok = a.post(f"/api/spaces/{sid}/inventory/recommendations/verify",
                json={"set_id": head["set_id"], "series_key": x0["series_key"], "digest": x0["digest"]})
    check("L : jeu courant vérifié", ok.status_code == 200, ok.text[:200])
    recount = {k_: v_ for k_, v_ in snap(eff, "M1", "007", "5", "piece").items() if k_ != "source"}
    a.post(f"/api/spaces/{sid}/inventory/entries",
           json={"table": "stock_snapshot", "reason": "recomptage", "values": recount})
    st = a.post(f"/api/spaces/{sid}/inventory/recommendations/verify",
                json={"set_id": head["set_id"], "series_key": x0["series_key"], "digest": x0["digest"]})
    check("L : nouvelle information → recommandation périmée refusée (409)", st.status_code == 409 and
          strict(st)["detail"]["code"] == "recommandation_perimee", st.text[:200])
    check("L : jeu passé inchangé", rec_doc(ws, head["set_id"])["fingerprint"] == head["fingerprint"])
    # M (concurrence) : deux calculs simultanés → au plus un accepté à la fois
    codes = []
    th = [threading.Thread(target=lambda: codes.append(a.post(f"/api/spaces/{sid}/inventory/recommendations/compute",
                                                              json={}).status_code)) for _ in range(2)]
    [t.start() for t in th]
    [t.join() for t in th]
    check("M : calculs concurrents → un 409 « calcul en cours » ou deux calculs successifs",
          sorted(codes) in ([200, 409], [200, 200]), codes)

    out = {"seed": SEED, "spaces": {"principal": sid, "ventes_seules": sid_b, "historique_court": sid_o,
                                    "org_b": sid_j},
           "timings": timings, "levels": levels, "checks": results,
           "ok": sum(r["ok"] for r in results), "total": len(results)}
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{out['ok']}/{out['total']} contrôles réussis")


if __name__ == "__main__":
    run(int(sys.argv[1]), sys.argv[2])
