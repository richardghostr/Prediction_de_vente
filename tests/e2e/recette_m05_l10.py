"""Recette HTTP M05-L10 (suivi des décisions, promotions, fraîcheur, tâche de fond) sur un uvicorn isolé.

Données synthétiques, graine 50599 (réservée à cette recette, consommée). Préparation identique à L09 (import des
ventes M03, entraînement léger M04 en processus, `HORIZON_ENFORCE_TRAINING_CONTEXT=0` pour la préparation seule) ;
tout le reste passe par HTTP. Le serveur isolé est lancé avec `HORIZON_ENV=development` et
`HORIZON_TODAY=<lendemain du dernier jour de ventes>` (date de décision = aujourd'hui : décision actuelle).

  python -X utf8 tests/e2e/http_recette.py prepare
  python -X utf8 tests/e2e/recette_m05_l10.py PORT OUT.json

Scénarios (mission L10 §21) : A positive ; suivie puis commande déclarée et rapprochée ; quantité modifiée ;
refus ; report ; réception partielle ; retard ; stock insuffisant ; promotion annoncée, ignorée par le modèle ;
rupture après promotion ; marge inconnue ; changement de données et recommandation périmée ; correction
antidatée ; unités ; deux organisations ; lecteur ; absence d'historique ; Z1 ; périssables ; export ; annulation
de calcul ; M03 et M04 toujours servis.
"""
from __future__ import annotations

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
from http_recette import client  # noqa: E402

SEED = L9.recipe_seed(50599)          # 50599 consommée ; rejeu M06 : HORIZON_M06_RECETTE_SEED (60601-60610)
START = L9.START
DAYS_MAIN = 600
END = START + pd.Timedelta(days=DAYS_MAIN - 1)
TODAY = END + pd.Timedelta(days=1)
results = []


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print("OK  " if ok else "KO  ", name, "" if ok else str(detail)[:200], flush=True)


def wait_job(c, sid, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = c.get(f"/api/spaces/{sid}/inventory/recommendations/job").json()["job"]
        if st and st["state"] != "en_cours":
            return st
        time.sleep(0.5)
    return {"state": "delai_depasse"}


def journal_row(c, sid, store, product):
    rows = c.get(f"/api/spaces/{sid}/inventory/journal", params={"store": store, "product": product}).json()["rows"]
    return rows[0] if rows else None


def run(port, out_path):
    rng = np.random.default_rng(SEED)
    a, ca = client(port, "a")
    v, _ = client(port, "v")
    b, cb = client(port, "b")
    org_a, org_b = ca["org"], cb["org"]
    timings = {}
    eff, known = str(END.date()), f"{END.date()}T21:00:00"
    spec = {("M1", "LAIT-001"): ("piece", "regulier"), ("M1", "007"): ("piece", "regulier"),
            ("M1", "FROM-KG"): ("kg", "regulier"), ("M1", "PROMO-1"): ("piece", "regulier"),
            ("M1", "PIECE-RARE"): ("piece", "intermittent"), ("M1", "YAOURT"): ("piece", "regulier"),
            ("M2", "LAIT-001"): ("piece", "regulier"), ("M2", "BEURRE"): ("piece", "regulier")}
    t = time.time()
    sid, ws, tr = L9.prepare_space(a, org_a, "recette-l10-supermarche", L9.sales_frame(rng, DAYS_MAIN, spec))
    timings["entrainement_s"] = round(time.time() - t, 1)
    check("préparation : entraînement M04 de l'espace principal", tr["etat"] == "done", tr)
    sid_empty, _, tr_e = L9.prepare_space(a, org_a, "recette-l10-sans-inventaire",
                                          L9.sales_frame(rng, 210, {("M1", "X"): ("piece", "regulier")}))
    sid_b, _, tr_b = L9.prepare_space(b, org_b, "recette-l10-org-b",
                                      L9.sales_frame(rng, 210, {("M1", "LAIT-001"): ("piece", "regulier")}))
    check("préparation : espaces secondaires", tr_e["etat"] == "done" and tr_b["etat"] == "done", (tr_e, tr_b))

    # ---------------------------------------------------------------- données de stock (HTTP)
    settings = dict(L9.SETTINGS, review_weekday=int(TODAY.dayofweek))
    check("réglages déclarés", a.put(f"/api/spaces/{sid}/inventory/settings", json=settings).status_code == 200)
    stock = {("M1", "LAIT-001"): ("20", "piece"), ("M1", "007"): ("4", "piece"), ("M1", "FROM-KG"): ("7,5", "kg"),
             ("M1", "PROMO-1"): ("15", "piece"), ("M1", "PIECE-RARE"): ("2", "piece"), ("M1", "YAOURT"): ("0", "piece"),
             ("M2", "LAIT-001"): ("25", "piece")}                       # M2/BEURRE : marge inconnue (aucun relevé)
    snaps = [L9.snap(eff, s, p, q, u) for (s, p), (q, u) in stock.items()]
    snaps += [dict(x, measure="reserve", quantity="0") for x in snaps]
    r, _ = L9.publish(a, sid, "stock_snapshot", snaps, known)
    check("relevés publiés", r.status_code == 200, r.text[:300])
    prods = sorted({p for _, p in spec})
    L9.publish(a, sid, "lead_time", [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p,
                                      "nominal_days": "3"} for p in prods], known)
    L9.publish(a, sid, "order_constraint", [{"effective_date": "2024-01-01", "supplier_id": "F1", "product_id": p,
                                             "unit": "kg" if p == "FROM-KG" else "piece", "pack_size": "6",
                                             "min_order_quantity": "", "order_multiple": "",
                                             "max_order_quantity": ""} for p in prods], known)
    sets = []
    for p in prods:
        sets += [{"effective_date": "2024-01-01", "product_id": p, "setting": k, "value": val} for k, val in (
            ("aucun_minimum", "oui"), ("aucun_multiple", "oui"), ("aucun_plafond", "oui"),
            ("convention_delai", "jours_calendaires"), ("nature_unite", "divisible" if p == "FROM-KG" else
                                                        "denombrable"), ("commandes_ouvertes", "aucune"))]
    sets += [{"effective_date": "2024-01-01", "store_id": s, "product_id": p, "setting": "capacite_stockage",
              "value": "500", "unit": u} for (s, p), (_, u) in stock.items()]
    r, _ = L9.publish(a, sid, "item_setting", sets, "2024-01-01T08:00:00")
    check("réglages par article (dont capacités de stockage)", r.status_code == 200, r.text[:300])
    cal = []
    for d in pd.date_range(END - pd.Timedelta(days=14), END + pd.Timedelta(days=70)):
        for s in ("M1", "M2"):
            cal.append({"effective_date": str(d.date()), "kind": "ouverture", "store_id": s, "supplier_id": "",
                        "day_status": "ouvert"})
            cal.append({"effective_date": str(d.date()), "kind": "livraison", "store_id": s, "supplier_id": "F1",
                        "day_status": "ouvert" if d.dayofweek < 5 else "ferme"})
    L9.publish(a, sid, "calendar", cal, "2024-01-01T08:00:00")
    lots = [{"effective_date": eff, "store_id": "M1", "product_id": "YAOURT", "lot_id": "L1",
             "expiry_date": str((TODAY + pd.Timedelta(days=3)).date()), "lot_quantity": "6", "unit": "piece",
             "shelf_life_days": "21"}]
    L9.publish(a, sid, "perishability", lots, known)

    # ---------------------------------------------------------------- calcul en tâche de fond
    t = time.time()
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"background": True})
    r2 = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"background": True})
    check("tâche de fond : 202 et double clic = même tâche", r.status_code == 202 and r2.status_code == 202 and
          r2.json()["job_id"] == r.json()["job_id"] and r2.json()["created"] is False, (r.text[:200], r2.text[:200]))
    st = wait_job(a, sid)
    timings["calcul_s"] = round(time.time() - t, 1)
    check("tâche de fond : terminée, progression complète", st["state"] == "termine" and st["progress"] == 1.0, st)
    s = L9.strict(a.get(f"/api/spaces/{sid}/inventory/summary"))
    fr = (s["recommendations"]["stale"] or {}).get("freshness") or {}
    check("fraîcheur : décision du jour (dates distinctes publiées)", fr.get("status") == "actuelle" and
          fr.get("last_sales_date") == eff and fr.get("decision_date") == str(TODAY.date()), fr)
    doc = L9.rec_doc(ws, st["set_id"])
    k = L9.by_key(doc)
    levels = {f"{x[0]}/{x[1]}": r_["level"] for x, r_ in k.items()}
    pos = [r_ for r_ in doc["recommendations"] if r_["level"] == "A" and (r_["executable_quantity"] or 0) > 0]
    check("A positive exécutable (supermarché)", bool(pos), levels)

    # ---------------------------------------------------------------- priorités et périssables
    cats = {x["key"]: x for x in s["priorities"]["categories"]}
    yaourt = any(i["product_id"] == "YAOURT" for i in cats["rupture"]["items"])
    check("priorités : rupture actuelle (YAOURT à 0)", yaourt, cats["rupture"])
    shown = [(i["store_id"], i["product_id"]) for x in s["priorities"]["categories"] for i in x["items"]]
    check("priorités : chaque produit une seule fois, règle explicite, aucun score",
          len(shown) == len(set(shown)) and all(x["rule"] for x in s["priorities"]["categories"]) and
          "score" not in json.dumps(s["priorities"]["categories"]), s["priorities"]["categories"])
    check("périssables : lot proche de la péremption compté",
          next(x for x in s["indicators"] if x["key"] == "peremption")["value"] == 1, s["indicators"])
    check("marge inconnue : M2/BEURRE sans relevé → aucune A", k[("M2", "BEURRE")]["level"] != "A", levels)
    check("Z1 / intermittent : PIECE-RARE jamais A", k[("M1", "PIECE-RARE")]["level"] != "A", levels)

    # ---------------------------------------------------------------- retours utilisateur
    fb = f"/api/spaces/{sid}/inventory/journal/feedback"
    target = pos[0]
    row = journal_row(a, sid, target["store_id"], target["product_id"])
    r = a.post(fb, json={"decision_id": row["decision_id"], "status": "suivie", "request_id": "a" * 32})
    r_dup = a.post(fb, json={"decision_id": row["decision_id"], "status": "suivie", "request_id": "a" * 32})
    check("suivie : quantité proposée retenue, double clic sans doublon", r.status_code == 201 and
          r_dup.status_code == 200 and r.json()["quantity"] == row["proposal"], (r.text[:200], r_dup.status_code))
    od = str(TODAY.date())
    line = {"order_id": "CMD-L10-1", "line_id": "1", "supplier_id": "F1", "store_id": target["store_id"],
            "product_id": target["product_id"], "ordered_quantity": str(int(row["proposal"])),
            "cancelled_quantity": "0", "unit": target["unit"], "order_date": od,
            "expected_receipt_date": str((TODAY + pd.Timedelta(days=3)).date()), "status": "ouverte",
            "effective_date": od, "source": "recette"}
    r, _ = L9.publish(a, sid, "purchase_order_line", [line], f"{od}T10:00:00")
    check("commande déclarée après la décision", r.status_code == 200, r.text[:200])
    row = journal_row(a, sid, target["store_id"], target["product_id"])
    check("rapprochement proposé, jamais forcé", row["reconciliation"] == "rapprochement_propose", row)
    r = a.post(f"/api/spaces/{sid}/inventory/journal/links", json={
        "decision_id": row["decision_id"], "order_id": "CMD-L10-1", "line_id": "1"})
    check("rapprochement explicite confirmé", r.status_code == 201, r.text[:200])
    rec = [{"effective_date": od, "receipt_id": "R-L10-1",
            "order_id": "CMD-L10-1", "line_id": "1", "store_id": target["store_id"],
            "product_id": target["product_id"], "received_quantity": "6", "unit": target["unit"], "source": "recette"}]
    L9.publish(a, sid, "receipt", rec, f"{od}T11:00:00")
    row = journal_row(a, sid, target["store_id"], target["product_id"])
    check("réception partielle visible sur la décision", row["lines"] and row["lines"][0]["partielle"] is True, row)

    other = [r_ for r_ in doc["recommendations"] if r_["series_key"] != target["series_key"]]
    outs = {}
    bodies = ({"status": "modifiee", "quantity": 18, "motif": "place"}, {"status": "refusee", "motif": "tresorerie"},
              {"status": "reportee", "motif": "fournisseur"})
    for r_, body in zip(other[:3], bodies):
        jr = journal_row(a, sid, r_["store_id"], r_["product_id"])
        outs[body["status"]] = a.post(fb, json={"decision_id": jr["decision_id"], **body}).status_code
    check("modifiée, refusée et reportée enregistrées", list(outs.values()) == [201, 201, 201], outs)
    kg = journal_row(a, sid, "M1", "FROM-KG")
    r = a.post(fb, json={"decision_id": kg["decision_id"], "status": "commande_externe", "quantity": 2.5})
    tl = a.get(f"/api/spaces/{sid}/inventory/journal/items/M1/FROM-KG").json()["timeline"]
    check("unités : 2,5 kg conservé et affiché « 2,5 kg »", r.status_code in (201, 409) and (
        r.status_code == 409 or any("2,5 kg" in x["text"] for x in tl)), (r.text[:200], tl[-2:]))
    z = journal_row(a, sid, "M1", "PIECE-RARE")
    r = a.post(fb, json={"decision_id": z["decision_id"], "status": "suivie"})
    check("Z1 : « suivie » refusée sans quantité proposée", z["proposal"] is not None or (
        r.status_code == 409 and r.json()["detail"]["code"] == "aucune_proposition"), r.text[:200])

    # ---------------------------------------------------------------- retard et alertes
    late = dict(line, order_id="CMD-L10-RETARD", order_date=str((END - pd.Timedelta(days=9)).date()),
                expected_receipt_date=str((END - pd.Timedelta(days=2)).date()),
                effective_date=str((END - pd.Timedelta(days=9)).date()), product_id="LAIT-001", store_id="M2")
    L9.publish(a, sid, "purchase_order_line", [late], f"{eff}T22:00:00")       # connue la veille au soir
    items = L9.strict(a.get(f"/api/spaces/{sid}/inventory/items", params={"flag": "retard"}))
    check("retard : commande attendue non reçue signalée", ("M2", "LAIT-001") in {
        (x["store_id"], x["product_id"]) for x in items["rows"]}, items["rows"])
    al = a.get(f"/api/spaces/{sid}/inventory/journal/alerts").json()
    rules = {x["rule"] for x in al["alerts"]}
    check("alerte : rupture observée (incident opérationnel)", "rupture_observee" in rules, rules)
    check("alertes : sous l'effectif « Non évalué — historique insuffisant. », aucune action automatique",
          all(e["result"] == "Non évalué — historique insuffisant." for e in al["evaluations"]) and
          "aucune" in al["automatic_actions"], al["evaluations"][:2])
    m = a.get(f"/api/spaces/{sid}/inventory/journal/metrics").json()
    check("métriques : population, effectif, dénominateur, provenance publiés",
          all(k_ in m["commandes_constatees"] for k_ in ("population", "n", "denominator", "provenance")) and
          m["commandes_constatees"]["n"] == 1, m["commandes_constatees"])
    check("métriques : gaspillage et surstock non évalués (jamais 0)", m["gaspillage"]["value"] is None and
          m["surstock"]["value"] is None, (m["gaspillage"], m["surstock"]))

    # ---------------------------------------------------------------- promotion annoncée
    snap_dec = (Path(ws.path) / "inventory/journal/decisions" / f"{st['set_id']}.json").read_bytes()
    promo = [{"effective_date": eff, "promotion_id": "PROMO-NOEL", "store_id": "M1", "product_id": "PROMO-1",
              "start_date": str(TODAY.date()),
              "end_date": str((TODAY + pd.Timedelta(days=6)).date()), "status": "prevue",
              "description": "Promotion annoncée"}]
    r, _ = L9.publish(a, sid, "promotion", promo, f"{eff}T22:00:00")              # annoncée la veille au soir
    check("promotion annoncée importée", r.status_code == 200, r.text[:200])
    s2 = L9.strict(a.get(f"/api/spaces/{sid}/inventory/summary"))
    check("promotion : jeu courant signalé « plan promotionnel modifié » (périmé)",
          s2["recommendations"]["stale"]["stale"] and any(
              "promotion" in c_ for c_ in s2["recommendations"]["stale"]["changes"]),
          s2["recommendations"]["stale"]["changes"])
    ver = a.post(f"/api/spaces/{sid}/inventory/recommendations/verify", json={"set_id": st["set_id"]})
    check("recommandation périmée : réutilisation refusée (409)", ver.status_code == 409, ver.text[:200])
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    check("recalcul après promotion", r.status_code == 200, r.text[:200])
    doc2 = L9.rec_doc(ws, r.json()["set_id"])
    check("informations du jour : comptées et signalées « non lues par ce calcul » (convention début de jour)",
          (doc2.get("known_after_decision") or {}).get("total", 0) >= 2 and doc2["known_after_decision"]["note"],
          doc2.get("known_after_decision"))
    p1 = L9.by_key(doc2)[("M1", "PROMO-1")]
    pr = p1.get("promotions") or {}
    check("promotion ignorée par le modèle : jamais A, motif publié, aucun effet chiffré",
          p1["level"] != "A" and pr.get("plan_used") is False and pr.get("simulated_effect") is None and
          pr.get("taken_into_account") is False, {"level": p1["level"], "promo": {k_: pr.get(k_) for k_ in (
              "plan_used", "model_reads_promotions", "taken_into_account")}})
    jour = [dict(promo[0], promotion_id="PROMO-JOUR", product_id="LAIT-001", description="Annonce du jour")]
    L9.publish(a, sid, "promotion", jour, f"{od}T07:00:00")
    r3 = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={})
    lt = L9.by_key(L9.rec_doc(ws, r3.json()["set_id"]))[("M1", "LAIT-001")]["promotions"]
    check("promotion annoncée le jour même : publiée « non lue par ce calcul », jamais ignorée en silence",
          [x["promotion_id"] for x in lt["announced_after_decision"]] == ["PROMO-JOUR"] and
          lt["after_decision_note"] and lt["declared"] == [], lt.get("announced_after_decision"))
    check("décisions passées inchangées après recalcul (immuables)",
          (Path(ws.path) / "inventory/journal/decisions" / f"{st['set_id']}.json").read_bytes() == snap_dec)
    after = [x for x in a.get(f"/api/spaces/{sid}/inventory/journal", params={"size": 200}).json()["rows"]
             if x["product_id"] == "PROMO-1" and x["store_id"] == "M1"]
    check("une décision par produit et par jour (recalcul du même jour non recompté)", len(after) == 1, after)
    # rupture après promotion (relevé à 0 déclaré pendant la promotion)
    r, _ = L9.publish(a, sid, "stock_snapshot", [L9.snap(od, "M1", "PROMO-1", "0", "piece")], f"{od}T23:00:00")
    al = a.get(f"/api/spaces/{sid}/inventory/journal/alerts", params={"product": "PROMO-1"}).json()
    check("rupture pendant la promotion : relevé à 0 → alerte « rupture observée », aucune action automatique",
          r.status_code == 200 and any(x["rule"] == "rupture_observee" for x in al["alerts"]), (r.text[:200], al[
              "alerts"]))

    # ---------------------------------------------------------------- correction antidatée
    before = (Path(ws.path) / "inventory/journal/decisions" / f"{st['set_id']}.json").read_bytes()
    r, _ = L9.publish(a, sid, "stock_snapshot", [L9.snap(eff, "M1", "LAIT-001", "21", "piece")], f"{od}T13:00:00")
    check("correction antidatée acceptée, décision figée inchangée", r.status_code == 200 and (
        Path(ws.path) / "inventory/journal/decisions" / f"{st['set_id']}.json").read_bytes() == before, r.text[:200])

    # ---------------------------------------------------------------- export
    r = a.get(f"/api/spaces/{sid}/inventory/export.csv", params={"kind": "recommandations"})
    check("export : fraîcheur indiquée", r.status_code == 200 and any(
        x in r.content.decode("utf-8-sig") for x in ("Décision du jour", "CONSULTATION HISTORIQUE",
                                                     "JEU PÉRIMÉ")), r.text[:200])

    # ---------------------------------------------------------------- organisations, lecteur, sans historique
    check("autre organisation : journal introuvable (404)",
          b.get(f"/api/spaces/{sid}/inventory/journal").status_code == 404)
    check("autre organisation : retour refusé (404)", b.post(fb, json={"decision_id": row["decision_id"],
                                                                       "status": "refusee"}).status_code == 404)
    check("lecteur : lit le suivi, ne peut ni répondre ni rapprocher ni annuler",
          v.get(f"/api/spaces/{sid}/inventory/journal").status_code == 200 and [
              v.post(fb, json={"decision_id": row["decision_id"], "status": "refusee"}).status_code,
              v.post(f"/api/spaces/{sid}/inventory/journal/links", json={"decision_id": row["decision_id"],
                                                                         "order_id": "X", "line_id": "1"}).status_code,
              v.post(f"/api/spaces/{sid}/inventory/recommendations/job/cancel", json={}).status_code] == [403] * 3)
    e = a.get(f"/api/spaces/{sid_empty}/inventory/journal/metrics").json()
    check("sans historique : aucune décision, mesures « non évaluées »", e["n_decisions"] == 0 and
          not e["commandes_constatees"]["evaluated"], e["commandes_constatees"])

    # ---------------------------------------------------------------- annulation d'un calcul
    r = a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={"background": True})
    cur_before = L9.strict(a.get(f"/api/spaces/{sid}/inventory/recommendations")).get("set", {}).get("set_id")
    cr = a.post(f"/api/spaces/{sid}/inventory/recommendations/job/cancel", json={})
    st3 = wait_job(a, sid)
    cur_after = L9.strict(a.get(f"/api/spaces/{sid}/inventory/recommendations")).get("set", {}).get("set_id")
    check("annulation : calcul annulé sans publication (ou terminé avant l'annulation)",
          (st3["state"] == "annule" and cur_after == cur_before and st3["set_id"] is None) or
          (st3["state"] == "termine" and cr.status_code in (200, 409)), (st3, cr.status_code))

    # ---------------------------------------------------------------- M03 / M04 toujours servis
    check("M03 : qualité des données servie", a.get(f"/api/spaces/{sid}/data-quality").status_code == 200)
    check("M04 : prévisions servies", a.get(f"/api/spaces/{sid}/forecasts").status_code == 200)

    out = {"seed": SEED, "today": str(TODAY.date()), "timings": timings, "levels": levels,
           "annulation_observee": st3["state"], "annulation_progression": st3.get("progress"),
           "spaces": {"principal": sid, "sans_inventaire": sid_empty, "org_b": sid_b},
           "checks": results, "passed": sum(r_["ok"] for r_ in results), "total": len(results)}
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(json.dumps({"passed": out["passed"], "total": out["total"]}))
    return 0 if all(r_["ok"] for r_ in results) else 1


if __name__ == "__main__":
    sys.exit(run(int(sys.argv[1]), sys.argv[2]))
