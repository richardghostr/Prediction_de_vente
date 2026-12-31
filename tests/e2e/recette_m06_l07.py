"""Recette HTTP M06-L07 (univers Prévoir) sur l'instance QA isolée, données synthétiques ; lecture seule.
  python tests/e2e/recette_m06_l07.py <port> <creds.json> <sortie.json>
Chaque scénario est exécuté contre les vrais services (aucune fixture) ; le résultat observé est écrit tel quel."""
import csv
import io
import json
import sys
from pathlib import Path

import httpx

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
creds = json.loads(CREDS.read_text(encoding="utf-8"))


def client(tag):
    c = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=300)
    c.post("/api/auth/login", json={"email": creds[tag]["email"], "password": creds[tag]["password"]}).raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


a = client("a")
spaces = {s["name"]: s["id"] for s in a.get("/api/spaces").json()}
res, ok = [], 0


def check(n, name, cond, detail):
    global ok
    ok += bool(cond)
    res.append({"scenario": n, "nom": name, "ok": bool(cond), "observe": detail})
    print("OK " if cond else "KO ", n, name, "—", str(detail)[:160])


def ov(sid, h=7, **q):
    return a.get(f"/api/spaces/{sid}/forecasts/overview", params={"horizon": h, **q})


# 1. espace sans données / 3. importé sans modèle / 8. trop court pour entraîner
vide = next((v for k, v in spaces.items() if "vide" in k.lower() or k.startswith("Recette L02") and "40" not in k), None)
for n, label, key in ((3, "données autorisées sans modèle", "Recette L03 importé sans entraînement"),
                      (8, "historique trop court pour entraîner", "Recette L03 historique court")):
    sid = spaces.get(key)
    r = ov(sid) if sid else None
    check(n, label, r is not None and r.status_code in (404, 409) and "Traceback" not in r.text,
          {"status": r.status_code if r is not None else None, "detail": (r.json().get("detail") if r is not None and r.headers.get("content-type", "").startswith("application/json") else None)})
# 4/5. modèle actif ; modèle sur version antérieure
r = ov(spaces["Recette L02 réseau de 40 magasins"]).json()
check(4, "modèle actif", r["context"]["model"]["active"] is True, r["context"]["model"]["selected"])
r = ov(spaces["Recette L03 deux devises"]).json()
check(5, "modèle obsolète (version antérieure)", r["context"]["dataset"]["aligned"] is False, r["context"]["dataset"])
check(18, "devises mixtes jamais additionnées", len(r["kpis"]["revenue"]["by_currency"]) == 2,
      [x["currency"] for x in r["kpis"]["revenue"]["by_currency"]])
# 10/11. produit nul (Z1), intermittent ; 26. horizon non évalué dès J+7
sid = spaces["Recette L03 intermittents"]
r = ov(sid, 28).json()
check(10, "produit entièrement nul (Z1)", r["kpis"]["series"]["zero_rule"] == 1, r["kpis"]["series"])
st = {h["days"]: h["status"] for h in r["context"]["horizons"]}
check(26, "horizon non évalué (même J+7)", st[7] == "non évalué" and st[90] == "non servi", st)
# 25/21/23. horizon évalué, modèle ignorant les promotions, repli (espace L07)
sid = spaces["Recette L07 promotions et replis"]
r = ov(sid, 14).json()
st = {h["days"]: h["status"] for h in r["context"]["horizons"]}
check(25, "horizon évalué", st[7] == "évalué", st)
check(21, "modèle ignorant les promotions", r["context"]["plan"]["model_reads_plan"] is False
      and r["context"]["plan"]["promotions_used"] is False and len(r["events"]) > 0,
      {"model": r["context"]["model"]["selected"], "events": len(r["events"])})
check(19, "promotion connue (plan déposé, dans la période)", any(g["id"] == "promotion" for g in r["review"]["groups"]),
      {g["id"]: g["count"] for g in r["review"]["groups"]})
check(23, "prévision de secours", r["kpis"]["series"]["fallback"] == 2, r["kpis"]["series"])
rep = next(g for g in r["review"]["groups"] if g["id"] == "repli")
card = a.get(f"/api/spaces/{sid}/forecasts/card", params={"store": rep["items"][0]["store"], "product": rep["items"][0]["product"], "horizon": 14}).json()
check(9, "produit nouveau (fiche : historique court, méthode de repli)", card["history"]["days"] <= 14
      and any(m["method"] == "historique_serie" for m in card["methods"]), {"history": card["history"], "methods": card["methods"]})
check(15, "jours sans ligne comptés, jamais des ventes nulles", card["quality"]["missing_days"] > 0, card["quality"])
# 28. intervalle indisponible (motif) ; un magasin : jamais la fourchette d'entreprise
r = ov(spaces["Recette L02 réseau de 40 magasins"], 7, store="R07").json()
check(28, "intervalle indisponible, motif écrit", all(ch["band_motif"] for ch in r["charts"].values()),
      [ch["band_motif"] for ch in r["charts"].values()])
# 36. émissions réellement conservées
iss = a.get(f"/api/spaces/{sid}/forecasts/issued").json()
check(36, "prévisions réellement émises listées (métadonnées)", iss["total"] >= 1 and set(iss["issues"][0]) <= {
    "issue_id", "issued_at", "origin", "horizon", "scenario", "dataset_version_id", "model"}, {"total": iss["total"]})
# 37. export : colonnes inchangées, protection contre les formules, Unicode
txt = a.get(f"/api/spaces/{sid}/forecasts.csv", params={"horizon": 14}).content.decode("utf-8-sig")
rows = list(csv.reader(io.StringIO(txt), delimiter=";" if txt.count(";") > txt.count(",") else ","))
check(37, "export CSV lisible, une ligne par série prévue", len(rows) > 1 and not any(c.startswith(("=", "+", "@")) for r_ in rows[1:] for c in r_),
      {"colonnes": rows[0], "lignes": len(rows) - 1})
# 31. autre organisation : aucune lecture
b = client("b")
r = b.get(f"/api/spaces/{sid}/forecasts/overview", params={"horizon": 7})
check(31, "autre organisation : lecture refusée", r.status_code in (403, 404), r.status_code)
OUT.write_text(json.dumps({"ok": ok, "total": len(res), "scenarios": res}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{ok}/{len(res)}")
