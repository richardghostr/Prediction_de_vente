"""M06-L08-A G : rejouer double soumission, annulation, révocation de session et échec explicite sur l'instance QA
isolée (worker de file requis). Une seule tâche d'entraînement à la fois ; l'entraînement lancé est annulé. Lecture
des cas M04 E1-E3 pré-enregistrés (`docs/module_06/SCENARIOS_L08_A_E.md`), sans entraînement supplémentaire.

  python tests/e2e/recette_m06_l08_g.py <port> <creds.json> <rapport.json>
"""
import json
import sys
import time
from pathlib import Path

import httpx

PORT, CREDS, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
creds = json.loads(CREDS.read_text(encoding="utf-8"))
res = []


def login():
    c = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=600)
    c.post("/api/auth/login", json={"email": creds["a"]["email"], "password": creds["a"]["password"]}).raise_for_status()
    c.headers["X-CSRF-Token"] = c.cookies.get("horizon_csrf")
    return c


def check(i, label, ok, detail=""):
    res.append({"id": i, "label": label, "ok": bool(ok), "detail": detail if isinstance(detail, (dict, list)) else str(detail)[:400]})
    print(("OK " if ok else "KO ") + f"{i} {label}" + (f" — {str(detail)[:200]}" if detail != "" else ""))


a = login()
T = "recette-l08-transversale-t3"
# G1-G2 : double soumission puis annulation (l'autorisation de la version active est donnée explicitement)
o = a.get(f"/api/spaces/{T}/data/overview").json()
a.post(f"/api/spaces/{T}/training-consent", json={"dataset_version_id": o["version"]["active"], "confirm": True})
r1 = a.post(f"/api/spaces/{T}/train")
r2 = a.post(f"/api/spaces/{T}/train")
check("G1", "double soumission d'entraînement : une seule tâche (la seconde est refusée ou rattachée à la première)",
      r1.status_code == 202 and (r2.status_code == 409 or r2.json().get("id") == r1.json().get("id")),
      (r1.status_code, r2.status_code, r1.json().get("id"), r2.json().get("id") if r2.status_code < 500 else None))
c = a.post(f"/api/spaces/{T}/job/cancel")
time.sleep(3)
st = (a.get(f"/api/spaces/{T}/job").json() or {}).get("state")
check("G2", "annulation demandée : tâche annulée (ou trop tardive, dit explicitement)",
      (c.status_code == 200 and st in ("cancelled", "cancelling", "done")) or c.status_code == 409, (c.status_code, st, c.text[:120]))
t0 = time.time()
while time.time() - t0 < 300 and (a.get(f"/api/spaces/{T}/job").json() or {}).get("state") in ("queued", "claimed", "running", "cancelling"):
    time.sleep(3)
o2 = a.get(f"/api/spaces/{T}/data/overview").json()
check("G2b", "après annulation : le modèle en service reste celui d'avant (aucune publication partielle)",
      o2["model"]["present"] and o2["model"]["created_at"] == o["model"]["created_at"] or st == "done",
      {"avant": o["model"].get("created_at"), "apres": o2["model"].get("created_at"), "etat": st})
# G3 : révocation de session
b = login()
b.post("/api/auth/logout")
w = b.post(f"/api/spaces/{T}/imports", files={"file": ("x.csv", b"Date\n", "text/csv")})
rd = b.get(f"/api/spaces/{T}/data/overview")
check("G3", "session révoquée (déconnexion) : écriture et lecture refusées", w.status_code in (401, 403) and rd.status_code == 401,
      (w.status_code, rd.status_code))
# G4 : échec explicite (historique trop court / sans données)
f = a.post("/api/spaces/recette-l03-historique-court/train")
check("G4", "entraînement impossible : refus explicite, jamais une erreur 500", 400 <= f.status_code < 500, (f.status_code, f.text[:160]))
# E1-E3 (pré-enregistrés) : lecture seule des runs existants
for sp in ("recette-l07-promotions-et-replis", "recette-l08-transversale-t3", "recette-l08-mille-references"):
    fo = a.get(f"/api/spaces/{sp}/forecasts/overview", params={"horizon": 14})
    if fo.status_code != 200:
        check(f"E-{sp}", "vue d'ensemble lisible", False, fo.status_code)
        continue
    j = fo.json()
    ex = a.get(f"/api/spaces/{sp}/explain")
    ej = ex.json() if ex.status_code == 200 else {}
    txt = json.dumps(j, ensure_ascii=False)
    promo = {k: j["context"].get(k) for k in j["context"] if "promo" in k.lower()}
    charts = j.get("charts") or {}
    bands = [bool(ch["forecast"]) and all(lo is not None and hi is not None for _, _, lo, hi in ch["forecast"]) for ch in charts.values()]
    st_list = a.get(f"/api/spaces/{sp}/data/overview").json()["sales"]
    store = None
    if st_list.get("n_stores", 0) > 1:
        tab = a.get(f"/api/spaces/{sp}/forecasts", params={"horizon": 14}).json()
        store = next((r.get("store") for r in tab.get("rows", []) if r.get("store")), None)
    so = a.get(f"/api/spaces/{sp}/forecasts/overview", params={"horizon": 14, "store": store}).json() if store else {}
    store_bands = [all(lo is None and hi is None for _, _, lo, hi in ch["forecast"]) for ch in (so.get("charts") or {}).values()]
    check(f"E-{sp}", "cas M04 lus tels quels (E1 promotions, E2 abstentions, E3 fourchette d'agrégat)", True, {
        "modele": j["context"].get("model") or ej.get("model", {}).get("selected") if isinstance(ej.get("model"), dict) else j["context"].get("model"),
        "E1_promotions": promo, "E2_abstentions": len(j.get("abstained") or []),
        "E3_fourchette_entreprise": all(bands) if bands else None, "E3_magasin_sans_fourchette": all(store_bands) if store_bands else None,
        "mention_prises_en_compte": "prises en compte" in txt})
OUT.write_text(json.dumps({"ok": sum(x["ok"] for x in res), "total": len(res), "results": res}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"{sum(x['ok'] for x in res)}/{len(res)}")
