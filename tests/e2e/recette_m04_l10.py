"""Recette HTTP M04-L10 : parcours complet Data -> ML -> prévisions -> explication, sur un uvicorn isolé ET le
worker de file persistant (comme le runtime natif), données synthétiques uniquement.

  python tests/e2e/http_recette.py prepare             -> comptes synthétiques (A, V, B), WORKSPACES_DIR neuf
  python tests/e2e/recette_m04_l10.py PORT OUT.json    -> parcours, résultat JSON strict dans OUT.json

Cas couverts : historique long (2 magasins x 3 articles, prix, promotions, unités « pièce » et « kg », devise
XOF), historique court, ventes intermittentes avec une série en devises mêlées, unités mêlées dans une série
(import bloqué), deux organisations, lecteur. Entraînements réels, l'un après l'autre (jamais en parallèle).
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from http_recette import client  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": str(detail)[:400]})
    print("OK  " if ok else "KO  ", name, "" if ok else str(detail)[:200], flush=True)


def strict(r):
    """JSON strict : NaN / Infinity refusés (une réponse qui en contient est un défaut)."""
    def bad(x):
        raise ValueError(f"constante non JSON : {x}")
    return json.loads(r.text, parse_constant=bad)


UNITS = {"A1": "pièce", "A2": "kg", "A3": "pièce"}


def long_frame(start, end, seed=11):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range(start, end):
        for s in ("M1", "M2"):
            for p in ("A1", "A2", "A3"):
                promo = int(d.day in (5, 6, 7, 20, 21) and p != "A3")
                base = 20 + 6 * (d.dayofweek >= 5) + (5 if s == "M2" else 0) + (8 if p == "A2" else 0)
                q = max(0, int(rng.poisson(base * (1.4 if promo else 1.0))))
                rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": s, "Article": p, "Quantité": q,
                             "Prix": round((2.5 if p != "A2" else 4.0) * (0.8 if promo else 1.0), 2),
                             "Promotion": promo, "Unité": UNITS[p], "Devise": "XOF"})
    return pd.DataFrame(rows)


def intermittent_frame(start, end, seed=5):
    rng = np.random.default_rng(seed)
    rows = []
    for i, d in enumerate(pd.date_range(start, end)):
        for p in ("B1", "B2", "B3"):
            q = int(rng.poisson(6)) if rng.random() < 0.25 else 0
            cur = ("EUR" if i % 2 else "USD") if p == "B3" else "EUR"     # B3 : devises mêlées dans la série
            rows.append({"Date": d.strftime("%Y-%m-%d"), "Magasin": "M1", "Article": p, "Quantité": q,
                         "Prix": 3.0, "Unité": "pièce", "Devise": cur})
    return pd.DataFrame(rows)


def csv(df):
    return df.to_csv(index=False).encode("utf-8")


def main(port, out):
    a, ca = client(port, "a")
    a_ = a
    v, _ = client(port, "v")
    b, cb = client(port, "b")

    # M04-L14 : `who` = client de la seconde organisation pour le parcours de suivi (défaut : organisation A)
    def space(name, who=None, org=None):
        r = (who or a).post("/api/spaces", json={"name": name, "organization_id": org or ca["org"]})
        return r.json()["id"]

    def current(sid, who=None):
        return (who or a).get(f"/api/spaces/{sid}/versions").json().get("current")

    def guided(sid, df, name="ventes.csv", who=None):
        a = who or a_
        d = a.post(f"/api/spaces/{sid}/imports", files={"file": (name, csv(df), "text/csv")})
        if d.status_code != 201:
            return d, None
        imp, up = d.json()["import"], d.json()["upload"]
        m = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/mapping",
                   json={"mapping": up["mapping"], "revision": imp["revision"]})
        if m.status_code != 200:
            return m, None
        c = a.post(f"/api/spaces/{sid}/imports/{imp['id']}/check",
                   json={"missing_days": "zero", "holidays": "none", "revision": m.json()["import"]["revision"]})
        if c.status_code != 200:
            return c, None
        return c.json()["import"], c.json()["check"]

    def publish(sid, imp, chk, who=None):
        return (who or a).post(f"/api/spaces/{sid}/imports/{imp['id']}/publish",
                      json={"plan": chk["plan"], "confirm": True, "revision": imp["revision"]})

    def train(sid, label, who=None):
        a = who or a_
        vid = current(sid, a)
        r = a.post(f"/api/spaces/{sid}/training-consent", json={"dataset_version_id": vid, "confirm": True})
        check(f"{label} : autorisation d'entraînement pour la version publiée", r.status_code == 200, r.text[:160])
        t0 = time.time()
        r = a.post(f"/api/spaces/{sid}/train")
        check(f"{label} : entraînement mis en file (worker persistant)", r.status_code == 202, r.text[:160])
        state = None
        while r.status_code == 202 and time.time() - t0 < 1800:
            state = a.get(f"/api/spaces/{sid}/job").json().get("state")
            if state in ("done", "failed", "cancelled", "interrupted"):
                break
            time.sleep(3)
        dur = round(time.time() - t0, 1)
        check(f"{label} : entraînement réel terminé ({dur} s)", state == "done", state)
        return vid, dur

    def explain(sid, who=a):
        r = who.get(f"/api/spaces/{sid}/explain")
        return r.status_code, (strict(r) if r.status_code == 200 else None)

    durations = {}

    # ======================= 1. historique long : parcours complet ==========================================
    sl = space("Recette M04-L10 long")
    hist = long_frame("2023-01-01", "2024-06-30")
    imp, chk = guided(sl, hist)
    r = publish(sl, imp, chk) if chk else None
    check("Long 1-2 : import guidé, contrôle, publication", r is not None and r.status_code == 200,
          r.text[:200] if r is not None else getattr(imp, "text", imp))
    check("Long 3 : publication sans autorisation d'entraînement", r is not None
          and r.json()["training_consent"]["granted"] is False)
    r = a.post(f"/api/spaces/{sl}/train")
    check("Long 3 : entraînement sans autorisation refusé (409)", r.status_code == 409
          and r.json()["detail"]["code"] == "training_consent_required", r.text[:160])
    v1, durations["long_1"] = train(sl, "Long 4")
    code, ex = explain(sl)
    check("Long 5 : fiche explicative (JSON strict)", code == 200 and ex, code)
    if ex:
        check("Long 5 : méthode retenue et méthodes comparées publiées", ex["selection"].get("selected")
              and len(ex["selection"].get("compared") or []) >= 2, ex["selection"].get("selected"))
        check("Long 6 : modèle en service = modèle expliqué", ex["run"]["is_active"] is True, ex["run"])
        check("Long : modèle aligné sur la version publiée", ex["alignment"]["status"] == "aligne",
              ex["alignment"])
        check("Long : méthodologie M04 complète", ex["methodology"]["status"] == "m04", ex["methodology"])
        us = ex["units"]
        check("Long : unités « pièce » et « kg » tracées, jamais additionnées",
              set(us.get("units") or []) >= {"pièce", "kg"}, us)
        check("Long : devise XOF tracée", "XOF" in (us.get("currencies") or []), us.get("currencies"))
        fe = ex["features"]
        check("Long : importance des variables présentée comme association (ou absence motivée)",
              ("cause" in (fe.get("causality_note") or "")) if fe.get("importance") else bool(fe.get("motif")),
              {x: fe.get(x) for x in ("causality_note", "motif")})
        check("Long : effet des promotions qualifié (utilisées / ignorées / inconnu)",
              ex["promotions"]["status"] in ("utilisees", "ignorees", "inconnu"), ex["promotions"])
        ids = [c["id"] for c in ex["business"]]
        check("Long : lecture métier (ce que nous prévoyons, méthode, fiabilité, horizons, fourchettes)",
              {"what", "why", "perf", "horizons", "intervals"} <= set(ids), ids)
        check("Long : fourchette 95 % = intervalle central P2,5-P97,5",
              "central" in json.dumps(ex["intervals"], ensure_ascii=False).lower(), ex["intervals"].get("criterion_95"))
    hev = None
    for H in (7, 14, 28, 56):
        r = a.get(f"/api/spaces/{sl}/forecasts", params={"horizon": H})
        doc = strict(r) if r.status_code == 200 else {}
        hev = doc.get("evaluated_horizon", hev)
        rows = doc.get("rows") or []
        check(f"Long 7 : prévisions à {H} jours", r.status_code == 200 and doc.get("horizon") == H and rows,
              r.status_code)
        if rows:
            check(f"Long 7 : {H} j, chaque ligne porte son unité et sa devise",
                  all("unit" in x and "currency" in x for x in rows)
                  and {x["unit"] for x in rows} >= {"pièce", "kg"}, rows[0])
    r = a.get(f"/api/spaces/{sl}/forecasts", params={"horizon": 57})
    check("Long 7 : horizon au-delà de 56 jours refusé par l'écran (422)", r.status_code == 422, r.status_code)
    r = a.get(f"/api/spaces/{sl}/fill/modele.csv", params={"horizon": 90})
    ok = r.status_code == 200
    if ok:
        f = a.post(f"/api/spaces/{sl}/fill", params={"horizon": 90},
                   files={"file": ("a_completer.csv", r.content, "text/csv")})
        rep = strict(f) if f.status_code == 200 else {}
        check("Long 7 : prévision à 90 jours (fichier à compléter)", f.status_code == 200
              and rep.get("evaluated_horizon") is not None, f.text[:200])
    else:
        check("Long 7 : modèle de fichier à 90 jours", False, r.status_code)
    d = a.get(f"/api/spaces/{sl}/dashboard", params={"horizon": 28})
    dd = strict(d) if d.status_code == 200 else {}
    k = dd.get("kpi") or {}
    check("Long : tableau de bord, devise du chiffre d'affaires = XOF (jamais l'euro par défaut)",
          d.status_code == 200 and k.get("revenue_currency") == "XOF", {x: k.get(x) for x in
                                                                        ("revenue_currency", "revenue_currency_motif")})
    p = a.get(f"/api/spaces/{sl}/performance")
    check("Long 8 : performance et intervalles (JSON strict)", p.status_code == 200 and strict(p), p.status_code)
    plan = [{"date": str((pd.Timestamp("2024-07-01") + pd.Timedelta(days=i)).date()), "on_promo": 1, "price": 2.0}
            for i in range(7)]
    base = a.post(f"/api/spaces/{sl}/simulate", json={"store": "M1", "product": "A1", "horizon": 7, "plan": []})
    sim = a.post(f"/api/spaces/{sl}/simulate", json={"store": "M1", "product": "A1", "horizon": 7, "plan": plan})
    check("Long 9 : simulation de promotion", base.status_code == 200 and sim.status_code == 200, sim.text[:200])
    if sim.status_code == 200 and ex:
        ignored = ex["promotions"]["status"] == "ignorees"
        warn = json.dumps(strict(sim), ensure_ascii=False)
        check("Long 9 : si le modèle ignore les promotions, l'avertissement L07 est affiché",
              (not ignored) or ("promotion" in warn.lower()), ex["promotions"]["status"])
    e = a.get(f"/api/spaces/{sl}/forecasts.csv", params={"horizon": 56})
    txt = e.content.decode("utf-8-sig") if e.status_code == 200 else ""
    hdr = txt.splitlines()[0].split(";") if txt else []
    check("Long 10 : export CSV (médiane, fourchettes, unité, devise, évaluation)", e.status_code == 200
          and {"mediane", "bas_80", "haut_80", "bas_95", "haut_95", "fourchette", "unite", "devise",
               "evaluation"} <= set(hdr), hdr)
    if txt and hev:
        ev = pd.read_csv(io.StringIO(txt), sep=";", decimal=",")
        check(f"Long 10 : jours au-delà de l'horizon évalué ({hev} j) marqués « non évalué »",
              set(ev.loc[ev["h"] > hev, "evaluation"]) == {"non évalué"}
              and set(ev.loc[ev["h"] <= hev, "evaluation"]) == {"évalué"}, hev)
        check("Long 10 : aucun symbole euro dans l'export d'un espace en XOF", "€" not in txt)
    # 11-13 : import incrémental -> modèle désaligné -> réentraînement aligné
    imp, chk = guided(sl, long_frame("2024-07-01", "2024-07-31", seed=12), "juillet.csv")
    r = publish(sl, imp, chk) if chk else None
    v2 = current(sl)
    check("Long 11 : import incrémental (ajout) publié, nouvelle version", r is not None and r.status_code == 200
          and v2 != v1 and chk.get("mode") == "append", r.text[:160] if r is not None else imp)
    code, ex = explain(sl)
    check("Long 12 : ancien modèle signalé désaligné", ex and ex["alignment"]["status"] == "desaligne",
          ex and ex["alignment"])
    d = strict(a.get(f"/api/spaces/{sl}/dashboard"))
    check("Long 12 : alerte « nouvelles ventes non prises en compte »",
          any("pas encore été prises en compte" in x["title"] for x in d.get("alerts", [])),
          [x["title"] for x in d.get("alerts", [])])
    r = a.post(f"/api/spaces/{sl}/train")
    check("Long 12 : la nouvelle version exige une nouvelle autorisation (409)", r.status_code == 409, r.text[:120])
    _, durations["long_2"] = train(sl, "Long 13")
    code, ex = explain(sl)
    check("Long 13 : modèle réentraîné aligné sur la nouvelle version", ex and ex["alignment"]["status"] == "aligne"
          and ex["alignment"].get("run_version") == v2, ex and ex["alignment"])
    # retour arrière vers v1 : à date égale ou antérieure, l'alerte ML-40 doit apparaître
    r = a.post(f"/api/spaces/{sl}/versions/{v1}/activate", json={"confirm": True, "expected_current": v2})
    check("Compatibilité : retour arrière vers la version 1 (confirmé)", r.status_code == 200, r.text[:200])
    code, ex = explain(sl)
    d = strict(a.get(f"/api/spaces/{sl}/dashboard"))
    check("Compatibilité : après retour arrière, modèle signalé désaligné et alerte affichée",
          ex and ex["alignment"]["status"] == "desaligne"
          and any("ont changé" in x["title"] or "pas encore" in x["title"] for x in d.get("alerts", [])),
          [x["title"] for x in d.get("alerts", [])])
    r = a.post(f"/api/spaces/{sl}/versions/{v2}/activate", json={"confirm": True, "expected_current": v1})
    check("Compatibilité : retour à la version 2, modèle de nouveau aligné", r.status_code == 200
          and explain(sl)[1]["alignment"]["status"] == "aligne", r.text[:200])

    # ======================= 2. isolation, rôles ============================================================
    for route in ("explain", "forecasts", "performance", "forecasts.csv", "dashboard", "tracking"):
        check(f"Isolation : autre organisation, /{route} -> 404", b.get(f"/api/spaces/{sl}/{route}").status_code
              == 404)
    check("Rôles : lecteur lit la fiche explicative", v.get(f"/api/spaces/{sl}/explain").status_code == 200)
    check("Rôles : lecteur ne peut pas entraîner (403)", v.post(f"/api/spaces/{sl}/train").status_code == 403)
    r = a.get(f"/api/spaces/{sl}/explain", params={"run": "../../etc"})
    check("Sécurité : identifiant de run hors motif refusé (422)", r.status_code == 422, r.status_code)
    r = a.post(f"/api/spaces/{sl}/explain")
    check("Sécurité : fiche explicative en lecture seule (405)", r.status_code == 405, r.status_code)

    # ======================= 3. historique court ============================================================
    st = space("Recette M04-L10 trop court")
    imp, chk = guided(st, long_frame("2024-04-15", "2024-06-30", seed=3))
    txt = getattr(imp, "text", "") if chk is None else json.dumps(chk, ensure_ascii=False)
    check("Trop court (77 jours) : publication refusée avec un motif explicite, rien publié",
          chk is None and "au moins 140" in txt and current(st) is None, txt[:200])
    ss = space("Recette M04-L10 court")
    imp, chk = guided(ss, long_frame("2024-02-01", "2024-06-30", seed=3))
    r = publish(ss, imp, chk) if chk else None
    check("Court (151 jours) : import publié", r is not None and r.status_code == 200,
          getattr(imp, "text", "")[:200])
    if r is not None and r.status_code == 200:
        _, durations["court"] = train(ss, "Court")
        code, ex = explain(ss)
        check("Court : fiche explicative (JSON strict)", code == 200 and ex, code)
        if ex:
            day = ex["intervals"].get("day") or {}
            card = next((b for b in ex["business"] if b["id"] == "intervals"), {})
            check("Court : fourchettes étalonnées, OU indisponibles avec un motif par niveau et une carte qui le dit",
                  day.get("status") == "étalonné" or (bool(day.get("motifs")) and "indisponibles" in card.get("title", "")),
                  {"day": day.get("status"), "carte": card.get("title")})
            check("Court : limites d'horizon publiées", ex["horizons"]["status"] in ("qualifié", "non qualifié"),
                  ex["horizons"]["status"])
        f = strict(a.get(f"/api/spaces/{ss}/forecasts", params={"horizon": 28}))
        check("Court : prévisions 28 j avec avertissements explicites", f.get("rows") is not None,
              f.get("warnings"))

    # ======================= 4. ventes intermittentes, devises mêlées =======================================
    si = space("Recette M04-L10 intermittent")
    imp, chk = guided(si, intermittent_frame("2023-01-01", "2024-06-30"))
    r = publish(si, imp, chk) if chk else None
    check("Intermittent : import publié", r is not None and r.status_code == 200, getattr(imp, "text", "")[:200])
    if r is not None and r.status_code == 200:
        _, durations["intermittent"] = train(si, "Intermittent")
        code, ex = explain(si)
        check("Intermittent : fiche explicative (JSON strict)", code == 200 and ex, code)
        f = strict(a.get(f"/api/spaces/{si}/forecasts", params={"horizon": 14}))
        b3 = [x for x in f.get("rows", []) if x.get("product") == "B3"]
        check("Intermittent : série en devises mêlées -> devise non précisée (jamais choisie d'office)",
              b3 and all(x.get("currency") in (None, "") for x in b3), b3[:1])
        k = strict(a.get(f"/api/spaces/{si}/dashboard")).get("kpi") or {}
        check("Intermittent : CA du tableau de bord sans devise unique -> jamais additionné, motif publié",
              k.get("revenue") is None and not k.get("revenue_currency")
              and (k.get("revenue_motif") or k.get("revenue_currency_motif")),
              {x: k.get(x) for x in ("revenue", "revenue_currency", "revenue_motif", "revenue_by_currency")})

    # ======================= 5. unités mêlées dans une série : import bloqué ================================
    sx = space("Recette M04-L10 unités mêlées")
    mixed = long_frame("2024-01-01", "2024-03-31", seed=8)
    mixed.loc[mixed.index % 3 == 0, "Unité"] = "carton"
    imp, chk = guided(sx, mixed)
    blocked = chk is None or chk.get("status") != "ready"
    check("Unités mêlées dans une série : publication bloquée (question ou blocage, jamais additionnées)",
          blocked and current(sx) is None, (chk or {}).get("status") if chk else getattr(imp, "text", "")[:200])

    # ======================= 6. M04-L14 : suivi des prévisions émises (seconde organisation) ==============
    sb = space("Recette M04-L14 suivi", who=b, org=cb["org"])
    imp, chk = guided(sb, long_frame("2023-01-01", "2024-03-31", seed=21), who=b)
    r = publish(sb, imp, chk, who=b) if chk else None
    check("Suivi (org. B) : import guidé publié", r is not None and r.status_code == 200,
          r.text[:200] if r is not None else getattr(imp, "text", imp))
    _, durations["suivi"] = train(sb, "Suivi (org. B)", who=b)
    d = b.get(f"/api/spaces/{sb}/dashboard", params={"horizon": 28})          # prévision montrée = émise
    mo = (explain(sb, b)[1] or {}).get("monitoring") or {}
    check("Suivi : prévision émise journalisée au calcul du service (fiche : émissions ≥ 1)",
          d.status_code == 200 and (mo.get("issued_forecasts") or 0) >= 1, mo)
    imp, chk = guided(sb, long_frame("2024-04-01", "2024-04-30", seed=22), "avril.csv", who=b)
    r = publish(sb, imp, chk, who=b) if chk else None
    check("Suivi : ventes d'avril ajoutées (mode ajout), sans réentraînement", r is not None and r.status_code == 200
          and chk.get("mode") == "append", r.text[:160] if r is not None else imp)
    t0, tr = time.time(), {"status": "computing"}
    while tr.get("status") == "computing" and time.time() - t0 < 300:
        tr = strict(b.get(f"/api/spaces/{sb}/tracking"))
        if tr.get("status") == "computing":
            time.sleep(2)
    wk = tr.get("weeks") or []
    src = [(str(w.get("origin"))[:10], w.get("source")) for w in wk]
    check("Suivi : semaine du 31/03 comparée à la prévision ÉMISE (journal), les autres rejouées et marquées",
          ("2024-03-31", "journal") in src and all(s in ("journal", "rejeu") for _, s in src), src)
    check("Suivi : sources publiées (émises / rejouées) et statut sans réentraînement automatique",
          (tr.get("sources") or {}).get("journal", 0) >= 1 and tr.get("status") in ("stable", "watch", "degraded")
          and (explain(sb, b)[1] or {}).get("alignment", {}).get("status") == "desaligne",
          {k: tr.get(k) for k in ("status", "sources", "not_evaluated")})
    check("Isolation : suivi de l'organisation B invisible pour A (404)",
          a.get(f"/api/spaces/{sb}/tracking").status_code == 404)

    Path(out).write_text(json.dumps({"checks": results, "durations_s": durations,
                                     "ok": sum(c["ok"] for c in results), "ko": sum(not c["ok"] for c in results),
                                     "spaces": {"long": sl, "court": ss, "intermittent": si, "mixte": sx, "suivi": sb}},
                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{sum(c['ok'] for c in results)} OK, {sum(not c['ok'] for c in results)} KO")


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
