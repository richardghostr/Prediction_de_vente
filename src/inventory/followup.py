"""Suivi des décisions : métriques et alertes (M05-L10-E §17-18). Contrat : docs/module_05/CONTRAT_SUIVI_DECISIONS.md.

Chaque métrique publie sa population, sa période, son effectif, son dénominateur, ses exclusions, son unité et sa
provenance. Principes :
- une vente n'est pas une demande : aucune « satisfaction de la demande » exacte n'est publiée sous censure ;
- aucune économie n'est affichée sans contrefactuel ;
- simulé ≠ observé : seules des données déclarées (relevés, commandes, réceptions, retours) sont lues ici ;
- les décisions du responsable ne mesurent pas la performance du moteur (et réciproquement).

Les alertes suivent des règles VERSIONNÉES (`ALERT_RULES`, figées avant toute mesure) : sous l'effectif minimal,
« Non évalué — historique insuffisant. » ; l'absence d'alerte ne prouve pas une bonne performance. Aucune alerte
ne déclenche de réentraînement, de changement de politique ni d'assouplissement de seuil.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from src.inventory import journal as J

INSUFFICIENT = "Non évalué — historique insuffisant."
NO_ALERT_NOTE = "Aucune alerte ne signifie pas une bonne performance : seules les règles ci-dessous sont vérifiées."
ALERT_RULES_VERSION = "alertes-1"
# règles figées le 28/12/2026 (L10-E), avant toute mesure ; toute révision = nouvelle version
ALERT_RULES = {
    "rupture_observee": {
        "kind": "incident_operationnel", "min_n": 0, "period_days": 7,
        "rule": "dernier relevé final connu à 0 dans les 7 derniers jours",
        "limit": "un relevé à 0 peut venir d'une erreur de saisie ; une rupture entre deux relevés n'est pas vue"},
    "commande_en_retard": {
        "kind": "incident_operationnel", "min_n": 0, "period_days": None,
        "rule": "ligne de commande déclarée, réception prévue passée, reste possiblement positif",
        "limit": "une réception non déclarée apparaît comme un retard"},
    "releve_ancien": {
        "kind": "qualite_donnees", "min_n": 0, "period_days": 7,
        "rule": "aucun relevé de stock depuis plus de 7 jours",
        "limit": "la fréquence de relevé attendue dépend du magasin"},
    "refus_frequents": {
        "kind": "information_preventive", "min_n": 8, "period_days": 56, "threshold": 0.5,
        "rule": "au moins 8 décisions avec réponse sur 56 jours, dont au moins la moitié refusées ou modifiées",
        "limit": "mesure l'écart entre vos décisions et les propositions, pas la qualité du moteur ; les décisions "
                 "d'un même produit ne sont pas indépendantes"},
    "ruptures_frequentes": {
        "kind": "alerte_statistique", "min_n": 20, "period_days": 140, "nominal": 0.10, "alpha": 0.01,
        "rule": "au moins 20 cycles « suivis » observés (relevé final dans les 7 jours suivants) ; part des cycles "
                "avec un relevé à 0 significativement au-dessus de 10 % (binomiale exacte unilatérale, α = 1 %)",
        "limit": "cycles consécutifs d'un même produit dépendants ; une rupture entre deux relevés n'est pas vue ; "
                 "10 % est la cible nominale non validée, pas une garantie"},
}


def _metric(value, unit, population, period, n, denominator, exclusions=None, provenance="déclaré", note=None,
            evaluated=True) -> Dict[str, Any]:
    v = None if value is None or (isinstance(value, float) and not math.isfinite(value)) else value
    return {"value": v if evaluated else None, "evaluated": bool(evaluated and v is not None),
            "text": None if evaluated and v is not None else (note or INSUFFICIENT), "unit": unit,
            "population": population, "period": period, "n": n, "denominator": denominator,
            "exclusions": exclusions or {}, "provenance": provenance, "note": note}


def answered_ids(ev: List[Mapping[str, Any]]) -> set:
    """Décisions ayant reçu une réponse ou un rapprochement de l'utilisateur (événements réels)."""
    return {e.get("decision_id") for e in ev if e.get("type") in ("retour", "rapprochement")}


def population(decs: List[Mapping[str, Any]], start: Optional[str], end: Optional[str],
               filters: Mapping[str, Any], answered: Optional[set] = None) -> Dict[str, Any]:
    """Une décision par (série, date de décision) ; les autres sont des recalculs du même jour (exclus, comptés) —
    jamais de double comptage. Retenue : la décision à laquelle l'utilisateur a répondu (ou qu'il a rapprochée)
    — un recalcul ultérieur du même jour n'efface jamais sa réponse (recette L10-F) — sinon la plus récente."""
    answered = answered or set()
    keep: Dict[tuple, Mapping[str, Any]] = {}
    replaced = 0
    for d in decs:
        if start and d["decision_date"] < start or end and d["decision_date"] > end:
            continue
        if any(v and str(d.get(k)) != str(v) for k, v in filters.items() if k in ("store_id", "product_id",
                                                                                  "supplier_id", "level")):
            continue
        k = (d["series_key"], d["decision_date"])
        if k in keep:
            replaced += 1
            a_new, a_old = d["decision_id"] in answered, keep[k]["decision_id"] in answered
            if a_old and not a_new:
                continue
            if a_new == a_old and (d.get("computed_at") or "") <= (keep[k].get("computed_at") or ""):
                continue
        keep[k] = d
    return {"decisions": sorted(keep.values(), key=lambda d: (d["decision_date"], d["series_key"])),
            "recalculs_meme_jour": replaced}


def _final_snapshots(frames: Mapping[str, Any], org: str) -> Optional[pd.DataFrame]:
    sn = frames.get("stock_snapshot")
    if sn is None or sn.empty:
        return None
    sn = sn[(sn["organization_id"] == org) & (sn["measure"] == "final")].copy()
    if sn.empty:
        return None
    sn["q"] = pd.to_numeric(sn["quantity"], errors="coerce")
    sn["d"] = pd.to_datetime(sn["effective_date"]).dt.normalize()
    # dernière version connue de chaque relevé (une correction remplace la lecture, jamais la décision passée)
    sn = sn.sort_values("known_at", kind="stable").drop_duplicates(["store_id", "product_id", "d"], keep="last")
    return sn


def metrics(decs: List[Mapping[str, Any]], ev: List[Mapping[str, Any]], frames: Mapping[str, Any], *, org: str,
            start: Optional[str], end: Optional[str], filters: Mapping[str, Any], today) -> Dict[str, Any]:
    pop = population(decs, start, end, filters, answered_ids(ev))
    ds = pop["decisions"]
    fb = J.effective_feedback(ev)
    status = filters.get("status")
    if status:
        ds = [d for d in ds if (fb.get(d["decision_id"]) or {}).get("status", "sans_reponse") == status]
    n = len(ds)
    period = {"start": start, "end": end, "dates": [ds[0]["decision_date"], ds[-1]["decision_date"]] if ds else None}
    popdesc = "décisions figées (une par produit, magasin et jour), filtres appliqués"
    excl = {"recalculs_meme_jour": pop["recalculs_meme_jour"]}
    out: Dict[str, Any] = {"n_decisions": n, "period": period}
    counts = {s: 0 for s in (*J.STATUSES, "sans_reponse")}
    for d in ds:
        counts[(fb.get(d["decision_id"]) or {}).get("status", "sans_reponse")] += 1
    out["reponses"] = {s: _metric(c / n if n else None, "part", popdesc, period, c, n, excl,
                                  "retours déclarés par les utilisateurs",
                                  "« suivie » n'est pas une commande passée" if s == "suivie" else None, n > 0)
                       for s, c in counts.items()}
    rec = J.reconcile(ds, ev, frames, today)
    linked = sum(1 for d in ds if rec[d["decision_id"]]["status"] == "rapprochee")
    out["commandes_constatees"] = _metric(linked / n if n else None, "part", popdesc, period, linked, n,
                                          {**excl, "rapprochements_proposes_non_confirmes": sum(
                                              1 for d in ds if rec[d["decision_id"]]["status"] ==
                                              "rapprochement_propose"),
                                           "rapprochements_ambigus": sum(
                                              1 for d in ds if rec[d["decision_id"]]["status"] ==
                                              "rapprochement_ambigu")},
                                          "rapprochements explicites commande ↔ décision", None, n > 0)
    # délais prévus / réalisés : lignes rapprochées ayant au moins une réception connue
    planned, real, no_receipt = [], [], 0
    rc = frames.get("receipt")
    for d in ds:
        for ln in rec[d["decision_id"]]["lines"]:
            if "order_date" not in ln:
                continue
            got = None
            if rc is not None and not rc.empty:
                m = rc[(rc["organization_id"] == org) & (rc["order_id"].astype(str) == ln["order_id"]) &
                       (rc["line_id"].astype(str) == ln["line_id"])]
                if not m.empty:
                    got = pd.to_datetime(m["effective_date"]).min()
            if got is None:
                no_receipt += 1
                continue
            real.append((got.normalize() - pd.Timestamp(ln["order_date"])).days)
            lv = d.get("lead_days")
            if lv is not None:
                planned.append(float(lv))
    nl = len(real)
    out["delai_realise_jours"] = _metric(sum(real) / nl if nl else None, "jours", "lignes rapprochées reçues",
                                         period, nl, nl, {"sans_reception": no_receipt}, "réceptions déclarées",
                                         None, nl > 0)
    out["delai_prevu_jours"] = _metric(sum(planned) / len(planned) if planned else None, "jours",
                                       "lignes rapprochées reçues dont le délai prévu était connu", period,
                                       len(planned), nl, {"delai_inconnu": nl - len(planned)},
                                       "décisions figées", None, bool(planned))
    # ruptures et stock observés : relevés finaux des produits de la population, sur la période
    sn = _final_snapshots(frames, org)
    keys = {(str(d["store_id"]), str(d["product_id"])) for d in ds}
    rupt = {"jours_observes": 0, "jours_a_zero": 0, "episodes": [], "stock": {}}
    if sn is not None and keys:
        lo = pd.Timestamp(start) if start else sn["d"].min()
        hi = pd.Timestamp(end) + pd.Timedelta(days=7) if end else sn["d"].max()
        sel = sn[(sn["d"] >= lo) & (sn["d"] <= hi)]
        sel = sel[[(str(a), str(b)) in keys for a, b in zip(sel["store_id"], sel["product_id"])]]
        sel = sel[sel["q"].notna()]
        rupt["jours_observes"] = int(len(sel))
        rupt["jours_a_zero"] = int((sel["q"] <= 0).sum())
        for (_, _), g in sel.sort_values("d").groupby(["store_id", "product_id"], sort=False):
            run = 0
            prev = None
            for day, q in zip(g["d"], g["q"]):
                if q <= 0 and (run == 0 or (prev is not None and (day - prev).days == 1)):
                    run += 1
                elif q <= 0:
                    rupt["episodes"].append(run)
                    run = 1
                elif run:
                    rupt["episodes"].append(run)
                    run = 0
                prev = day
            if run:
                rupt["episodes"].append(run)
        for u, g in sel.groupby(sel["unit"].fillna("inconnue").astype(str)):
            rupt["stock"][u] = (float(g["q"].mean()), int(len(g)))
    nd, nz = rupt["jours_observes"], rupt["jours_a_zero"]
    note_r = ("vente ≠ demande : une rupture censure la demande ; aucune satisfaction exacte n'est mesurée. "
              "Une rupture entre deux relevés n'est pas vue.")
    out["frequence_rupture"] = _metric(nz / nd if nd else None, "part des relevés", "relevés finaux des produits "
                                       "de la population", period, nz, nd, {}, "relevés de stock déclarés",
                                       note_r if nd else None, nd > 0)
    ep = rupt["episodes"]
    out["duree_rupture_jours"] = _metric(sum(ep) / len(ep) if ep else None, "jours consécutifs relevés à 0",
                                         "épisodes de relevés à 0", period, len(ep), len(ep), {},
                                         "relevés de stock déclarés", None if ep else "Aucun épisode observé.",
                                         bool(ep))
    out["stock_moyen"] = {u: _metric(v, u, "relevés finaux", period, c, c, {}, "relevés de stock déclarés")
                          for u, (v, c) in rupt["stock"].items()} or {
        "aucune_unite": _metric(None, None, "relevés finaux", period, 0, 0, evaluated=False)}
    cyc: Dict[str, int] = {}
    for d in ds:
        cyc[d["series_key"]] = cyc.get(d["series_key"], 0) + 1
    out["cycles_observes"] = _metric(sum(cyc.values()) / len(cyc) if cyc else None, "décisions par produit",
                                     "produits de la population", period, len(cyc), len(cyc), {},
                                     "décisions figées", None, bool(cyc))
    out["surstock"] = _metric(None, None, "—", period, 0, 0, evaluated=False,
                              note="Non évalué : aucune référence de surstock observée n'est définie (la référence "
                                   "du moteur est simulée, jamais observée).")
    out["gaspillage"] = _metric(None, None, "—", period, 0, 0, evaluated=False,
                                note="Non évalué : aucune perte ni démarque n'est déclarée dans l'inventaire.")
    out["couverture"] = _metric(None, None, "—", period, 0, 0, evaluated=False,
                                note="Non évalué : la couverture rapporterait un stock observé à une prévision "
                                     "simulée ; elle n'est pas publiée comme une mesure.")
    out["avertissements"] = [
        "Une vente n'est pas une demande ; aucune économie n'est affichée sans contrefactuel.",
        "Ces mesures décrivent vos décisions et vos données déclarées ; elles ne mesurent pas la performance du "
        "moteur de proposition."]
    return out


def _binom_sf(k: int, n: int, p: float) -> float:
    """P(X ≥ k), X ~ B(n, p), exacte."""
    return float(sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1)))


def alerts(decs: List[Mapping[str, Any]], ev: List[Mapping[str, Any]], frames: Mapping[str, Any], *, org: str,
           today, filters: Mapping[str, Any]) -> Dict[str, Any]:
    t = pd.Timestamp(today).normalize()
    pop = population(decs, None, None, filters, answered_ids(ev))["decisions"]
    fb = J.effective_feedback(ev)
    by_series: Dict[str, List[Mapping[str, Any]]] = {}
    for d in pop:
        by_series.setdefault(d["series_key"], []).append(d)
    sn = _final_snapshots(frames, org)
    rec = J.reconcile(pop, ev, frames, today)
    out: List[Dict[str, Any]] = []
    evaluations: List[Dict[str, Any]] = []
    for key, ds in sorted(by_series.items()):
        store, product = str(ds[-1]["store_id"]), str(ds[-1]["product_id"])
        base = {"series_key": key, "store_id": store, "product_id": product}
        g = None
        if sn is not None:
            g = sn[(sn["store_id"].astype(str) == store) & (sn["product_id"].astype(str) == product) &
                   (sn["d"] <= t)].sort_values("d")
        if g is not None and len(g):
            last = g.iloc[-1]
            if pd.notna(last["q"]) and last["q"] <= 0 and (t - last["d"]).days <= 7:
                out.append({**base, "rule": "rupture_observee", "date": str(last["d"].date()),
                            "message": "Dernier relevé de stock à 0."})
            if (t - last["d"]).days > 7:
                out.append({**base, "rule": "releve_ancien", "date": str(last["d"].date()),
                            "message": f"Aucun relevé de stock depuis {(t - last['d']).days} jours."})
        else:
            out.append({**base, "rule": "releve_ancien", "date": None, "message": "Aucun relevé de stock connu."})
        for d in ds:
            for ln in rec[d["decision_id"]]["lines"]:
                if ln.get("en_retard"):
                    out.append({**base, "rule": "commande_en_retard", "date": ln.get("expected_receipt_date"),
                                "message": f"Commande {ln['order_id']} attendue le {ln['expected_receipt_date']}, "
                                           "non reçue."})
        # information préventive : décisions avec réponse sur 56 jours
        r = ALERT_RULES["refus_frequents"]
        recent = [d for d in ds if (t - pd.Timestamp(d["decision_date"])).days <= r["period_days"]]
        answered = [fb[d["decision_id"]] for d in recent if d["decision_id"] in fb]
        diverge = sum(1 for e in answered if e["status"] in ("refusee", "modifiee"))
        ev1 = {**base, "rule": "refus_frequents", "n": len(answered), "min_n": r["min_n"]}
        if len(answered) < r["min_n"]:
            ev1["result"] = INSUFFICIENT
        else:
            share = diverge / len(answered)
            ev1.update(result="alerte" if share >= r["threshold"] else "sous_le_seuil", share=share)
            if share >= r["threshold"]:
                out.append({**base, "rule": "refus_frequents", "date": None,
                            "message": f"{diverge} décisions sur {len(answered)} refusées ou modifiées : vérifiez "
                                       "les informations déclarées (stocks, conditionnements, délais)."})
        evaluations.append(ev1)
        # alerte statistique : cycles « suivis » observés dans les 7 jours suivants
        r = ALERT_RULES["ruptures_frequentes"]
        cycles, hits = 0, 0
        for d in ds:
            dd = pd.Timestamp(d["decision_date"])
            if (t - dd).days > r["period_days"] or (fb.get(d["decision_id"]) or {}).get("status") != "suivie":
                continue
            if g is None or not len(g):
                continue
            w = g[(g["d"] >= dd) & (g["d"] < dd + pd.Timedelta(days=7)) & g["q"].notna()]
            if (dd + pd.Timedelta(days=7)) > t or w.empty:
                continue
            cycles += 1
            hits += int((w["q"] <= 0).any())
        ev2 = {**base, "rule": "ruptures_frequentes", "n": cycles, "min_n": r["min_n"]}
        if cycles < r["min_n"]:
            ev2["result"] = INSUFFICIENT
        else:
            p = _binom_sf(hits, cycles, r["nominal"])
            ev2.update(result="alerte" if p < r["alpha"] else "sous_le_seuil", hits=hits, p_value=p)
            if p < r["alpha"]:
                out.append({**base, "rule": "ruptures_frequentes", "date": None,
                            "message": f"Rupture observée dans {hits} cycles suivis sur {cycles}."})
        evaluations.append(ev2)
    for a in out:
        a["kind"] = ALERT_RULES[a["rule"]]["kind"]
    return {"rules_version": ALERT_RULES_VERSION, "rules": ALERT_RULES, "alerts": out,
            "evaluations": evaluations, "note": NO_ALERT_NOTE,
            "automatic_actions": "aucune (ni réentraînement, ni changement de politique, ni assouplissement de seuil)"}
