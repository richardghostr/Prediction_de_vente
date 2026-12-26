"""Fiche explicative d'un modèle (M04-L10) : ce qu'Horizon prévoit, pourquoi ce modèle, avec quelles données,
quelle fiabilité mesurée, jusqu'à quel horizon, avec quelles fourchettes et quelles limites.

Règles (contrat : `docs/module_04/CONTRAT_EXPLICABILITE.md`) :

- **Aucune justification inventée.** Chaque valeur est lue dans un artefact du moteur (`run.json`,
  `selection.json`, `validation_metrics.json`, `quantiles.json`, `units.json`, `series_profiles.json`,
  `demand.json`, `data_quality.json`, `metrics_test.json`) ; la source est publiée (`sources`). Rien n'est
  recalculé ni ré-entraîné ici.
- **Pièce absente = dite absente.** Un run antérieur à un lot de M04 n'a pas tous les artefacts : l'élément vaut
  `null` et `missing` donne le motif (« run antérieur à M04-Lxx, non recalculé »). Jamais de valeur par défaut.
- **Pas de causalité.** L'importance d'une variable est une association apprise, publiée comme telle.
- **Ventes observées, pas demande.** La cible est décrite par la politique du run (`run.json` → `target`).
- Deux lectures construites sur les mêmes données : `business` (phrases courtes, sans jargon) et `expert`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from src.models.registry import load_json

VERSION = 1

MODEL_LABELS = {
    "naive": "Dernière valeur connue", "seasonal_naive": "Même jour de la semaine précédente",
    "weekday_mean": "Moyenne par jour de semaine", "ets": "Lissage exponentiel (ETS)", "lightgbm": "LightGBM",
    "xgboost": "XGBoost", "ensemble": "Moyenne de plusieurs méthodes", "croston": "Croston", "sba": "SBA",
    "tsb": "TSB",
}
BASELINES = ("naive", "seasonal_naive", "weekday_mean")
# Pièces de méthodologie apportées par chaque lot de M04 : clé du run → lot et motif d'absence
METHODOLOGY = (
    ("target", "L01", "politique de cible (jours inconnus, imputés, ruptures) non enregistrée"),
    ("protocol", "L02", "protocole temporel (blocs de sélection et d'étalonnage, scénario sans plan) non enregistré"),
    ("feature_contract", "L04", "contrat des caractéristiques non enregistré"),
    ("selection_engine", "L07", "moteur de sélection (couverture, abstentions, replis) non enregistré"),
    ("horizons", "L08", "qualification mesurée des horizons 7/14/28/90 non enregistrée"),
    ("uncertainty", "L09", "intervalles étalonnés sur un bloc dédié (P2,5 à P97,5) non enregistrés"),
    ("units", "L09", "unités et devises non tracées"),
)
FALLBACK_METHODS = {
    "modele": "prévision du modèle", "non_declare": "méthode non déclarée par le modèle (pas un repli constaté)",
    "zero_observe": "prévision nulle : 56 derniers jours observés sans vente (règle Z1) ; une longue absence de "
                    "vente ne prouve pas l'arrêt du produit",
    "fermeture": "prévision nulle : magasin fermé ce jour-là selon votre calendrier d'activité",
}
CAUSALITY_NOTE = ("Importance = part des décisions de l'arbre qui utilisent la variable pendant l'apprentissage. "
                  "C'est une association apprise sur l'historique, pas une cause : modifier cette variable dans la "
                  "réalité n'aurait pas forcément l'effet suggéré.")
SALES_NOT_DEMAND = ("Horizon prévoit des ventes enregistrées, pas la demande réelle : un jour de rupture de stock, "
                    "les ventes sous-estiment ce que les clients auraient acheté.")


def label(model: Optional[str]) -> Optional[str]:
    return MODEL_LABELS.get(model, model) if model else None


def _read(path: Path) -> Optional[Dict[str, Any]]:
    return load_json(path) if path.exists() else None


def _num(x) -> Optional[float]:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _pct(x: Optional[float], digits: int = 0) -> str:
    return "non mesuré" if x is None else f"{x * 100:.{digits}f} %".replace(".", ",")


def _overall(d: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not d:
        return None
    o = d.get("overall", d)
    return {k: _num(o.get(k)) for k in ("WAPE", "weekly_WAPE", "MAE", "bias_pct", "MASE")} | \
        {"n": o.get("n"), "abstentions": d.get("abstentions", o.get("abstentions"))}


# ---------------------------------------------------------------------------------------------------------------
# Éléments
# ---------------------------------------------------------------------------------------------------------------
def methodology(run: Dict[str, Any], test: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Génération méthodologique du run : quelles pièces de M04 il contient, lesquelles manquent (jamais recalculées)."""
    present, missing = [], []
    for key, lot, motif in METHODOLOGY:
        ok = bool(run.get(key))
        if key == "uncertainty" and ok:
            ok = run[key].get("method") is not None and "day" in run[key]
        (present if ok else missing).append({"element": key, "lot": lot, **({} if ok else {
            "motif": f"run antérieur à M04-{lot} : {motif} ; résultat non recalculé"})})
    scenario = (test or {}).get("information_scenario")
    if test is not None and scenario is None:
        missing.append({"element": "test_scenario", "lot": "L02",
                        "motif": "rapport de test antérieur à M04-L02 : promotions réelles des jours prévus connues "
                                 "(scénario « oracle »), mesure optimiste ; non recalculée"})
    status = "m04" if not missing else ("partielle" if present else "ancienne")
    return {"status": status, "present": present, "missing": missing,
            "label": {"m04": "méthodologie scientifique M04 (après L09)",
                      "partielle": "méthodologie M04 partielle : run antérieur à certains lots",
                      "ancienne": "ancienne méthodologie (avant M04) : chiffres conservés tels quels, non recalculés"}[status]}


def target(run: Dict[str, Any]) -> Dict[str, Any]:
    t = run.get("target") or {}
    meaning = (t.get("target") or {}).get("meaning")
    eval_ex = (t.get("eval") or {}).get("excluded") if isinstance(t.get("eval"), dict) else None
    return {"column": (run.get("spec") or {}).get("target"),
            "meaning": meaning,
            "kind": (t.get("policy") or {}).get("kind"),
            "sales_not_demand": SALES_NOT_DEMAND,
            "rows": t.get("rows"), "status_counts": t.get("status_counts"),
            "eval_excluded": eval_ex, "excluded_series_rows": t.get("excluded_series_rows"),
            "policy_sha256": t.get("policy_sha256"),
            "motif": None if t else "politique de cible non enregistrée (run antérieur à M04-L01)"}


def alignment(run: Dict[str, Any], current_version: Optional[str], current_status: str,
              data_end: Optional[str]) -> Dict[str, Any]:
    """Le modèle a-t-il été appris sur la version de données actuellement publiée ?"""
    rv = run.get("dataset_version_id")
    through = run.get("production_trained_through")
    if current_status == "illisible":
        status, motif = "inconnu", "pointeur de version des données illisible : alignement non vérifiable"
    elif rv is None or current_version is None:
        status, motif = "non_versionne", ("modèle ou données sans version (run antérieur à M03-L06 ou données "
                                          "externes) : seule la date des dernières ventes peut être comparée")
    elif rv == current_version:
        status, motif = "aligne", None
    else:
        status, motif = "desaligne", ("les données publiées ont changé depuis l'entraînement (nouvel import, "
                                      "correction ou retour à une autre version) : le modèle ne les a pas vues")
    newer_sales = bool(through and data_end and str(through) < str(data_end))
    if status in ("aligne", "non_versionne") and newer_sales:
        status = "desaligne" if status == "aligne" else status
        motif = motif or f"ventes publiées jusqu'au {data_end}, modèle appris jusqu'au {through}"
    return {"status": status, "motif": motif, "run_version": rv, "current_version": current_version,
            "trained_through": through, "data_end": data_end, "newer_sales": newer_sales}


def selection(run: Dict[str, Any], sel: Optional[Dict[str, Any]], val: Dict[str, Any],
              test: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    chosen = run.get("selected")
    results = (test or {}).get("results") or {}
    compared = []
    for m in run.get("candidates") or []:
        v = val.get(m) or {}
        cov = v.get("coverage") or {}
        compared.append({"model": m, "label": label(m), "selected": m == chosen,
                         "validation": _overall(v), "test": _overall(results.get(m)) if m in results else None,
                         "validation_score": _num(((sel or {}).get("scores") or {}).get(m)),
                         "admissible": cov.get("admissible"), "abstentions": cov.get("abstentions"),
                         "fallback_rows": cov.get("fallback_rows"), "methods": cov.get("methods"),
                         "seconds": v.get("seconds")})
    return {"selected": chosen, "label": label(chosen),
            "reason": (sel or {}).get("reason"), "metric": (sel or {}).get("metric"),
            "status": (sel or {}).get("status"), "tolerance": (sel or {}).get("tolerance"),
            "relative": (sel or {}).get("relative"), "reference": (sel or {}).get("reference"),
            "best_score_model": (sel or {}).get("best_score_model"),
            "alternatives": (sel or {}).get("alternatives"), "excluded": (sel or {}).get("excluded"),
            "routing": (sel or {}).get("routing"), "compared": compared,
            "motif": None if sel else "selection.json absent : raison du choix non enregistrée"}


def data_quality(run_dir: Path, run: Dict[str, Any]) -> Dict[str, Any]:
    dq = _read(run_dir / "data_quality.json") or {}
    prof = _read(run_dir / "series_profiles.json")
    dem = _read(run_dir / "demand.json")
    return {"dataset_version_id": run.get("dataset_version_id"),
            "periods": run.get("periods"), "n_series": len(run.get("series") or []),
            "excluded_series": run.get("excluded_series") or [],
            "corrupted": dq.get("corrupted"), "inactive": dq.get("inactive"),
            "collapsed_periods": dq.get("collapsed_periods"),
            "profiles": (prof or {}).get("summary"), "profile_note": (prof or {}).get("note"),
            "demand": (dem or {}).get("summary"),
            "motif": None if dq else "data_quality.json absent"}


def performance(run: Dict[str, Any], test: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    chosen = run.get("selected")
    if not test:
        return {"status": "non mesuré", "motif": "le test n'a pas encore été évalué pour ce run",
                "selected": None, "baselines": {}}
    res = test.get("results") or {}
    sel = _overall(res.get(chosen))
    base = {m: _overall(res[m]) for m in BASELINES if m in res}
    ref = base.get("seasonal_naive") or {}
    # M04-L10 (ML-44) : deux gains nommés. Le gain jour par jour est celui de la lecture simple (models.js, même
    # libellé) ; le gain par semaine est publié à part. Référence nulle → gain non publié (jamais d'epsilon).
    def _gain(k):
        return 1 - sel[k] / ref[k] if sel and sel.get(k) is not None and ref.get(k) else None
    gain, gain_day = _gain("weekly_WAPE"), _gain("WAPE")
    an = test.get("analysis") or {}
    return {"status": "mesuré", "selected": sel, "baselines": base, "gain_vs_seasonal_naive": gain,
            "gain_vs_seasonal_naive_day": gain_day,
            "population": "mêmes lignes pour toutes les méthodes (population commune, abstentions comptées)",
            "scenario": test.get("information_scenario") or "oracle (rapport antérieur à M04-L02)",
            "noise_floor": an.get("noise_floor"), "by_profile": an.get("by_profile"),
            "store_total": an.get("store_total"), "periods_test_origins": len(run.get("test_origins") or [])}


def horizons(run: Dict[str, Any]) -> Dict[str, Any]:
    hz = run.get("horizons")
    if not hz:
        h = (run.get("spec") or {}).get("horizon")
        return {"status": "non qualifié", "trained": h, "items": [],
                "motif": f"run antérieur à M04-L08 : seul l'horizon d'entraînement ({h} jours) a été mesuré ; "
                         "au-delà, non évalué"}
    items = []
    for k in sorted(hz, key=lambda x: int(x)):
        q = hz[k]
        items.append({"horizon": int(k), "status": q.get("status"), "motif": q.get("motif"),
                      "weekly_WAPE": _num(q.get("weekly_WAPE")), "origins": q.get("origins"),
                      "abstentions": q.get("abstentions"), "fallback_rows": q.get("fallback_rows"),
                      "bands": [{"band": b.get("band"), "status": b.get("status"), "motif": b.get("motif"),
                                 "WAPE": _num(b.get("WAPE")), "n": b.get("n")} for b in q.get("bands") or []],
                      "path": q.get("path")})
    return {"status": "qualifié", "trained": (run.get("spec") or {}).get("horizon"), "items": items, "motif": None}


def intervals(run: Dict[str, Any], test: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    u = run.get("uncertainty")
    qc = ((test or {}).get("analysis") or {}).get("quantile_coverage") or {}
    iv = (qc.get("day") or {}).get("intervals") if isinstance(qc.get("day"), dict) else None
    if not u or "day" not in u:
        return {"status": "non conforme", "method": (u or {}).get("method"), "day": None, "week": None,
                "aggregates": None, "test": None,
                "motif": "run antérieur à M04-L09 : fourchettes non étalonnées sur un bloc dédié ; non affichées "
                         "comme intervalles étalonnés"}
    return {"status": u.get("status"), "method": u.get("method"), "source": u.get("source"),
            "day": u.get("day"), "week": u.get("week"), "aggregates": u.get("aggregates"),
            "test": iv, "criterion_95": "intervalle central P2,5-P97,5 (le P95 unilatéral est une autre information)",
            "note": "couverture empirique mesurée sur le test, sans garantie théorique ; une abstention reste "
                    "une abstention (aucune fourchette inventée)", "motif": None}


def promotions(run: Dict[str, Any], test: Optional[Dict[str, Any]], uses_known_future: Optional[bool],
               plan: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    wp = ((test or {}).get("analysis") or {}).get("without_plan")
    planned = (run.get("availability") or {}).get("planned") or []
    if uses_known_future is False:
        status, motif = "ignorees", ("la méthode retenue n'utilise ni les promotions ni les prix : un plan déposé "
                                     "est conservé mais sans effet sur ces prévisions ; une simulation de promotion "
                                     "ne change rien avec cette méthode")
    elif uses_known_future is None:
        status, motif = "inconnu", "modèle illisible : usage des promotions non vérifiable"
    else:
        status, motif = "utilisees", None
    return {"status": status, "motif": motif, "plannable": planned,
            "scenario": (run.get("availability") or {}).get("label"),
            "measured_effect": wp, "plan": plan,
            "note": "l'effet mesuré compare le même modèle avec les promotions réellement observées (borne "
                    "optimiste) et sans plan ; ce n'est pas une estimation causale de l'effet d'une promotion"}


def fallbacks(run: Dict[str, Any], val: Dict[str, Any], forecast_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    cov = (val.get(run.get("selected")) or {}).get("coverage") or {}
    methods = cov.get("methods") or {}
    return {"validation": {"rows_with_truth": cov.get("rows_with_truth"), "abstentions": cov.get("abstentions"),
                           "fallback_rows": cov.get("fallback_rows"),
                           "partial_series_origins": cov.get("partial_series_origins"),
                           "methods": [{"method": k, "rows": v, "label": FALLBACK_METHODS.get(k, k)}
                                       for k, v in methods.items()]},
            "production": ({"abstained_series": (forecast_info or {}).get("abstained_series"),
                            "totals": (forecast_info or {}).get("totals")} if forecast_info else None),
            "motif": None if cov else "couverture du modèle retenu non enregistrée (run antérieur à M04-L05)"}


def features(val: Dict[str, Any], chosen: Optional[str]) -> Dict[str, Any]:
    m = (val.get(chosen) or {}).get("model") or {}
    fi = m.get("feature_importance") or []
    return {"params": m.get("params") or m.get("best_params"), "training": m.get("training"),
            "importance": fi[:15], "causality_note": CAUSALITY_NOTE if fi else None,
            "motif": None if fi else "la méthode retenue ne publie pas d'importance de variables"}


# ---------------------------------------------------------------------------------------------------------------
# Lecture métier (phrases construites uniquement à partir des éléments ci-dessus)
# ---------------------------------------------------------------------------------------------------------------
def monitoring(run_dir: Path, run: Dict[str, Any]) -> Dict[str, Any]:
    """M04-L13 : suivi lu tel quel (`tracking.json`, journal des prévisions émises) ; rien n'est recalculé."""
    from src.evaluation import journal
    tr = _read(run_dir / "tracking.json")
    metas, bad = journal.scan(run_dir)
    out = {"issued_forecasts": len(metas), "journal_unreadable": bad, "zero_rule": run.get("zero_rule"),
           "status": None, "weeks": 0, "sources": None, "undefined_weeks": None, "not_evaluated": [],
           "motif": None}
    if not tr:
        out["motif"] = ("suivi pas encore calculé : il commence avec les premières ventes postérieures à la mise en "
                        "service")
        return out
    out.update(status=tr.get("status"), weeks=len(tr.get("weeks") or []), sources=tr.get("sources"),
               undefined_weeks=tr.get("undefined_weeks"), not_evaluated=list(tr.get("not_evaluated") or []),
               computed_at=tr.get("computed_at"))
    if tr.get("sources") is None:
        out["motif"] = "suivi calculé avant M04-L13 : semaines toutes rejouées, sans journal des prévisions émises"
    return out


def business(doc: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    run, sel, tg, al = doc["run"], doc["selection"], doc["target"], doc["alignment"]
    if not run["is_active"]:
        out.append({"id": "active", "level": "warning", "title": "Ce n'est pas le modèle en service",
                    "text": f"Vous consultez l'entraînement {run['id']} ({run['stage']}). Le modèle en service est "
                            f"{run['active_id'] or 'aucun'}."})
    elif run.get("newer_not_active"):
        n = run["newer_not_active"]
        out.append({"id": "active", "level": "info", "title": "Un entraînement plus récent n'est pas en service",
                    "text": f"L'entraînement {n['id']} ({n['stage']}) n'a pas été mis en service : les prévisions "
                            "affichées restent celles du modèle en service."})
    units = doc["units"] or {}
    what = "les quantités vendues" if tg.get("column") else "les ventes"
    u_txt = {"unique": f"dans une seule unité ({', '.join(units.get('units') or [])})",
             "plusieurs": "dans plusieurs unités : les totaux sont donnés unité par unité",
             "inconnue": "dans une unité non précisée à l'import"}.get(units.get("status"), "unité non tracée")
    out.append({"id": "what", "level": "info", "title": "Ce que nous prévoyons",
                "text": f"{what.capitalize()} par produit, magasin et jour, {u_txt}. {SALES_NOT_DEMAND}"})
    if sel.get("selected"):
        n = len(sel["compared"])
        best = sel.get("best_score_model")
        if sel.get("reason") is None:
            why = "Raison du choix non enregistrée (run ancien)."
        elif best and best != sel["selected"]:
            why = (f"{label(best)} avait un score à peine meilleur ; la méthode plus simple, presque aussi juste, "
                   "a été préférée (règle fixée avant de regarder les résultats).")
        else:
            why = "C'est celle qui s'est le moins trompée."
        alt = next((a for a in sel.get("alternatives") or [] if a.get("model") != best), None)
        extra = (f" La suivante, {label(alt['model'])}, se trompait de {_pct(_num(alt.get('gap')))} de plus."
                 if alt and _num(alt.get("gap")) is not None and (not best or best == sel["selected"]) else "")
        out.append({"id": "why", "level": "info", "title": f"Méthode retenue : {sel['label']}",
                    "text": f"{n} méthode(s) comparée(s) sur des semaines passées que le modèle n'avait pas vues. "
                            + why + extra})
    perf = doc["performance"]
    if perf["status"] == "mesuré" and perf["selected"]:
        s = perf["selected"]
        g, gw = perf.get("gain_vs_seasonal_naive_day"), perf.get("gain_vs_seasonal_naive")
        txt = (f"Sur une période de contrôle jamais utilisée pour choisir, l'écart sur une semaine est de "
               f"± {_pct(s.get('weekly_WAPE'))} et de ± {_pct(s.get('WAPE'))} jour par jour.")
        if g is not None:
            # même chiffre et même libellé que la lecture simple de la page (ML-44) ; le gain par semaine est nommé
            txt += (f" Jour par jour, c'est {_pct(g)} d'erreur en moins que « même jour de la semaine précédente »"
                    if g > 0 else " Jour par jour, ce n'est pas mieux que « même jour de la semaine précédente »")
            txt += (f" ({_pct(gw)} de moins sur les totaux de la semaine)." if gw is not None and gw > 0 else ".")
        out.append({"id": "perf", "level": "info" if g is None or g > 0 else "warning", "title": "Fiabilité mesurée",
                    "text": txt})
    else:
        out.append({"id": "perf", "level": "warning", "title": "Fiabilité non mesurée", "text": perf["motif"]})
    hz = doc["horizons"]
    if hz["items"]:
        ok = [str(i["horizon"]) for i in hz["items"] if i["status"] == "évalué"]
        ko = [i for i in hz["items"] if i["status"] != "évalué"]
        txt = (f"Horizons vérifiés : {', '.join(ok)} jours." if ok else "Aucun horizon n'a assez de recul pour être vérifié.")
        if ko:
            txt += (" Non vérifiés, faute d'assez de semaines passées pour les contrôler : "
                    + ", ".join(str(i["horizon"]) for i in ko) + " jours. Au-delà de l'horizon vérifié, la prévision "
                    "est indicative et sans fourchette.")
        out.append({"id": "horizons", "level": "warning" if ko else "info", "title": "Jusqu'où se fier aux prévisions",
                    "text": txt})
    else:
        out.append({"id": "horizons", "level": "warning", "title": "Horizons non qualifiés", "text": hz["motif"]})
    iv = doc["intervals"]
    day = iv.get("day") or {}
    if iv["status"] == "non conforme":
        out.append({"id": "intervals", "level": "warning", "title": "Fourchettes non étalonnées", "text": iv["motif"]})
    elif day.get("status") != "étalonné":
        motifs = "; ".join(sorted(set((day.get("motifs") or {}).values())))[:300]
        out.append({"id": "intervals", "level": "warning", "title": "Fourchettes indisponibles",
                    "text": "Pas assez d'historique pour étalonner une fourchette fiable : aucune n'est affichée."
                            + (f" ({motifs})" if motifs else "")})
    else:
        c80 = ((iv.get("test") or {}).get("80") or {}).get("coverage")
        txt = ("Les fourchettes à 80 % sont calculées sur des semaines réservées à cet usage."
               + (f" Sur la période de contrôle, la vente réelle y est tombée {_pct(_num(c80))} du temps." if c80 is not None
                  else " Leur couverture n'a pas encore été mesurée sur la période de contrôle."))
        missing = [lv for lv in ("0.025", "0.975") if lv in (day.get("motifs") or {})]
        if missing:
            txt += " La fourchette à 95 % n'est pas disponible (pas assez de recul)."
        out.append({"id": "intervals", "level": "info", "title": "Fourchettes de prévision", "text": txt})
    pr = doc["promotions"]
    if pr["status"] == "ignorees":
        out.append({"id": "promo", "level": "warning", "title": "Promotions non prises en compte", "text": pr["motif"]})
    fb = doc["fallbacks"]["validation"]
    if (fb.get("abstentions") or 0) > 0:
        out.append({"id": "fallback", "level": "warning", "title": "Produits sans prévision",
                    "text": f"{fb['abstentions']} prévision(s) n'ont pas pu être faites faute d'historique lors des "
                            "vérifications : elles ne sont jamais remplacées par zéro."})
    if al["status"] in ("desaligne", "inconnu") or al.get("newer_sales"):
        out.append({"id": "alignment", "level": "warning", "title": "Données plus récentes que le modèle",
                    "text": (al["motif"] or "") + ". Mettez à jour les prévisions pour qu'elles en tiennent compte."})
    mo = doc.get("monitoring") or {}
    if mo.get("weeks"):
        src = mo.get("sources") or {}
        txt = (f"{mo['weeks']} semaine(s) comparée(s) à vos ventes depuis la mise en service, dont "
               f"{src.get('journal', 0)} sur la prévision réellement émise et {src.get('rejeu', 0)} reconstituée(s). "
               if src else f"{mo['weeks']} semaine(s) reconstituée(s) par rejeu du modèle. ")
        txt += " ".join(mo.get("not_evaluated") or [])
        out.append({"id": "monitoring", "level": "warning" if mo.get("status") in ("degraded", "watch") else "info",
                    "title": "Suivi depuis la mise en service", "text": txt.strip()})
    meth = doc["methodology"]
    if meth["status"] != "m04":
        out.append({"id": "methodology", "level": "warning", "title": "Ancienne méthode de vérification",
                    "text": "Ces chiffres ont été établis avant la méthode scientifique actuelle et ne sont pas "
                            "recalculés. Un nouvel entraînement les établira selon la méthode actuelle."})
    rank = {"warning": 0, "info": 1}
    return sorted(out, key=lambda x: rank.get(x["level"], 2))


# ---------------------------------------------------------------------------------------------------------------
def build(run_dir: Path, run: Dict[str, Any], *, test: Optional[Dict[str, Any]], active_id: Optional[str],
          latest: Optional[Dict[str, Any]], current_version: Optional[str], current_status: str = "ok",
          data_end: Optional[str] = None, uses_known_future: Optional[bool] = None,
          plan: Optional[Dict[str, Any]] = None, forecast_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fiche explicative d'un run. `latest` = dernier run de l'espace (id, stage), pour distinguer entraîné et actif."""
    sel = _read(run_dir / "selection.json")
    val = _read(run_dir / "validation_metrics.json") or {}
    units = run.get("units")
    is_active = run.get("run_id") == active_id
    newer = None
    if latest and latest.get("id") not in (None, run.get("run_id")) and latest.get("id", "") > (active_id or ""):
        newer = latest
    sources = sorted(p.name for p in run_dir.iterdir() if p.suffix == ".json")
    if test is not None:
        sources.append("metrics_test.json")
    doc: Dict[str, Any] = {
        "version": VERSION,
        "run": {"id": run.get("run_id"), "created_at": run.get("created_at"), "stage": run.get("stage"),
                "is_active": is_active, "active_id": active_id, "newer_not_active": newer,
                "test_evaluated": bool(run.get("test_evaluated")), "trained_horizon": (run.get("spec") or {}).get("horizon")},
        "methodology": methodology(run, test),
        "target": target(run),
        "units": units or {"status": "inconnue", "units": [], "currencies": [],
                           "motif": "run antérieur à M04-L09 : unités non tracées"},
        "alignment": alignment(run, current_version, current_status, data_end),
        "selection": selection(run, sel, val, test),
        "data": data_quality(run_dir, run),
        "performance": performance(run, test),
        "horizons": horizons(run),
        "intervals": intervals(run, test),
        "promotions": promotions(run, test, uses_known_future, plan),
        "fallbacks": fallbacks(run, val, forecast_info),
        "monitoring": monitoring(run_dir, run),
        "features": features(val, run.get("selected")),
        "protocol": run.get("protocol"),
        "library_versions": run.get("versions"),
        "sources": sources,
    }
    doc["business"] = business(doc)
    return doc
