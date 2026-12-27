"""Socle commun des politiques de réapprovisionnement (M05-L04).

Contrat : `docs/module_05/CONTRAT_POLITIQUES.md`. Sans FastAPI, déterministe, aucune écriture : une politique ne
modifie jamais une commande ni un stock ; elle publie une quantité **théorique**.

- **Admissibilité** : la qualification L03 (`eligibility.Decision`) est la seule source du niveau A/B/C. Elle est
  vérifiée avant tout calcul : intègre (empreinte recalculée), même série, même date de décision, même projection,
  même protection (durées, révision, niveau), mêmes seuils. Toute qualification absente, altérée, incohérente,
  périmée ou portant sur une autre série, date ou durée donne C. Le niveau final n'est jamais meilleur que celui de
  la qualification (un B ne devient jamais A).
- **Position de la politique** : disponible à t (réservations déduites, L02) − commandes en attente + réceptions
  **datées dans la fenêtre** de la politique. Une commande en retard sans date, prévue un jour interdit ou dont le
  reste est inconnu n'est comptée qu'en borne haute ; une réception datée après la fenêtre n'est pas comptée
  (publiée). La position globale L02 (tout l'en-cours connu) est publiée à côté, jamais à la place.
- **Quantité théorique** : jamais le stock cible seul ; inconnue = `None` (jamais 0) ; incertaine = bornes.
- **Risque avant réception** : la projection L02 (scénario central) est lue jusqu'à l'arrivée de la commande
  passée à t ; une position positive ne prouve pas l'absence de rupture.
"""
from __future__ import annotations

import weakref
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.inventory import eligibility as E
from src.inventory import position as P
from src.inventory import protection as PR

# issues d'un calcul
ORDER, NO_ORDER, UNCERTAIN, UNDETERMINED, NOT_REVIEW_DAY = (
    "commande_theorique", "aucune_commande_necessaire", "quantite_incertaine", "indeterminee",
    "hors_date_de_revision")
USAGE = {E.A: "candidat", E.B: "simulation_conditionnelle", E.C: "abstention"}
USAGE_TEXT = {
    E.A: "Calcul candidat à une future recommandation. La politique elle-même n'est pas validée (simulation L07, "
         "sélection L08).",
    E.B: "Simulation conditionnelle : le résultat dépend des hypothèses publiées.",
    E.C: "Abstention : aucune quantité de commande exploitable ; décision humaine."}
SUPPLIER_NOTE = ("Quantité théorique avant minimums, multiples, conditionnements, plafonds et coûts (L05) : elle "
                 "n'est pas directement commandable.")
QUANTITY_DEFINITION = "max(0, cible − position de la politique) ; jamais la cible seule"

# avertissements (sans effet sur le niveau ; le niveau vient de la qualification)
WARNINGS = {
    "rupture_projetee_avant_reception": "Rupture projetée (scénario central) avant l'arrivée de la commande passée "
                                        "aujourd'hui : cette commande ne peut pas l'éviter.",
    "risque_avant_reception_inconnu": "Risque avant réception non mesurable (consommation ou arrivée inconnue).",
    "reception_apres_fenetre_non_comptee": "Une réception prévue après la fenêtre de la politique n'est pas comptée "
                                           "dans la position de la politique.",
    "encours_incertain_borne_haute": "Commande en retard, non datée, prévue un jour interdit ou à reste inconnu : "
                                     "comptée seulement en borne haute.",
    "quantite_fixe_insuffisante": "La quantité fixe Q ne ramène pas la position au-dessus du seuil.",
    "couverture_sans_risque_explicite": "La couverture en jours ne protège pas explicitement contre l'aléa de la "
                                        "demande.",
    "couverture_inferieure_a_la_protection": "La couverture choisie est plus courte que la durée de protection "
                                             "(délai, ou délai + révision).",
    "position_inconnue": "Position de stock inconnue.",
}

_BLOCK_IF_C = ("threshold", "target", "quantity", "quantity_bounds")


@dataclass
class Inputs:
    """Entrées d'un calcul de politique pour une série à la décision `t`."""
    series_key: str
    store_id: str
    product_id: str
    t: Any
    projection: Optional[P.Projection]
    period: Optional[Mapping[str, Any]]
    protection: Optional[Mapping[str, Any]]
    decision: Optional[E.Decision]
    series_unit: Optional[str]
    thresholds: PR.Thresholds = field(default_factory=PR.Thresholds)


def _f(x) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _row(x: Inputs) -> Optional[Dict[str, Any]]:
    s = x.projection.series if x.projection is not None else None
    if s is None or s.empty:
        return None
    m = s[(s["store_id"] == x.store_id) & (s["product_id"] == x.product_id)]
    return m.iloc[0].to_dict() if len(m) == 1 else None


_DAYS_INDEX: Dict[str, Any] = {"ref": None, "groups": None}


def _days(x: Inputs) -> pd.DataFrame:
    """Jours projetés de la série, triés par date. L08-A-BIS (optimisation vérifiée à l'identique) : les positions
    par (magasin, produit) sont indexées une fois par tableau de projection (référence faible : un autre tableau,
    donc une autre politique ou un autre jour, recalcule) ; le sous-tableau rendu est une copie, comme avant."""
    d = x.projection.days if x.projection is not None else None
    if d is None or d.empty:
        return pd.DataFrame()
    ref = _DAYS_INDEX["ref"]
    if ref is None or ref() is not d:
        _DAYS_INDEX["ref"] = weakref.ref(d)
        _DAYS_INDEX["groups"] = d.groupby(["store_id", "product_id"], sort=False).indices
    pos = _DAYS_INDEX["groups"].get((x.store_id, x.product_id))
    if pos is None:
        return d.iloc[0:0].sort_values("date")
    return d.iloc[np.sort(pos)].sort_values("date")


# ------------------------------------------------------------------------------------------------- admissibilité
def admissibility(x: Inputs, *, level: Optional[float]) -> List[str]:
    """Codes C si la qualification ne vaut pas pour ce calcul (liste vide sinon)."""
    d, p, pr = x.decision, x.protection, x.projection
    if d is None or not p or pr is None or not x.period:
        return ["qualification_absente"]
    codes: List[str] = []
    codes_d = [r["code"] for r in d.reasons]
    expected_level = E.C if any(r["level"] == E.C for r in d.reasons) else E.B if d.reasons else E.A
    recomputed = PR.digest({"series_key": d.series_key, "inputs": d.inputs, "level": d.level, "codes": codes_d})
    if recomputed != d.digest or expected_level != d.level or \
            any(E.CATALOG.get(r["code"], (E.B,))[0] != r["level"] for r in d.reasons):
        codes.append("qualification_alteree")
    if PR.digest({k: v for k, v in p.items() if k != "digest"}) != p.get("digest"):
        codes.append("qualification_alteree")
    row = _row(x)
    if d.series_key != x.series_key or p.get("series_key") != x.series_key or row is None:
        codes.append("qualification_autre_serie")
    if pd.Timestamp(pr.pins.get("decision_date")).normalize() != pd.Timestamp(x.t).normalize():
        codes.append("qualification_autre_date")
    inp = d.inputs or {}
    if inp.get("projection_pins_digest") != pr.pins.get("digest") or inp.get("protection_digest") != p.get("digest"):
        codes.append("qualification_incoherente")
    if row is not None and inp.get("projection_row") is not None and \
            PR.digest({k: row.get(k) for k in sorted(row)}) != PR.digest(inp.get("projection_row")):
        codes.append("qualification_incoherente")
    if inp.get("thresholds_digest") != x.thresholds.digest():
        codes.append("qualification_perimee")
    per_d = {str(k): float(v) for k, v in (x.period.get("durations") or {}).items()}
    prot_d = {str(k): float(v) for k, v in (p.get("durations") or {}).items()}
    if per_d != prot_d or x.period.get("review") != p.get("review"):
        codes.append("qualification_autre_duree")
    if level is not None and _f(p.get("level")) != float(level):
        codes.append("qualification_autre_duree")
    return sorted(set(codes))


# ------------------------------------------------------------------------------------------------------ positions
def positions(x: Inputs, window_days: int) -> Dict[str, Any]:
    """Positions à `t` (début du jour) et réceptions datées dans la fenêtre [t, t + window − 1]."""
    row, days = _row(x), _days(x)
    t = pd.Timestamp(x.t).normalize()
    out: Dict[str, Any] = {"window_days": int(window_days), "mode": (x.projection.pins.get("mode")
                                                                     if x.projection is not None else None),
                           "definition": "disponible − commandes en attente + réceptions datées dans la fenêtre"}
    if row is None:
        out.update(available=None, policy=None, policy_max=None, complete=False)
        return out
    if days.empty:
        out.update(available=_f(row.get("sellable_at_t")), policy=None, policy_max=None, complete=False)
        return out
    first = days.iloc[0]
    available = _f(row.get("sellable_at_t"))
    backlog = _f(first["backlog_start"])
    end = t + pd.Timedelta(days=int(window_days) - 1)
    in_win = days[(days["date"] >= t) & (days["date"] <= end)]
    complete = len(days) > 0 and days["date"].max() >= end
    planned_in = float(in_win["receipts_planned"].sum()) if len(in_win) else 0.0
    confirmed_in = float(in_win["receipts_confirmed"].sum()) if len(in_win) else 0.0
    on_order = _f(row.get("on_order_known")) or 0.0
    late = _f(row.get("late_unscheduled")) or 0.0
    forbidden = _f(row.get("forbidden_day_unscheduled")) or 0.0
    uncertain = _f(row.get("on_order_uncertain_max")) or 0.0
    after = max(0.0, on_order - late - forbidden - planned_in)
    physical = _f(first["physical_start"])
    pol = None if available is None else available - (backlog or 0.0) + planned_in + confirmed_in
    out.update(
        physical=physical, available=available,
        reserved_or_unavailable=(physical - available) if physical is not None and available is not None else None,
        backlog=backlog, on_order_known=on_order, receipts_in_window=planned_in + confirmed_in,
        receipts_after_window=after, late_or_undated=late, forbidden_day=forbidden, uncertain_max=uncertain,
        global_position=_f(row.get("inventory_position")), policy=pol,
        policy_max=None if pol is None else pol + late + forbidden + uncertain, complete=bool(complete))
    return out


def risk_before_receipt(x: Inputs, arrivals: List[Optional[int]]) -> Dict[str, Any]:
    """Manque projeté (scénario central L02) du jour t jusqu'à la veille de l'arrivée de la commande passée à t."""
    days = _days(x)
    t = pd.Timestamp(x.t).normalize()
    known = [a for a in arrivals if a is not None]
    if not known or len(known) != len(arrivals) or days.empty:
        return {"measured": False, "until": None, "projected_shortfall": None, "first_date": None}
    last = t + pd.Timedelta(days=max(known) - 1)
    sub = days[(days["date"] >= t) & (days["date"] <= last)]
    if max(known) == 0:
        return {"measured": True, "until": None, "projected_shortfall": 0.0, "first_date": None,
                "scenario": "central"}
    if sub["shortfall"].isna().any() or sub["date"].max() < last:
        return {"measured": False, "until": str(last.date()), "projected_shortfall": None, "first_date": None}
    short = float(sub["shortfall"].sum())
    first = sub.loc[sub["shortfall"] > 0, "date"].min() if short > 0 else None
    return {"measured": True, "until": str(last.date()), "projected_shortfall": short,
            "first_date": str(first.date()) if first is not None else None, "scenario": "central",
            "note": "projection L02 avec la prévision centrale : le quantile n'est pas appliqué jour par jour"}


def order_up_to(target: float, pos: Optional[float], pos_max: Optional[float]) -> Tuple[str, Optional[float], Any]:
    """(issue, quantité, bornes) pour « reconstituer jusqu'à la cible »."""
    if pos is None:
        return UNDETERMINED, None, None
    hi = max(0.0, target - pos)
    lo = max(0.0, target - (pos_max if pos_max is not None else pos))
    if hi == lo:
        return (ORDER if hi > 0 else NO_ORDER), hi, None
    return UNCERTAIN, None, [lo, hi]


def unit_ok(params: Mapping[str, Any], x: Inputs, quantities: Tuple[str, ...]) -> bool:
    if not any(params.get(k) is not None for k in quantities):
        return True
    u, su = params.get("unit"), x.series_unit
    return bool(u) and bool(su) and str(u).strip().lower() == str(su).strip().lower()


def _forecast_digest(x: Inputs) -> Optional[str]:
    days = _days(x)
    if x.projection is None:
        return None
    return PR.digest({"versions": x.projection.pins.get("forecast_versions"),
                      "consumption": [None if pd.isna(v) else float(v) for v in days.get("consumption", [])],
                      "central": (x.protection or {}).get("central"),
                      "central_kind": (x.protection or {}).get("central_kind")})


# ------------------------------------------------------------------------------------------------ assemblage
def finish(policy: str, version: int, x: Inputs, params: Mapping[str, Any], *, extra_codes: List[str],
           pos: Dict[str, Any], body: Dict[str, Any], warnings: List[str], arrivals: List[Optional[int]],
           horizon: Dict[str, Any]) -> Dict[str, Any]:
    d = x.decision
    base_codes = [r["code"] for r in d.reasons] if d is not None else []
    codes = sorted(set(base_codes + extra_codes),
                   key=lambda c: (E.PRIORITY.index(c) if c in E.PRIORITY else len(E.PRIORITY), c))
    reasons = [E._reason(c) for c in codes]
    level = E.C if any(r["level"] == E.C for r in reasons) else E.B if reasons else E.A
    if d is not None and {E.A: 0, E.B: 1, E.C: 2}[level] < {E.A: 0, E.B: 1, E.C: 2}[d.level]:
        level = d.level                                   # jamais meilleur que la qualification
    t = pd.Timestamp(x.t).normalize()
    res: Dict[str, Any] = {
        "policy": policy, "policy_version": version, "series_key": x.series_key, "store_id": x.store_id,
        "product_id": x.product_id, "decision_date": str(t.date()), "level": level, "usage": USAGE[level],
        "usage_text": USAGE_TEXT[level], "unit": x.series_unit, "parameters": dict(params),
        "protection": {"review": (x.period or {}).get("review"), "review_days": (x.period or {}).get("review_days"),
                       "durations": {str(k): v for k, v in ((x.period or {}).get("durations") or {}).items()},
                       "lead_source": (x.period or {}).get("lead_source"),
                       "service_level_nominal": (x.protection or {}).get("level"),
                       "quantile_scope": (x.protection or {}).get("scope")},
        "horizon": horizon, "position": pos,
        "expected_receipt_dates": [str((t + pd.Timedelta(days=a)).date()) for a in arrivals if a is not None],
        "risk_before_receipt": risk_before_receipt(x, arrivals),
        "quantity_definition": QUANTITY_DEFINITION, "supplier_constraints": {"applied": False, "note": SUPPLIER_NOTE},
        "reasons": reasons, "primary_reason": reasons[0]["code"] if reasons else None,
        "missing_information": sorted({r["missing"] for r in reasons if r["missing"]}),
        "expected_actions": list(dict.fromkeys(r["action"] for r in reasons)),
        "hypotheses": [r for r in reasons if r["level"] == E.B],
        "informations": list(d.informations) if d is not None else []}
    res.update(body)
    if level == E.C:
        for k in _BLOCK_IF_C:
            res[k] = None
        res.update(outcome=UNDETERMINED, triggered=None, trigger_date=None, central=None, safety_stock=None)
    rk = res["risk_before_receipt"]
    if rk.get("projected_shortfall"):
        warnings = warnings + ["rupture_projetee_avant_reception"]
    elif not rk.get("measured"):
        warnings = warnings + ["risque_avant_reception_inconnu"]
    res["warnings"] = [{"code": w, "message": WARNINGS[w]} for w in sorted(set(warnings))]
    res["explanation"] = explain(res)
    res["digests"] = {"data": (x.projection.pins.get("inputs_digest") if x.projection is not None else None),
                      "forecast": _forecast_digest(x),
                      "projection": (x.projection.pins.get("digest") if x.projection is not None else None),
                      "protection": (x.protection or {}).get("digest"),
                      "qualification": d.digest if d is not None else None,
                      "parameters": PR.digest(dict(params)), "thresholds": x.thresholds.digest()}
    res["digests"]["result"] = PR.digest({k: v for k, v in res.items() if k != "digests"} | {
        "digests": dict(res["digests"])})
    return res


def _n(v: Optional[float]) -> str:
    return "inconnue" if v is None else f"{v:,.2f}".replace(",", " ").replace(".", ",")


def explain(r: Mapping[str, Any]) -> List[str]:
    out = [f"Politique {r['policy']} (version {r['policy_version']}), niveau {r['level']} : {r['usage_text']}"]
    pos = r.get("position") or {}
    out.append(f"Position de la politique : {_n(pos.get('policy'))} {r.get('unit') or ''} "
               f"({pos.get('definition')}, fenêtre de {pos.get('window_days')} jours) ; position globale L02 : "
               f"{_n(pos.get('global_position'))}.")
    if r["level"] == E.C:
        out.append("Aucune quantité : " + "; ".join(x["message"] for x in r["reasons"] if x["level"] == E.C))
        return out
    if r.get("threshold") is not None:
        out.append(f"Seuil de commande : {_n(r['threshold'])}.")
    if r.get("target") is not None:
        out.append(f"Stock cible : {_n(r['target'])} (ce n'est pas une quantité à acheter).")
    o = r.get("outcome")
    if o == ORDER:
        out.append(f"Quantité théorique : {_n(r['quantity'])} ({QUANTITY_DEFINITION}).")
    elif o == NO_ORDER:
        out.append("Aucune commande nécessaire : la position atteint le seuil ou la cible.")
    elif o == UNCERTAIN:
        b = r.get("quantity_bounds") or [None, None]
        out.append(f"Quantité impossible à déterminer exactement : entre {_n(b[0])} et {_n(b[1])}.")
    elif o == NOT_REVIEW_DAY:
        out.append(f"Pas une date de révision : prochaine révision le {r.get('next_review_date')}.")
    else:
        out.append("Quantité impossible à déterminer.")
    out.append(SUPPLIER_NOTE)
    return out
