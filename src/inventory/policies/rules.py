"""Politiques de réapprovisionnement (M05-L04) : couverture en jours, (s, Q), (s, S), (R, S).

Contrat : `docs/module_05/CONTRAT_POLITIQUES.md`. Aucune politique n'est adoptée ni sélectionnée par défaut (L08).

Le seuil `s` et le stock cible `S` des politiques à risque sont le **quantile qualifié** L03 de la consommation
cumulée sur la durée de protection (prévision centrale + stock de sécurité empirique, D-M05-26) : jamais une marge
arbitraire, jamais l'ancien `stock_90`, jamais un quantile global non qualifié. Sans quantile qualifié, la
qualification L03 est C et aucune quantité n'est publiée.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import pandas as pd

from src.inventory import protection as PR
from src.inventory.policies import base as BS

VERSION = 1
COVERAGE, REORDER_POINT, MIN_MAX, PERIODIC = "couverture_jours", "point_de_commande_sQ", "min_max_sS", \
    "revision_periodique_RS"


def _num(v) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _arrivals(x: BS.Inputs) -> List[Optional[int]]:
    arr = (x.period or {}).get("arrivals") or {}
    out = {a for v in arr.values() for a in v}
    return sorted(out, key=lambda a: (a is None, a or 0))


def _min_duration(x: BS.Inputs) -> Optional[int]:
    d = (x.period or {}).get("durations") or {}
    return min(int(k) for k in d) if d else None


def _protection_numbers(x: BS.Inputs) -> Dict[str, Any]:
    p = x.protection or {}
    return {"central": _num(p.get("central")), "central_kind": p.get("central_kind"),
            "safety_stock": _num(p.get("safety_stock")), "quantile": _num(p.get("target_stock")),
            "safety_stock_definition": p.get("safety_stock_definition")}


def _horizon(x: BS.Inputs, need: Optional[int]) -> Dict[str, Any]:
    d = x.decision
    return {"projection_days": (x.projection.pins.get("horizon_days") if x.projection is not None else None),
            "needed_days": need,
            "forecast_horizon_evaluated": (d.inputs.get("horizon_evaluated") if d is not None else None)}


def _common(policy: str, x: BS.Inputs, params: Mapping[str, Any], *, window: Optional[int],
            codes: List[str]) -> Dict[str, Any]:
    empty = {"window_days": None, "policy": None, "policy_max": None, "complete": False}
    pos = BS.positions(x, window) if window else empty
    if window and not pos.get("complete"):
        codes.append("horizon_projection_insuffisant")
    return pos


def _warn_position(pos: Mapping[str, Any]) -> List[str]:
    w = []
    if (pos.get("receipts_after_window") or 0) > 0:
        w.append("reception_apres_fenetre_non_comptee")
    if pos.get("policy_max") is not None and pos.get("policy") is not None and pos["policy_max"] > pos["policy"]:
        w.append("encours_incertain_borne_haute")
    if pos.get("policy") is None:
        w.append("position_inconnue")
    return w


def _trigger(s: float, pos: Optional[float], pos_max: Optional[float]) -> Optional[bool]:
    """Déclenchement à la position ≤ s : vrai, faux, ou `None` si les bornes de la position encadrent s."""
    if pos is None:
        return None
    if (pos_max if pos_max is not None else pos) <= s:
        return True
    if pos > s:
        return False
    return None


# ------------------------------------------------------------------------------------------- couverture en jours
def coverage(x: BS.Inputs, params: Mapping[str, Any]) -> Dict[str, Any]:
    """Cible = somme de la prévision centrale (projection L02, jours fermés à 0) sur `cover_days` jours à partir de
    t ; quantité = max(0, cible − position sur la même fenêtre). Aucun risque explicite (avertissement)."""
    codes = BS.admissibility(x, level=None)
    n = params.get("cover_days")
    ok = isinstance(n, (int, np.integer)) and not isinstance(n, bool) and n >= 1
    if not ok:
        codes.append("parametre_politique_invalide")
    window = int(n) if ok else None
    pos = _common(COVERAGE, x, params, window=window, codes=codes)
    warnings = ["couverture_sans_risque_explicite"] + _warn_position(pos)
    pmin = _min_duration(x)
    if ok and pmin is not None and window < pmin:
        warnings.append("couverture_inferieure_a_la_protection")
    he = (x.decision.inputs.get("horizon_evaluated") if x.decision is not None else None)
    if ok and (he is None or window > int(he)):
        codes.append("horizon_non_evalue")
    body: Dict[str, Any] = {"threshold": None, "fixed_quantity": None, "target": None, "quantity": None,
                            "quantity_bounds": None, "outcome": BS.UNDETERMINED, "triggered": None,
                            "trigger_date": None, "rule": "révision à chaque calcul ; cible = prévision centrale "
                                                          "cumulée sur la couverture"}
    if ok and pos.get("complete"):
        days = BS._days(x)
        t = pd.Timestamp(x.t).normalize()
        sub = days[(days["date"] >= t) & (days["date"] < t + pd.Timedelta(days=window))]
        if not sub["consumption"].isna().any():
            target = float(sub["consumption"].sum())
            outcome, q, bounds = BS.order_up_to(target, pos.get("policy"), pos.get("policy_max"))
            body.update(target=target, quantity=q, quantity_bounds=bounds, outcome=outcome,
                        triggered=None if outcome == BS.UNCERTAIN else outcome == BS.ORDER,
                        central=target, central_kind=(x.protection or {}).get("central_kind"))
            if outcome == BS.ORDER:
                body["trigger_date"] = str(t.date())
    return BS.finish(COVERAGE, VERSION, x, dict(params), extra_codes=codes, pos=pos, body=body,
                     warnings=warnings, arrivals=_arrivals(x), horizon=_horizon(x, window))


# --------------------------------------------------------------------------------------------- (s, Q) et (s, S)
def _continuous(policy: str, x: BS.Inputs, params: Mapping[str, Any], quantity_keys) -> tuple:
    codes = BS.admissibility(x, level=params.get("service_level"))
    if (x.period or {}).get("review") not in (None, PR.CONTINUOUS):
        codes.append("revue_incompatible_avec_la_politique")
    if _num(params.get("service_level")) is None:
        codes.append("parametre_politique_invalide")
    if not BS.unit_ok(params, x, quantity_keys):
        codes.append("unite_incompatible")
    window = _min_duration(x)
    pos = _common(policy, x, params, window=window, codes=codes)
    return codes, pos, window


def reorder_point(x: BS.Inputs, params: Mapping[str, Any]) -> Dict[str, Any]:
    """(s, Q), révision continue : si position ≤ s, commander exactement Q (déclaré) ; s = quantile qualifié de la
    consommation cumulée sur le délai. Si position + Q ≤ s, avertissement (jamais un multiple de Q d'office)."""
    codes, pos, window = _continuous(REORDER_POINT, x, params, ("Q",))
    q_fix = _num(params.get("Q"))
    if q_fix is None or q_fix <= 0:
        codes.append("parametre_politique_invalide")
    nums = _protection_numbers(x)
    s = nums["quantile"]
    warnings = _warn_position(pos)
    body: Dict[str, Any] = {"threshold": s, "fixed_quantity": q_fix, "target": None, "quantity": None,
                            "quantity_bounds": None, "outcome": BS.UNDETERMINED, "triggered": None,
                            "trigger_date": None, "central": nums["central"], "safety_stock": nums["safety_stock"],
                            "safety_stock_definition": nums["safety_stock_definition"],
                            "rule": "si position ≤ s : commander Q ; sinon rien"}
    if s is not None and q_fix is not None and q_fix > 0:
        trig = _trigger(s, pos.get("policy"), pos.get("policy_max"))
        t = pd.Timestamp(x.t).normalize()
        if trig is True:
            body.update(triggered=True, quantity=q_fix, outcome=BS.ORDER, trigger_date=str(t.date()))
            if pos["policy_max"] + q_fix <= s:
                warnings.append("quantite_fixe_insuffisante")
        elif trig is False:
            body.update(triggered=False, quantity=0.0, outcome=BS.NO_ORDER)
        elif pos.get("policy") is not None:
            body.update(outcome=BS.UNCERTAIN, quantity_bounds=[0.0, q_fix])
    return BS.finish(REORDER_POINT, VERSION, x, dict(params), extra_codes=codes, pos=pos, body=body,
                     warnings=warnings, arrivals=_arrivals(x), horizon=_horizon(x, window))


def min_max(x: BS.Inputs, params: Mapping[str, Any]) -> Dict[str, Any]:
    """(s, S), révision continue : si position ≤ s, commander S − position. s = quantile qualifié sur le délai ;
    S déclaré soit par l'écart `gap` (S = s + gap), soit par le niveau `max_level` (> s)."""
    codes, pos, window = _continuous(MIN_MAX, x, params, ("gap", "max_level"))
    gap, mx = _num(params.get("gap")), _num(params.get("max_level"))
    nums = _protection_numbers(x)
    s = nums["quantile"]
    big_s = None
    if (gap is None) == (mx is None) or (gap is not None and gap <= 0):
        codes.append("parametre_politique_invalide")
    elif s is not None:
        big_s = s + gap if gap is not None else mx
        if big_s <= s:
            codes.append("parametre_politique_invalide")
            big_s = None
    warnings = _warn_position(pos)
    body: Dict[str, Any] = {"threshold": s, "fixed_quantity": None, "target": big_s, "quantity": None,
                            "quantity_bounds": None, "outcome": BS.UNDETERMINED, "triggered": None,
                            "trigger_date": None, "central": nums["central"], "safety_stock": nums["safety_stock"],
                            "safety_stock_definition": nums["safety_stock_definition"],
                            "rule": "si position ≤ s : commander S − position ; sinon rien"}
    if s is not None and big_s is not None:
        trig = _trigger(s, pos.get("policy"), pos.get("policy_max"))
        t = pd.Timestamp(x.t).normalize()
        if trig is True:
            outcome, q, bounds = BS.order_up_to(big_s, pos.get("policy"), pos.get("policy_max"))
            body.update(triggered=True, quantity=q, quantity_bounds=bounds, outcome=outcome,
                        trigger_date=str(t.date()))
        elif trig is False:
            body.update(triggered=False, quantity=0.0, outcome=BS.NO_ORDER)
        elif pos.get("policy") is not None:
            body.update(outcome=BS.UNCERTAIN, quantity_bounds=[0.0, max(0.0, big_s - pos["policy"])])
    return BS.finish(MIN_MAX, VERSION, x, dict(params), extra_codes=codes, pos=pos, body=body,
                     warnings=warnings, arrivals=_arrivals(x), horizon=_horizon(x, window))


# ------------------------------------------------------------------------------------------------------- (R, S)
def periodic(x: BS.Inputs, params: Mapping[str, Any]) -> Dict[str, Any]:
    """(R, S) : aux seules dates de révision `review_anchor + k·R` (k ≥ 0), commander max(0, S − position) ;
    S = quantile qualifié de la consommation cumulée sur R + délai. Hors date : aucune décision (prochaine date
    publiée), ce qui n'est pas « aucune commande nécessaire »."""
    codes = BS.admissibility(x, level=params.get("service_level"))
    if _num(params.get("service_level")) is None:
        codes.append("parametre_politique_invalide")
    per = x.period or {}
    if per.get("review") not in (None, PR.PERIODIC):
        codes.append("revue_incompatible_avec_la_politique")
    r = params.get("review_days")
    anchor = params.get("review_anchor")
    valid = isinstance(r, (int, np.integer)) and not isinstance(r, bool) and r >= 1 and anchor is not None
    if not valid or (per.get("review_days") not in (None, r)):
        codes.append("parametre_politique_invalide" if not valid else "qualification_autre_duree")
    window = _min_duration(x)
    pos = _common(PERIODIC, x, params, window=window, codes=codes)
    nums = _protection_numbers(x)
    big_s = nums["quantile"]
    warnings = _warn_position(pos)
    t = pd.Timestamp(x.t).normalize()
    body: Dict[str, Any] = {"threshold": None, "fixed_quantity": None, "target": big_s, "quantity": None,
                            "quantity_bounds": None, "outcome": BS.UNDETERMINED, "triggered": None,
                            "trigger_date": None, "next_review_date": None, "is_review_date": None,
                            "central": nums["central"], "safety_stock": nums["safety_stock"],
                            "safety_stock_definition": nums["safety_stock_definition"],
                            "rule": "aux dates de révision : commander max(0, S − position)"}
    if valid:
        a = pd.Timestamp(anchor).normalize()
        delta = (t - a).days
        on = delta >= 0 and delta % int(r) == 0
        nxt = t if on else (a if delta < 0 else t + pd.Timedelta(days=int(r) - delta % int(r)))
        body.update(is_review_date=bool(on), next_review_date=str(nxt.date()))
        if not on:
            body.update(outcome=BS.NOT_REVIEW_DAY, triggered=False)
        elif big_s is not None:
            outcome, q, bounds = BS.order_up_to(big_s, pos.get("policy"), pos.get("policy_max"))
            body.update(triggered=True, quantity=q, quantity_bounds=bounds, outcome=outcome,
                        trigger_date=str(t.date()))
    return BS.finish(PERIODIC, VERSION, x, dict(params), extra_codes=codes, pos=pos, body=body,
                     warnings=warnings, arrivals=_arrivals(x), horizon=_horizon(x, window))


REGISTRY = {COVERAGE: coverage, REORDER_POINT: reorder_point, MIN_MAX: min_max, PERIODIC: periodic}
