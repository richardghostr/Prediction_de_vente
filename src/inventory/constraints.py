"""Contraintes fournisseurs et proposition de quantité (M05-L05).

Contrat : `docs/module_05/CONTRAT_CONTRAINTES_ET_COUTS.md`. Sans FastAPI, déterministe, sans écriture : aucune
commande n'est passée.

Une quantité théorique L04 devient une **proposition** seulement si les informations le permettent :

- contraintes lues dans `order_constraint` (L01) **telles que connues à t**, pour l'organisation et le produit ; un
  champ vide est **inconnu**, sauf s'il est déclaré explicitement « aucune contrainte » (`none_declared`) ;
- aucune conversion d'unité (cartons, pièces, kilogrammes) : unité de commande ≠ unité de la série → C ;
- plusieurs fournisseurs sans règle déclarée → C, jamais de choix d'office ;
- quantités admissibles q > 0 : multiples du pas (PPCM exact du conditionnement et du multiple), q ≥ minimum,
  q ≤ plafond par commande, et stock projeté + q ≤ capacité de stockage si elle est déclarée, **chaque jour de la
  projection à partir de l'arrivée** (L06 : réceptions tardives comprises ; deux limites distinctes) ; calcul en
  fractions exactes (unités fractionnaires légitimes) ;
- le minimum ne s'applique que si une commande est déclenchée (quantité théorique > 0) ;
- arrondi : au-dessus par défaut (la quantité théorique est le minimum pour atteindre la cible qualifiée), règle
  déclarée sinon ; les deux voisins admissibles, l'excédent et le déficit sont toujours publiés ;
- aucune quantité admissible, contraintes incompatibles, Q fixe incompatible → C, conflit publié, décision humaine ;
  Q n'est jamais changé (variantes conditionnelles publiées à part) ;
- le niveau final n'est jamais meilleur que celui de la politique ; « commandable » seulement en A avec toutes les
  contraintes connues ou déclarées absentes.

L06-A : trois statuts publiés séparément dans `feasibility` (D-M05-48) — conformité aux contraintes connues
(`conforme` / `incomplete` / `conflit`), faisabilité logistique (`demontree` jusqu'à une date / `non_verifiable` avec
la liste de ce qui manque / `decision_humaine`). « Commandable » signifie conforme aux contraintes connues ; il
n'affirme jamais une capacité ou un calendrier inconnus.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Tuple

import pandas as pd

from src.inventory import contract as C
from src.inventory import economics as EC
from src.inventory import eligibility as E
from src.inventory import protection as PR
from src.inventory import temporal as T
from src.inventory.policies import base as BS
from src.inventory.policies import rules as RU

VERSION = 1
FIELDS = ("pack_size", "min_order_quantity", "order_multiple", "max_order_quantity")
UP, DOWN, NEAREST = "superieur", "inferieur", "plus_proche"
# nature de l'unité (L08-A-BIS, STK-14) : déclaration métier, jamais déduite des données
COUNTABLE, DIVISIBLE = "denombrable", "divisible"
UNIT_KINDS = (COUNTABLE, DIVISIBLE)
# origine du pas de commande publiée
STEP_DECLARED, STEP_UNIT, STEP_NONE, STEP_UNKNOWN = "declare", "pas_unite_denombrable", "aucun_unite_divisible", \
    "inconnu"
QUESTION_STEP = {"code": "pas_de_commande_inconnu",
                 "question": "Ce produit se commande-t-il à l'unité (dénombrable) ou en quantité fractionnaire "
                             "(divisible, par exemple au kilo) ? Quel est le pas de commande du fournisseur ?",
                 "answers": [COUNTABLE, DIVISIBLE, "pas_de_commande"],
                 "lot": "L09 (question préparée, interface non réalisée)"}
KNOWN, NONE_DECLARED, UNKNOWN = "connue", "aucune_declaree", "inconnue"
COMPLIANT, INCOMPLETE, CONFLICT = "conforme", "incomplete", "conflit"
DEMONSTRATED, NOT_VERIFIABLE, HUMAN, NOT_APPLICABLE = "demontree", "non_verifiable", "decision_humaine", "sans_objet"
CONFLICT_CODES = ("contraintes_incompatibles", "aucune_quantite_admissible", "quantite_fixe_incompatible",
                  "unite_commande_incompatible", "unite_capacite_incompatible", "pas_incompatible_unite")
HUMAN_CODES = CONFLICT_CODES + ("capacite_stockage_depassee", "livraison_fournisseur_fermee",
                                "fournisseur_non_determine")
WARNINGS = {
    "excedent_arrondi": "Quantité proposée supérieure au besoin théorique (arrondi aux contraintes).",
    "deficit_arrondi": "Quantité proposée inférieure au besoin théorique (règle d'arrondi déclarée).",
    "minimum_impose_excedent": "Le minimum de commande impose une quantité supérieure au besoin.",
    "quantite_fractionnaire_sans_multiple": "Quantité non entière sans multiple ni conditionnement : à vérifier.",
    "pas_unite_denombrable": "Unité déclarée dénombrable sans pas fournisseur : commande à l'unité (règle métier).",
    "surstock_possible": "Avec les réceptions prévues après la fenêtre, le stock projeté dépasse le niveau de "
                         "référence de la politique.",
    "surstock_non_evaluable": "Risque de surstock non évaluable (projection trop courte ou mode commandes en "
                              "attente).",
    "capacite_inconnue": "Capacité de stockage non déclarée : non vérifiée.",
    "calendrier_fournisseur_inconnu": "Calendrier de livraison du fournisseur inconnu pour la date de réception.",
    "capacite_borne_prudente": "Capacité vérifiée avec une borne prudente (mode de projection sans ventes perdues).",
    "frequence_fournisseur_revue_continue": "Le fournisseur impose une fréquence de commande ; la politique suppose "
                                            "une révision continue.",
}


@dataclass(frozen=True)
class Declarations:
    """Déclarations du scénario (jamais déduites des données)."""
    supplier_id: Optional[str] = None
    none_declared: FrozenSet[str] = field(default_factory=frozenset)
    storage_capacity: Optional[float] = None
    storage_capacity_unit: Optional[str] = None
    rounding: str = UP
    unit_kind: Optional[str] = None          # denombrable | divisible | None (inconnue)

    def as_dict(self) -> Dict[str, Any]:
        d = {"supplier_id": self.supplier_id, "none_declared": sorted(self.none_declared),
             "storage_capacity": self.storage_capacity, "storage_capacity_unit": self.storage_capacity_unit,
             "rounding": self.rounding}
        if self.unit_kind is not None:        # absente = empreintes L05-L08-A inchangées
            d["unit_kind"] = self.unit_kind
        return d


def _frac(v) -> Optional[Fraction]:
    if v is None:
        return None
    f = float(v)
    if not math.isfinite(f):
        return None
    return Fraction(str(v)) if isinstance(v, str) else Fraction(repr(f))


def _out(v: Optional[Fraction]) -> Optional[float]:
    return None if v is None else float(v)


def _lcm(a: Fraction, b: Fraction) -> Fraction:
    den = a.denominator * b.denominator // math.gcd(a.denominator, b.denominator)
    x, y = int(a * den), int(b * den)
    return Fraction(x * y // math.gcd(x, y), den)


# ------------------------------------------------------------------------------------------------ lecture à t
_MEMO: Dict[str, Tuple[Any, Tuple[Any, ...], Any]] = {}


def _memo(name: str, frame: pd.DataFrame, args: Tuple[Any, ...], fn):
    """Lecture à t mémorisée pour LE MÊME tableau (référence faible : jamais confondu avec un autre) et les mêmes
    arguments : la chaîne relit la même table pour chaque série (L10-D). Même résultat, calculé une fois."""
    import weakref
    key = (*args, len(frame))
    ent = _MEMO.get(name)
    if ent is not None and ent[0]() is frame and ent[1] == key:
        return ent[2]
    val = fn()
    _MEMO[name] = (weakref.ref(frame), key, val)
    return val


def _by(frame: pd.DataFrame, cols: List[str]) -> Tuple[pd.DataFrame, Dict[Any, pd.DataFrame]]:
    """(tableau vide de même schéma, {valeur(s) : lignes dans l'ordre d'origine})."""
    if frame.empty:
        return frame, {}
    keys = cols[0] if len(cols) == 1 else cols
    return frame.iloc[0:0], {k: g for k, g in frame.groupby(keys, sort=False, dropna=False)}


def supplier_constraints(frame: Optional[pd.DataFrame], organization_id: str, product_id: str, t,
                         declarations: Declarations = Declarations()) -> Dict[str, Any]:
    """Contraintes du fournisseur retenu, connues à `t`. Statut de chaque champ : connue, aucune_declaree,
    inconnue."""
    if frame is None:
        f = EC._current(frame, organization_id, t, C.TABLES["order_constraint"]["key"])
    else:
        empty, groups = _memo("order_constraint", frame, (organization_id, pd.Timestamp(t)), lambda: _by(
            EC._current(frame, organization_id, t, C.TABLES["order_constraint"]["key"]), ["product_id"]))
        f = groups.get(product_id, empty)
    suppliers = sorted({str(v) for v in f["supplier_id"] if EC._text(v) is not None}) if not f.empty else []
    reasons: List[str] = []
    sup = declarations.supplier_id
    if sup is None:
        if len(suppliers) > 1:
            reasons.append("fournisseur_non_determine")
        elif suppliers:
            sup = suppliers[0]
    row = f[f["supplier_id"] == sup].iloc[-1] if sup is not None and not f.empty and (f["supplier_id"] == sup).any() \
        else None
    fields: Dict[str, Dict[str, Any]] = {}
    for name in FIELDS:
        v = C.quantity_or_none(row[name]) if row is not None else None
        st = KNOWN if v is not None else NONE_DECLARED if name in declarations.none_declared else UNKNOWN
        fields[name] = {"value": v, "status": st}
    rp = C.quantity_or_none(row["review_period_days"]) if row is not None else None
    unit = EC._text(row["unit"]) if row is not None else None
    return {"supplier_id": sup, "candidates": suppliers, "unit": unit,
            "fields": fields, "review_period_days": rp, "reasons": reasons,
            "digest": PR.digest({"supplier": sup, "candidates": suppliers,
                                 "unit": unit, "fields": fields,
                                 "review_period_days": rp, "declarations": declarations.as_dict()})}


# ------------------------------------------------------------------------------------------------ résolution
def admissible(need: Fraction, *, step: Optional[Fraction], lo: Optional[Fraction], hi: Optional[Fraction]
               ) -> Dict[str, Any]:
    """Voisins admissibles d'un besoin > 0. Admissible : q > 0, multiple de `step`, q ≥ lo, q ≤ hi."""
    lo0 = lo if lo is not None and lo > 0 else Fraction(0)
    if step is not None:
        k = math.ceil(lo0 / step)
        first = max(k, 1) * step
    else:
        first = lo0 if lo0 > 0 else None            # continu : toute quantité > 0 au-dessus du minimum
    if hi is not None and (hi <= 0 or (first is not None and first > hi)):
        return {"empty": True, "down": None, "up": None, "first": None}
    target = max(need, lo0)
    if step is not None:
        up = math.ceil(target / step) * step
        down = math.floor(min(need, hi) / step) * step if hi is not None else math.floor(need / step) * step
    else:
        up, down = target, (min(need, hi) if hi is not None else need)
    if hi is not None and up > hi:
        up = None
    if down is not None and (down <= 0 or down < lo0):
        down = None
    return {"empty": False, "down": down, "up": up, "first": first}


def is_admissible(q: Fraction, *, step, lo, hi) -> bool:
    if q <= 0:
        return False
    if step is not None and (q / step).denominator != 1:
        return False
    if lo is not None and q < lo:
        return False
    return hi is None or q <= hi


def _choose(need: Fraction, nb: Dict[str, Any], rounding: str) -> Tuple[Optional[Fraction], List[str]]:
    down, up = nb["down"], nb["up"]
    codes: List[str] = []
    if rounding == DOWN:
        pick = down
    elif rounding == NEAREST:
        cand = [c for c in (down, up) if c is not None]
        pick = min(cand, key=lambda c: (abs(c - need), -c)) if cand else None
    else:
        pick = up
    if pick is None:
        pick = up if up is not None else down
        if pick is not None and pick == up:
            codes.append("regle_arrondi_non_applicable")      # arrondi inférieur impossible (minimum)
        elif pick is not None:
            codes.append("quantite_plafonnee_deficit")        # arrondi supérieur impossible (plafond)
    return pick, codes


# ------------------------------------------------------------------------------------------------ surstock
def capacity_bound(x: BS.Inputs, arrival, capacity: Fraction) -> Optional[Dict[str, Any]]:
    """Plus grande quantité q telle que le stock projeté reste ≤ capacité chaque jour de la projection à partir de
    l'arrivée de q (L06-A). Sans commande, A_d = stock vendable + réceptions du jour d ; avec q (ventes perdues,
    réceptions avant ventes), A_d(q) = A_d + max(0, q − R_d), R_d = ventes perdues sans commande entre l'arrivée et
    la veille de d (q sert d'abord ces ventes). Donc q ≤ min_d (capacité − A_d + R_d), et si un A_d dépasse déjà la
    capacité, aucune quantité ne la respecte. Autre mode : R_d = 0 (borne prudente, A_d(q) ≤ A_d + q).
    None : stock non projeté à partir de l'arrivée."""
    days = BS._days(x)
    if days.empty or arrival is None:
        return None
    arr = pd.Timestamp(arrival)
    sub = days[days["date"] >= arr]
    if sub.empty or sub["date"].min() != arr or sub["sellable_start"].isna().any():
        return None
    pins = x.projection.pins
    exact = pins.get("mode") == "ventes_perdues" and pins.get("intraday") == "receptions_avant_ventes" and \
        not sub["shortfall"].isna().any()
    lost, best, peak, bound_day = Fraction(0), None, None, None
    for r in sub.itertuples():
        a = _frac(float(r.sellable_start + r.receipts_planned + r.receipts_confirmed))
        b = capacity - a + (lost if exact else 0)
        if best is None or b < best:
            best, bound_day = b, r.date
        peak = a if peak is None else max(peak, a)
        if exact:
            lost += _frac(float(r.shortfall))
    first = sub.iloc[0]
    return {"max_quantity": best, "binding_day": str(pd.Timestamp(bound_day).date()),
            "stock_at_arrival": float(first["sellable_start"] + first["receipts_planned"]
                                      + first["receipts_confirmed"]),
            "peak_without_order": _out(peak), "exceeded_without_order": peak > capacity, "exact": exact,
            "verified_through": str(pd.Timestamp(sub["date"].max()).date())}


def _late_beyond_projection(x: BS.Inputs, policy_result: Mapping[str, Any]) -> bool:
    days = BS._days(x)
    pos = policy_result.get("position") or {}
    late = float(pos.get("receipts_after_window") or 0.0)
    if days.empty:
        return late > 0
    win_end = pd.Timestamp(x.t).normalize() + pd.Timedelta(days=int(pos.get("window_days") or 0) - 1)
    return late > float(days.loc[days["date"] > win_end, "receipts_planned"].sum()) + 1e-9


def overstock(x: BS.Inputs, policy_result: Mapping[str, Any], q: Optional[float]) -> Dict[str, Any]:
    """Stock projeté (L02, scénario central, ventes perdues, réceptions avant ventes) avec la quantité proposée
    ajoutée à son arrivée, comparé au niveau de référence de la politique (S, s + Q, ou cible de couverture)."""
    days = BS._days(x)
    pos = policy_result.get("position") or {}
    late = float(pos.get("receipts_after_window") or 0.0)
    ref = policy_result.get("target")
    if ref is None and policy_result.get("threshold") is not None:
        ref = policy_result["threshold"] + (policy_result.get("fixed_quantity") or 0.0)
    out = {"receipts_after_window": late, "reference_level": ref, "projected_max_stock": None,
           "excess_over_reference": None, "evaluated": False}
    arrivals = policy_result.get("expected_receipt_dates") or []
    mode = x.projection.pins.get("mode") if x.projection is not None else None
    if days.empty or q is None or not arrivals or mode != "ventes_perdues" or \
            x.projection.pins.get("intraday") != "receptions_avant_ventes":
        return out
    arr = pd.Timestamp(arrivals[0])
    if days["date"].max() < arr or days["consumption"].isna().any():
        return out
    win_end = pd.Timestamp(x.t).normalize() + pd.Timedelta(days=int(pos.get("window_days") or 0) - 1)
    after_in_projection = float(days.loc[days["date"] > win_end, "receipts_planned"].sum())
    if late > after_in_projection + 1e-9:
        out["note"] = "réception après la fenêtre au-delà de l'horizon projeté"
        return out
    level, peak = None, None
    for r in days.itertuples():
        start = float(r.sellable_start) if level is None else level
        avail = start + float(r.receipts_planned + r.receipts_confirmed) + (q if r.date == arr else 0.0)
        peak = avail if peak is None else max(peak, avail)
        level = max(0.0, avail - float(r.consumption))
    out.update(projected_max_stock=peak, evaluated=True,
               excess_over_reference=(max(0.0, peak - ref) if ref is not None else None))
    return out


# ------------------------------------------------------------------------------------------------ proposition
def propose(policy_result: Mapping[str, Any], x: BS.Inputs, *, constraints: Optional[pd.DataFrame],
            calendars: Optional[pd.DataFrame] = None, costs: Optional[pd.DataFrame] = None,
            demand: Optional[Mapping[str, Any]] = None, perishable: Optional[bool] = None,
            declarations: Declarations = Declarations(), organization_id: str) -> Dict[str, Any]:
    """Quantité théorique L04 → quantité admissible → (EOQ théorique, à titre de comparaison) → proposition."""
    if declarations.rounding not in (UP, DOWN, NEAREST):
        raise ValueError("Règle d'arrondi : superieur, inferieur ou plus_proche.")
    if declarations.unit_kind is not None and declarations.unit_kind not in UNIT_KINDS:
        raise ValueError("Nature d'unité : denombrable, divisible ou non renseignée.")
    t = pd.Timestamp(x.t).normalize()
    sc = supplier_constraints(constraints, organization_id, x.product_id, t, declarations)
    codes: List[str] = list(sc["reasons"])
    warnings: List[str] = []
    fv = {k: _frac(v["value"]) for k, v in ((n, sc["fields"][n]) for n in FIELDS)}
    unknown = [n for n in FIELDS if sc["fields"][n]["status"] == UNKNOWN]
    if unknown:
        codes.append("contraintes_fournisseur_inconnues")
    if sc["unit"] is not None and (x.series_unit is None or str(sc["unit"]).strip().lower() !=
                                   str(x.series_unit).strip().lower()):
        codes.append("unite_commande_incompatible")
    step = None
    for n in ("pack_size", "order_multiple"):
        if fv[n] is not None and fv[n] > 0:
            step = fv[n] if step is None else _lcm(step, fv[n])
    kind = declarations.unit_kind
    step_source = STEP_DECLARED if step is not None else STEP_NONE if kind == DIVISIBLE else STEP_UNKNOWN
    if step is not None and kind == COUNTABLE and step.denominator != 1:
        codes.append("pas_incompatible_unite")              # pas fractionnaire pour une unité dénombrable
    elif step is None and kind == COUNTABLE:
        step, step_source = Fraction(1), STEP_UNIT          # règle métier publiée, jamais supposée sans déclaration
        warnings.append("pas_unite_denombrable")
    lo, hi_order = fv["min_order_quantity"], fv["max_order_quantity"]
    if lo is not None and hi_order is not None and lo > hi_order:
        codes.append("contraintes_incompatibles")
    # capacité de stockage (déclarée seulement) : stock projeté + q ≤ capacité chaque jour à partir de l'arrivée
    cap_hi, cap, capinfo = None, None, None
    unverified: List[str] = []
    dates = policy_result.get("expected_receipt_dates") or []
    if declarations.storage_capacity is None:
        warnings.append("capacite_inconnue")
        unverified.append("capacite_stockage")
    elif declarations.storage_capacity_unit is None or x.series_unit is None or \
            str(declarations.storage_capacity_unit).strip().lower() != str(x.series_unit).strip().lower():
        codes.append("unite_capacite_incompatible")
        unverified.append("capacite_stockage")
    else:
        capinfo = capacity_bound(x, min(pd.Timestamp(d) for d in dates) if dates else None,
                                 _frac(declarations.storage_capacity))
        if capinfo is None:
            codes.append("capacite_non_verifiable")
            unverified.append("capacite_stockage")
        else:
            cap = capinfo["stock_at_arrival"]
            if capinfo["exceeded_without_order"]:
                codes.append("capacite_stockage_depassee")       # décision humaine : déjà dépassée sans commande
            else:
                cap_hi = capinfo["max_quantity"]
            if not capinfo["exact"]:
                warnings.append("capacite_borne_prudente")
            if _late_beyond_projection(x, policy_result):
                unverified.append("capacite_au_dela_de_la_projection")
            capinfo = dict(capinfo, max_quantity=_out(capinfo["max_quantity"]))
    hi = hi_order if cap_hi is None else (cap_hi if hi_order is None else min(hi_order, cap_hi))
    # fréquence de commande et calendrier du fournisseur
    review = (x.period or {}).get("review")
    rp = sc["review_period_days"]
    if rp is not None:
        if review == PR.PERIODIC and int((x.period or {}).get("review_days") or 0) != rp:
            codes.append("frequence_commande_differente")
        elif review == PR.CONTINUOUS:
            warnings.append("frequence_fournisseur_revue_continue")
    # calendrier de livraison : absent ou incomplet = inconnu (jamais supposé ouvert, L06-A)
    status: Dict[pd.Timestamp, Any] = {}
    if sc["supplier_id"] is not None and calendars is not None and not calendars.empty:
        # un calendrier décrit des jours futurs : seule la date de connaissance est filtrée (pas la date d'effet)
        def deliveries():
            k0 = T.as_known_at(calendars[calendars["organization_id"] == organization_id], t,
                               C.TABLES["calendar"]["key"])
            return _by(k0[k0["kind"] == "livraison"] if not k0.empty else k0, ["supplier_id", "store_id"])
        empty, groups = _memo("calendar_delivery", calendars, (organization_id, pd.Timestamp(t)), deliveries)
        k = groups.get((sc["supplier_id"], x.store_id), empty)
        status = {pd.Timestamp(d).normalize(): s for d, s in zip(k.get("effective_date", []), k.get("day_status", []))}
    for d in dates:
        st = status.get(pd.Timestamp(d))
        if st == "ferme":
            codes.append("livraison_fournisseur_fermee")
        elif st is None:
            warnings.append("calendrier_fournisseur_inconnu")
            if "calendrier_fournisseur" not in unverified:
                unverified.append("calendrier_fournisseur")

    theo = {"quantity": policy_result.get("quantity"), "bounds": policy_result.get("quantity_bounds"),
            "outcome": policy_result.get("outcome"), "level": policy_result.get("level"),
            "result_digest": (policy_result.get("digests") or {}).get("result")}
    adm: Dict[str, Any] = {"step": _out(step), "min": _out(lo), "max_order": _out(hi_order),
                           "max_after_capacity": _out(hi), "stock_at_arrival": cap, "down": None, "up": None,
                           "empty": None, "capacity_check": capinfo}
    prop: Dict[str, Any] = {"quantity": None, "rule": declarations.rounding, "excess": None, "deficit": None,
                            "variants_for_human_decision": [], "status": BS.UNDETERMINED}
    base_level = policy_result.get("level")
    blocking = base_level == E.C or any(E.CATALOG[c][0] == E.C for c in codes)
    outcome = policy_result.get("outcome")
    if base_level != E.C:
        first = admissible(Fraction(1), step=step, lo=lo, hi=hi)
        if first["empty"] and "contraintes_incompatibles" not in codes and outcome != BS.NO_ORDER:
            codes.append("contraintes_incompatibles")
            blocking = True
        adm["empty"] = first["empty"]
    if not blocking and outcome == BS.NO_ORDER:
        prop.update(quantity=0.0, status=BS.NO_ORDER, excess=0.0, deficit=0.0)       # minimum non appliqué
    elif not blocking and outcome == BS.ORDER and policy_result.get("policy") == RU.REORDER_POINT:
        qf = _frac(policy_result.get("fixed_quantity"))
        nb = admissible(qf, step=step, lo=lo, hi=hi)
        adm.update(down=_out(nb["down"]), up=_out(nb["up"]))
        if is_admissible(qf, step=step, lo=lo, hi=hi):
            prop.update(quantity=float(qf), status=BS.ORDER, excess=0.0, deficit=0.0, rule="quantite_fixe")
            if step is None and kind is None and qf.denominator != 1:
                codes.append("pas_de_commande_inconnu")     # Q fixe jamais modifiée : question posée
        else:
            codes.append("quantite_fixe_incompatible")
            prop["variants_for_human_decision"] = [
                {"quantity": _out(v), "label": lab, "conditional": True}
                for v, lab in ((nb["down"], "variante inférieure à Q"), (nb["up"], "variante supérieure à Q"))
                if v is not None]
    elif not blocking and outcome == BS.ORDER:
        need = _frac(policy_result.get("quantity"))
        nb = admissible(need, step=step, lo=lo, hi=hi)
        adm.update(down=_out(nb["down"]), up=_out(nb["up"]))
        pick, extra = _choose(need, nb, declarations.rounding)
        codes += extra
        if pick is None:
            codes.append("aucune_quantite_admissible")
        else:
            prop.update(quantity=float(pick), status=BS.ORDER, excess=float(max(Fraction(0), pick - need)),
                        deficit=float(max(Fraction(0), need - pick)))
            if pick > need:
                warnings.append("excedent_arrondi")
                if lo is not None and need < lo:
                    warnings.append("minimum_impose_excedent")
            if pick < need and "quantite_plafonnee_deficit" not in codes:
                if declarations.rounding in (DOWN, NEAREST) and nb["up"] is not None:
                    warnings.append("deficit_arrondi")
                else:
                    codes.append("quantite_plafonnee_deficit")
            if step is None and pick.denominator != 1 and kind != DIVISIBLE:
                warnings.append("quantite_fractionnaire_sans_multiple")
                codes.append("pas_de_commande_inconnu")
    elif not blocking and outcome == BS.UNCERTAIN:
        b = policy_result.get("quantity_bounds") or [None, None]
        rng = []
        for v in b:
            fv_ = _frac(v)
            if fv_ is None or fv_ == 0:
                rng.append(0.0)
            else:
                nb = admissible(fv_, step=step, lo=lo, hi=hi)
                rng.append(_out(nb["up"] if nb["up"] is not None else nb["down"]))
        prop.update(status=BS.UNCERTAIN, admissible_range=rng)
    elif not blocking:
        prop["status"] = outcome

    reasons = [E._reason(c) for c in sorted(set([r["code"] for r in policy_result.get("reasons") or []] + codes),
                                            key=lambda c: (E.PRIORITY.index(c) if c in E.PRIORITY
                                                           else len(E.PRIORITY), c))]
    level = E.C if any(r["level"] == E.C for r in reasons) else E.B if reasons else E.A
    rank = {E.A: 0, E.B: 1, E.C: 2}
    if base_level in rank and rank[level] < rank[base_level]:
        level = base_level
    if level == E.C:
        variants = prop["variants_for_human_decision"] if "quantite_fixe_incompatible" in codes and \
            base_level != E.C else []
        prop.update(quantity=None, excess=None, deficit=None, status=BS.UNDETERMINED,
                    variants_for_human_decision=variants)
        if base_level == E.C:
            adm.update(down=None, up=None)
    eco: Dict[str, Any] = {"status": "non_demandee"}
    if demand is not None or costs is not None:
        d = x.decision
        eco = EC.eoq(demand=demand, costs=EC.costs_at(costs, organization_id, x.product_id, sc["supplier_id"], t),
                     series_unit=x.series_unit, profile_classes=(d.inputs.get("profile_classes") if d else None),
                     history=(d.inputs.get("history") if d else None), perishable=perishable,
                     short_history_days=x.thresholds.short_history_days)
        if eco["status"] == "calculee" and level != E.C:
            q = Fraction(repr(eco["eoq"]))
            nb = admissible(q, step=step, lo=lo, hi=hi)
            cands = [c for c in {nb["down"], nb["up"]} if c is not None]
            table = [{"quantity": float(c), "cycle_cost": EC.cycle_cost(float(c), eco["demand_per_year"],
                                                                        eco["ordering_cost"],
                                                                        eco["holding_cost_per_unit_year"])}
                     for c in sorted(cands)]
            best = min(table, key=lambda r: (r["cycle_cost"], r["quantity"])) if table else None
            eco.update(admissible_around_eoq=table, best_admissible_lot=best,
                       use="comparaison seulement : la politique et la quantité proposée ne sont pas modifiées")
            pq = prop.get("quantity")
            if best is not None and pq:
                cc = EC.cycle_cost(pq, eco["demand_per_year"], eco["ordering_cost"],
                                   eco["holding_cost_per_unit_year"])
                eco["proposed_as_lot"] = {"quantity": pq, "cycle_cost": cc,
                                          "simulated_gap_vs_best": cc - best["cycle_cost"],
                                          "note": "écart simulé dans le modèle EOQ, pas une économie obtenue"}
        elif eco["status"] == "calculee":
            eco = {"status": "non_calculee_niveau_C", "reasons": [], "eoq": None}
    ov = overstock(x, policy_result, prop.get("quantity") if prop.get("quantity") else 0.0) \
        if level != E.C else {"evaluated": False}
    if level != E.C and (ov.get("receipts_after_window") or 0) > 0:
        if not ov.get("evaluated"):
            warnings.append("surstock_non_evaluable")
        elif (ov.get("excess_over_reference") or 0) > 0:
            warnings.append("surstock_possible")
    complete = not unknown and "fournisseur_non_determine" not in codes
    orderable = bool(level == E.A and prop["status"] == BS.ORDER and complete)
    allc = set(codes)
    comp = CONFLICT if allc & set(CONFLICT_CODES) else COMPLIANT if complete and sc["supplier_id"] is not None \
        else INCOMPLETE
    human = sorted(allc & set(HUMAN_CODES))
    if human:
        log = {"status": HUMAN, "reasons": human, "unverified": unverified, "verified_through": None}
    elif prop["status"] == BS.NO_ORDER:
        log = {"status": NOT_APPLICABLE, "reasons": [], "unverified": [], "verified_through": None}
    elif prop["status"] != BS.ORDER:
        log = {"status": NOT_VERIFIABLE, "reasons": [], "unverified": unverified + ["quantite_non_determinee"],
               "verified_through": None}
    else:
        log = {"status": DEMONSTRATED if not unverified else NOT_VERIFIABLE, "reasons": [], "unverified": unverified,
               "verified_through": capinfo["verified_through"] if capinfo and not unverified else None}
    feas = {"compliance": {"status": comp, "unknown_fields": unknown},
            "logistics": log,
            "note": "conformité = contraintes connues respectées ; la faisabilité logistique n'est démontrée qu'avec "
                    "une capacité déclarée vérifiée sur la projection et un calendrier fournisseur connu"}
    res = {"version": VERSION, "policy": policy_result.get("policy"), "series_key": x.series_key,
           "organization_id": organization_id, "store_id": x.store_id, "product_id": x.product_id,
           "decision_date": str(t.date()), "unit": x.series_unit, "level": level, "usage": BS.USAGE[level],
           "orderable": orderable,
           "orderable_note": ("quantité candidate respectant toutes les contraintes renseignées ; la politique "
                              "n'est pas validée (L07-L08)" if orderable else
                              "non commandable telle quelle : voir les motifs"),
           "theoretical": theo, "constraints": sc, "declarations": declarations.as_dict(), "admissible": adm,
           "proposed": prop, "economic": eco, "overstock": ov, "feasibility": feas,
           "reasons": reasons, "primary_reason": reasons[0]["code"] if reasons else None,
           "hypotheses": [r for r in reasons if r["level"] == E.B],
           "warnings": [{"code": w, "message": WARNINGS.get(w, w)} for w in sorted(set(warnings))]}
    res["quantity_contract"] = quantity_contract(res, step_source)
    res["explanation"] = explain(res)
    res["digests"] = {"policy_result": theo["result_digest"], "constraints": sc["digest"],
                      "declarations": PR.digest(declarations.as_dict()),
                      "demand": PR.digest(dict(demand or {})), "economic": PR.digest(eco)}
    res["digests"]["proposal"] = PR.digest({k: v for k, v in res.items() if k != "digests"} | {
        "digests": dict(res["digests"])})
    return res


def quantity_contract(res: Mapping[str, Any], step_source: str) -> Dict[str, Any]:
    """Publication séparée (STK-14) : besoin théorique, quantités admissibles, proposition, excédent / déficit,
    commandabilité et motif. La quantité fixe n'est jamais modifiée."""
    prop, adm, theo = res["proposed"], res["admissible"], res["theoretical"]
    codes = [r["code"] for r in res["reasons"]]
    return {"version": 1, "unit": res["unit"], "unit_kind": res["declarations"].get("unit_kind"),
            "theoretical_need": theo.get("quantity"),
            "step": {"value": adm.get("step"), "source": step_source},
            "admissible": {"down": adm.get("down"), "up": adm.get("up"), "min": adm.get("min"),
                           "max": adm.get("max_after_capacity")},
            "proposal": prop.get("quantity"), "rule": prop.get("rule"),
            "excess": prop.get("excess"), "deficit": prop.get("deficit"),
            "orderable": res["orderable"], "level": res["level"],
            "motif": res.get("primary_reason") or ("commandable" if res["orderable"] else prop.get("status")),
            "question": dict(QUESTION_STEP) if "pas_de_commande_inconnu" in codes else None}


def executable(res: Mapping[str, Any], *, integer_units: bool = True) -> Dict[str, Any]:
    """Règle d'exécutabilité UNIQUE, partagée par la chaîne et le simulateur (STK-14) : niveau A, statut
    commande, commandable, logistique démontrée, quantité admissible (entière si l'exécutant ne manipule que des
    unités entières). « Pas de commande » A est exécutable (quantité 0)."""
    prop = res["proposed"]
    st = prop["status"]
    if res["level"] != E.A:
        return {"executable": False, "quantity": 0, "motif": "niveau_" + str(res["level"])}
    if st == BS.NO_ORDER:
        return {"executable": True, "quantity": 0, "motif": "pas_de_commande"}
    if st != BS.ORDER:
        return {"executable": False, "quantity": 0, "motif": str(st)}
    if not res["orderable"]:
        return {"executable": False, "quantity": 0, "motif": "non_commandable"}
    if res["feasibility"]["logistics"]["status"] != DEMONSTRATED:
        return {"executable": False, "quantity": 0, "motif": "logistique_non_demontree"}
    q = prop["quantity"]
    if q is None:
        return {"executable": False, "quantity": 0, "motif": "quantite_non_determinee"}
    if integer_units and not float(q).is_integer():
        return {"executable": False, "quantity": 0, "motif": "quantite_non_entiere"}
    return {"executable": True, "quantity": int(q) if integer_units else q, "motif": "commande"}


def _n(v) -> str:
    return "inconnue" if v is None else f"{v:,.3f}".rstrip("0").rstrip(".").replace(",", " ").replace(".", ",")


def explain(r: Mapping[str, Any]) -> List[str]:
    th, pr, ad = r["theoretical"], r["proposed"], r["admissible"]
    out = [f"Niveau {r['level']} ({r['usage']}). Quantité théorique de la politique : {_n(th['quantity'])}."]
    if r["level"] == E.C:
        out.append("Aucune quantité commandable : " + "; ".join(x["message"] for x in r["reasons"]
                                                                if x["level"] == E.C))
        for v in pr.get("variants_for_human_decision") or []:
            out.append(f"Variante conditionnelle pour décision humaine : {_n(v['quantity'])} ({v['label']}).")
        return out
    if ad.get("down") is not None or ad.get("up") is not None:
        out.append(f"Quantités admissibles voisines : {_n(ad.get('down'))} et {_n(ad.get('up'))}.")
    if pr["status"] == BS.ORDER:
        out.append(f"Quantité proposée pour ce scénario : {_n(pr['quantity'])} (excédent {_n(pr['excess'])}, "
                   f"déficit {_n(pr['deficit'])}).")
    elif pr["status"] == BS.NO_ORDER:
        out.append("Aucune commande : le minimum de commande ne s'applique pas sans commande déclenchée.")
    else:
        out.append("Quantité proposée impossible à déterminer.")
    out.append("Commandable : oui (candidat conforme aux contraintes connues, politique non validée)."
               if r["orderable"] else "Commandable : non (simulation ou information manquante).")
    lg = (r.get("feasibility") or {}).get("logistics") or {}
    if lg.get("status") == DEMONSTRATED:
        out.append(f"Faisabilité logistique démontrée jusqu'au {lg['verified_through']} (capacité, calendrier).")
    elif lg.get("status") == NOT_VERIFIABLE:
        out.append("Faisabilité logistique non vérifiable : " + ", ".join(
            UNVERIFIED.get(u, u) for u in lg.get("unverified") or []) + ".")
    elif lg.get("status") == HUMAN:
        out.append("Décision humaine nécessaire (faisabilité logistique).")
    return out


UNVERIFIED = {"capacite_stockage": "capacité de stockage", "calendrier_fournisseur": "calendrier du fournisseur",
              "capacite_au_dela_de_la_projection": "capacité au-delà de la projection",
              "quantite_non_determinee": "quantité non déterminée"}
