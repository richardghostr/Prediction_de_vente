"""Coûts et quantité économique de commande (M05-L05).

Contrat : `docs/module_05/CONTRAT_CONTRAINTES_ET_COUTS.md` §4-5. Sans FastAPI, déterministe, sans écriture.

- Coûts lus dans la table `cost` du contrat L01, **tels que connus à t**, pour l'organisation seulement. Un coût
  absent reste inconnu : aucun coût fictif, aucun taux de possession implicite, aucune conversion de devise.
- EOQ = √(2 · D · K / H) avec D la demande sur une année, K le coût fixe par commande, H = taux de possession annuel ×
  coût d'achat unitaire (même devise que K). La demande vient d'une prévision ou d'une déclaration, jamais des ventes
  observées (une vente n'est pas une demande : censure, ruptures).
- L'EOQ est **refusée** si un coût manque, est nul, négatif ou dans une autre devise, et si ses hypothèses ne sont
  pas raisonnablement applicables : demande intermittente, sporadique, instable (tendance, ML-46), Z1, reprise,
  historique court, produit périssable sans coût de péremption.
- La fonction de coût comparée est le coût annuel de cycle CT(q) = D/q · K + q/2 · H : coût d'achat constant (pas de
  remise par quantité), stock de sécurité identique pour toutes les tailles de lot, rupture non modélisée. C'est une
  **économie simulée**, jamais une économie obtenue.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional

import pandas as pd

from src.inventory import contract as C
from src.inventory import temporal as T

DAYS_PER_YEAR = 365
DEMAND_SOURCES = ("prevision", "declaree")
UNSTABLE_TREND = ("hausse", "baisse")
INTERMITTENT = ("intermittent", "sporadique_volumineux")
REFUSALS = {
    "demande_non_qualifiee": "Demande absente, non positive, ou tirée des ventes observées (une vente n'est pas "
                             "une demande).",
    "periode_demande_invalide": "Période de la demande absente ou non positive.",
    "unite_demande_incompatible": "Demande dans une autre unité que la série.",
    "cout_commande_inconnu": "Coût fixe par commande inconnu.",
    "cout_commande_nul": "Coût fixe par commande nul : l'EOQ n'est pas définie.",
    "taux_possession_inconnu": "Taux de possession annuel inconnu (aucun taux implicite).",
    "taux_possession_nul": "Taux de possession nul : l'EOQ n'est pas définie.",
    "cout_achat_inconnu": "Coût d'achat unitaire inconnu : coût de possession non calculable.",
    "cout_achat_nul": "Coût d'achat unitaire nul : coût de possession nul.",
    "cout_invalide": "Coût négatif ou illisible.",
    "devises_differentes": "Coût de commande et coût d'achat dans des devises différentes (aucune conversion).",
    "devise_absente": "Montant sans devise.",
    "demande_intermittente": "Demande intermittente ou sporadique : hypothèse de demande régulière non satisfaite.",
    "demande_instable": "Demande instable (tendance ou saisonnalité avec tendance, ML-46).",
    "z1_ou_reprise": "Absence de vente prolongée ou reprise : demande inconnue (Z1).",
    "historique_court": "Historique trop court pour une demande annuelle (ML-45).",
    "perissable_sans_cout_peremption": "Produit périssable sans coût de péremption : EOQ non applicable.",
}


def _current(frame: Optional[pd.DataFrame], organization_id: str, t, key) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame()
    f = frame[frame["organization_id"] == organization_id]
    f = T.as_known_at(f, t, key)
    if f.empty:
        return f
    f = f[f["effective_date"] <= pd.Timestamp(t).normalize()]
    return f.sort_values("effective_date", kind="stable").drop_duplicates(subset=list(key), keep="last")


def _text(v) -> Optional[str]:
    """Texte ou None (jamais `pd.NA` ni NaN dans une publication)."""
    return None if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


def costs_at(costs: Optional[pd.DataFrame], organization_id: str, product_id: str, supplier_id: Optional[str],
             t) -> Dict[str, Dict[str, Any]]:
    """Coût de chaque nature connu à `t` : propre au fournisseur s'il existe, sinon commun au produit. Statut
    `connu` ou `inconnu` ; un montant absent n'est jamais 0."""
    f = _current(costs, organization_id, t, C.TABLES["cost"]["key"])
    out: Dict[str, Dict[str, Any]] = {}
    for kind in C.COST_KINDS:
        row = None
        if not f.empty:
            g = f[(f["product_id"] == product_id) & (f["kind"] == kind)]
            spec = g[g["supplier_id"] == supplier_id] if supplier_id is not None else g.iloc[0:0]
            gen = g[g["supplier_id"].isna()]
            row = spec.iloc[-1] if len(spec) else gen.iloc[-1] if len(gen) else None
        amount = C.quantity_or_none(row["amount"]) if row is not None else None
        out[kind] = {"amount": amount, "currency": (_text(row["currency"]) if row is not None else None),
                     "status": "connu" if amount is not None else "inconnu",
                     "scope": (None if row is None else "fournisseur" if _text(row["supplier_id"]) is not None
                               else "produit")}
    out["peremption_unitaire"] = {"amount": None, "currency": None, "status": "inconnu", "scope": None,
                                  "note": "absent du contrat L01 : toujours inconnu"}
    return out


def cycle_cost(q: float, d_year: float, k: float, h_year: float) -> float:
    """Coût annuel de cycle : commandes D/q · K + possession moyenne du stock de cycle q/2 · H."""
    return d_year / q * k + q / 2.0 * h_year


def eoq(*, demand: Optional[Mapping[str, Any]], costs: Mapping[str, Mapping[str, Any]], series_unit: Optional[str],
        profile_classes: Optional[Mapping[str, str]], history: Optional[Mapping[str, Any]],
        perishable: Optional[bool], short_history_days: int = 182) -> Dict[str, Any]:
    """EOQ théorique ou refus motivé. `demand` : {quantity, unit, period_days, source} (source = prevision |
    declaree). `perishable` : vrai, faux ou inconnu (None : avertissement)."""
    why: List[str] = []
    warn: List[str] = []
    d = demand or {}
    qd, pdays = d.get("quantity"), d.get("period_days")
    if d.get("source") not in DEMAND_SOURCES or qd is None or not math.isfinite(float(qd)) or float(qd) <= 0:
        why.append("demande_non_qualifiee")
    if pdays is None or not math.isfinite(float(pdays)) or float(pdays) <= 0:
        why.append("periode_demande_invalide")
    if d.get("unit") is None or series_unit is None or str(d.get("unit")).strip().lower() != \
            str(series_unit).strip().lower():
        why.append("unite_demande_incompatible")

    def amount(kind, unknown, zero):
        c = costs.get(kind) or {}
        a = c.get("amount")
        if a is None:
            why.append(unknown)
            return None
        if not math.isfinite(float(a)) or float(a) < 0:
            why.append("cout_invalide")
            return None
        if float(a) == 0:
            why.append(zero)
            return None
        return float(a)
    k = amount("commande_fixe", "cout_commande_inconnu", "cout_commande_nul")
    rate = amount("possession_taux_annuel", "taux_possession_inconnu", "taux_possession_nul")
    c = amount("achat_unitaire", "cout_achat_inconnu", "cout_achat_nul")
    cur_k, cur_c = (costs.get("commande_fixe") or {}).get("currency"), (costs.get("achat_unitaire") or {}).get(
        "currency")
    if (k is not None and not cur_k) or (c is not None and not cur_c):
        why.append("devise_absente")
    elif k is not None and c is not None and str(cur_k).upper() != str(cur_c).upper():
        why.append("devises_differentes")
    cl, h = profile_classes or {}, history or {}
    if cl.get("demande") in INTERMITTENT:
        why.append("demande_intermittente")
    if cl.get("tendance") in UNSTABLE_TREND:
        why.append("demande_instable")
    if h.get("z1") or h.get("reprise"):
        why.append("z1_ou_reprise")
    if cl.get("historique") == "insuffisant" or int(h.get("age_days") or 0) < short_history_days:
        why.append("historique_court")
    if perishable is True:
        why.append("perissable_sans_cout_peremption")
    elif perishable is None:
        warn.append("peremption_inconnue")
    res: Dict[str, Any] = {
        "formula": "EOQ = √(2 · D · K / H), D annuelle, H = taux de possession annuel × coût d'achat unitaire",
        "cost_function": "CT(q) = D/q · K + q/2 · H (coût annuel de cycle ; achat constant, stock de sécurité "
                         "identique, rupture non modélisée)",
        "costs": {kk: dict(v) for kk, v in costs.items()},
        "rupture_cost_used": False, "warnings": sorted(set(warn)),
        "note": "optimum théorique d'un modèle simple, pas une optimisation universelle ; toute économie est "
                "simulée, jamais obtenue"}
    if why:
        uniq = sorted(set(why))
        res.update(status="refusee", reasons=[{"code": w, "message": REFUSALS[w]} for w in uniq], eoq=None,
                   demand_per_year=None, holding_cost_per_unit_year=None, currency=None)
        return res
    d_year = float(qd) * DAYS_PER_YEAR / float(pdays)
    h_year = rate * c
    q = math.sqrt(2.0 * d_year * k / h_year)
    res.update(status="calculee", reasons=[], eoq=q, demand_per_year=d_year, demand_source=d.get("source"),
               demand_period_days=float(pdays), ordering_cost=k, holding_cost_per_unit_year=h_year,
               currency=str(cur_k).upper(), cycle_cost_at_eoq=cycle_cost(q, d_year, k, h_year))
    return res
