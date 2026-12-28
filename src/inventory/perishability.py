"""Péremption : vérification préparatoire (M05-L06-H). Aucune optimisation de la péremption n'est revendiquée.

Distingue la capacité physique de stockage (L05) de la **capacité d'écoulement avant expiration** : une quantité peut
tenir dans le magasin et expirer avant d'être vendue. Hypothèses explicites, publiées :

- écoulement premier expiré, premier sorti (FEFO) sur la prévision **centrale** quotidienne (pas une garantie) ;
- un lot expire à la fin de sa date d'expiration ; le lot commandé arrive à `arrival` et expire à arrival + durée de
  vie − 1 ;
- information manquante (durée de vie, dates des lots, prévision jusqu'à l'expiration) → « non vérifiable », jamais
  « sans risque ». Pas de gestion d'entrepôt.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import pandas as pd

from src.inventory import protection as PR

VERSION = 1
VERIFIED, NOT_VERIFIABLE = "verifiee_sur_prevision_centrale", "non_verifiable"


def expiry_check(*, t, consumption: Mapping[Any, float], lots: Optional[Sequence[Mapping[str, Any]]],
                 order_quantity: float, arrival, shelf_life_days: Optional[int]) -> Dict[str, Any]:
    """Quantité du lot commandé consommable avant expiration et stock susceptible d'expirer.

    `consumption` : date → prévision centrale du jour (à partir de t) ; `lots` : stock existant
    [{quantity, expiry_date}] (None = lots inconnus)."""
    t = pd.Timestamp(t).normalize()
    missing: List[str] = []
    if shelf_life_days is None or int(shelf_life_days) <= 0:
        missing.append("duree_de_vie")
    if lots is None or any(lot.get("expiry_date") in (None, "") for lot in lots):
        missing.append("dates_expiration_lots")
    cons = {pd.Timestamp(d).normalize(): float(v) for d, v in consumption.items() if v is not None}
    arr = pd.Timestamp(arrival).normalize()
    out: Dict[str, Any] = {"version": VERSION, "status": NOT_VERIFIABLE, "missing": missing,
                           "order_quantity": float(order_quantity), "arrival": str(arr.date()),
                           "new_lot_expiry": None, "new_lot_consumable_before_expiry": None,
                           "new_lot_at_risk": None, "existing_units_at_risk": None,
                           "hypotheses": ["FEFO", "prévision centrale quotidienne (pas une garantie)"],
                           "note": "capacité d'écoulement avant expiration ≠ capacité physique de stockage"}
    if not missing:
        exp_new = arr + pd.Timedelta(days=int(shelf_life_days) - 1)
        out["new_lot_expiry"] = str(exp_new.date())
        last = max([exp_new] + [pd.Timestamp(lot["expiry_date"]).normalize() for lot in lots])
        days = pd.date_range(t, last)
        if any(d not in cons for d in days):
            missing.append("prevision_jusqu_a_expiration")
        else:
            stock = [{"q": float(lot["quantity"]), "exp": pd.Timestamp(lot["expiry_date"]).normalize(), "new": False}
                     for lot in lots]
            expired_existing = 0.0
            new_used = 0.0
            for d in days:
                if d == arr:
                    stock.append({"q": float(order_quantity), "exp": exp_new, "new": True})
                need = cons[d]
                for lot in sorted(stock, key=lambda x: (x["exp"], x["new"])):
                    take = min(lot["q"], need)
                    lot["q"] -= take
                    need -= take
                    if lot["new"]:
                        new_used += take
                    if need <= 0:
                        break
                for lot in stock:                     # fin de journée : les lots arrivés à expiration sortent
                    if lot["exp"] <= d and lot["q"] > 0:
                        if not lot["new"]:
                            expired_existing += lot["q"]
                        lot["q"] = 0.0
            out.update(status=VERIFIED, new_lot_expiry=str(exp_new.date()), new_lot_consumable_before_expiry=new_used,
                       new_lot_at_risk=float(order_quantity) - new_used, existing_units_at_risk=expired_existing)
    out["missing"] = missing
    out["digest"] = PR.digest({k: v for k, v in out.items() if k != "digest"})
    return out


def shelf_life_cap(*, t, consumption: Mapping[Any, float], lots: Optional[Sequence[Mapping[str, Any]]],
                   arrival, shelf_life_days: Optional[int]) -> Dict[str, Any]:
    """Quantité au plus consommable avant expiration (M05-L08-A, STK-18) : consommation prévue (centrale) sur la vie du
    nouveau lot [arrivée, arrivée + durée de vie − 1] moins le stock existant consommé sur la même fenêtre
    (FEFO : un lot
    existant expire avant le nouveau et passe en premier). Mêmes hypothèses que `expiry_check` ; information manquante
    → `max_quantity = None` (non vérifiable), jamais « sans risque ». Aucune décision de sortie de stock n'est prise
    ici : la gestion FEFO des sorties est une hypothèse du calcul, la quantité à acheter en est distincte."""
    t = pd.Timestamp(t).normalize()
    missing: List[str] = []
    if shelf_life_days is None or int(shelf_life_days) <= 0:
        missing.append("duree_de_vie")
    if lots is None or any(lot.get("expiry_date") in (None, "") for lot in lots):
        missing.append("dates_expiration_lots")
    cons = {pd.Timestamp(d).normalize(): float(v) for d, v in consumption.items() if v is not None}
    arr = pd.Timestamp(arrival).normalize()
    out: Dict[str, Any] = {"version": VERSION, "status": NOT_VERIFIABLE, "missing": missing, "max_quantity": None,
                           "arrival": str(arr.date()), "new_lot_expiry": None,
                           "hypotheses": ["FEFO", "prévision centrale quotidienne (pas une garantie)"]}
    if not missing:
        exp_new = arr + pd.Timedelta(days=int(shelf_life_days) - 1)
        days = pd.date_range(t, exp_new)
        if any(d not in cons for d in days):
            missing.append("prevision_jusqu_a_expiration")
        else:
            stock = sorted(([float(lot["quantity"]), pd.Timestamp(lot["expiry_date"]).normalize()] for lot in lots),
                           key=lambda x: x[1])
            window_cons, existing_used = 0.0, 0.0
            for d in days:
                need = cons[d]
                for lot in stock:
                    if lot[1] < d or lot[0] <= 0:
                        continue
                    take = min(lot[0], need)
                    lot[0] -= take
                    need -= take
                    if d >= arr:
                        existing_used += take
                    if need <= 0:
                        break
                if d >= arr:
                    window_cons += cons[d]
                for lot in stock:                    # fin de journée : lots arrivés à expiration
                    if lot[1] <= d:
                        lot[0] = 0.0
            out.update(status=VERIFIED, new_lot_expiry=str(exp_new.date()),
                       max_quantity=max(0.0, window_cons - existing_used),
                       window_consumption=window_cons, existing_consumed_in_window=existing_used)
    out["missing"] = missing
    out["digest"] = PR.digest({k: v for k, v in out.items() if k != "digest"})
    return out
