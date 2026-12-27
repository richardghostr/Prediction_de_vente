"""Temporalité et provenance des données opérationnelles (M05-L01, D-M05-05).

Une décision prise au jour *t* ne lit que ce qui était **connu** à *t* (`known_at <= t`) :

- une livraison **prévue** (date de réception future) est connue dès que la commande l'est ;
- une réception **réelle** n'est connue qu'à son enregistrement, jamais rétroactivement ;
- une correction antidatée (même date d'effet, `known_at` plus récent) remplace l'ancienne valeur **seulement**
  pour les décisions postérieures à sa connaissance : l'état connu lors d'une décision passée est inchangé.

Une quantité inconnue reste inconnue (`NaN`) : aucune fonction de ce module ne la remplace par zéro.
Les mesures de stock (physique, disponible, réservé…) ne sont jamais additionnées entre elles.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

from src.inventory import contract as C


def _ts(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo is not None else t


def as_known_at(frame: pd.DataFrame, t, key: Sequence[str]) -> pd.DataFrame:
    """Ce qui était connu à `t` : lignes acceptées avec `known_at <= t`, puis, pour chaque clé et date d'effet, la
    version la plus récemment connue (une correction ultérieure n'est pas visible avant d'être connue)."""
    if frame.empty:
        return frame.copy()
    t = _ts(t)
    f = frame[(frame["known_at"] <= t)]
    if "validation_status" in f.columns:
        f = f[f["validation_status"] != C.REJECTED]
    if f.empty:
        return f.copy()
    cols = [*key, "effective_date"]
    order = ["known_at"] + (["_seq"] if "_seq" in f.columns else [])
    f = f.sort_values(order, kind="stable")
    return f.drop_duplicates(subset=cols, keep="last").reset_index(drop=True)


def latest_snapshots(snapshots: pd.DataFrame, t, max_age_days: Optional[float] = None) -> pd.DataFrame:
    """Dernier relevé connu à `t` pour chaque (organisation, magasin, produit, mesure), avec son âge en jours.

    `max_age_days` doit être fourni explicitement pour qualifier la fraîcheur (`frais`) : aucun seuil implicite."""
    key = C.TABLES["stock_snapshot"]["key"]
    k = as_known_at(snapshots, t, key)
    k = k[k["effective_date"] <= _ts(t)]
    if k.empty:
        return k.assign(age_days=pd.Series(dtype=float), frais=pd.Series(dtype=object))
    k = k.sort_values("effective_date", kind="stable").drop_duplicates(subset=list(key), keep="last")
    age = (_ts(t).normalize() - k["effective_date"]).dt.days.astype(float)
    k = k.assign(age_days=age)
    k["frais"] = (age <= float(max_age_days)) if max_age_days is not None else None
    return k.reset_index(drop=True)


def measure(snapshots: pd.DataFrame, name: str) -> pd.DataFrame:
    """Une seule mesure de stock (jamais une somme de mesures : physique et disponible décrivent souvent la même
    marchandise). Mesure absente : cadre vide, jamais zéro."""
    if name not in C.STOCK_MEASURES:
        raise C.ContractError(f"Mesure de stock inconnue : {name}.")
    return snapshots[snapshots["measure"] == name].reset_index(drop=True)


def order_lines_as_of(lines: pd.DataFrame, receipts: pd.DataFrame, t) -> pd.DataFrame:
    """État des lignes de commande connu à `t`, réceptions connues à `t` comprises.

    - `received_known` : somme des réceptions connues à `t` (0 s'il n'y en a aucune : c'est un compte, pas une
      valeur inconnue) ;
    - `remaining` : restant à recevoir, connu seulement si l'annulation est connue (ou la ligne close : reçue ou
      annulée) ; sinon `NaN`, avec `remaining_max` = commandé − reçu, borne haute ;
    - `late` : réception prévue avant `t` et reste possiblement positif ;
    - `over_received` : réceptions au-delà du commandé net (à vérifier)."""
    t = _ts(t)
    key = C.TABLES["purchase_order_line"]["key"]
    k = as_known_at(lines, t, key)
    if k.empty:
        return k
    k = k.sort_values("known_at", kind="stable").drop_duplicates(subset=list(key), keep="last")
    r = as_known_at(receipts, t, C.TABLES["receipt"]["key"]) if receipts is not None else receipts
    if r is not None and not r.empty:
        r = r[r["order_id"].notna() & r["line_id"].notna()]
        got = r.groupby(["organization_id", "order_id", "line_id"])["received_quantity"].sum()
        k = k.join(got.rename("received_known"), on=["organization_id", "order_id", "line_id"])
    else:
        k = k.assign(received_known=np.nan)
    k["received_known"] = k["received_known"].fillna(0.0)
    closed = k["status"].isin(["recue", "annulee"])
    cancelled = k["cancelled_quantity"]
    upper = (k["ordered_quantity"] - k["received_known"]).clip(lower=0.0)
    net = k["ordered_quantity"] - cancelled - k["received_known"]
    remaining = pd.Series(np.where(closed, 0.0, np.where(cancelled.notna(), net.clip(lower=0.0), np.nan)),
                          index=k.index)
    k["remaining"] = remaining
    k["remaining_status"] = np.where(remaining.notna(), C.KNOWN, C.UNKNOWN)
    k["remaining_max"] = np.where(closed, 0.0, upper)
    k["late"] = (~closed & k["expected_receipt_date"].notna() & (k["expected_receipt_date"] < t.normalize())
                 & (k["remaining_max"] > 0))
    k["over_received"] = k["received_known"] > (k["ordered_quantity"] - cancelled.fillna(0.0))
    return k.reset_index(drop=True)


def observed_lead_times(lines: pd.DataFrame, receipts: pd.DataFrame, t) -> pd.DataFrame:
    """Délais observés (jours) des lignes entièrement reçues, connus à `t` : de la date de commande à la dernière
    réception connue. Une ligne encore ouverte n'a pas de délai observé (elle n'est pas comptée comme rapide)."""
    st = order_lines_as_of(lines, receipts, t)
    if st.empty or receipts is None or receipts.empty:
        return pd.DataFrame(columns=["organization_id", "supplier_id", "product_id", "order_id", "line_id",
                                     "lead_time_days"])
    r = as_known_at(receipts, t, C.TABLES["receipt"]["key"])
    last = r.groupby(["organization_id", "order_id", "line_id"])["effective_date"].max().rename("last_receipt")
    done = st[(st["status"] == "recue") | (st["remaining"] == 0)].join(
        last, on=["organization_id", "order_id", "line_id"], how="inner")
    done = done[done["status"] != "annulee"]
    done = done.assign(lead_time_days=(done["last_receipt"] - done["order_date"]).dt.days.astype(float))
    return done[["organization_id", "supplier_id", "product_id", "order_id", "line_id",
                 "lead_time_days"]].reset_index(drop=True)
