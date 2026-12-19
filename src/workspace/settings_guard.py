"""Réglages de l'utilisateur face à une nouvelle publication (M03-L05 provisoire, complété en M03-L07, ING-06).

Avant L05, chaque import régénérait la configuration : les séries exclues et les périodes non fiables
validées par l'utilisateur disparaissaient sans un mot. Règles en vigueur (L07) :

- un réglage dont la série existe dans les nouvelles données est CONSERVÉ tel quel ;
- un réglage dont la série a changé d'identifiant est REPORTÉ seulement si la correspondance est démontrée :
  * par les données elles-mêmes : produit affiché autrefois par son libellé (« Yaourt (A1) », « Lait entier »)
    et aujourd'hui par son code, lorsque le libellé désigne UN SEUL code du nouvel assemblage ;
  * ou par une correspondance CONFIRMÉE par l'utilisateur (`identity_links`).
  Un magasin unique remplacé par un autre magasin unique n'est PAS une preuve (constat 4 de l'audit L07) :
  la correspondance est seulement PROPOSÉE (`proposal`) et doit être confirmée ;
- un réglage d'une série absente des nouvelles données (série temporairement absente, ou supprimée par un
  remplacement complet) est conservé EN ATTENTE si l'utilisateur le décide (`keep_absent`) : il reste dans
  `settings.yaml` et s'appliquera si la série revient ;
- sinon la publication est REFUSÉE (`ReimportRiskError`, HTTP 409 `reimport_risk`) avec la liste précise des
  réglages concernés : rien n'est réinitialisé en silence.
Les périodes non fiables générales (sans série) sont toujours conservées.

Les réglages sont lus STRICTEMENT (constat 3) : une erreur de lecture lève `SettingsUnreadable`, elle n'est
jamais assimilée à une absence de réglages.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from src.data.load import DataValidationError
from src.workspace.settings import SettingsUnreadable  # noqa: F401 (réexporté)

LABEL_WITH_CODE = re.compile(r"^(.*) \(([^()]+)\)$")


class ReimportRiskError(DataValidationError):
    """La publication invaliderait des réglages de l'utilisateur sans correspondance démontrée."""

    code = "reimport_risk"

    def __init__(self, message: str, problems: List[Dict[str, Any]]):
        super().__init__(message)
        self.problems = problems


def _previous(ws) -> Dict[str, Any]:
    """Réglages actuels : `settings.yaml` (M03-L06), sinon ceux de l'ancienne configuration. Lecture stricte :
    `SettingsUnreadable` si la source existe mais est illisible (jamais `{}`)."""
    from src.workspace import settings as user_settings
    values = user_settings.read(ws.path)
    return {"excluded_series": list(values.get("excluded_series") or []),
            "unreliable_periods": list(values.get("unreliable_periods") or [])}


def _links(identity_links: Optional[Dict[str, Any]], kind: str) -> Dict[str, str]:
    raw = (identity_links or {}).get(kind) or {}
    if not isinstance(raw, dict):
        raise DataValidationError("Correspondances d'identifiants illisibles.")
    return {str(k): str(v) for k, v in raw.items()}


def carry_over(ws, df: pd.DataFrame, labels: Optional[Dict[str, Dict[str, str]]] = None, *,
               identity_links: Optional[Dict[str, Any]] = None, keep_absent: bool = False
               ) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    """Réglages à reporter dans la nouvelle configuration, et notes. Lève `ReimportRiskError`."""
    prev = _previous(ws)
    out: Dict[str, List[Dict[str, Any]]] = {"excluded_series": [], "unreliable_periods": []}
    if not (prev["excluded_series"] or prev["unreliable_periods"]):
        return out, []
    new_series = set(zip(df["store_id"].astype(str), df["product_id"].astype(str)))
    new_stores = {s for s, _ in new_series}
    new_products = {p for _, p in new_series}
    old_stores = {str(e.get("store_id")) for e in prev["excluded_series"]} | \
        {str(e.get("store_id")) for e in prev["unreliable_periods"] if e.get("store_id") is not None}
    plabels = (labels or {}).get("products") or {}
    store_links, product_links = _links(identity_links, "stores"), _links(identity_links, "products")
    for old, new in store_links.items():
        if new not in new_stores:
            raise DataValidationError(f"Correspondance confirmée vers un magasin absent des données : « {new} ».")
    for old, new in product_links.items():
        if new not in new_products:
            raise DataValidationError(f"Correspondance confirmée vers un produit absent des données : « {new} ».")
    by_label: Dict[str, List[str]] = {}
    for code, lab in plabels.items():
        by_label.setdefault(str(lab), []).append(str(code))

    def store_of(s: str) -> Tuple[Optional[str], Optional[str]]:
        """(magasin retenu, magasin seulement proposé)."""
        if s in new_stores:
            return s, None
        if s in store_links:
            return store_links[s], None
        if len(new_stores) == 1 and len(old_stores - new_stores) == 1:
            return None, next(iter(new_stores))          # magasin unique → magasin unique : proposé seulement
        return None, None

    def product_of(p: str) -> Optional[str]:
        if p in new_products:
            return p
        if p in product_links:
            return product_links[p]
        m = LABEL_WITH_CODE.match(p)
        if m and m.group(2) in new_products and plabels.get(m.group(2)) == m.group(1):
            return m.group(2)
        cands = [c for c in by_label.get(p, []) if c in new_products]
        return cands[0] if len(cands) == 1 else None

    notes: List[str] = []
    problems: List[Dict[str, Any]] = []
    dormant = 0

    def problem(setting: str, entry: Dict[str, Any], s: Any, p: Any, proposed_store: Optional[str],
                product: Optional[str]) -> None:
        nonlocal dormant
        if keep_absent:
            out[setting].append(dict(entry))
            dormant += 1
            return
        item = {"setting": setting, "series": f"{s} / {p}", "from": {"store_id": str(s), "product_id": str(p)},
                "reason": "série absente des nouvelles données, sans correspondance démontrée"}
        if setting == "unreliable_periods":
            item["period"] = [entry.get("start"), entry.get("end")]
        if proposed_store is not None:
            item["proposal"] = {"store_id": proposed_store, "product_id": product if product is not None else p}
            item["reason"] = ("le magasin a changé d'identifiant : la correspondance proposée doit être "
                              "confirmée")
        problems.append(item)

    for e in prev["excluded_series"]:
        s, p = str(e.get("store_id")), str(e.get("product_id"))
        (ns, proposed), np_ = store_of(s), product_of(p)
        if ns is not None and np_ is not None and (ns, np_) in new_series:
            out["excluded_series"].append({**e, "store_id": ns, "product_id": np_})
            if (ns, np_) != (s, p):
                notes.append(f"Exclusion reportée : « {s} / {p} » → « {ns} / {np_} ».")
        else:
            problem("excluded_series", e, s, p, proposed, np_)
    for e in prev["unreliable_periods"]:
        s, p = e.get("store_id"), e.get("product_id")
        if s is None and p is None:
            out["unreliable_periods"].append(dict(e))
            continue
        ns, proposed = store_of(str(s)) if s is not None else (None, None)
        np_ = product_of(str(p)) if p is not None else None
        ok = (s is None or ns is not None) and (p is None or np_ is not None)
        if ok and s is not None and p is not None:
            ok = (ns, np_) in new_series
        if ok:
            new = dict(e)
            if s is not None:
                new["store_id"] = ns
            if p is not None:
                new["product_id"] = np_
            out["unreliable_periods"].append(new)
            if (s is not None and ns != s) or (p is not None and np_ != p):
                notes.append(f"Période non fiable reportée : « {s} / {p} » → « {ns} / {np_} ».")
        else:
            problem("unreliable_periods", e, s, p, proposed, np_)
    if problems:
        shown = "; ".join(f"{'exclusion' if x['setting'] == 'excluded_series' else 'période non fiable'} "
                          f"de « {x['series']} »" for x in problems[:5])
        raise ReimportRiskError(
            f"Cette publication ferait perdre {len(problems)} réglage(s) que vous avez validé(s) : {shown}"
            f"{'…' if len(problems) > 5 else ''} (série absente des nouvelles données, sans correspondance "
            "démontrée). Rien n'a été publié. Confirmez la correspondance proposée, gardez ces réglages en "
            "attente, rétablissez ces identifiants dans vos fichiers, ou retirez ces réglages (page Données) "
            "avant de réimporter.", problems)
    if dormant:
        notes.append(f"{dormant} réglage(s) gardé(s) en attente : leur série n'est pas dans ces données ; ils "
                     "s'appliqueront si elle revient.")
    if out["excluded_series"] or out["unreliable_periods"]:
        notes.insert(0, f"Réglages conservés : {len(out['excluded_series'])} série(s) exclue(s), "
                        f"{len(out['unreliable_periods'])} période(s) non fiable(s).")
    return out, notes
