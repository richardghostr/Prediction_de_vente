"""Réglages de l'utilisateur face à une nouvelle publication (M03-L05, traitement provisoire d'ING-06).

Avant L05, chaque import régénérait la configuration : les séries exclues et les périodes non fiables
validées par l'utilisateur disparaissaient sans un mot. La correction complète (réglages séparés de la
configuration générée, versions de données, reprise d'un réimport) relève de L06-L07. D'ici là :

- un réglage dont la série existe dans les nouvelles données est CONSERVÉ tel quel ;
- un réglage dont la série a changé d'identifiant est conservé et REPORTÉ seulement si la correspondance est
  démontrée :
  * magasin unique avant et après (ex. ancien « MAGASIN » ou nom de magasin → `__single__`) ;
  * produit affiché autrefois par son libellé (« Yaourt (A1) », « Lait entier ») et aujourd'hui par son code,
    lorsque le libellé désigne UN SEUL code du nouvel assemblage ;
- sinon la publication est REFUSÉE (`ReimportRiskError`) avec la liste précise des réglages concernés :
  rien n'est réinitialisé en silence.
Les périodes non fiables générales (sans série) sont toujours conservées.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml

from src.data.load import DataValidationError

LABEL_WITH_CODE = re.compile(r"^(.*) \(([^()]+)\)$")


class ReimportRiskError(DataValidationError):
    """La publication invaliderait des réglages de l'utilisateur sans correspondance démontrée."""

    def __init__(self, message: str, problems: List[Dict[str, Any]]):
        super().__init__(message)
        self.problems = problems


def _previous(ws) -> Dict[str, Any]:
    """Réglages actuels : `settings.yaml` (M03-L06), sinon ceux de l'ancienne configuration."""
    from src.workspace import settings as user_settings
    try:
        values = user_settings.read(ws.path)
    except (OSError, ValueError, yaml.YAMLError):
        return {}
    return {"excluded_series": list(values.get("excluded_series") or []),
            "unreliable_periods": list(values.get("unreliable_periods") or [])}


def _old_stores(ws) -> set:
    stores: set = set()
    for split in ("train", "validation", "test"):
        p = ws.path / "data" / "original" / f"{split}.csv"
        try:
            stores |= set(pd.read_csv(p, usecols=["store_id"], dtype=str)["store_id"].dropna().unique())
        except (OSError, ValueError):
            continue
    return stores


def carry_over(ws, df: pd.DataFrame, labels: Optional[Dict[str, Dict[str, str]]] = None
               ) -> Tuple[Dict[str, List[Dict[str, Any]]], List[str]]:
    """Réglages à reporter dans la nouvelle configuration, et notes. Lève `ReimportRiskError`."""
    prev = _previous(ws)
    out: Dict[str, List[Dict[str, Any]]] = {"excluded_series": [], "unreliable_periods": []}
    if not prev or not (prev["excluded_series"] or prev["unreliable_periods"]):
        return out, []
    new_series = set(zip(df["store_id"].astype(str), df["product_id"].astype(str)))
    new_stores = {s for s, _ in new_series}
    new_products = {p for _, p in new_series}
    old_stores = _old_stores(ws)
    plabels = (labels or {}).get("products") or {}
    by_label: Dict[str, List[str]] = {}
    for code, lab in plabels.items():
        by_label.setdefault(str(lab), []).append(str(code))

    def store_of(s: str) -> Optional[str]:
        if s in new_stores:
            return s
        if len(old_stores) == 1 and s in old_stores and len(new_stores) == 1:
            return next(iter(new_stores))
        return None

    def product_of(p: str) -> Optional[str]:
        if p in new_products:
            return p
        m = LABEL_WITH_CODE.match(p)
        if m and m.group(2) in new_products and plabels.get(m.group(2)) == m.group(1):
            return m.group(2)
        cands = [c for c in by_label.get(p, []) if c in new_products]
        return cands[0] if len(cands) == 1 else None

    notes: List[str] = []
    problems: List[Dict[str, Any]] = []
    for e in prev["excluded_series"]:
        s, p = str(e.get("store_id")), str(e.get("product_id"))
        ns, np_ = store_of(s), product_of(p)
        if ns is not None and np_ is not None and (ns, np_) in new_series:
            out["excluded_series"].append({**e, "store_id": ns, "product_id": np_})
            if (ns, np_) != (s, p):
                notes.append(f"Exclusion reportée : « {s} / {p} » → « {ns} / {np_} ».")
        else:
            problems.append({"setting": "excluded_series", "series": f"{s} / {p}",
                             "reason": "série absente des nouvelles données, sans correspondance démontrée"})
    for e in prev["unreliable_periods"]:
        s, p = e.get("store_id"), e.get("product_id")
        if s is None and p is None:
            out["unreliable_periods"].append(dict(e))
            continue
        ns = store_of(str(s)) if s is not None else None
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
            if (ns, np_) != (s, p) and (s is None or ns != s or p is None or np_ != p):
                notes.append(f"Période non fiable reportée : « {s} / {p} » → « {ns} / {np_} ».")
        else:
            problems.append({"setting": "unreliable_periods", "series": f"{s} / {p}",
                             "period": [e.get("start"), e.get("end")],
                             "reason": "série absente des nouvelles données, sans correspondance démontrée"})
    if problems:
        shown = "; ".join(f"{'exclusion' if x['setting'] == 'excluded_series' else 'période non fiable'} "
                          f"de « {x['series']} »" for x in problems[:5])
        raise ReimportRiskError(
            f"Cette publication ferait perdre {len(problems)} réglage(s) que vous avez validé(s) : {shown}"
            f"{'…' if len(problems) > 5 else ''} (série absente des nouvelles données, sans correspondance "
            "démontrée). Rien n'a été publié. Rétablissez ces identifiants dans vos fichiers, ou retirez ces "
            "réglages (page Données) avant de réimporter.", problems)
    if out["excluded_series"] or out["unreliable_periods"]:
        notes.insert(0, f"Réglages conservés : {len(out['excluded_series'])} série(s) exclue(s), "
                        f"{len(out['unreliable_periods'])} période(s) non fiable(s).")
    return out, notes
