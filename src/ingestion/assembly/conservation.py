"""Bilan de conservation de l'assemblage (M03-L05).

À chaque étape (lecture, lignes retenues, réunion des fichiers, chaque rattachement), on mesure : lignes,
séries et clés distinctes, quantités PAR UNITÉ, montants (quantité × prix) PAR DEVISE. Entre deux étapes,
l'écart doit être exactement expliqué par les lignes mises de côté à cette étape (raison et décision connues)
— sinon l'assemblage est refusé (`ConservationError`) : rien n'est publié avec un bilan incomplet.

Sommes :
- « exact » : toutes les valeurs ont au plus 6 décimales et restent sous 2^53 une fois mises à l'échelle ;
  la somme est calculée en entiers, sans arrondi binaire (0,1 + 0,2 = 0,3) ;
- « approximate » : une valeur dépasse ces bornes ; somme compensée (`math.fsum`), signalée ;
- « not_computable » : aucune valeur (montant sans prix, par exemple) ;
- « partial » : montant calculé sur une partie des lignes seulement (prix inconnus ailleurs).
Des unités ou des devises différentes ne sont JAMAIS additionnées entre elles.
"""
from __future__ import annotations

import math
from decimal import Decimal
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

MAX_SCALE = 6
LIMIT = float(2 ** 53)
NO_UNIT = "non précisée"


class ConservationError(ValueError):
    """Écart de conservation non expliqué : l'assemblage n'est pas publiable."""


def _scaled(v: np.ndarray) -> Optional[Tuple[np.ndarray, int]]:
    for k in range(MAX_SCALE + 1):
        s = v * (10.0 ** k)
        r = np.round(s)
        if np.all(np.abs(r) < LIMIT) and np.array_equal(r / (10.0 ** k), v):
            return r, k
    return None


def exact_sum(values: pd.Series) -> Dict[str, Any]:
    """Somme d'une série de nombres : {"sum": texte décimal, "status": exact|approximate|not_computable}."""
    v = pd.to_numeric(values, errors="coerce").to_numpy(dtype="float64")
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"sum": None, "status": "not_computable", "values": 0}
    sc = _scaled(v)
    if sc is None:
        return {"sum": repr(math.fsum(v.tolist())), "status": "approximate", "values": int(v.size)}
    r, k = sc
    total = sum(int(x) for x in r.astype(np.int64)) if r.size < 2_000 else _int_sum(r)
    d = Decimal(total).scaleb(-k)
    return {"sum": _fmt(d), "status": "exact", "values": int(v.size)}


def _int_sum(r: np.ndarray) -> int:
    ints = r.astype(np.int64)
    # par paquets : chaque paquet reste loin du dépassement d'un entier 64 bits (valeurs < 2^53)
    return sum(int(ints[i:i + 512].sum()) for i in range(0, ints.size, 512))


def _fmt(d: Decimal) -> str:
    s = format(d.normalize(), "f")
    return "0" if s in ("-0", "") else s


def _dec(s: Optional[str]) -> Decimal:
    return Decimal(s) if s not in (None, "") else Decimal(0)


def measure(df: pd.DataFrame, keys: Sequence[str] = ("store_id", "product_id")) -> Dict[str, Any]:
    """Mesures d'une table de faits (colonnes canoniques ; `unit`, `currency`, `_source` facultatives)."""
    out: Dict[str, Any] = {"rows": int(len(df))}
    ks = [k for k in keys if k in df]
    if ks:
        out["series"] = int(len(df[ks].astype(object).where(df[ks].notna(), "∅").drop_duplicates()))
    if "product_id" in df:
        out["products"] = int(df["product_id"].nunique(dropna=True))
    if "store_id" in df:
        out["stores"] = int(df["store_id"].nunique(dropna=True))
    if "date" in df:
        out["dated_rows"] = int(df["date"].notna().sum())
    unit = df["unit"].fillna(NO_UNIT).astype(str) if "unit" in df else pd.Series(NO_UNIT, index=df.index)
    q = pd.to_numeric(df["quantity"], errors="coerce") if "quantity" in df else pd.Series(np.nan, index=df.index)
    out["quantity"] = {u: exact_sum(q[unit == u]) for u in sorted(unit.unique())} if len(df) else {}
    out["quantity_missing"] = int(q.isna().sum())
    if "price" in df:
        cur = df["currency"].fillna(NO_UNIT).astype(str) if "currency" in df \
            else pd.Series(NO_UNIT, index=df.index)
        p = pd.to_numeric(df["price"], errors="coerce")
        amounts = {}
        for c in sorted(cur.unique()):
            m = cur == c
            known = m & p.notna() & q.notna()
            s = _amount(q[known], p[known])
            if s["status"] != "not_computable" and int((m & ~known).sum()):
                s = {**s, "status": "partial", "rows_without_price": int((m & ~known).sum())}
            amounts[c] = s
        out["amount"] = amounts
    return out


def _amount(q: pd.Series, p: pd.Series) -> Dict[str, Any]:
    qv, pv = q.to_numpy(dtype="float64"), p.to_numpy(dtype="float64")
    if qv.size == 0:
        return {"sum": None, "status": "not_computable", "values": 0}
    a, b = _scaled(qv), _scaled(pv)
    if a is not None and b is not None and np.all(np.abs(a[0]) * np.abs(b[0]) < LIMIT):
        prod = (a[0] * b[0]).astype(np.int64)
        total = sum(int(prod[i:i + 512].sum()) for i in range(0, prod.size, 512))
        return {"sum": _fmt(Decimal(total).scaleb(-(a[1] + b[1]))), "status": "exact", "values": int(qv.size)}
    return {"sum": repr(math.fsum((qv * pv).tolist())), "status": "approximate", "values": int(qv.size)}


def by_group(df: pd.DataFrame, col: str, limit: int = 200) -> Dict[str, Any]:
    """Mesures par groupe (fichier source, magasin) ; borné en nombre de groupes."""
    if col not in df:
        return {}
    out = {}
    for g, part in list(df.groupby(df[col].astype(object).where(df[col].notna(), "∅"), sort=True))[:limit]:
        m = measure(part)
        out[str(g)] = {"rows": m["rows"], "quantity": m["quantity"]}
    return out


class Report:
    """Bilan de conservation : étapes successives, lignes mises de côté (raison, décision), contrôles."""

    def __init__(self) -> None:
        self.stages: List[Dict[str, Any]] = []
        self.set_aside: Dict[str, Dict[str, Any]] = {}
        self.errors: List[str] = []

    def stage(self, name: str, label: str, df: pd.DataFrame, *, removed: Optional[pd.DataFrame] = None,
              reasons: Optional[pd.Series] = None, preserving: bool = False, groups: bool = False,
              detail: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Ajoute une étape. `removed` : lignes écartées à cette étape (`reasons` : raison par ligne).
        `preserving=True` : étape qui ne doit changer NI le nombre de lignes NI les sommes (rattachement)."""
        m = measure(df)
        entry: Dict[str, Any] = {"name": name, "label": label, **m}
        if groups:
            entry["by_source"] = by_group(df, "_source")
            entry["by_store"] = by_group(df, "store_id")
        if detail:
            entry["detail"] = detail
        removed_m = None
        if removed is not None and len(removed):
            removed_m = measure(removed)
            entry["set_aside"] = {"rows": removed_m["rows"], "quantity": removed_m["quantity"]}
            rs = reasons if reasons is not None else pd.Series("non précisée", index=removed.index)
            for r, part in removed.groupby(rs.reindex(removed.index).fillna("non précisée"), sort=True):
                pm = measure(part)
                acc = self.set_aside.setdefault(str(r), {"rows": 0, "stage": name})
                acc["rows"] += pm["rows"]
        if self.stages:
            prev = self.stages[-1]
            entry["check"] = self._check(prev, m, removed_m, preserving, name)
        self.stages.append(entry)
        return entry

    def _check(self, prev: Dict[str, Any], cur: Dict[str, Any], removed: Optional[Dict[str, Any]],
               preserving: bool, name: str) -> Dict[str, Any]:
        rem_rows = removed["rows"] if removed else 0
        ok_rows = prev["rows"] == cur["rows"] + rem_rows and (not preserving or rem_rows == 0)
        units = set(prev["quantity"]) | set(cur["quantity"]) | set((removed or {}).get("quantity", {}))
        sums_ok, exact = True, True
        for u in units:
            a = prev["quantity"].get(u, {"sum": None, "status": "not_computable"})
            b = cur["quantity"].get(u, {"sum": None, "status": "not_computable"})
            c = (removed or {}).get("quantity", {}).get(u, {"sum": None, "status": "not_computable"})
            if "approximate" in (a["status"], b["status"], c["status"]):
                exact = False
                diff = abs(float(a["sum"] or 0) - float(b["sum"] or 0) - float(c["sum"] or 0))
                sums_ok &= diff <= 1e-6 * max(1.0, abs(float(a["sum"] or 0)))
            else:
                sums_ok &= _dec(a["sum"]) == _dec(b["sum"]) + _dec(c["sum"])
        status = "ok" if ok_rows and sums_ok else "error"
        if status == "error":
            self.errors.append(f"étape « {name} » : {prev['rows']} lignes avant, {cur['rows']} après, "
                               f"{rem_rows} mises de côté ; quantités {'égales' if sums_ok else 'différentes'}.")
        return {"status": status, "rows": ok_rows, "quantities": sums_ok, "exact": exact}

    @property
    def complete(self) -> bool:
        return not self.errors and bool(self.stages)

    def raise_if_incomplete(self) -> None:
        if self.errors:
            raise ConservationError("Bilan de conservation incomplet : " + " ; ".join(self.errors))

    def to_dict(self) -> Dict[str, Any]:
        first, last = (self.stages[0], self.stages[-1]) if self.stages else ({}, {})
        return {"complete": self.complete, "errors": list(self.errors), "stages": self.stages,
                "set_aside": self.set_aside,
                "summary": {"rows_in": first.get("rows", 0), "rows_out": last.get("rows", 0),
                            "rows_set_aside": sum(v["rows"] for v in self.set_aside.values()),
                            "quantity_in": first.get("quantity", {}), "quantity_out": last.get("quantity", {}),
                            "amount_out": last.get("amount", {})}}
