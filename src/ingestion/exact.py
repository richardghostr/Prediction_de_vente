"""Factorisation EXACTE des textes (M03-L08).

`pandas.factorize` range les tableaux de chaînes dans une table de hachage de chaînes C : un texte est coupé
à son premier caractère NUL. « a\\x00 » et « a », ou « » et « \\x00NA », reçoivent alors le même code — deux
identifiants distincts confondus, une date suivie de « \\x00… » lue comme la date seule. Ce module rend le même
résultat que `pandas.factorize` sans cette confusion : en l'absence de NUL, appel direct (aucun coût
supplémentaire hors la détection) ; sinon, factorisation d'un codage injectif sans NUL (\\x01 -> \\x01\\x01,
\\x00 -> \\x01\\x02), puis valeurs distinctes reprises telles quelles à leur première occurrence.
"""
from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import pandas as pd


def _has_nul(arr: np.ndarray) -> bool:
    try:                                              # tableau de textes seulement : jointure en C
        return "\x00" in "".join(arr)
    except TypeError:
        return any(isinstance(v, str) and "\x00" in v for v in arr)


def _safe(v: Any) -> Any:
    return v.replace("\x01", "\x01\x01").replace("\x00", "\x01\x02") if isinstance(v, str) else v


def factorize(values: Any, *, sort: bool = False, use_na_sentinel: bool = True) -> Tuple[np.ndarray, Any]:
    """Comme `pandas.factorize(values, sort=..., use_na_sentinel=...)`, mais deux textes ne partagent un code
    que s'ils sont égaux caractère pour caractère (NUL compris)."""
    is_pandas = isinstance(values, (pd.Series, pd.Index))
    arr = values.to_numpy(dtype=object) if is_pandas else np.asarray(values)
    if arr.dtype != object or not len(arr) or not _has_nul(arr):
        return pd.factorize(values, sort=sort, use_na_sentinel=use_na_sentinel)
    safe = np.fromiter((_safe(v) for v in arr), dtype=object, count=len(arr))
    codes, _ = pd.factorize(safe, use_na_sentinel=use_na_sentinel)
    codes = np.asarray(codes, dtype=np.intp)
    present, first = np.unique(codes, return_index=True)
    keep = present >= 0
    uniques = arr[first[keep]]                       # code k -> valeur d'origine de sa première occurrence
    if sort and len(uniques):
        order = sorted(range(len(uniques)),
                       key=lambda k: (not isinstance(uniques[k], str), uniques[k] if isinstance(uniques[k], str)
                                      else ""))
        rank = np.empty(len(uniques), dtype=np.intp)
        rank[np.asarray(order, dtype=np.intp)] = np.arange(len(uniques), dtype=np.intp)
        uniques = uniques[np.asarray(order, dtype=np.intp)]
        codes = np.where(codes >= 0, rank[np.maximum(codes, 0)], codes)
    out = np.empty(len(uniques), dtype=object)
    out[:] = list(uniques)
    return codes, (pd.Index(out, dtype=object) if is_pandas else out)
