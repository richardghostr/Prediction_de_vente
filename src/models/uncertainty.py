"""Quantiles et intervalles de prévision (M04-L09, protocole `docs/module_04/PROTOCOLE_L09.md`).

Méthode publiée depuis L09 (`METHOD` = `RATIO_V2`, choisie par la règle pré-enregistrée du protocole §7 au banc
L09 : la méthode additive n'a gagné que pour 1 entreprise sur 3) : rapport réel / prévu par tranche de niveau
prévu, CORRIGÉ, étalonné sur les prévisions du BLOC D'ÉTALONNAGE de la validation (modèle appris sur le train
seul), puis appliqué au modèle ré-entraîné. La méthode additive (q = ŷ + r_τ) reste comparée et sert aux
niveaux agrégés (protocole §5).

- Niveaux 2,5 / 10 / 25 / 50 / 75 / 90 / 97,5 % ; intervalles CENTRAUX 50 % [q25, q75], 80 % [q10, q90],
  95 % [q2,5, q97,5] (ML-36). La médiane q50 est publiée à côté de la prévision ponctuelle, jamais à sa place.
- Effectif minimal par niveau n_min(τ) = ⌈5 / min(τ, 1 − τ)⌉ et au moins 2 origines d'étalonnage, sinon le
  niveau est publié `null` avec son motif (ML-34). Aucun intervalle inventé.
- Statistique d'ordre prudente (rang ⌈(n+1)τ⌉ au-dessus de la médiane, ⌊(n+1)τ⌋ en dessous) ; quantiles
  réarrangés par ligne (jamais croisés), finis, positifs.
- Une prévision absente (abstention) n'a pas de quantile (NaN) et n'entre jamais dans la couverture : elle est
  comptée à part (ML-33). Continu en zéro : pas de classe « prévision nulle » séparée (ML-35) ; sous la plus
  petite prévision positive étalonnée, q = ŷ + p_min · (r_τ − 1).
- Niveaux agrégés (produit, magasin, entreprise au jour, entreprise sur 7 jours cumulés) : étalonnage DIRECT
  des erreurs de l'agrégat, jamais une somme de quantiles marginaux ; une unité par groupe.

La couverture obtenue sur le modèle ré-entraîné est EMPIRIQUE : aucune garantie théorique n'est démontrée pour
des résidus d'un autre ajustement (protocole L09 §6).

Les tables antérieures à L09 (`RATIO`, rapport réel / prévu par tranche) restent lisibles sans réécriture ;
`fit_ratio_tables` reproduit cette méthode, comme référence de comparaison seulement.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

LEVELS = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)
INTERVALS = {"50": (0.25, 0.75), "80": (0.1, 0.9), "95": (0.025, 0.975)}
MIN_TAIL = 5            # dépassements attendus au minimum dans chaque queue : n_min(τ) = ⌈5 / min(τ, 1 − τ)⌉
MAX_BINS = 5
MIN_ORIGINS = 2         # les lignes d'une même origine sont dépendantes
ADDITIVE = "résidus additifs par tranche de niveau prévu"
RATIO = "rapport réel/prévu par tranche de niveau"
RATIO_V2 = "rapport réel/prévu par tranche de niveau prévu, corrigé (L09)"
CALIBRATED = (ADDITIVE, RATIO_V2)          # tables L09 : niveaux, effectifs et motifs publiés
VERSION = 2

# Référence multiplicative (méthode antérieure à L09), conservée pour les anciens runs et la comparaison
LEGACY_LEVELS = (0.1, 0.5, 0.9, 0.95)
N_BINS = 10
MIN_ROWS = 30
MIN_PER_BIN = 20


def n_min(level: float) -> int:
    return int(math.ceil(round(MIN_TAIL / min(level, 1.0 - level), 9)))


def weekly(preds: pd.DataFrame) -> pd.DataFrame:
    """Somme par série et par origine des 7 jours h 1-7, semaine complète (réel ET prévu connus) seulement.

    ML-55 : un jour fermé confirmé (colonne `closed`) compte pour un réel nul et sa prévision effective ; un
    jour inconnu rend toujours la semaine incomplète."""
    from src.evaluation.metrics import with_closed_truth
    p = with_closed_truth(preds).dropna(subset=["y_true", "y_pred"])
    p = p[p["h"].isin(range(1, 8))].sort_values(["series_key", "origin", "h"], kind="stable")   # sommes reproductibles
    groups = p.groupby(["series_key", "origin"])
    complete = groups.filter(lambda g: len(g) == 7 and g["h"].nunique() == 7)
    return complete.groupby(["series_key", "origin"], as_index=False)[["y_true", "y_pred"]].sum()


# ---------------------------------------------------------------------------------------------------------------
# Méthode additive (L09)
# ---------------------------------------------------------------------------------------------------------------
def _order_stat(e_sorted: np.ndarray, level: float) -> float:
    n = len(e_sorted)
    if level > 0.5:
        k = min(n, int(math.ceil(round((n + 1) * level, 9))))
    elif level < 0.5:
        k = max(1, int(math.floor(round((n + 1) * level, 9))))
    else:
        return float(np.median(e_sorted))
    return float(e_sorted[k - 1])


def _bins(p: np.ndarray, need: int, max_bins: int = MAX_BINS, factor: int = 4) -> np.ndarray:
    """Bornes intérieures de tranches à effectifs égaux, chaque tranche comptant au moins `need` lignes.

    Additive (§4) : au plus 5 tranches, ⌊n / (4·n_min)⌋. Multiplicative corrigée : règle de la référence (au plus
    10 tranches, ⌊n / effectif minimal⌋), l'effectif minimal par tranche étant n_min(τ) (addendum L09)."""
    k = min(max_bins, max(1, len(p) // (factor * need)))
    while k > 1:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, k + 1))[1:-1])
        counts = np.bincount(np.digitize(p, edges), minlength=len(edges) + 1)
        if counts.min() >= need:
            return edges
        k -= 1
    return np.asarray([], float)


def fit_additive(df: pd.DataFrame, levels: Iterable[float] = LEVELS, horizon: Optional[int] = None
                 ) -> Dict[str, Any]:
    """Table additive d'UN jeu de prévisions (colonnes y_true, y_pred, et `origin` si connue).

    Les lignes sans prévision (abstention) ou sans réel sont comptées, jamais utilisées."""
    levels = tuple(levels)
    n_all = int(len(df))
    abst = int(df["y_pred"].isna().sum())
    d = df.dropna(subset=["y_true", "y_pred"])
    n = int(len(d))
    n_orig = int(d["origin"].nunique()) if "origin" in d else None
    p = d["y_pred"].to_numpy(float)
    e = d["y_true"].to_numpy(float) - p
    table: Dict[str, Any] = {"method": ADDITIVE, "version": VERSION, "n": n, "rows": n_all,
                             "abstentions": abst, "origins": n_orig, "horizon": horizon,
                             "levels": {}, "motifs": {}}
    for a in levels:
        k = str(a)
        need = n_min(a)
        if n_orig is not None and n_orig < MIN_ORIGINS:
            table["levels"][k] = None
            table["motifs"][k] = (f"{n_orig} origine(s) d'étalonnage, au moins {MIN_ORIGINS} nécessaires (les "
                                  "jours d'une même origine ne sont pas indépendants)")
            continue
        if n < need:
            table["levels"][k] = None
            table["motifs"][k] = f"{n} cas étalonnables, au moins {need} nécessaires au niveau {a:g}"
            continue
        edges = _bins(p, need)
        b = np.digitize(p, edges)
        offs, counts = [], []
        for i in range(len(edges) + 1):
            ei = np.sort(e[b == i])
            offs.append(_order_stat(ei, a))
            counts.append(int(len(ei)))
        table["levels"][k] = {"edges": [float(x) for x in edges], "offsets": offs, "counts": counts}
    return table


def fit_ratio_corrected(df: pd.DataFrame, levels: Iterable[float] = LEVELS, horizon: Optional[int] = None
                        ) -> Dict[str, Any]:
    """Méthode retenue en L09 (règle pré-enregistrée, PROTOCOLE_L09.md §7) : rapport réel / prévu par tranche de
    niveau prévu, corrigé. Mêmes effectifs minimaux, origines, statistique d'ordre et abstentions que la méthode
    additive ; tranches sur les prévisions positives. Sous la plus petite prévision positive p_min (prévision
    nulle comprise) : q = ŷ + p_min · (r_τ − 1), continu en p_min et en 0 (ML-35), sans classe « zéro ».
    Les lignes à prévision nulle ne servent pas à estimer un rapport : elles sont comptées (`zeros`)."""
    levels = tuple(levels)
    n_all = int(len(df))
    abst = int(df["y_pred"].isna().sum())
    d = df.dropna(subset=["y_true", "y_pred"])
    pos = d[d["y_pred"] > 0]
    n = int(len(pos))
    n_orig = int(d["origin"].nunique()) if "origin" in d else None
    p = pos["y_pred"].to_numpy(float)
    r = pos["y_true"].to_numpy(float) / p if n else np.asarray([], float)
    table: Dict[str, Any] = {"method": RATIO_V2, "version": VERSION, "n": n, "rows": n_all, "abstentions": abst,
                             "zeros": int(len(d) - n), "origins": n_orig, "horizon": horizon,
                             "p_min": float(p.min()) if n else None, "levels": {}, "motifs": {}}
    for a in levels:
        k = str(a)
        need = n_min(a)
        if n_orig is not None and n_orig < MIN_ORIGINS:
            table["levels"][k] = None
            table["motifs"][k] = (f"{n_orig} origine(s) d'étalonnage, au moins {MIN_ORIGINS} nécessaires (les "
                                  "jours d'une même origine ne sont pas indépendants)")
            continue
        if n < need:
            table["levels"][k] = None
            table["motifs"][k] = f"{n} prévisions positives étalonnables, au moins {need} nécessaires au niveau {a:g}"
            continue
        edges = _bins(p, need, max_bins=N_BINS, factor=1)
        b = np.digitize(p, edges)
        ratios, counts = [], []
        for i in range(len(edges) + 1):
            ri = np.sort(r[b == i])
            ratios.append(_order_stat(ri, a))
            counts.append(int(len(ri)))
        table["levels"][k] = {"edges": [float(x) for x in edges], "ratios": ratios, "counts": counts}
    return table


def _raw_ratio_v2(table: Dict[str, Any], entry: Optional[Dict[str, Any]], p: np.ndarray) -> np.ndarray:
    if not entry:
        return np.full_like(p, np.nan)
    pz = np.nan_to_num(p)
    f = np.asarray(entry["ratios"], float)[np.digitize(pz, np.asarray(entry["edges"], float))]
    pm = float(table["p_min"])
    q = np.where(pz >= pm, pz * f, pz + pm * (f - 1.0))
    return np.where(np.isnan(p), np.nan, np.maximum(q, 0.0))


def _raw_additive(entry: Optional[Dict[str, Any]], p: np.ndarray) -> np.ndarray:
    if not entry:
        return np.full_like(p, np.nan)
    off = np.asarray(entry["offsets"], float)[np.digitize(np.nan_to_num(p), np.asarray(entry["edges"], float))]
    return np.where(np.isnan(p), np.nan, np.maximum(p + off, 0.0))


def _raw_ratio(table: Dict[str, Any], p: np.ndarray, level: float) -> np.ndarray:
    k = str(level)
    if k not in table["zero"]:
        raise KeyError(f"Niveau {level} non étalonné ({sorted(table['zero'])}).")
    if table["ratios"]:
        f = np.asarray(table["ratios"][k])[np.digitize(np.nan_to_num(p), np.asarray(table["edges"]))]
    else:
        f = np.full_like(p, table["fallback"][k])
    q = np.where(p > 0, np.maximum(p * f, 0.0), table["zero"][k])
    return np.where(np.isnan(p), np.nan, q)                 # ML-33 : une abstention n'a pas de quantile


def table_levels(table: Optional[Dict[str, Any]]) -> List[float]:
    if not table:
        return []
    if table.get("method") in CALIBRATED:
        return sorted(float(k) for k in table["levels"])
    return sorted(float(k) for k in table["zero"])


def _raw(table: Dict[str, Any], p: np.ndarray, lv: List[float]) -> np.ndarray:
    if table.get("method") == ADDITIVE:
        return np.vstack([_raw_additive(table["levels"][str(a)], p) for a in lv])
    if table.get("method") == RATIO_V2:
        return np.vstack([_raw_ratio_v2(table, table["levels"][str(a)], p) for a in lv])
    return np.vstack([_raw_ratio(table, p, a) for a in lv])


def quantiles(table: Optional[Dict[str, Any]], pred) -> Dict[float, np.ndarray]:
    """Tous les quantiles étalonnés d'une table, réarrangés par ligne (jamais croisés) ; NaN si non étalonné."""
    p = np.atleast_1d(np.asarray(pred, float))
    lv = table_levels(table)
    if not lv:
        return {}
    raw = _raw(table, p, lv)
    ok = ~np.isnan(raw)
    for j in range(raw.shape[1]):             # réarrangement monotone parmi les niveaux étalonnés de la ligne
        m = ok[:, j]
        if m.sum() > 1:
            raw[m, j] = np.sort(raw[m, j])
    return {a: raw[i] for i, a in enumerate(lv)}


def quantile(table: Optional[Dict[str, Any]], pred, level: float) -> np.ndarray:
    """Quantile `level` pour des prévisions `pred` (unités) ; NaN si la table ou le niveau n'est pas étalonné.

    `KeyError` pour un niveau qui n'a jamais fait partie de la table."""
    p = np.atleast_1d(np.asarray(pred, float))
    if not table:
        return np.full_like(p, np.nan)
    if float(level) not in table_levels(table):
        raise KeyError(f"Niveau {level} non étalonné ({table_levels(table)}).")
    return quantiles(table, p)[float(level)]


def crossings(table: Optional[Dict[str, Any]], pred) -> int:
    """Lignes dont les quantiles bruts étaient croisés avant réarrangement (publié, jamais masqué)."""
    p = np.atleast_1d(np.asarray(pred, float))
    lv = table_levels(table)
    if len(lv) < 2:
        return 0
    raw = _raw(table, p, lv)
    bad = np.zeros(raw.shape[1], bool)
    for i in range(len(lv) - 1):
        bad |= raw[i] > raw[i + 1] + 1e-12
    return int(bad.sum())


METHOD = RATIO_V2       # méthode publiée, décidée par la règle pré-enregistrée (PROTOCOLE_L09.md §7, banc L09)
FITTERS = {ADDITIVE: fit_additive, RATIO_V2: fit_ratio_corrected}


def fit_tables(preds: pd.DataFrame, levels: Iterable[float] = LEVELS, n_bins: Optional[int] = None,
               source: str = "validation", horizon: Optional[int] = None, method: str = METHOD) -> Dict[str, Any]:
    """Tables jour et semaine (série × 7 jours) d'UN modèle (`preds` : series_key, origin, h, y_true, y_pred).

    `n_bins` : ignoré (compatibilité d'appel), le nombre de tranches suit l'effectif (protocole L09 §4)."""
    levels = tuple(levels)
    fit = FITTERS[method]
    h = horizon if horizon is not None else (int(preds["h"].max()) if len(preds) and "h" in preds else None)
    return {"version": VERSION, "levels": list(levels), "intervals": {k: list(v) for k, v in INTERVALS.items()},
            "source": source, "method": method,
            "day": fit(preds, levels, horizon=h), "week": fit(weekly(preds), levels, horizon=7)}


# ---------------------------------------------------------------------------------------------------------------
# Niveaux agrégés : étalonnage direct des erreurs de l'agrégat (jamais de somme de quantiles)
# ---------------------------------------------------------------------------------------------------------------
AGG_LEVELS = {"produit_jour": ("produit", "jour"), "magasin_jour": ("magasin", "jour"),
              "entreprise_jour": ("entreprise", "jour"), "entreprise_7j": ("entreprise", "7j")}
UNKNOWN_UNIT = "inconnue"


def aggregate_errors(preds: pd.DataFrame, level: str, series_cols: Sequence[str],
                     units: Optional[pd.Series] = None) -> pd.DataFrame:
    """Réel et prévu agrégés par (groupe, unité, origine, jour), ou (groupe, unité, origine) en cumul 7 jours.

    Seules les contributions prévues sont agrégées (le total publié est celui des séries prévues) ; un agrégat
    dont une contribution prévue a un réel inconnu n'a pas de vérité (NaN, écarté de l'étalonnage). `units` :
    unité par ligne (même index), qui fait partie de la clé : deux unités ne sont jamais additionnées."""
    who, period = AGG_LEVELS[level]
    series_cols = list(series_cols)
    cols = {"produit": [series_cols[-1]], "magasin": [series_cols[0]], "entreprise": []}[who]
    from src.evaluation.metrics import with_closed_truth          # ML-55 : jour fermé = réel nul dans l'agrégat
    d = with_closed_truth(preds[preds["y_pred"].notna()]).copy()
    d["unit"] = (units.reindex(d.index).fillna(UNKNOWN_UNIT).astype(str) if units is not None else UNKNOWN_UNIT)
    if period == "7j":
        d = d[d["h"].between(1, 7)]
    keys = cols + ["unit", "origin"] + ([] if period == "7j" else ["date"])
    d["_known"] = d["y_true"].notna()
    out = d.groupby(keys, dropna=False).agg(y_true=("y_true", "sum"), y_pred=("y_pred", "sum"),
                                            known=("_known", "all"), days=("h", "nunique")).reset_index()
    out.loc[~out["known"], "y_true"] = np.nan
    if period == "7j":
        out = out[out["days"] == 7]                    # cumul 7 jours complet seulement
    return out.drop(columns=["known", "days"])


def fit_aggregates(preds: pd.DataFrame, series_cols: Sequence[str], units: Optional[pd.Series] = None,
                   levels: Iterable[float] = LEVELS) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in AGG_LEVELS:
        if name == "magasin_jour" and len(list(series_cols)) < 2:
            continue
        agg = aggregate_errors(preds, name, series_cols, units)
        out[name] = {str(u): fit_additive(g, levels) for u, g in agg.groupby("unit")} or None
    return out


# ---------------------------------------------------------------------------------------------------------------
# Évaluation
# ---------------------------------------------------------------------------------------------------------------
def _pinball(y: np.ndarray, q: np.ndarray, a: float) -> float:
    return float(np.mean(np.maximum(a * (y - q), (a - 1) * (y - q))))


DISCRETE_TOL = 1e-9       # une vente égale à la borne (à 1e-9 unité près) est « sur » la borne
DISCRETE_SLACK = 0.01     # marge fixe pour la dépendance entre lignes d'une même origine


def discrete_check(y, q, level: float) -> Dict[str, Any]:
    """Critère C5-D (consolidation complémentaire §4.1) : q est un quantile τ d'une variable discrète si
    P(Y < q) ≤ τ ≤ P(Y ≤ q) (Czado, Gneiting et Held, 2009). Vérifié avec la marge m = 2·√(τ(1−τ)/n) + 0,01.

    Publie les deux fréquences, la marge et le verdict ; `None` (motif) sous n_min(τ) lignes ou sans quantile.
    Ne remplace pas la couverture inclusive du critère C5 historique."""
    y, q = np.asarray(y, float), np.asarray(q, float)
    ok = ~(np.isnan(y) | np.isnan(q))
    y, q = y[ok], q[ok]
    n = int(len(y))
    out: Dict[str, Any] = {"level": level, "n": n, "below": None, "at_or_below": None, "margin": None,
                           "ok": None, "motif": None}
    if n < n_min(level):
        out["motif"] = f"effectif insuffisant ({n} lignes, au moins {n_min(level)})"
        return out
    below = float(np.mean(y < q - DISCRETE_TOL))
    at_or_below = float(np.mean(y <= q + DISCRETE_TOL))
    m = 2 * math.sqrt(level * (1 - level) / n) + DISCRETE_SLACK
    out.update(below=below, at_or_below=at_or_below, margin=m,
               ok=bool(below <= level + m and at_or_below >= level - m))
    return out


def evaluate(table: Optional[Dict[str, Any]], df: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """Couverture unilatérale par niveau, couverture et largeur des intervalles centraux, pinball ; les lignes
    sans prévision sont comptées (`abstentions`), jamais couvertes ni non couvertes."""
    if not table or df.empty:
        return None
    df = df.dropna(subset=["y_true"])
    ok = df["y_pred"].notna().to_numpy()
    ab = int((~ok).sum())
    d = df[ok]
    y = d["y_true"].to_numpy(float)
    Q = quantiles(table, d["y_pred"].to_numpy(float))
    res: Dict[str, Any] = {}
    for a, q in Q.items():
        m = ~np.isnan(q)
        res[str(a)] = ({"coverage": float((y[m] <= q[m]).mean()), "pinball": _pinball(y[m], q[m], a),
                        "n": int(m.sum()), "abstentions": ab} if m.any() else None)
    ybar = float(y.mean()) if len(y) else float("nan")
    iv: Dict[str, Any] = {"n": int(len(y)), "abstentions": ab}
    for name, (lo, hi) in INTERVALS.items():
        if lo not in Q or hi not in Q:
            iv[name] = None
            continue
        ql, qh = Q[lo], Q[hi]
        m = ~np.isnan(ql) & ~np.isnan(qh)
        if not m.any():
            iv[name] = None
            continue
        w = qh[m] - ql[m]
        iv[name] = {"coverage": float(((y[m] >= ql[m]) & (y[m] <= qh[m])).mean()), "width": float(w.mean()),
                    "relative_width": float(w.mean() / ybar) if ybar > 0 else None, "n": int(m.sum())}
    res["intervals"] = iv
    core = [res.get(str(a)) for a in (0.1, 0.5, 0.9)]
    iv["pinball_10_50_90"] = float(np.mean([c["pinball"] for c in core])) if all(core) else None
    return res


def coverage(tables: Dict[str, Any], preds: pd.DataFrame) -> Dict[str, Any]:
    """Vérification sur des prévisions jamais vues (test) : jour et semaine (série × 7 jours)."""
    out: Dict[str, Any] = {}
    for lvl, df in (("day", preds), ("week", weekly(preds))):
        r = evaluate(tables.get(lvl), df)
        if r is not None:
            out[lvl] = r
    return out


def _one(t: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not t:
        return {"status": "non étalonné"}
    if t.get("method") not in CALIBRATED:
        return {"status": "méthode antérieure à L09", "levels": table_levels(t)}
    cal = [float(k) for k, v in t["levels"].items() if v]
    return {"status": "étalonné" if cal else "non étalonné", "levels": cal, "n": t["n"],
            "origins": t["origins"], "abstentions": t["abstentions"], "motifs": t["motifs"]}


def summary(tables: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Résumé publié dans `run.json` : méthode, niveaux étalonnés et motifs d'abstention."""
    if not tables:
        return {"status": "absent", "motif": "aucune table d'étalonnage"}
    return {"method": tables.get("method"), "source": tables.get("source"), "status": tables.get("status"),
            "day": _one(tables.get("day")), "week": _one(tables.get("week")),
            "aggregates": {k: ({u: _one(t) for u, t in v.items()} if v else None)
                           for k, v in (tables.get("aggregates") or {}).items()}}


# ---------------------------------------------------------------------------------------------------------------
# Référence multiplicative (méthode antérieure à L09, comparaison seulement)
# ---------------------------------------------------------------------------------------------------------------
def _fit_ratio(df: pd.DataFrame, levels: Iterable[float], n_bins: int) -> Optional[Dict[str, Any]]:
    df = df.dropna(subset=["y_true", "y_pred"])
    if len(df) < MIN_ROWS:
        return None
    y, p = df["y_true"].to_numpy(float), df["y_pred"].to_numpy(float)
    pos = p > 0
    zero = {str(a): float(np.quantile(y[~pos], a)) if (~pos).any() else 0.0 for a in levels}
    if pos.sum() < MIN_PER_BIN:
        return None
    r = y[pos] / p[pos]
    n_bins = max(1, min(n_bins, int(pos.sum()) // MIN_PER_BIN))
    edges = np.unique(np.quantile(p[pos], np.linspace(0, 1, n_bins + 1))[1:-1])
    b = np.digitize(p[pos], edges)
    ratios = {str(a): [float(np.quantile(r[b == i], a)) if (b == i).any() else float(np.quantile(r, a))
                       for i in range(len(edges) + 1)] for a in levels}
    return {"method": RATIO, "edges": [float(e) for e in edges], "ratios": ratios,
            "fallback": {str(a): float(np.quantile(r, a)) for a in levels}, "zero": zero, "n": int(len(df))}


def fit_ratio_tables(preds: pd.DataFrame, levels: Iterable[float] = LEVELS, n_bins: int = N_BINS,
                     source: str = "validation") -> Dict[str, Any]:
    levels = tuple(levels)
    return {"levels": list(levels), "source": source, "method": RATIO,
            "day": _fit_ratio(preds, levels, n_bins), "week": _fit_ratio(weekly(preds), levels, n_bins)}
