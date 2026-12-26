"""Scénario d'information commun au backtest et à l'inférence (M04-L02, défaut ML-02).

À une origine o (dernier jour connu), le modèle ne reçoit pour les jours o+1..o+H que ce qui est
réellement disponible au soir du jour o :

- **calendrier** : connu à l'avance (dérivé de la date par les modèles) ;
- **variables reportées** (`price`, et toute colonne de `carried_forward`) : dernière valeur connue
  à l'origine, prolongée. Une série sans aucune valeur connue reste sans valeur (NaN) et elle est
  comptée : la provenance inconnue n'est jamais remplacée par une valeur inventée ;
- **variables planifiables** (ex. `on_promo`) : valeur d'un plan de l'entreprise SEULEMENT si ce
  plan était disponible à l'origine (`known_since` <= o). Sans plan : hypothèse « aucune
  promotion » (0), déclarée et comptée. Une promotion observée après l'origine n'est jamais une
  promotion planifiée ;
- **stocks et toute autre observation future** : jamais transmis (colonnes non autorisées).

Scénarios :

- `sans_plan` (défaut) : ce que fait la production sans plan. Sert à la validation, à la sélection
  et à la mesure principale du test ;
- `plan` : un plan daté (`known_since`) est fourni ; les lignes connues après l'origine sont ignorées ;
- `oracle` : valeurs réellement observées des jours prévus. **Mesure seulement** (« plan parfait »,
  borne optimiste) ; jamais utilisé pour sélectionner, étalonner ni régler.

Les mêmes fonctions construisent le futur du backtest (`src.evaluation.backtest`) et de l'inférence
(`src.inference.predict`) : parité validation / production par construction (testée).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SANS_PLAN, PLAN, ORACLE = "sans_plan", "plan", "oracle"
SCENARIOS = (SANS_PLAN, PLAN, ORACLE)
KNOWN_SINCE = "known_since"
SCENARIO_LABELS = {
    SANS_PLAN: "sans plan : dernier prix connu prolongé, aucune promotion supposée",
    PLAN: "plan de l'entreprise disponible à l'origine (known_since <= origine)",
    ORACLE: "plan parfait (valeurs réellement observées) : borne optimiste, mesure seulement",
}


# Colonnes OBSERVÉES (connues seulement après coup) : jamais « connues d'avance » (ML-19). La cible, la date et
# les identifiants sont ajoutés par `check_known_future`.
OBSERVED_ONLY = ("stock", "quantity_returned", "day_status", "price_source", "_eval_target", "split")


class LeakError(RuntimeError):
    """Une information postérieure à l'origine atteindrait le modèle."""


def forbidden_known_future(known_future, target: str, date_col: str, series_cols, stock_col=None) -> List[str]:
    """Colonnes déclarées connues d'avance alors qu'elles ne sont observées qu'après coup (ML-19)."""
    banned = {*OBSERVED_ONLY, target, date_col, *series_cols} | ({stock_col} if stock_col else set())
    return sorted(c for c in known_future if c in banned)


def check_known_future(spec) -> None:
    bad = forbidden_known_future(spec.known_future, spec.target, spec.date_col, spec.series_cols,
                                 getattr(spec, "stock_col", None))
    if bad:
        raise ValueError(f"Variables observées déclarées connues d'avance : {bad}. Leurs valeurs futures ne sont "
                         "pas connues au moment de prévoir (fuite) : retirez-les de `known_future`.")


def carried_columns(spec) -> List[str]:
    """Variables connues seulement jusqu'à l'origine : le prix (toujours, tiré des tickets ou d'un
    catalogue dont la valeur future n'est pas observée) et les colonnes déclarées `carried_forward`."""
    declared = set(getattr(spec, "carried_forward", None) or [])
    return [c for c in spec.known_future if c == "price" or c in declared]


def planned_columns(spec) -> List[str]:
    """Variables qu'un plan de l'entreprise peut fixer à l'avance (ex. promotions)."""
    carried = set(carried_columns(spec))
    return [c for c in spec.known_future if c not in carried]


def _key_index(frame: pd.DataFrame, series_cols: List[str]):
    if len(series_cols) > 1:
        return pd.MultiIndex.from_frame(frame[series_cols].astype(str))
    return frame[series_cols[0]].astype(str)


def last_known(history: pd.DataFrame, keys: pd.DataFrame, spec, col: str) -> np.ndarray:
    """Dernière valeur non vide de `col` par série dans `history` (déjà bornée à l'origine)."""
    if col not in history.columns:
        return np.full(len(keys), np.nan)
    h = history.dropna(subset=[col]).sort_values(spec.date_col)
    if h.empty:
        return np.full(len(keys), np.nan)
    h = h.assign(**{c: h[c].astype(str) for c in spec.series_cols})
    last = h.groupby(spec.series_cols)[col].last()
    return pd.to_numeric(last.reindex(_key_index(keys, spec.series_cols)), errors="coerce").to_numpy(float)


def _merge_plan(fut: pd.DataFrame, plan: pd.DataFrame, spec, cols: List[str]) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Fusion déterministe (ML-18) : par jour et série, la version la plus récente disponible (`known_since`
    maximal) ; deux versions de même date de disponibilité aux valeurs différentes sont refusées ; doublons
    identiques ignorés. Sans `known_since` (plan saisi maintenant) : doublons contradictoires refusés."""
    d = spec.date_col
    given = plan.copy()
    given[d] = pd.to_datetime(given[d]).dt.normalize()
    for c in spec.series_cols:
        given[c] = given[c].astype(str)
    keep = [c for c in cols if c in given.columns]
    key = [d, *spec.series_cols]
    version = [KNOWN_SINCE] if KNOWN_SINCE in given.columns else []
    if version:
        given[KNOWN_SINCE] = pd.to_datetime(given[KNOWN_SINCE]).dt.normalize()
    for c in keep:
        given[c] = pd.to_numeric(given[c], errors="coerce")
    if keep:
        distinct = given.drop_duplicates([*key, *version, *keep])
        clash = distinct.duplicated([*key, *version], keep=False)
        if clash.any():
            raise ValueError(f"Plan contradictoire : {int(clash.sum())} ligne(s) donnent des valeurs différentes pour "
                             "un même jour, une même série" + (" et une même date de disponibilité" if version else "")
                             + " : impossible de choisir sans dépendre de l'ordre du fichier.")
    given = given.sort_values([*key, *version], kind="stable").drop_duplicates(key, keep="last")
    merged = fut.merge(given[[d, *spec.series_cols, *keep]], how="left", on=[d, *spec.series_cols],
                       suffixes=("", "_plan"), validate="many_to_one")
    filled = {}
    for c in keep:
        v = pd.to_numeric(merged[f"{c}_plan"], errors="coerce")
        filled[c] = int(v.notna().sum())
        merged[c] = v.fillna(merged[c])
        merged = merged.drop(columns=f"{c}_plan")
    return merged, filled


def future_frame(history: pd.DataFrame, keys: pd.DataFrame, spec, origin, scenario: str = SANS_PLAN,
                 plan: Optional[pd.DataFrame] = None, oracle: Optional[pd.DataFrame] = None,
                 require_known_since: bool = True) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Jours à prévoir (`keys` : date + identifiants, index conservé) complétés par l'information
    disponible à `origin` selon `scenario`. Renvoie (futur, description comptée).

    `history` doit être bornée à l'origine (contrôlé). `oracle` : valeurs réelles des variables
    planifiables pour les mêmes lignes, exigées par le scénario `oracle` et refusées ailleurs."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scénario d'information inconnu : {scenario!r} (connus : {list(SCENARIOS)})")
    check_known_future(spec)
    s, origin = spec, pd.Timestamp(origin)
    if len(history) and pd.Timestamp(history[s.date_col].max()) > origin:
        raise LeakError(f"historique postérieur à l'origine {origin.date()} transmis au scénario d'information")
    if (oracle is not None) != (scenario == ORACLE):
        raise ValueError("les valeurs réelles ne sont transmises qu'au scénario « oracle » (mesure seulement)")
    if (plan is not None) and scenario != PLAN:
        raise ValueError("un plan n'est utilisé que dans le scénario « plan »")

    fut = keys[[s.date_col, *s.series_cols]].copy()
    fut[s.target] = np.nan
    carried, planned = carried_columns(s), planned_columns(s)
    info: Dict[str, Any] = {"scenario": scenario, "origin": str(origin.date()), "rows": int(len(fut)),
                            "carried": carried, "planned": planned, "carried_unknown": {},
                            "planned_from_plan": {}, "planned_default_zero": {}}
    for c in carried:
        fut[c] = last_known(history, keys, s, c)
        info["carried_unknown"][c] = int(np.isnan(fut[c].to_numpy(float)).sum())
    for c in planned:
        fut[c] = 0.0
    if scenario == ORACLE:
        for c in planned:
            if c in oracle.columns:
                fut[c] = pd.to_numeric(oracle.loc[fut.index, c], errors="coerce").fillna(0.0).to_numpy(float)
                info["planned_from_plan"][c] = int(len(fut))
    elif scenario == PLAN and plan is not None and len(plan):
        p = plan
        if KNOWN_SINCE in p.columns:
            ks = pd.to_datetime(p[KNOWN_SINCE]).dt.normalize()
            info["plan_rows_after_origin"] = int((ks > origin).sum())
            info["plan_rows_without_date"] = int(ks.isna().sum())
            p = p[ks.notna() & (ks <= origin)]
        elif require_known_since:
            raise LeakError("plan sans date de disponibilité (`known_since`) : impossible de prouver qu'il "
                            "était connu à l'origine")
        idx = fut.index
        fut, filled = _merge_plan(fut.reset_index(drop=True), p, s, planned)
        fut.index = idx
        info["planned_from_plan"] = filled
    for c in planned:
        info["planned_default_zero"][c] = int(len(fut)) - int(info["planned_from_plan"].get(c, 0))
    return fut, info


def merge_info(infos: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Somme des descriptions par origine (publiée dans le run)."""
    if not infos:
        return {}
    out: Dict[str, Any] = {"scenario": infos[0]["scenario"], "label": SCENARIO_LABELS[infos[0]["scenario"]],
                           "origins": len(infos), "rows": sum(i["rows"] for i in infos),
                           "carried": infos[0]["carried"], "planned": infos[0]["planned"]}
    for k in ("carried_unknown", "planned_from_plan", "planned_default_zero"):
        acc: Dict[str, int] = {}
        for i in infos:
            for c, n in i.get(k, {}).items():
                acc[c] = acc.get(c, 0) + int(n)
        out[k] = acc
    for k in ("plan_rows_after_origin", "plan_rows_without_date", "series_unknown_at_origin_rows"):
        if any(k in i for i in infos):
            out[k] = sum(int(i.get(k, 0)) for i in infos)
    return out
