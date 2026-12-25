"""Agrégats hiérarchiques et temporels des prévisions, construits par somme des séries de base (M04-L08, ML-09).

Niveaux : `serie` (magasin × produit), `produit` (tous magasins), `magasin`, `entreprise`. Périodes : `jour`,
`semaine` (7 jours consécutifs depuis l'origine : h = 7k+1 … 7k+7) et `mois` (mois civil).

Règles :

- **Somme des séries de base** (bottom-up), sans réconciliation optimisée : les niveaux sont cohérents par
  construction (Σ produits = Σ magasins = entreprise ; Σ jours = semaine = mois). `check` le vérifie.
- **Agrégat partiel déclaré** : une contribution sans prévision (abstention) ou une période que la fenêtre ne
  couvre pas entièrement (semaine ou mois partiel) rend l'agrégat partiel (`partiel`, `contributions_manquantes`,
  `periode_complete`). Jamais présenté comme complet.
- **Prix inconnu** : le chiffre d'affaires d'un agrégat dont une contribution n'a pas de prix vaut `NaN`
  (sérialisé `null`) ; la somme connue (`ca_connu`) et le nombre de contributions sans prix (`ca_sans_prix`) sont
  publiés. Jamais 0 (ML-30).
- **Unités et devises** : les colonnes `unit` et `currency`, si elles existent, font partie de la clé
  d'agrégation. Des quantités d'unités différentes, ou des montants de devises différentes, ne sont jamais
  additionnés.
- Les **quantiles ne sont jamais additionnés** : la somme de quantiles n'est pas le quantile de la somme
  (intervalles agrégés : L09). Seules les quantités et les chiffres d'affaires prévus sont agrégés.

Une prévision ne concerne qu'un espace (une organisation) : les agrégats ne mélangent jamais deux espaces.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.keys import join_key

LEVELS = ("serie", "produit", "magasin", "entreprise")
PERIODS = ("jour", "semaine", "mois")
COMPAT_COLS = ("unit", "currency")
REL_TOL = 1e-9


class HierarchyError(ValueError):
    """Agrégation impossible sans mélanger des grandeurs incompatibles."""


def level_cols(level: str, series_cols: Sequence[str]) -> List[str]:
    if level not in LEVELS:
        raise HierarchyError(f"niveau inconnu : {level}")
    series_cols = list(series_cols)
    if level == "serie":
        return series_cols
    if level == "produit":
        return [series_cols[-1]]
    if level == "magasin":
        if len(series_cols) < 2:
            raise HierarchyError("aucune colonne magasin : niveau « magasin » indisponible")
        return [series_cols[0]]
    return []


def revenue_sum(revenue: pd.Series) -> Dict[str, Any]:
    """Somme d'un chiffre d'affaires : `None` si une contribution n'a pas de prix (jamais 0), avec la somme
    connue et le nombre de contributions sans prix."""
    r = pd.to_numeric(revenue, errors="raise").astype(float)
    missing = int(r.isna().sum())
    known = float(r.sum()) if missing < len(r) else None
    return {"total": None if missing else float(r.sum()), "known": known, "rows_without_price": missing}


def _period(df: pd.DataFrame, period: str, date_col: str, origin: pd.Timestamp, last: pd.Timestamp):
    """(étiquette de période, début, fin, période complète) par ligne."""
    d = df[date_col]
    if period == "jour":
        return d, d, d, pd.Series(True, index=df.index)
    if period == "semaine":
        k = ((d - origin).dt.days - 1) // 7
        start = origin + pd.to_timedelta(7 * k + 1, unit="D")
        end = start + pd.Timedelta(days=6)
        return k + 1, start, end, end <= last
    if period == "mois":
        start = d.dt.to_period("M").dt.start_time
        end = d.dt.to_period("M").dt.end_time.dt.normalize()
        return d.dt.strftime("%Y-%m"), start, end, (start > origin) & (end <= last)
    raise HierarchyError(f"période inconnue : {period}")


def aggregate(per: pd.DataFrame, *, date_col: str, series_cols: Sequence[str], qty_col: str, level: str,
              period: str = "jour", origin: Optional[pd.Timestamp] = None, last: Optional[pd.Timestamp] = None,
              revenue_col: str = "revenue_pred") -> pd.DataFrame:
    """Agrégat bottom-up de `per` (une ligne par série × jour ; prévision NaN = abstention, gardée pour être
    COMPTÉE). `origin` : dernier jour connu (veille du premier jour prévu) ; `last` : dernier jour prévu."""
    if per.empty:
        return pd.DataFrame()
    origin = pd.Timestamp(origin) if origin is not None else per[date_col].min() - pd.Timedelta(days=1)
    last = pd.Timestamp(last) if last is not None else per[date_col].max()
    df = per.copy()
    label, start, end, complete = _period(df, period, date_col, origin, last)
    df["periode"], df["debut"], df["fin"], df["_complete"] = label, start, end, complete
    keys = [*level_cols(level, series_cols), *[c for c in COMPAT_COLS if c in df.columns]]
    q = df[qty_col].astype(float)
    df["_q"] = q.fillna(0.0)
    df["_sk"] = join_key(df, list(series_cols))
    df["_missing"] = q.isna()
    has_rev = revenue_col in df.columns
    if has_rev:
        rv = df[revenue_col].astype(float)
        # une contribution en abstention n'a pas de chiffre d'affaires : comptée dans `contributions_manquantes`,
        # pas dans `ca_sans_prix` (prix connu ou non)
        df["_r"] = rv.fillna(0.0)
        df["_nr"] = rv.isna() & ~df["_missing"]
    group = [*keys, "periode", "debut", "fin"]
    agg = {"_q": "sum", "_missing": "sum", "_complete": "all", date_col: "nunique", "_sk": "nunique"}
    if has_rev:
        agg.update({"_r": "sum", "_nr": "sum"})
    out = df.groupby(group, sort=True, dropna=False).agg(agg).reset_index()
    out = out.rename(columns={"_q": "quantite", "_missing": "contributions_manquantes", "_complete":
                              "periode_complete", date_col: "jours", "_sk": "series"})
    out["contributions_manquantes"] = out["contributions_manquantes"].astype(int)
    if has_rev:
        out["ca_sans_prix"] = out.pop("_nr").astype(int)
        out["ca_connu"] = out.pop("_r")
        out["ca"] = out["ca_connu"].where((out["ca_sans_prix"] == 0) & (out["contributions_manquantes"] == 0))
    out["partiel"] = (out["contributions_manquantes"] > 0) | ~out["periode_complete"]
    out.insert(0, "niveau", level)
    out.insert(1, "periode_type", period)
    return out


def check(per: pd.DataFrame, *, date_col: str, series_cols: Sequence[str], qty_col: str,
          origin: Optional[pd.Timestamp] = None, last: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Contrôles de cohérence bottom-up : Σ produits = Σ magasins = entreprise (chaque jour), Σ jours = semaines
    complètes = mois complets. Renvoie le détail et `ok`."""
    if per.empty:
        return {"ok": True, "checks": {}, "detail": "aucune prévision"}
    kw = dict(date_col=date_col, series_cols=series_cols, qty_col=qty_col, origin=origin, last=last)
    ent = aggregate(per, level="entreprise", period="jour", **kw)
    compat = [c for c in COMPAT_COLS if c in per.columns]
    byday = ent.groupby([*compat, "debut"])["quantite"].sum()

    def close(a: pd.Series, b: pd.Series) -> bool:
        a, b = a.sort_index(), b.reindex(a.index)
        return bool(np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=REL_TOL, atol=1e-9))

    checks = {}
    for level in ("produit", "magasin", "serie"):
        if level == "magasin" and len(series_cols) < 2:
            continue
        lv = aggregate(per, level=level, period="jour", **kw)
        checks[f"somme_{level}s_egale_entreprise"] = close(lv.groupby([*compat, "debut"])["quantite"].sum(), byday)
    o = pd.Timestamp(origin) if origin is not None else per[date_col].min() - pd.Timedelta(days=1)
    e = pd.Timestamp(last) if last is not None else per[date_col].max()
    days = ent.assign(**{date_col: ent["debut"]})
    for period in ("semaine", "mois"):
        p = aggregate(per, level="entreprise", period=period, **kw)
        lab = _period(days, period, date_col, o, e)[0].rename("periode")
        from_days = days.groupby([*[days[c] for c in compat], lab])["quantite"].sum()
        checks[f"jours_egalent_{period}s"] = close(from_days, p.set_index([*compat, "periode"])["quantite"])
    return {"ok": all(checks.values()), "checks": checks}


def summary(per: pd.DataFrame, *, date_col: str, series_cols: Sequence[str], qty_col: str,
            origin: Optional[pd.Timestamp] = None, last: Optional[pd.Timestamp] = None) -> Dict[str, Any]:
    """Résumé publiable (JSON strict) : contrôles, agrégats partiels par niveau et période, unités et devises."""
    kw = dict(date_col=date_col, series_cols=series_cols, qty_col=qty_col, origin=origin, last=last)
    out: Dict[str, Any] = {"methode": "somme des séries de base (bottom-up)", "quantiles_agreges": False,
                           "controles": check(per, **kw), "partiels": {}}
    for c in COMPAT_COLS:
        if c in per.columns:
            out[c] = sorted(str(v) for v in per[c].dropna().unique())
    for level in ("produit", "magasin", "entreprise"):
        if level == "magasin" and len(series_cols) < 2:
            continue
        for period in PERIODS:
            a = aggregate(per, level=level, period=period, **kw)
            out["partiels"][f"{level}/{period}"] = {
                "agregats": int(len(a)), "partiels": int(a["partiel"].sum()),
                "periodes_incompletes": int((~a["periode_complete"]).sum()),
                "avec_abstention": int((a["contributions_manquantes"] > 0).sum()),
                "ca_inconnu": int(a["ca"].isna().sum()) if "ca" in a.columns else None}
    return out
