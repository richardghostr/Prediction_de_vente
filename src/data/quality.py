"""Audit qualité des séries (informatif).

Calculé sur la période d'entraînement uniquement, pour que les décisions
(quarantaine dans `configs/pipeline.yaml`) ne s'appuient jamais sur la
validation ou le test. Aucune donnée n'est modifiée ici.

Signaux :
- `level_vs_peers` : médiane de la série / médiane du même produit dans les
  autres magasins. Un niveau 20x supérieur trahit une corruption.
- `inactive` : aucune vente sur les `inactive_days` derniers jours (produit arrêté).
- `value_consistency` : part des lignes où value = quantity x price.
- `non_products` : lignes qui ne sont pas des marchandises (frais de port, remises, frais
  bancaires, ajustements, saisies manuelles…) d'après leur code produit. Proposées à
  l'exclusion : les prévoir n'a pas de sens et elles faussent les mesures d'erreur.
- `collapsed_periods` : mois où une série tombe sous 5 % de son niveau mensuel habituel
  PUIS revient à la normale (ventes non enregistrées). Un effondrement qui dure jusqu'à
  la fin n'est pas signalé : c'est un produit arrêté (vrai zéro).
"""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import Config


def series_quality(train: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    d = cfg.data
    q = cfg.quality
    ratio_max = float(q.get("level_ratio_vs_peers", 20))
    inactive_days = int(q.get("inactive_days", 90))
    end = train[d.date_col].max()
    recent = train[train[d.date_col] > end - pd.Timedelta(days=inactive_days)]

    g = train.groupby(d.series_cols)
    out = pd.DataFrame({
        "rows": g.size(),
        "start": g[d.date_col].min().dt.date.astype(str),
        "end": g[d.date_col].max().dt.date.astype(str),
        "missing_target": g[d.target].apply(lambda s: int(s.isna().sum())),
        "median": g[d.target].median(),
        "max": g[d.target].max(),
        "zero_share": g[d.target].apply(lambda s: float((s == 0).mean())),
        "recent_sales": recent.groupby(d.series_cols)[d.target].sum(),
    })
    if "value" in train.columns and "price" in train.columns:
        ok = (train["value"] - train[d.target] * train["price"]).abs() <= 0.01 * train["value"].abs() + 0.05
        out["value_consistency"] = ok.groupby([train[c] for c in d.series_cols]).mean()

    # Niveau comparé aux autres magasins pour le même produit (premier identifiant
    # = magasin, dernier = produit dans la config par défaut)
    if len(d.series_cols) >= 2:
        prod = d.series_cols[-1]
        peers = pd.Series(np.nan, index=out.index)
        for _, med in out["median"].groupby(level=prod):   # même produit, autres magasins
            vals = med.to_numpy(dtype=float)
            for i, key in enumerate(med.index):
                others = np.delete(vals, i)
                others = others[others > 0]
                ref = np.median(others) if len(others) else np.nan
                peers[key] = vals[i] / ref if ref and ref > 0 else np.nan
        out["level_vs_peers"] = peers
    else:
        out["level_vs_peers"] = np.nan

    # Croissance interne : médiane (jours > 0) des 90 derniers jours / des 90 premiers.
    # Indépendant des autres magasins (utile avec un seul magasin).
    growth_max = float(q.get("growth_ratio_max", 50))
    growth = []
    for _, s in g:
        s = s.sort_values(d.date_col)
        first = s[s[d.date_col] < s[d.date_col].min() + pd.Timedelta(days=90)][d.target]
        last = s[s[d.date_col] > s[d.date_col].max() - pd.Timedelta(days=90)][d.target]
        a, b = first[first > 0].median(), last[last > 0].median()
        growth.append(float(b / a) if a and a > 0 and pd.notna(b) else np.nan)
    out["growth_ratio"] = growth

    out["flag_corrupted"] = (out["level_vs_peers"] > ratio_max) | (out["growth_ratio"] > growth_max)
    out["flag_inactive"] = out["recent_sales"].fillna(0) == 0
    excluded = {tuple(k) for k in cfg.data.excluded_keys()}
    out["excluded"] = [tuple(map(str, k)) in excluded for k in out.index]
    return out.reset_index()


# Mots désignant autre chose qu'une marchandise (codes normalisés : minuscules, sans accents)
NON_PRODUCT_WORDS = {
    "post", "postage", "port", "fraisdeport", "fraisport", "shipping", "delivery", "livraison", "carriage",
    "transport", "expedition", "envio", "frais", "fee", "fees", "amazonfee", "commission", "bankcharges",
    "bankcharge", "charges", "adjust", "adjustment", "ajustement", "discount", "remise", "rabais", "manual",
    "manuel", "tax", "tva", "vat", "deposit", "consigne", "sample", "samples", "echantillon", "giftvoucher",
    "voucher", "bonachat", "avoir", "credit", "test", "dotcom", "dotcompostage", "cruk", "donation", "don",
}


def _norm_code(v: Any) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", str(v)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


def non_product_codes(products) -> List[str]:
    """Codes produit qui désignent des frais, remises ou ajustements plutôt qu'une marchandise.

    - mot connu (« POST », « Frais de port », « BANK CHARGES », « Discount », « Manual »…) ;
    - code d'une à trois lettres sans chiffre (« M », « D », « S », « DOT ») quand la grande
      majorité des codes contient des chiffres (ce sont alors des codes de service).
    Une famille de produits en toutes lettres (« BEVERAGES ») n'est jamais visée : la seconde
    règle ne s'applique que si au moins 80 % des codes contiennent un chiffre."""
    prods = sorted({str(p) for p in products})
    if not prods:
        return []
    digits = np.mean([any(ch.isdigit() for ch in p) for p in prods])
    out = []
    for p in prods:
        n = _norm_code(p)
        words = {_norm_code(w) for w in str(p).replace("_", " ").replace("-", " ").split()}
        if n in NON_PRODUCT_WORDS or words & NON_PRODUCT_WORDS:
            out.append(p)
        elif digits >= 0.8 and not any(ch.isdigit() for ch in p) and len(n) <= 3:
            out.append(p)
    return out


def collapsed_periods(train: pd.DataFrame, cfg: Config, ratio: float = 0.05,
                      min_monthly: float = 30.0) -> List[Dict[str, str]]:
    """Mois effondrés (< ratio x médiane mensuelle de la série) suivis d'un mois normal."""
    d = cfg.data
    out: List[Dict[str, str]] = []
    month = train[d.date_col].dt.to_period("M")
    # moyenne journalière du mois : les mois partiels (début/fin de série) restent comparables
    monthly = train.groupby([*d.series_cols, month])[d.target].mean()
    for key, s in monthly.groupby(level=list(range(len(d.series_cols)))):
        s = s.droplevel(list(range(len(d.series_cols)))).sort_index().dropna()
        med = s.median()
        if not med or med * 30 < min_monthly or len(s) < 6:
            continue
        low = (s < ratio * med).to_numpy()
        i, n = 0, len(s)
        while i < n:
            if low[i]:
                j = i
                while j + 1 < n and low[j + 1]:
                    j += 1
                if j + 1 < n:                  # retour à la normale ensuite
                    key_t = key if isinstance(key, tuple) else (key,)
                    out.append({**{c: str(v) for c, v in zip(d.series_cols, key_t)},
                                "start": str(s.index[i].start_time.date()),
                                "end": str(s.index[j].end_time.date())})
                i = j + 1
            else:
                i += 1
    return out


def store_outages(train: pd.DataFrame, cfg: Config, min_days: int = 3,
                  min_daily: float = 5.0) -> List[Dict[str, str]]:
    """Jours d'affilée (≥ `min_days`) sans AUCUNE vente dans un magasin qui vend d'habitude au moins
    `min_daily` unités par jour, avant un retour à la normale : panne de caisse, export manquant,
    fermeture. Trop courts pour `collapsed_periods` (au mois), ils deviendraient des « zéro vente ».
    Une période par série active du magasin (même forme que `collapsed_periods`) ; l'utilisateur
    décide ensuite de les ignorer ou non."""
    d = cfg.data
    if len(d.series_cols) < 2 or train.empty:
        return []
    store = d.series_cols[0]
    daily = train.groupby([store, d.date_col])[d.target].sum(min_count=1)
    out: List[Dict[str, str]] = []
    for st, s in daily.groupby(level=0):
        s = s.droplevel(0).sort_index().asfreq("D")
        if not (s.median() >= min_daily):
            continue
        zero = (s == 0).to_numpy()
        run_id = np.cumsum(np.r_[True, zero[1:] != zero[:-1]])
        for r in np.unique(run_id[zero]):
            idx = np.flatnonzero(run_id == r)
            if len(idx) < min_days or idx[-1] + 1 >= len(s) or not (s.iloc[idx[-1] + 1:] > 0).any():
                continue
            a, b = s.index[idx[0]], s.index[idx[-1]]
            sub = train[(train[store] == st) & (train[d.date_col] >= a) & (train[d.date_col] <= b)]
            for key in sub[d.series_cols].drop_duplicates().itertuples(index=False):
                out.append({**{c: str(v) for c, v in zip(d.series_cols, key)},
                            "start": str(a.date()), "end": str(b.date())})
    return out


def quality_report(train: pd.DataFrame, cfg: Config) -> Dict[str, Any]:
    collapsed = collapsed_periods(train, cfg)
    for p in store_outages(train, cfg):       # pannes de quelques jours, invisibles au mois
        if p not in collapsed:
            collapsed.append(p)
    if collapsed:   # niveau et croissance calculés hors périodes non enregistrées
        from dataclasses import replace

        from src.data.load import mask_unreliable
        train, _ = mask_unreliable(train, replace(cfg, data=replace(cfg.data, unreliable_periods=collapsed)))
    table = series_quality(train, cfg)
    flagged = table[table["flag_corrupted"]]
    not_excluded = flagged[~flagged["excluded"]]
    key = lambda r: " / ".join(str(r[c]) for c in cfg.data.series_cols)  # noqa: E731
    return {
        "period": [str(train[cfg.data.date_col].min().date()), str(train[cfg.data.date_col].max().date())],
        "n_series": int(len(table)),
        "corrupted": [key(r) for _, r in flagged.iterrows()],
        "corrupted_not_excluded": [key(r) for _, r in not_excluded.iterrows()],
        "inactive": [key(r) for _, r in table[table["flag_inactive"]].iterrows()],
        "non_products": non_product_keys(table, cfg),
        "collapsed_periods": collapsed,
        "excluded": [key(r) for _, r in table[table["excluded"]].iterrows()],
        "series": table.replace({np.nan: None}).to_dict("records"),
    }


def non_product_keys(table: pd.DataFrame, cfg: Config) -> List[str]:
    """Séries (« magasin / produit ») dont le produit n'est pas une marchandise."""
    prod = cfg.data.series_cols[-1]
    bad = set(non_product_codes(table[prod].astype(str)))
    return [" / ".join(str(r[c]) for c in cfg.data.series_cols) for _, r in table.iterrows() if str(r[prod]) in bad]
