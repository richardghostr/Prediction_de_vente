"""Audit qualité des séries (informatif).

Calculé sur la période d'entraînement uniquement, pour que les décisions
(quarantaine dans `configs/pipeline.yaml`) ne s'appuient jamais sur la
validation ou le test. Aucune donnée n'est modifiée ici.

Signaux :
- `level_vs_peers` : médiane de la série / médiane du même produit dans les
  autres magasins. Un niveau 20x supérieur trahit une corruption.
- `inactive` : aucune vente sur les `inactive_days` derniers jours (produit arrêté).
- `value_consistency` : part des lignes où value = quantity x price.
"""
from __future__ import annotations

from typing import Any, Dict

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
        med = out["median"]
        peers = []
        for key in out.index:
            others = med[(med.index.get_level_values(prod) == key[-1]) & (med.index != key)]
            ref = others[others > 0].median()
            peers.append(float(med[key] / ref) if ref and ref > 0 else np.nan)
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


def quality_report(train: pd.DataFrame, cfg: Config) -> Dict[str, Any]:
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
        "excluded": [key(r) for _, r in table[table["excluded"]].iterrows()],
        "series": table.replace({np.nan: None}).to_dict("records"),
    }
