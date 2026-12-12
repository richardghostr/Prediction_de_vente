"""Feature engineering pour les modèles globaux (LightGBM / XGBoost).

Règle anti-fuite (stratégie directe, horizon H) : toute feature d'un jour t ne
dépend que des ventes jusqu'à t - H. Depuis une origine o, les jours o+1..o+H
peuvent donc être prévus en une fois avec uniquement le passé connu. Les seules
informations du jour t lui-même sont le calendrier et les variables connues à
l'avance (prix, promotion planifiés).

Les statistiques ajustées (codes des identifiants, prix de référence par série)
sont apprises sur les données d'entraînement uniquement (`fit_encoders`) puis
réappliquées telles quelles.

La liste des features est POSITIVE (`feature_names`) : une colonne n'entre
dans le modèle que si elle est explicitement construite ici. Aucune colonne
du fichier (ex. `value` = CA, qui contient la cible) ne peut fuiter par oubli.

Hypothèse : chaque série est sur un calendrier quotidien continu
(garanti par `src.data.load.complete_calendar`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import Config
from src.features.calendar import calendar_flags, event_flags

CALENDAR = ["dayofweek", "is_weekend", "day_of_month", "month", "weekofyear", "doy_sin", "doy_cos"]


@dataclass(frozen=True)
class FeatureSpec:
    date_col: str
    series_cols: List[str]
    target: str
    known_future: List[str]
    horizon: int
    lags: List[int]
    windows: List[int]
    calendar_events: bool = False   # jours fériés + événements (connus à l'avance)
    holiday_country: str = "FR"     # code pays (bibliothèque holidays)
    carried_forward: List[str] = field(default_factory=list)   # connues seulement jusqu'à l'origine

    @classmethod
    def from_config(cls, cfg: Config) -> "FeatureSpec":
        d = cfg.data
        return cls(d.date_col, list(d.series_cols), d.target, list(d.known_future),
                   cfg.horizon, list(cfg.lags), list(cfg.windows),
                   bool(cfg.raw.get("features", {}).get("calendar_events", False)),
                   str(cfg.raw.get("features", {}).get("holiday_country", "FR")),
                   list(d.carried_forward))

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


def _country(spec: FeatureSpec) -> str:
    return getattr(spec, "holiday_country", "FR")  # absent des specs des anciens runs


def feature_names(spec: FeatureSpec) -> List[str]:
    names = [f"{c}_code" for c in spec.series_cols] + list(CALENDAR)
    if getattr(spec, "calendar_events", False):  # absent des specs des anciens runs
        names += event_flags(_country(spec)) + ["lag_7_was_event"]
    names += [f"lag_{k}" for k in spec.lags]
    for w in spec.windows:
        names += [f"roll_mean_{w}", f"roll_std_{w}", f"roll_max_{w}"]
    if any(k % 7 == 0 for k in spec.lags):
        names.append("weekday_mean")
    if len(spec.windows) >= 2:
        names.append("trend_ratio")
    names += list(spec.known_future)
    if "price" in spec.known_future:
        names.append("price_rel")
    return names


def fit_encoders(train: pd.DataFrame, spec: FeatureSpec) -> Dict[str, Any]:
    """Statistiques apprises sur l'entraînement uniquement."""
    enc: Dict[str, Any] = {
        c: {v: i for i, v in enumerate(sorted(train[c].astype(str).unique()))} for c in spec.series_cols
    }
    if "price" in spec.known_future:
        key = train[spec.series_cols].astype(str).agg(" / ".join, axis=1)
        enc["ref_price"] = {k: float(v) for k, v in train["price"].groupby(key).median().items()}
        enc["ref_price_global"] = float(train["price"].median())
    return enc


def build_features(df: pd.DataFrame, spec: FeatureSpec, encoders: Dict[str, Any]) -> pd.DataFrame:
    """Renvoie les features (colonnes = feature_names(spec)) alignées sur `df`
    (même index). La cible peut être NaN sur les jours à prévoir."""
    d = df.sort_values([*spec.series_cols, spec.date_col])
    out = pd.DataFrame(index=d.index)
    keys = [d[c] for c in spec.series_cols]
    y = d[spec.target].astype(float)
    dt = d[spec.date_col].dt
    H = spec.horizon

    for c in spec.series_cols:
        out[f"{c}_code"] = d[c].astype(str).map(encoders[c]).fillna(-1).astype(int)

    out["dayofweek"] = dt.dayofweek
    out["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    out["day_of_month"] = dt.day
    out["month"] = dt.month
    out["weekofyear"] = dt.isocalendar().week.astype(int).values
    out["doy_sin"] = np.sin(2 * np.pi * dt.dayofyear / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * dt.dayofyear / 365.25)

    if getattr(spec, "calendar_events", False):
        country = _country(spec)
        flags = calendar_flags(d[spec.date_col], country)
        for name in event_flags(country):
            out[name] = flags[name].to_numpy()
        prev = calendar_flags(d[spec.date_col] - pd.Timedelta(days=7), country)
        # le lag_7 tombe sur un jour atypique : le modèle peut le relativiser
        out["lag_7_was_event"] = (sum(prev[n] for n in event_flags(country)) > 0).astype(int).to_numpy()

    grouped = y.groupby(keys, sort=False)
    for k in spec.lags:
        out[f"lag_{k}"] = grouped.shift(k)

    base = grouped.shift(H)  # dernière information connue pour un horizon H
    base_grouped = base.groupby(keys, sort=False)
    for w in spec.windows:
        mp = max(2, w // 2)
        roll = base_grouped.rolling(w, min_periods=mp)
        out[f"roll_mean_{w}"] = roll.mean().reset_index(level=list(range(len(keys))), drop=True)
        out[f"roll_std_{w}"] = roll.std().reset_index(level=list(range(len(keys))), drop=True)
        out[f"roll_max_{w}"] = roll.max().reset_index(level=list(range(len(keys))), drop=True)

    weekly = [f"lag_{k}" for k in spec.lags if k % 7 == 0]
    if weekly:
        out["weekday_mean"] = out[weekly].mean(axis=1)
    if len(spec.windows) >= 2:
        short, long_ = spec.windows[0], spec.windows[-1]
        out["trend_ratio"] = out[f"roll_mean_{short}"] / out[f"roll_mean_{long_}"].replace(0, np.nan)

    for c in spec.known_future:
        out[c] = d[c].astype(float)
    if "price" in spec.known_future:
        key = d[spec.series_cols].astype(str).agg(" / ".join, axis=1)
        ref = key.map(encoders.get("ref_price", {})).fillna(encoders.get("ref_price_global", np.nan))
        out["price_rel"] = d["price"].astype(float) / ref

    return out[feature_names(spec)].reindex(df.index)
