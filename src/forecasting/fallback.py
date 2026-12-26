"""Replis explicables quand un modèle ne peut pas prévoir une série (M04-L05, ML-05).

Un modèle qui ne dispose d'aucune information utilisable pour une série (aucun jour observé avant l'origine,
ajustement impossible...) ne doit jamais rendre 0 en silence. Il déclare, ligne par ligne, la méthode employée :

- ``modele``                        : prévision du modèle lui-même ;
- ``historique_serie``              : niveau récent de la série elle-même (moyenne des jours OBSERVÉS des
                                      `WINDOW_DAYS` derniers jours, au moins `MIN_OBSERVED` jours observés) ;
- ``meme_produit_autres_magasins``  : médiane des niveaux récents du même produit dans les autres magasins de
                                      l'espace (chacun calculé comme ci-dessus) ;
- ``abstention``                    : aucune information suffisante ; prévision absente (NaN), motif publié.

Règles :

- seule l'information disponible à l'origine est lue (historique daté au plus tard de l'origine, qui est la
  veille du premier jour prévu) ;
- un jour inconnu (vide, fermé, rupture masquée) n'est jamais compté comme une vente nulle : seuls les jours
  observés entrent dans les moyennes ;
- un zéro justifié (une série observée qui ne vend pas) reste un zéro ;
- les ventes d'un magasin ne sont jamais réparties entre des produits nouveaux : le niveau d'un autre produit
  n'est jamais emprunté ;
- (M04-L12, ML-49) quand l'historique porte les unités (colonne `unit`, `units.attach`), le même produit n'est
  emprunté qu'aux séries de MÊME unité déclarée ; une unité inconnue n'emprunte jamais une unité déclarée
  (abstention motivée). Un espace sans unités garde la règle précédente. Le contrat canonique ne porte pas de hiérarchie produit (famille, rayon) : aucun niveau
  supérieur compatible n'est disponible, d'où l'abstention (décision D-M04-41).
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.keys import join_key

UNIT_COL = "unit"
UNKNOWN_UNIT = "inconnue"            # = src.forecasting.units.UNKNOWN (sans dépendance circulaire)

MODEL = "modele"
OWN = "historique_serie"
SAME_PRODUCT = "meme_produit_autres_magasins"
ABSTAIN = "abstention"
# Modèle qui ne publie pas sa trace (`last_fallback` absent, ex. XGBoost) : méthode NON DÉCLARÉE, jamais comptée
# ni annoncée comme un repli constaté (M04-L10, ML-39).
UNDECLARED = "non_declare"
NOT_FALLBACK = (MODEL, ABSTAIN, UNDECLARED)
METHODS = (MODEL, OWN, SAME_PRODUCT, ABSTAIN)
COLUMNS = ("fallback_method", "fallback_source", "fallback_motif")

WINDOW_DAYS = 56          # 8 semaines : niveau récent, sans remonter avant un éventuel changement de régime ancien
MIN_OBSERVED = 7          # au moins une semaine de jours observés pour parler d'un niveau


def frame(index, method: str = MODEL, source=None, motif=None) -> pd.DataFrame:
    """Tableau de traçabilité aligné sur `index` (une ligne par jour prévu)."""
    return pd.DataFrame({"fallback_method": method, "fallback_source": source, "fallback_motif": motif},
                        index=index, dtype=object)


def origin_of(future: pd.DataFrame, date_col: str) -> pd.Timestamp:
    return pd.Timestamp(future[date_col].min()) - pd.Timedelta(days=1)


def recent_levels(history: pd.DataFrame, series_cols: Sequence[str], date_col: str, target: str,
                  origin: pd.Timestamp) -> pd.DataFrame:
    """Par série : nombre de jours observés et moyenne observée sur ]origine − WINDOW_DAYS, origine]."""
    h = history[(history[date_col] <= origin) & (history[date_col] > origin - pd.Timedelta(days=WINDOW_DAYS))]
    h = h[h[target].notna()]
    if h.empty:
        return pd.DataFrame(columns=["key", *series_cols, "n_obs", "level"])
    g = h.assign(key=join_key(h, series_cols)).groupby("key", sort=True)
    out = g[target].agg(n_obs="count", level="mean").reset_index()
    first = g[[*series_cols, *([UNIT_COL] if UNIT_COL in h.columns else [])]].first().reset_index()
    return out.merge(first, on="key")


def _known(u) -> bool:
    return u is not None and not (isinstance(u, float) and np.isnan(u)) and str(u) not in ("", UNKNOWN_UNIT)


def resolve(history: pd.DataFrame, future: pd.DataFrame, rows: np.ndarray, series_cols: Sequence[str],
            date_col: str, target: str, motif: str, levels: Optional[pd.DataFrame] = None,
            origin: Optional[pd.Timestamp] = None, units: Optional[Dict[str, str]] = None):
    """Repli pour les lignes `rows` (masque booléen sur `future`) : (prévisions, traçabilité) alignées sur
    `future.index`, NaN / non renseignées hors de `rows`. `motif` : pourquoi le modèle n'a pas prévu.

    `origin` : dernier jour réellement observable (M04-L08, ML-28). En prévision récursive, les blocs suivants
    commencent après des jours PRÉVUS : le niveau récent reste celui des ventes observées jusqu'à la vraie
    origine, jamais celui des prévisions réinjectées. Absent : la veille du premier jour prévu."""
    pred = pd.Series(np.nan, index=future.index)
    trace = frame(future.index, method=None)
    if not rows.any():
        return pred, trace
    origin = origin_of(future, date_col) if origin is None else pd.Timestamp(origin)
    history = history[history[date_col] <= origin]
    lv = recent_levels(history, series_cols, date_col, target, origin) if levels is None else levels
    ok = lv[lv["n_obs"] >= MIN_OBSERVED]
    own = ok.set_index("key")["level"]
    product_col = series_cols[-1]
    sub = future.loc[rows]
    keys = join_key(sub, series_cols)
    if units is not None:
        # ML-53 : unités de la version portées par le modèle (même source en validation et en production)
        with_units = any(_known(u) for u in units.values())
        hist_unit = pd.Series(units, dtype=object) if with_units else None
        if with_units:
            ok = ok.assign(**{UNIT_COL: ok["key"].map(units).fillna(UNKNOWN_UNIT)})
    else:
        with_units = UNIT_COL in history.columns and history[UNIT_COL].map(_known).any()
        hist_unit = (history.assign(_k=join_key(history, series_cols)).groupby("_k")[UNIT_COL].first()
                     if with_units else None)
    for key, idx in keys.groupby(keys, sort=False).groups.items():
        if key in own.index:
            pred.loc[idx] = float(own[key])
            trace.loc[idx, list(COLUMNS)] = [OWN, f"moyenne de {int(lv.set_index('key').loc[key, 'n_obs'])} jour(s) "
                                             f"observé(s) sur les {WINDOW_DAYS} derniers jours de la série", motif]
            continue
        others = pd.Series(dtype=float)
        unit_motif = None
        if len(series_cols) > 1:
            prod = sub.loc[idx[0], product_col]
            cand = ok[(ok[product_col] == prod) & (ok["key"] != key)]
            if with_units:
                u = (units.get(key) if units is not None
                     else sub.loc[idx[0], UNIT_COL] if UNIT_COL in sub.columns else None)
                if not _known(u):
                    u = hist_unit.get(key) if hist_unit is not None else None
                if not _known(u):
                    cand = cand.iloc[0:0]
                    unit_motif = "unité du produit inconnue : aucun emprunt à une série d'unité déclarée"
                else:
                    n_all = len(cand)
                    cand = cand[cand[UNIT_COL].astype(str) == str(u)] if UNIT_COL in cand.columns else cand.iloc[0:0]
                    if n_all and not len(cand):
                        unit_motif = f"même produit vendu dans une autre unité que « {u} » : jamais emprunté"
            others = cand["level"]
        if len(others):
            pred.loc[idx] = float(np.median(others.to_numpy(float)))
            trace.loc[idx, list(COLUMNS)] = [SAME_PRODUCT, f"médiane des niveaux récents de {len(others)} série(s) du "
                                             "même produit dans d'autres magasins", motif]
            continue
        trace.loc[idx, list(COLUMNS)] = [ABSTAIN, None, motif + " ; " + (unit_motif or (
            f"aucune série du même produit avec au moins {MIN_OBSERVED} jours observés sur les {WINDOW_DAYS} "
            "derniers jours"))]
    return pred, trace


def counts(trace: pd.DataFrame) -> dict:
    vc = trace["fallback_method"].value_counts()
    return {**{m: int(vc.get(m, 0)) for m in METHODS}, **{str(k): int(v) for k, v in vc.items()}}
