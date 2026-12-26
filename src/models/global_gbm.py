"""Modèle global LightGBM « à l'origine » (stratégie directe multi-horizon).

Pour une origine o (dernier jour connu) et un horizon h = 1..H, la ligne d'apprentissage
décrit ce que l'on sait au soir du jour o, et la cible est la vente du jour t = o + h :

- passé récent de la série : ventes des 7 derniers jours (l0..l6), moyennes sur 7 à 364
  jours, écart-type, part de jours sans vente, jours depuis la dernière vente, ancienneté ;
- mêmes jours de semaine que t, les 1re à 8e semaines observables avant l'origine
  (t - 7k <= o avec k >= ⌈h/7⌉ : identique à « 1 à 8 semaines avant t » pour h <= 7) ;
- contexte : niveau et tendance du produit (tous magasins), niveau du magasin, poids de la
  série dans son produit, profil de jour de semaine du magasin et de l'ensemble ;
- calendrier du jour t (jour de semaine, du mois, mois, fériés, événements) et h ;
- variables connues à l'avance (`known_future`) : valeur au jour t SEULEMENT si elle est
  planifiée ; une variable « reportée » (`carried_forward`, ex. prix tiré des tickets de
  caisse) n'est lue qu'au jour o — sa valeur future n'est pas connue au moment de prévoir.
  M04-L02 (ML-02) : le prix est toujours reporté (`availability.carried_columns`), comme au
  backtest et en production ; un modèle antérieur garde la règle de son entraînement.

Toute variable d'historique n'utilise que les ventes <= o : aucune fuite possible, quel que
soit h (vérifié pour h = 7, 14, 28, 90 : tests/module04/test_m04_l04_features.py). Contrat versionné des
caractéristiques : `src/features/contract.py` (version 2 depuis M04-L04 ; un modèle enregistré avant L04 garde
la version 1, relue telle quelle). Contrairement à l'ancien modèle (`gbm.py`, ventes <= t - 7 pour tous les jours), la
prévision de demain profite des ventes d'aujourd'hui.

Validé sur Favorita (13 origines de validation, mêmes lignes) : WAPE 0,158 contre 0,163
(ETS) et 0,172 (ancien LightGBM). Objectif Tweedie (comptages avec beaucoup de zéros).
Early stopping sur les `inner_holdout_days` derniers jours du TRAIN uniquement.
"""
from __future__ import annotations

import math
import os
import time
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.features.build import FeatureSpec
from src.models.base import Forecaster
from src.forecasting import fallback as fb
from src.data.keys import ambiguity_message, ambiguous_keys, join_key
from src.features import contract
from src.forecasting.availability import carried_columns

# Paramètres re-qualifiés en M04-L06 sur la validation de DÉVELOPPEMENT (bloc de sélection, D-M04-50) : seul
# `min_child_samples` change (100 → 300 : meilleur sur chaque graine, écart entre graines 5,1 % → 0,2 %) ; les autres
# valeurs héritées sont déclarées « non inférieures » ou leurs alternatives « moins bonnes »
# (docs/module_04/RAPPORT_L06.md). Aucune mesure sur test-dev ni sur le jeu final.
DEFAULT_PARAMS: Dict[str, Any] = {
    "objective": "tweedie", "tweedie_variance_power": 1.2, "n_estimators": 3000, "learning_rate": 0.05,
    "num_leaves": 127, "min_child_samples": 300, "subsample": 0.8, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 1.0,
}
MAX_ROWS = 2_500_000          # lignes d'apprentissage visées (le pas entre origines s'adapte)
WINDOWS = (7, 14, 28, 56, 112, 364)
YEAR = 364                    # 52 semaines : même jour de la semaine l'an dernier
YEARLY_MIN_DAYS = 2 * 365     # « an dernier » : seulement avec au moins 2 ans d'historique d'entraînement
# Version du contrat de caractéristiques des NOUVEAUX modèles (M04-L04). Un modèle sérialisé sans `feature_version`
# est un modèle de la version 1 : ses caractéristiques sont recalculées exactement comme à son entraînement.
FEATURE_VERSION = 2
# Cible relative au niveau récent de chaque série. Choisie à l'origine sur « validation ET test » (ML-01) ;
# re-décidée en M04-L06 sur la seule validation de développement (D-M04-48) : la cible absolue (False) et
# "auto" (qui choisit l'absolue sur la réserve) sont moins bonnes (weekly_WAPE moyen des 2 graines 0,1138 contre
# 0,1061, nouveaux produits +67 %) → True conservé.
SCALING = True                # True, False ou "auto"
# M04-L06 : lignes d'apprentissage — variables planifiables des jours prévus lues comme réalisées (« realise »,
# plan parfait rétrospectif, D-M04-37), toutes à 0 déclaré (« sans_plan ») ou une origine sur deux (« mixte »).
# La réserve d'arrêt anticipé est toujours « sans plan » (ML-24). M04-L06 (D-M04-51) : les trois stratégies sont
# équivalentes à ±2 % sans plan ; « realise » est conservé car c'est la seule qui exploite pleinement un plan connu
# (promotions, scénario oracle : −20 % d'erreur contre 0 % pour « sans_plan »).
PROMO_STRATEGIES = ("realise", "sans_plan", "mixte")
PROMO_TRAINING = "realise"
EARLY_STOPPING_ROUNDS = 100
MIN_LEVEL = 0.1               # niveau plancher (ventes / jour) pour la mise à l'échelle
# variables exprimées en ventes de la série : divisées par son niveau récent quand on met à l'échelle
LEVEL_COLS = (["l%d" % k for k in range(7)] + ["m%d" % w for w in WINDOWS]
              + ["sd28", "nz_mean56", "wd1", "wd2", "wd3", "wd4", "wd8", "wd_mean4", "ly7", "ly28", "ly_o28"])


def _wmean(C: np.ndarray, CN: np.ndarray, a: int, b: int) -> np.ndarray:
    """Moyenne par jour observé sur [a, b] (sommes cumulées C, effectifs CN) ; NaN si aucun jour observé."""
    a = max(a, 0)
    s = C[..., b + 1] - C[..., a]
    n = CN[..., b + 1] - CN[..., a]
    return np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)


def _ratio(num, den) -> np.ndarray:
    """num / den ; NaN si le dénominateur est nul ou indéfini (ML-22 : jamais d'epsilon ni d'infini)."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    ok = np.isfinite(den) & (den != 0)
    return np.where(ok, num / np.where(ok, den, 1.0), np.nan)


def _nanmean_rows(a: np.ndarray) -> np.ndarray:
    cnt = (~np.isnan(a)).sum(-1)
    return np.where(cnt > 0, np.nansum(a, -1) / np.maximum(cnt, 1), np.nan)


def _weekday_days(o: int, h: int) -> List[int]:
    """Les 8 mêmes jours de semaine que t = o + h observables à l'origine : t - 7k, k = ⌈h/7⌉ … ⌈h/7⌉ + 7
    (ML-20). Pour h <= 7 : t - 7 … t - 56, comme avant L04."""
    k0 = -(-h // 7)
    return [o + h - 7 * k for k in range(k0, k0 + 8) if o + h - 7 * k >= 0]


def _carried(spec: FeatureSpec) -> List[str]:
    """Règle antérieure à L02 (modèles enregistrés sans `carried`) : seules les colonnes déclarées."""
    return [c for c in getattr(spec, "carried_forward", []) if c in spec.known_future]


class _Panel:
    """Données en matrices (séries × jours) : calculs vectorisés et sans fuite par origine."""

    def __init__(self, df: pd.DataFrame, spec: FeatureSpec, keys: List[str], end: pd.Timestamp,
                 store_of: Dict[str, str], product_of: Dict[str, str], version: int = FEATURE_VERSION):
        s = spec
        self.version = version
        self.cache: Dict[str, Any] = {}
        self.keys = keys
        self.start = df[s.date_col].min()
        self.dates = pd.date_range(self.start, end, freq="D")
        S, D = len(keys), len(self.dates)
        kidx = {k: i for i, k in enumerate(keys)}
        key = join_key(df, s.series_cols)
        ok = key.isin(kidx).to_numpy()
        si = key[ok].map(kidx).to_numpy()
        di = (df.loc[ok, s.date_col] - self.start).dt.days.to_numpy()

        def wide(col, fill=np.nan):
            a = np.full((S, D), fill, np.float64)
            a[si, di] = pd.to_numeric(df.loc[ok, col], errors="coerce").to_numpy(float)
            return a

        self.Y = wide(s.target)
        present = np.zeros((S, D), bool)
        present[si, di] = True
        self.started = np.maximum.accumulate(present, axis=1)
        self.cov = {}
        for c in s.known_future:
            if c in df:
                a = wide(c)
                if c == "price":
                    self.cov[c] = pd.DataFrame(a).ffill(axis=1).to_numpy()     # report du passé seulement
                else:   # v1 : inconnu = 0 ; v2 : inconnu reste inconnu (NaN), jamais une valeur nulle
                    self.cov[c] = np.nan_to_num(a) if version < 2 else a
        Y0 = np.nan_to_num(self.Y)
        N0 = (~np.isnan(self.Y)).astype(float)
        z = np.zeros((S, 1))
        self.C = np.concatenate([z, np.cumsum(Y0, 1)], 1)
        self.CN = np.concatenate([z, np.cumsum(N0, 1)], 1)
        self.C2 = np.concatenate([z, np.cumsum(Y0 ** 2, 1)], 1)
        self.CZ = np.concatenate([z, np.cumsum((self.Y == 0).astype(float), 1)], 1)
        self.last_sale = np.maximum.accumulate(np.where(Y0 > 0, np.arange(D)[None, :], -10 ** 6), axis=1)
        stores = np.array([store_of[k] for k in keys], dtype=object)
        prods = np.array([product_of[k] for k in keys], dtype=object)
        self.store_names, self.product_names = stores, prods       # ML-23 : identifiants lus dans les colonnes
        _, self.st_idx = np.unique(stores, return_inverse=True)
        _, self.pr_idx = np.unique(prods, return_inverse=True)
        YS = np.zeros((self.st_idx.max() + 1, D))
        np.add.at(YS, self.st_idx, Y0)
        YP = np.zeros((self.pr_idx.max() + 1, D))
        np.add.at(YP, self.pr_idx, Y0)
        self.YS, self.TOT = YS, Y0.sum(0)
        self.CS = np.concatenate([np.zeros((len(YS), 1)), np.cumsum(YS, 1)], 1)
        self.CT = np.concatenate([[0.0], np.cumsum(self.TOT)])
        self.CP = np.concatenate([np.zeros((len(YP), 1)), np.cumsum(YP, 1)], 1)
        if version >= 2:   # ML-21 : effectifs de séries-jours observées par magasin, produit, espace
            NS = np.zeros_like(YS)
            np.add.at(NS, self.st_idx, N0)
            NP = np.zeros_like(YP)
            np.add.at(NP, self.pr_idx, N0)
            NT = N0.sum(0)
            self.CSN = np.concatenate([np.zeros((len(NS), 1)), np.cumsum(NS, 1)], 1)
            self.CPN = np.concatenate([np.zeros((len(NP), 1)), np.cumsum(NP, 1)], 1)
            self.CTN = np.concatenate([[0.0], np.cumsum(NT)])
            self.SD = _ratio(YS, NS)          # vente moyenne par série-jour observée, par magasin et par jour
            self.TD = _ratio(self.TOT, NT)    # idem pour l'espace

    def window_mean(self, C: np.ndarray, CN: Optional[np.ndarray], a: int, b: int) -> np.ndarray:
        """Moyenne sur les jours [a, b] (bornés au début des données) ; NaN si la fenêtre est vide."""
        D = C.shape[-1] - 1
        a, b = max(a, 0), min(b, D - 1)
        if b < a:
            return np.full(C.shape[:-1], np.nan)
        s = C[..., b + 1] - C[..., a]
        n = (CN[..., b + 1] - CN[..., a]) if CN is not None else np.full(C.shape[:-1], float(b - a + 1))
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / np.maximum(n, 1), np.nan)

    def idx(self, d: pd.Timestamp) -> int:
        return int((pd.Timestamp(d) - self.start).days)

    def aggregates(self, o: int, hmax: int = 7) -> Dict[str, np.ndarray]:
        """Contexte produit / magasin / espace connu au jour o (par série, puis par jour de semaine, h = 1 … hmax).
        Version 2 (L04) : moyennes par série-jour OBSERVÉE (ML-21), dénominateur nul → NaN (ML-22), profils de jour
        de semaine bornés à l'origine pour tout h (ML-04, ML-20)."""
        if self.version < 2:
            return self._aggregates_v1(o)
        a28, a7 = max(o - 27, 0), max(o - 6, 0)
        pm28, pm7 = _wmean(self.CP, self.CPN, a28, o), _wmean(self.CP, self.CPN, a7, o)
        sm28 = _wmean(self.CS, self.CSN, a28, o)
        out = {"prod_m28": pm28[self.pr_idx], "store_m28": sm28[self.st_idx],
               "prod_trend": _ratio(pm7, pm28)[self.pr_idx]}
        tot56 = _wmean(self.CT, self.CTN, max(o - 55, 0), o)
        for h in range(1, max(7, hmax) + 1):
            wk = _weekday_days(o, h)
            sd = _nanmean_rows(self.SD[:, wk]) if wk else np.full(len(sm28), np.nan)
            td = _nanmean_rows(self.TD[wk]) if wk else np.nan
            out[f"store_dow_{h}"] = _ratio(sd, sm28)[self.st_idx]
            out[f"tot_dow_{h}"] = np.full(len(self.keys), float(_ratio(td, tot56)))
        return out

    def _aggregates_v1(self, o: int) -> Dict[str, np.ndarray]:
        """Modèles d'avant L04 (contrat v1) : inchangé, pour des prévisions identiques à leur entraînement."""
        n28, n7 = min(28, o + 1), min(7, o + 1)
        pm28 = (self.CP[:, o + 1] - self.CP[:, o + 1 - n28]) / n28
        pm7 = (self.CP[:, o + 1] - self.CP[:, o + 1 - n7]) / n7
        sm28 = (self.CS[:, o + 1] - self.CS[:, o + 1 - n28]) / n28
        out = {"prod_m28": pm28[self.pr_idx], "store_m28": sm28[self.st_idx]}
        with np.errstate(invalid="ignore", divide="ignore"):
            out["prod_trend"] = (pm7 / pm28)[self.pr_idx]
        tot56 = max(self.TOT[max(o - 55, 0):o + 1].mean(), 1e-6)
        for h in range(1, 8):
            wk = [o + h - 7 * k for k in range(1, 9) if o + h - 7 * k >= 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                out[f"store_dow_{h}"] = (self.YS[:, wk].mean(1) / np.maximum(sm28, 1e-6))[self.st_idx]
            out[f"tot_dow_{h}"] = np.full(len(self.keys), self.TOT[wk].mean() / tot56)
        return out


class GlobalGBMForecaster(Forecaster):
    name = "lightgbm"
    uses_planned_variables = True
    recursive_beyond_horizon = True

    def __init__(self, spec: FeatureSpec, params: Dict[str, Any] | None = None, seed: int = 42,
                 inner_holdout_days: int = 56):
        params = dict(params or {})
        super().__init__(spec, params, seed)
        # anciennes configurations : {"params": {...}, "grid": {...}} ; la grille n'est plus utilisée
        self.lgb_params = {**DEFAULT_PARAMS, **dict(params.get("params", {}))}
        self.n_jobs = int(params.get("n_jobs", min(8, os.cpu_count() or 1)))
        self.inner_holdout_days = inner_holdout_days
        self.best_iteration: Optional[int] = None
        self.model = None
        self.columns: List[str] = []
        self.categorical: List[str] = []
        self.stores: Dict[str, int] = {}
        self.products: Dict[str, int] = {}
        self.cached: Optional[Dict[str, Any]] = None
        self.info: Dict[str, Any] = {}
        self.yearly = False           # variables « an dernier » (décidé à l'apprentissage)
        self.ly_ref: Optional[Dict[str, Any]] = None
        self.scaled = False           # cible relative au niveau récent de la série (décidé à l'apprentissage)
        self.carried = carried_columns(spec)   # M04-L02 : variables lues à l'origine seulement
        self.feature_version = FEATURE_VERSION  # M04-L04 : contrat des caractéristiques (absent = version 1)
        # M04-L06 : stratégie d'apprentissage des variables planifiables (promotions) et patience de l'arrêt anticipé
        self.promo_training = str(params.get("promo_training", PROMO_TRAINING))
        if self.promo_training not in PROMO_STRATEGIES:
            raise ValueError(f"promo_training inconnu : {self.promo_training} (attendu : {PROMO_STRATEGIES})")
        self.early_stopping_rounds = int(params.get("early_stopping_rounds", EARLY_STOPPING_ROUNDS))

    def _fv(self) -> int:
        return int(getattr(self, "feature_version", 1))

    def _carried_cols(self) -> List[str]:
        c = getattr(self, "carried", None)    # absent des modèles d'avant L02
        return list(c) if c is not None else _carried(self.spec)

    # ------------------------------------------------------------------ variables
    @staticmethod
    def _level(X: pd.DataFrame) -> np.ndarray:
        """Niveau récent de la série au jour o : moyenne 56 jours (sinon 28, 7), plancher MIN_LEVEL."""
        lvl = X["m56"].fillna(X["m28"]).fillna(X["m7"]).fillna(1.0).to_numpy(float)
        return np.maximum(lvl, MIN_LEVEL)

    def _to_relative(self, X: pd.DataFrame, inplace: bool = False) -> tuple:
        """Mise à l'échelle (Montero-Manso & Hyndman 2021, modèles globaux) : ventes passées et
        cible divisées par le niveau récent de la série. Les arbres apprennent des formes
        (saison, promotion, jour de semaine) communes à toutes les tailles de séries et suivent
        un niveau jamais vu à l'apprentissage, qu'ils ne savent pas extrapoler sinon. Le niveau
        reste une variable (`level`) : petites et grosses séries ne se comportent pas pareil.
        `inplace` : évite une copie de la matrice d'apprentissage (millions de lignes)."""
        lvl = self._level(X)
        if not inplace:
            X = X.copy()
        for c in LEVEL_COLS:
            if c in X:
                X[c] = (X[c].to_numpy(float) / lvl).astype(np.float32)
        X["level"] = lvl.astype(np.float32)
        return X, lvl

    def _ids(self, df: pd.DataFrame):
        s = self.spec
        u = df[s.series_cols].drop_duplicates()
        key = join_key(u, s.series_cols)
        amb = ambiguous_keys(u, s.series_cols)
        if amb:   # ML-23 : deux séries distinctes, une même clé « a / b » : refus, jamais de fusion
            raise ValueError(ambiguity_message(amb, s.series_cols))
        store_of = dict(zip(key, u[s.series_cols[0]].astype(str)))
        product_of = dict(zip(key, u[s.series_cols[-1]].astype(str)))
        return sorted(set(key)), store_of, product_of

    def _features(self, P: _Panel, o: int, hs, agg: Dict[str, np.ndarray]) -> pd.DataFrame:
        """Caractéristiques des jours o + h (h dans `hs`) vues depuis l'origine o : une ligne par (h, série)."""
        return pd.DataFrame(self._feature_arrays(P, o, hs, agg), copy=False)

    def _id_codes(self, P: _Panel):
        if "ids" not in P.cache:
            if self._fv() >= 2:     # ML-23 : codes lus dans les colonnes, jamais par découpage de la clé
                st, pr = pd.Series(P.store_names), pd.Series(P.product_names)
            else:                   # v1 : règle de l'entraînement de ces modèles
                st = pd.Series([k.split(" / ")[0] for k in P.keys])
                pr = pd.Series([k.split(" / ", 1)[-1] for k in P.keys])
            P.cache["ids"] = (st.map(self.stores).fillna(-1).to_numpy(), pr.map(self.products).fillna(-1).to_numpy())
        return P.cache["ids"]

    def _feature_arrays(self, P: _Panel, o: int, hs, agg: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Colonnes float32 empilées par horizon (h1 : toutes les séries, puis h2 …). Ne lit que les jours <= o,
        sauf le calendrier et les variables planifiables du jour t (scénario d'information)."""
        s, S, v = self.spec, len(P.keys), self._fv()
        hs = list(hs)
        Y = P.Y
        base: Dict[str, np.ndarray] = {}
        for k in range(7):
            base[f"l{k}"] = Y[:, o - k] if o - k >= 0 else np.full(S, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            for w in WINDOWS:
                a = max(o + 1 - w, 0)
                n = P.CN[:, o + 1] - P.CN[:, a]
                base[f"m{w}"] = np.where(n > 0, (P.C[:, o + 1] - P.C[:, a]) / np.maximum(n, 1), np.nan)
            a = max(o - 27, 0)
            n28 = P.CN[:, o + 1] - P.CN[:, a]
            mean28 = (P.C[:, o + 1] - P.C[:, a]) / n28
            base["sd28"] = np.sqrt(np.maximum((P.C2[:, o + 1] - P.C2[:, a]) / n28 - mean28 ** 2, 0))
            base["zero28"] = (P.CZ[:, o + 1] - P.CZ[:, a]) / n28
            base["trend"] = base["m7"] / base["m56"]
            a56 = max(o - 55, 0)
            n56 = P.CN[:, o + 1] - P.CN[:, a56]
            nz = 1 - (P.CZ[:, o + 1] - P.CZ[:, a56]) / np.maximum(n56, 1)
            if v >= 2:   # ML-22 : aucune vente observée → moyenne des jours vendus indéfinie
                base["nz_mean56"] = _ratio(base["m56"], np.where(n56 > 0, nz, np.nan))
                base["share_prod"] = _ratio(base["m28"], agg["prod_m28"])
            else:
                base["nz_mean56"] = base["m56"] / np.maximum(nz, 1e-3)
                base["share_prod"] = base["m28"] / agg["prod_m28"]
        base["since_sale"] = np.minimum(o - P.last_sale[:, o], 400).astype(float)
        base["age"] = P.CN[:, o + 1]
        base["prod_m28"], base["store_m28"], base["prod_trend"] = agg["prod_m28"], agg["store_m28"], agg["prod_trend"]
        base["store"], base["product"] = self._id_codes(P)
        carried = self._carried_cols()
        for c, a in P.cov.items():
            if c == "price":
                with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)   # série sans aucun prix connu
                    med = np.nanmedian(a[:, max(o - 55, 0):o + 1], 1)
                    base["price_o_rel"] = _ratio(a[:, o], med) if v >= 2 else a[:, o] / med
            elif v >= 2:   # promotions passées inconnues : NaN, jamais 0
                base[f"{c}_hist28"] = _nanmean_rows(a[:, max(o - 27, 0):o + 1])
                if c not in carried:
                    nxt = a[:, o + 1:o + 1 + s.horizon]
                    base[f"{c}_next"] = (np.where((~np.isnan(nxt)).any(1), np.nansum(nxt, 1), np.nan)
                                         if nxt.shape[1] else np.zeros(S))
            else:
                base[f"{c}_hist28"] = a[:, max(o - 27, 0):o + 1].mean(1)
                if c not in carried:
                    base[f"{c}_next"] = a[:, o + 1:o + 1 + s.horizon].sum(1) if o + 1 < a.shape[1] else np.zeros(S)
        if "cal" not in P.cache:
            P.cache["cal"] = self._calendar(P)
        flags = P.cache["cal"]
        per_h: List[Dict[str, np.ndarray]] = []
        for h in hs:
            t = o + h
            f: Dict[str, np.ndarray] = {"h": np.full(S, h, float)}
            k0 = -(-h // 7)          # ML-20 : t − 7k <= o pour tout h (k0 = 1 si h <= 7, comme avant L04)
            for k in (1, 2, 3, 4, 8):
                d = t - 7 * (k0 + k - 1)
                f[f"wd{k}"] = Y[:, d] if d >= 0 else np.full(S, np.nan)
            with np.errstate(invalid="ignore"):
                stack = np.stack([f["wd1"], f["wd2"], f["wd3"], f["wd4"]])
                cnt = (~np.isnan(stack)).sum(0)
                f["wd_mean4"] = np.where(cnt > 0, np.nansum(stack, 0) / np.maximum(cnt, 1), np.nan)
            f["store_dow_ratio"] = agg[f"store_dow_{h}"]
            f["tot_dow_ratio"] = agg[f"tot_dow_{h}"]
            d = P.dates[t]
            f["dow"] = np.full(S, d.dayofweek, float)
            f["dom"] = np.full(S, d.day, float)
            f["month"] = np.full(S, d.month, float)
            f["month_end"] = np.full(S, float(d.is_month_end))
            for name, val in flags.items():
                f[name] = np.full(S, float(val[t]))
            if getattr(self, "yearly", False):       # absent des modèles d'avant
                f.update(self._last_year(P, o, t))
            for c, a in P.cov.items():
                if c in carried:
                    continue
                if c == "price":
                    with np.errstate(invalid="ignore", divide="ignore"):
                        f["price_t_rel"] = _ratio(a[:, t], a[:, o]) if v >= 2 else a[:, t] / a[:, o]
                else:
                    f[f"{c}_t"] = a[:, t]
            per_h.append(f)
        # float32 : deux fois moins de mémoire (millions de lignes) ; LightGBM découpe de toute façon chaque
        # variable en au plus 255 intervalles. Ordre des colonnes : celui d'avant L04 (base, puis par horizon).
        nh = len(hs)
        out = {k: np.tile(np.asarray(a, np.float32), nh) for k, a in base.items()}
        for k in per_h[0]:
            out[k] = np.concatenate([np.asarray(f[k], np.float32) for f in per_h])
        return out

    def _last_year(self, P: _Panel, o: int, t: int) -> Dict[str, np.ndarray]:
        """Même période l'an dernier, sans fuite : jours <= t - 351 < o (horizon < 351 jours).

        - ly7 / ly28 : ventes de la série autour du même jour l'an dernier (centré) ;
        - ly_o28 : niveau de la série au moment équivalent à l'origine, l'an dernier ;
        - ly_ratio_tot / ly_ratio_store : évolution l'an dernier entre ce moment et le jour visé,
          pour l'entreprise et pour le magasin. Annonce les montées saisonnières (fêtes, soldes,
          été) que les ventes des dernières semaines ne laissent pas prévoir. Calculées sur des
          totaux : une série à 2 ventes par jour est trop bruitée pour mesurer une saison.
          Version 2 (L04) : par série-jour observée (un jour inconnu n'est pas une vente nulle).

        Les totaux viennent des données d'apprentissage (`ly_ref`) : prévoir une seule série
        (simulation) donne les mêmes rapports que dans le panel complet."""
        m = P.window_mean
        v2 = self._fv() >= 2
        out = {"ly7": m(P.C, P.CN, t - YEAR - 3, t - YEAR + 3),
               "ly28": m(P.C, P.CN, t - YEAR - 14, t - YEAR + 13),
               "ly_o28": m(P.C, P.CN, o - YEAR - 27, o - YEAR)}
        CT, CS, off, rows = P.CT, P.CS, 0, P.st_idx
        CTN, CSN = (P.CTN, P.CSN) if v2 else (None, None)
        ref = getattr(self, "ly_ref", None)
        if ref is not None and (not v2 or "CTN" in ref):
            roff = int((P.start - ref["start"]).days)
            if 0 <= t - YEAR + 3 + roff < ref["CT"].shape[0] - 1 and o - YEAR - 27 + roff >= -27:
                if "ly_rows" not in P.cache:
                    pos = {st: i for i, st in enumerate(ref["stores"])}
                    names = P.store_names if v2 else [k.split(" / ")[0] for k in P.keys]
                    P.cache["ly_rows"] = np.array([pos.get(n, -1) for n in names])
                CT, CS, off, rows = ref["CT"], ref["CS"], roff, P.cache["ly_rows"]
                if v2:
                    CTN, CSN = ref["CTN"], ref["CSN"]
        a1, b1, a0, b0 = t - YEAR - 3 + off, t - YEAR + 3 + off, o - YEAR - 27 + off, o - YEAR + off
        with np.errstate(invalid="ignore", divide="ignore"):
            if v2:
                tot = float(_ratio(m(CT, CTN, a1, b1), m(CT, CTN, a0, b0)))
                st = _ratio(m(CS, CSN, a1, b1), m(CS, CSN, a0, b0))
            else:
                tot = m(CT, None, a1, b1) / m(CT, None, a0, b0)
                st = m(CS, None, a1, b1) / m(CS, None, a0, b0)
        st = np.where(rows >= 0, st[np.maximum(rows, 0)], np.nan)
        out["ly_ratio_tot"] = np.full(len(P.keys), np.clip(tot, 0.1, 10) if np.isfinite(tot) else np.nan)
        out["ly_ratio_store"] = np.where(np.isfinite(st), np.clip(st, 0.1, 10), np.nan)
        return out

    def _calendar(self, P: _Panel) -> Dict[str, np.ndarray]:
        if not getattr(self.spec, "calendar_events", False):
            return {}
        from src.features.calendar import calendar_flags, event_flags
        country = getattr(self.spec, "holiday_country", "FR")
        cal = calendar_flags(pd.Series(P.dates), country)
        return {n: np.asarray(cal[n], float) for n in event_flags(country)}

    # ------------------------------------------------------------------ apprentissage
    def _planned_cols(self) -> List[str]:
        return [c for c in self.spec.known_future if c != "price" and c not in self._carried_cols()]

    def _design(self, P: _Panel, origins: List[int], last_target: int, groups: bool = False,
                sans_plan: bool = False, training: bool = False):
        """Lignes (origine, série, h) et cibles ; `groups` : identifiant (origine, série) de chaque
        ligne, pour mesurer l'erreur sur le total de la semaine prévue.
        `sans_plan` (réserve interne, ML-24) : variables planifiables des jours prévus = 0 déclaré, comme la
        sélection et la production sans plan ; l'apprentissage garde les valeurs réalisées (« plan parfait »).
        Matrice remplie en place (une seule allocation, pas de concaténation de copies)."""
        H = self.spec.horizon
        S = len(P.keys)
        hs = range(1, H + 1)
        plan = []
        for o in origins:
            t = np.repeat(np.arange(o + 1, o + H + 1), S)
            s = np.tile(np.arange(S), H)
            inside = t < P.Y.shape[1]
            y = np.full(len(t), np.nan)
            y[inside] = P.Y[s[inside], t[inside]]
            keep = ~np.isnan(y) & (t <= last_target) & P.started[s, o]
            if keep.any():
                plan.append((o, keep, y[keep], o * S + s[keep]))
        n = sum(int(k.sum()) for _, k, _, _ in plan)
        if not n:
            out = pd.DataFrame(columns=self.columns), np.array([])
            return (*out, np.array([], int)) if groups else out
        cols: Optional[Dict[str, np.ndarray]] = None
        pos = 0
        strategy = getattr(self, "promo_training", "realise") if training else "realise"
        planned = [f"{c}_{x}" for c in self._planned_cols() for x in ("t", "next")]
        for i, (o, keep, _, _) in enumerate(plan):
            agg = P.aggregates(o, H)
            f = self._feature_arrays(P, o, hs, agg)
            if cols is None:
                cols = {k: np.empty(n, np.float32) for k in f}
            k = int(keep.sum())
            for name, a in f.items():
                cols[name][pos:pos + k] = a[keep]
            if strategy == "sans_plan" or (strategy == "mixte" and i % 2 == 1):
                for name in planned:
                    if name in cols:
                        cols[name][pos:pos + k] = 0.0
            pos += k
        if sans_plan:
            for c in self._planned_cols():
                for name in (f"{c}_t", f"{c}_next"):
                    if name in cols:
                        cols[name][:] = 0.0
        X = pd.DataFrame(cols, copy=False)
        y = np.concatenate([p[2] for p in plan])
        return (X, y, np.concatenate([p[3] for p in plan])) if groups else (X, y)

    def _origin_step(self, end: int, warm: int, n_series: int) -> int:
        """Pas entre origines d'apprentissage pour viser MAX_ROWS lignes. h <= 7 (et modèles v1) : au plus 7,
        comme avant L04. h > 7 : pas libre (la matrice grandit avec H), jamais multiple de 7 (sinon toutes les
        origines tombent le même jour de semaine)."""
        H = self.spec.horizon
        possible = max(1, end - H + 1 - warm)
        raw = max(1, math.ceil(possible * n_series * H / MAX_ROWS))
        if self._fv() < 2 or H <= 7:
            return int(min(7, raw))
        return int(raw + 1 if raw > 1 and raw % 7 == 0 else raw)

    def _estimator(self, n_estimators: int):
        from lightgbm import LGBMRegressor
        p = {**self.lgb_params, "n_estimators": int(n_estimators)}
        return LGBMRegressor(**p, random_state=self.seed, deterministic=True, force_row_wise=True,
                             n_jobs=self.n_jobs, verbosity=-1)

    def _trial(self, Xtr, ytr, Xho, yho, gho, scaled: bool):
        """Apprentissage avec early stopping sur la réserve : (nombre d'arbres, WAPE hebdomadaire de
        la réserve — même critère que la sélection des modèles : au jour le jour, la WAPE récompense
        les prévisions trop basses quand les ventes sont irrégulières).
        Mise à l'échelle : cible y / niveau, poids = niveau (la perte reste en unités vendues)."""
        import lightgbm as lgb
        wtr = who = None
        lho = np.ones(len(yho))
        if scaled:   # dernier essai (variants = [False, True]) : les matrices peuvent être modifiées sur place
            Xtr, wtr = self._to_relative(Xtr, inplace=True)
            Xho, lho = self._to_relative(Xho, inplace=True)
            ytr, yho_fit, who = ytr / wtr, yho / lho, lho
        else:
            yho_fit = yho
        from src.models.lgb_compat import eval_kwargs
        est = self._estimator(self.lgb_params["n_estimators"])
        est.fit(Xtr, ytr, sample_weight=wtr, **eval_kwargs(est, Xho, yho_fit, who if scaled else None),
                categorical_feature=self.categorical,
                callbacks=[lgb.early_stopping(int(getattr(self, "early_stopping_rounds", 100)), verbose=False)])
        best = max(int(est.best_iteration_ or self.lgb_params["n_estimators"]), 1)
        pred = np.clip(est.predict(Xho, num_iteration=best), 0, None) * lho
        _, g = np.unique(gho, return_inverse=True)
        wy, wp = np.bincount(g, yho), np.bincount(g, pred)
        return best, float(np.abs(wp - wy).sum() / wy.sum())

    def fit(self, train: pd.DataFrame) -> "GlobalGBMForecaster":
        t0 = time.time()
        s, H, v = self.spec, self.spec.horizon, self._fv()
        train = train.dropna(subset=[s.date_col])
        keys, store_of, product_of = self._ids(train)
        self.stores = {v_: i for i, v_ in enumerate(sorted(set(store_of.values())))}
        self.products = {v_: i for i, v_ in enumerate(sorted(set(product_of.values())))}
        P = _Panel(train, s, keys, train[s.date_col].max(), store_of, product_of, version=v)
        end = len(P.dates) - 1
        if self.best_iteration is None:       # décidé une fois ; un ré-apprentissage garde les mêmes variables
            self.yearly = len(P.dates) >= YEARLY_MIN_DAYS
        warm = min(120, max(28, end // 3))
        step = self._origin_step(end, warm, len(keys))
        self.categorical = [c for c, n in (("store", len(self.stores)), ("product", len(self.products))) if n <= 200]
        if self.best_iteration is None:
            # v2 : réserve au moins égale à l'horizon (sinon aucune origine de réserve pour h > 56)
            cut = end - (self.inner_holdout_days if v < 2 else max(self.inner_holdout_days, H))
            tr = list(range(warm, cut - H + 1, step))
            ho = list(range(cut, end - H + 1, step))
            Xtr, ytr = self._design(P, tr, cut, training=True)
            Xho, yho, gho = self._design(P, ho, end, groups=True, sans_plan=v >= 2)
            mode = self.params.get("scaling", SCALING)
            if len(Xtr) and len(Xho) and yho.sum() > 0:
                # "auto" : les deux formulations sont essayées sur la même réserve (fin du TRAIN) et la
                # meilleure est gardée ; validation et test n'interviennent pas dans ce choix
                variants = [False, True] if mode == "auto" else [bool(mode)]
                trials = {v_: self._trial(Xtr, ytr, Xho, yho, gho, v_) for v_ in variants}   # dans cet ordre
                del Xtr, Xho
                self.scaled = min(trials, key=lambda v_: trials[v_][1])
                self.best_iteration, wape = trials[self.scaled]
                self.info["holdout_weekly_WAPE"] = wape
                if len(trials) > 1:
                    self.info["holdout_weekly_WAPE_by_scaling"] = {
                        ("relative" if v_ else "absolue"): w for v_, (_, w) in trials.items()}
            else:   # historique trop court pour une réserve : nombre d'arbres prudent, sans mise à l'échelle
                self.scaled = mode is True
                self.best_iteration = min(300, int(self.lgb_params["n_estimators"]))
        X, y = self._design(P, list(range(warm, end - H + 1, step)), end, training=True)
        w = None
        if getattr(self, "scaled", False):       # absent des modèles enregistrés avant
            X, lvl = self._to_relative(X, inplace=True)
            y, w = y / lvl, lvl
        self.columns = list(X.columns)
        if v >= 2:
            contract.check_columns(self.columns, self._calendar_names(), s.known_future)
        self.model = self._estimator(self.best_iteration)
        self.model.fit(X, y, sample_weight=w, categorical_feature=self.categorical)
        # contexte agrégé au dernier jour connu : sert quand on prévoit une seule série (simulation)
        self.cached = {"date": P.dates[end], "keys": keys, "agg": P.aggregates(end, H)}
        # totaux quotidiens (entreprise, magasins) pour les rapports « an dernier » d'une série seule
        ref = None
        if self.yearly:
            ref = {"start": P.start, "CT": P.CT, "CS": P.CS,
                   "stores": list(np.unique([store_of[k] for k in keys]))}
            if v >= 2:
                ref.update(CTN=P.CTN, CSN=P.CSN)
        self.ly_ref = ref
        self.trained_through = str(P.dates[end].date())
        self.info.update(rows=int(len(X)), origin_step=step, features=len(self.columns), yearly=self.yearly,
                         scaled=getattr(self, "scaled", False), seconds=round(time.time() - t0, 1))
        return self

    def _calendar_names(self) -> List[str]:
        if not getattr(self.spec, "calendar_events", False):
            return []
        from src.features.calendar import event_flags
        return list(event_flags(getattr(self.spec, "holiday_country", "FR")))

    def refit(self, train: pd.DataFrame) -> "GlobalGBMForecaster":
        """Même nombre d'arbres, ré-appris sur plus de données."""
        return self.fit(train)

    # ------------------------------------------------------------------ prévision
    def _inference(self, history: pd.DataFrame, future: pd.DataFrame):
        s = self.spec
        fut = future.copy()
        fut[s.target] = np.nan
        o_date = fut[s.date_col].min() - pd.Timedelta(days=1)
        hist = history[history[s.date_col] <= o_date]
        frame = pd.concat([hist, fut], ignore_index=True)
        keys, store_of, product_of = self._ids(frame)
        P = _Panel(frame, s, keys, fut[s.date_col].max(), store_of, product_of, version=self._fv())
        o = P.idx(o_date)
        hs = range(1, int((fut[s.date_col].max() - o_date).days) + 1)
        agg = P.aggregates(o, max(hs))
        c = self.cached
        if c is not None and pd.Timestamp(c["date"]) == o_date and len(set(keys)) < len(c["keys"]):
            # une seule série (ou quelques-unes) : contexte produit / magasin connu à l'entraînement
            pos = {k: i for i, k in enumerate(c["keys"])}
            ii = [pos.get(k) for k in keys]
            for name, arr in c["agg"].items():
                if name in agg:
                    agg[name] = np.array([arr[i] if i is not None else agg[name][j] for j, i in enumerate(ii)])
        X = self._features(P, o, hs, agg)
        return X, P, o, hs, keys

    def inference_features(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
        """Caractéristiques du chemin de prévision (avant mise à l'échelle) : contrôle de cohérence avec
        l'apprentissage (M04-L04)."""
        return self._inference(history, future)[0]

    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        s = self.spec
        X, P, o, hs, keys = self._inference(history, future)
        lvl = 1.0
        if getattr(self, "scaled", False):       # absent des modèles d'avant
            X, lvl = self._to_relative(X)
        pred = np.clip(self.model.predict(X[self.columns]), 0, None) * lvl
        t = np.repeat([o + h for h in hs], len(keys))
        si = np.tile(np.arange(len(keys)), len(hs))
        out = pd.Series(pred, index=pd.MultiIndex.from_arrays([np.array(keys)[si], P.dates[t]]))
        fkey = join_key(future, s.series_cols)
        idx = pd.MultiIndex.from_arrays([fkey, future[s.date_col]])
        res = pd.Series(out.reindex(idx).to_numpy(float), index=future.index)
        # M04-L05 (ML-05) : une série sans aucun jour observé avant l'origine n'a ni niveau ni historique propre ;
        # sa prévision vient d'un repli explicable (ou d'une abstention), jamais d'un 0 de complément.
        # M04-L08 (ML-28) : en prévision récursive, `observed_through` = vraie origine ; les jours prévus
        # réinjectés ensuite ne font pas d'une série sans historique une série observée.
        o_date = fb.origin_of(future, s.date_col)
        seen = getattr(self, "observed_through", None)
        o_obs = min(o_date, pd.Timestamp(seen)) if seen is not None else o_date
        past = history[(history[s.date_col] <= o_obs) & history[s.target].notna()]
        cold = ~fkey.isin(set(join_key(past, s.series_cols))).to_numpy()
        trace = fb.frame(future.index)
        if cold.any():
            rp, rt = fb.resolve(history, future, cold, s.series_cols, s.date_col,
                                s.target, "aucun jour observé pour cette série avant l'origine (modèle global sans "
                                "niveau propre)", origin=o_obs, units=getattr(self, "series_units", None))
            res = res.where(~cold, rp)
            trace.loc[cold] = rt.loc[cold].to_numpy()
        undeclared = res.isna().to_numpy() & (trace["fallback_method"] != fb.ABSTAIN).to_numpy()
        if undeclared.any():
            raise RuntimeError(f"lightgbm : {int(undeclared.sum())} prévision(s) manquante(s) non déclarée(s)")
        self.last_fallback = trace
        return res

    def describe(self) -> Dict[str, Any]:
        imp = None
        if self.model is not None:
            gain = self.model.booster_.feature_importance("gain")
            tot = float(gain.sum()) or 1.0
            imp = sorted(((n, round(100 * float(g) / tot, 2)) for n, g in zip(self.columns, gain)), key=lambda t: -t[1])
        fv = self._fv()
        return {"name": self.name, "design": "origine (direct multi-horizon)", "params": self.lgb_params,
                "best_iteration": self.best_iteration, "n_features": len(self.columns),
                "feature_importance": imp, "carried_forward": self._carried_cols(),
                "feature_contract": {"version": fv, "sha256": contract.fingerprint() if fv >= 2 else None},
                # M04-L06 : réglages d'apprentissage publiés (absents des modèles d'avant : valeurs d'alors)
                "training": {"seed": self.seed, "scaling": self.params.get("scaling", SCALING),
                             "scaled": getattr(self, "scaled", False),
                             "promo_training": getattr(self, "promo_training", "realise"),
                             "early_stopping_rounds": int(getattr(self, "early_stopping_rounds", 100)),
                             "calendar_events": bool(getattr(self.spec, "calendar_events", False)),
                             "holiday_country": getattr(self.spec, "holiday_country", None),
                             "inner_holdout_days": self.inner_holdout_days},
                "trained_through": getattr(self, "trained_through", None), **self.info}
