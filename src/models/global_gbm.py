"""Modèle global LightGBM « à l'origine » (stratégie directe multi-horizon).

Pour une origine o (dernier jour connu) et un horizon h = 1..H, la ligne d'apprentissage
décrit ce que l'on sait au soir du jour o, et la cible est la vente du jour t = o + h :

- passé récent de la série : ventes des 7 derniers jours (l0..l6), moyennes sur 7 à 364
  jours, écart-type, part de jours sans vente, jours depuis la dernière vente, ancienneté ;
- mêmes jours de semaine que t, 1 à 8 semaines avant (t - 7k <= o puisque h <= 7) ;
- contexte : niveau et tendance du produit (tous magasins), niveau du magasin, poids de la
  série dans son produit, profil de jour de semaine du magasin et de l'ensemble ;
- calendrier du jour t (jour de semaine, du mois, mois, fériés, événements) et h ;
- variables connues à l'avance (`known_future`) : valeur au jour t SEULEMENT si elle est
  planifiée ; une variable « reportée » (`carried_forward`, ex. prix tiré des tickets de
  caisse) n'est lue qu'au jour o — sa valeur future n'est pas connue au moment de prévoir.
  M04-L02 (ML-02) : le prix est toujours reporté (`availability.carried_columns`), comme au
  backtest et en production ; un modèle antérieur garde la règle de son entraînement.

Toute variable d'historique n'utilise que les ventes <= o : aucune fuite possible, quel que
soit h. Contrairement à l'ancien modèle (`gbm.py`, ventes <= t - 7 pour tous les jours), la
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
from src.data.keys import join_key
from src.forecasting.availability import carried_columns

DEFAULT_PARAMS: Dict[str, Any] = {
    "objective": "tweedie", "tweedie_variance_power": 1.2, "n_estimators": 3000, "learning_rate": 0.05,
    "num_leaves": 127, "min_child_samples": 100, "subsample": 0.8, "subsample_freq": 1,
    "colsample_bytree": 0.8, "reg_lambda": 1.0,
}
MAX_ROWS = 2_500_000          # lignes d'apprentissage visées (le pas entre origines s'adapte)
WINDOWS = (7, 14, 28, 56, 112, 364)
YEAR = 364                    # 52 semaines : même jour de la semaine l'an dernier
YEARLY_MIN_DAYS = 2 * 365     # « an dernier » : seulement avec au moins 2 ans d'historique d'entraînement
# Cible relative au niveau récent de chaque série. Mesuré sur 3 entreprises (validation ET test,
# mêmes conditions) : mieux partout — semaine : RICHARD 0,2080 -> 0,2050, teeka 0,6150 -> 0,6012,
# Favorita 0,0677 -> 0,0670 (validation 0,0847 -> 0,0808). "auto" (choix sur la réserve de fin
# de train) s'est trompé pour teeka : 8 semaines de réserve ne suffisent pas à trancher.
SCALING = True                # True, False ou "auto"
MIN_LEVEL = 0.1               # niveau plancher (ventes / jour) pour la mise à l'échelle
# variables exprimées en ventes de la série : divisées par son niveau récent quand on met à l'échelle
LEVEL_COLS = (["l%d" % k for k in range(7)] + ["m%d" % w for w in WINDOWS]
              + ["sd28", "nz_mean56", "wd1", "wd2", "wd3", "wd4", "wd8", "wd_mean4", "ly7", "ly28", "ly_o28"])


def _carried(spec: FeatureSpec) -> List[str]:
    """Règle antérieure à L02 (modèles enregistrés sans `carried`) : seules les colonnes déclarées."""
    return [c for c in getattr(spec, "carried_forward", []) if c in spec.known_future]


class _Panel:
    """Données en matrices (séries × jours) : calculs vectorisés et sans fuite par origine."""

    def __init__(self, df: pd.DataFrame, spec: FeatureSpec, keys: List[str], end: pd.Timestamp,
                 store_of: Dict[str, str], product_of: Dict[str, str]):
        s = spec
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
                self.cov[c] = pd.DataFrame(a).ffill(axis=1).to_numpy() if c == "price" else np.nan_to_num(a)
        Y0 = np.nan_to_num(self.Y)
        N0 = (~np.isnan(self.Y)).astype(float)
        z = np.zeros((S, 1))
        self.C = np.concatenate([z, np.cumsum(Y0, 1)], 1)
        self.CN = np.concatenate([z, np.cumsum(N0, 1)], 1)
        self.C2 = np.concatenate([z, np.cumsum(Y0 ** 2, 1)], 1)
        self.CZ = np.concatenate([z, np.cumsum((self.Y == 0).astype(float), 1)], 1)
        self.last_sale = np.maximum.accumulate(np.where(Y0 > 0, np.arange(D)[None, :], -10 ** 6), axis=1)
        stores = np.array([store_of[k] for k in keys])
        prods = np.array([product_of[k] for k in keys])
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

    def aggregates(self, o: int) -> Dict[str, np.ndarray]:
        """Contexte produit / magasin / ensemble connu au jour o (par série, puis par jour de semaine)."""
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
        store_of = dict(zip(key, u[s.series_cols[0]].astype(str)))
        product_of = dict(zip(key, u[s.series_cols[-1]].astype(str)))
        return sorted(set(key)), store_of, product_of

    def _features(self, P: _Panel, o: int, hs, agg: Dict[str, np.ndarray]) -> pd.DataFrame:
        s, S = self.spec, len(P.keys)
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
            base["nz_mean56"] = base["m56"] / np.maximum(nz, 1e-3)
            base["share_prod"] = base["m28"] / agg["prod_m28"]
        base["since_sale"] = np.minimum(o - P.last_sale[:, o], 400).astype(float)
        base["age"] = P.CN[:, o + 1]
        base["prod_m28"], base["store_m28"], base["prod_trend"] = agg["prod_m28"], agg["store_m28"], agg["prod_trend"]
        sid = pd.Series([k.split(" / ")[0] for k in P.keys]).map(self.stores).fillna(-1).to_numpy()
        pid = pd.Series([k.split(" / ", 1)[-1] for k in P.keys]).map(self.products).fillna(-1).to_numpy()
        base["store"], base["product"] = sid, pid
        carried = self._carried_cols()
        for c, a in P.cov.items():
            if c == "price":
                with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)   # série sans aucun prix connu
                    med = np.nanmedian(a[:, max(o - 55, 0):o + 1], 1)
                    base["price_o_rel"] = a[:, o] / med
            else:
                base[f"{c}_hist28"] = a[:, max(o - 27, 0):o + 1].mean(1)
                if c not in carried:
                    base[f"{c}_next"] = a[:, o + 1:o + 1 + s.horizon].sum(1) if o + 1 < a.shape[1] else np.zeros(S)
        flags = self._calendar(P)
        rows = []
        for h in hs:
            t = o + h
            f = dict(base)
            f["h"] = np.full(S, h, float)
            for k in (1, 2, 3, 4, 8):
                f[f"wd{k}"] = Y[:, t - 7 * k] if t - 7 * k >= 0 else np.full(S, np.nan)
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
            for name, v in flags.items():
                f[name] = np.full(S, float(v[t]))
            if getattr(self, "yearly", False):       # absent des modèles d'avant
                f.update(self._last_year(P, o, t))
            for c, a in P.cov.items():
                if c in carried:
                    continue
                if c == "price":
                    with np.errstate(invalid="ignore", divide="ignore"):
                        f["price_t_rel"] = a[:, t] / a[:, o]
                else:
                    f[f"{c}_t"] = a[:, t]
            # float32 : deux fois moins de mémoire (millions de lignes) ; LightGBM découpe de toute
            # façon chaque variable en au plus 255 intervalles
            rows.append(pd.DataFrame({k: np.asarray(v, np.float32) for k, v in f.items()}))
        X = pd.concat(rows, ignore_index=True)
        return X

    def _last_year(self, P: _Panel, o: int, t: int) -> Dict[str, np.ndarray]:
        """Même période l'an dernier, sans fuite : jours <= t - 351 < o (horizon < 351 jours).

        - ly7 / ly28 : ventes de la série autour du même jour l'an dernier (centré) ;
        - ly_o28 : niveau de la série au moment équivalent à l'origine, l'an dernier ;
        - ly_ratio_tot / ly_ratio_store : évolution l'an dernier entre ce moment et le jour visé,
          pour l'entreprise et pour le magasin. Annonce les montées saisonnières (fêtes, soldes,
          été) que les ventes des dernières semaines ne laissent pas prévoir. Calculées sur des
          totaux : une série à 2 ventes par jour est trop bruitée pour mesurer une saison.

        Les totaux viennent des données d'apprentissage (`ly_ref`) : prévoir une seule série
        (simulation) donne les mêmes rapports que dans le panel complet."""
        m = P.window_mean
        out = {"ly7": m(P.C, P.CN, t - YEAR - 3, t - YEAR + 3),
               "ly28": m(P.C, P.CN, t - YEAR - 14, t - YEAR + 13),
               "ly_o28": m(P.C, P.CN, o - YEAR - 27, o - YEAR)}
        CT, CS, off, rows = P.CT, P.CS, 0, P.st_idx
        ref = getattr(self, "ly_ref", None)
        if ref is not None:
            roff = int((P.start - ref["start"]).days)
            if 0 <= t - YEAR + 3 + roff < ref["CT"].shape[0] - 1 and o - YEAR - 27 + roff >= -27:
                if not hasattr(P, "_ly_rows"):
                    pos = {st: i for i, st in enumerate(ref["stores"])}
                    P._ly_rows = np.array([pos.get(k.split(" / ")[0], -1) for k in P.keys])
                CT, CS, off, rows = ref["CT"], ref["CS"], roff, P._ly_rows
        a1, b1, a0, b0 = t - YEAR - 3 + off, t - YEAR + 3 + off, o - YEAR - 27 + off, o - YEAR + off
        with np.errstate(invalid="ignore", divide="ignore"):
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
    def _design(self, P: _Panel, origins: List[int], last_target: int, groups: bool = False):
        """Lignes (origine, série, h) et cibles ; `groups` : identifiant (origine, série) de chaque
        ligne, pour mesurer l'erreur sur le total de la semaine prévue."""
        Xs, ys, gs = [], [], []
        H = self.spec.horizon
        S = len(P.keys)
        for o in origins:
            X = self._features(P, o, range(1, H + 1), P.aggregates(o))
            t = np.repeat(np.arange(o + 1, o + H + 1), S)
            s = np.tile(np.arange(S), H)
            inside = t < P.Y.shape[1]
            y = np.full(len(t), np.nan)
            y[inside] = P.Y[s[inside], t[inside]]
            keep = ~np.isnan(y) & (t <= last_target) & P.started[s, o]
            Xs.append(X[keep])
            ys.append(y[keep])
            gs.append(o * S + s[keep])
        if not Xs:
            out = pd.DataFrame(columns=self.columns), np.array([])
            return (*out, np.array([], int)) if groups else out
        out = pd.concat(Xs, ignore_index=True), np.concatenate(ys)
        return (*out, np.concatenate(gs)) if groups else out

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
        est = self._estimator(self.lgb_params["n_estimators"])
        est.fit(Xtr, ytr, sample_weight=wtr, eval_set=[(Xho, yho_fit)], eval_sample_weight=[who] if scaled else None,
                categorical_feature=self.categorical, callbacks=[lgb.early_stopping(100, verbose=False)])
        best = max(int(est.best_iteration_ or self.lgb_params["n_estimators"]), 1)
        pred = np.clip(est.predict(Xho, num_iteration=best), 0, None) * lho
        _, g = np.unique(gho, return_inverse=True)
        wy, wp = np.bincount(g, yho), np.bincount(g, pred)
        return best, float(np.abs(wp - wy).sum() / wy.sum())

    def fit(self, train: pd.DataFrame) -> "GlobalGBMForecaster":
        t0 = time.time()
        s, H = self.spec, self.spec.horizon
        train = train.dropna(subset=[s.date_col])
        keys, store_of, product_of = self._ids(train)
        self.stores = {v: i for i, v in enumerate(sorted(set(store_of.values())))}
        self.products = {v: i for i, v in enumerate(sorted(set(product_of.values())))}
        P = _Panel(train, s, keys, train[s.date_col].max(), store_of, product_of)
        end = len(P.dates) - 1
        if self.best_iteration is None:       # décidé une fois ; un ré-apprentissage garde les mêmes variables
            self.yearly = len(P.dates) >= YEARLY_MIN_DAYS
        warm = min(120, max(28, end // 3))
        possible = max(1, end - H + 1 - warm)
        step = int(min(7, max(1, math.ceil(possible * len(keys) * H / MAX_ROWS))))
        self.categorical = [c for c, n in (("store", len(self.stores)), ("product", len(self.products))) if n <= 200]
        if self.best_iteration is None:
            cut = end - self.inner_holdout_days
            tr = list(range(warm, cut - H + 1, step))
            ho = list(range(cut, end - H + 1, step))
            Xtr, ytr = self._design(P, tr, cut)
            Xho, yho, gho = self._design(P, ho, end, groups=True)
            mode = self.params.get("scaling", SCALING)
            if len(Xtr) and len(Xho) and yho.sum() > 0:
                # "auto" : les deux formulations sont essayées sur la même réserve (fin du TRAIN) et la
                # meilleure est gardée ; validation et test n'interviennent pas dans ce choix
                variants = [False, True] if mode == "auto" else [bool(mode)]
                trials = {v: self._trial(Xtr, ytr, Xho, yho, gho, v) for v in variants}   # dans cet ordre
                del Xtr, Xho
                self.scaled = min(trials, key=lambda v: trials[v][1])
                self.best_iteration, wape = trials[self.scaled]
                self.info["holdout_weekly_WAPE"] = wape
                if len(trials) > 1:
                    self.info["holdout_weekly_WAPE_by_scaling"] = {
                        ("relative" if v else "absolue"): w for v, (_, w) in trials.items()}
            else:   # historique trop court pour une réserve : nombre d'arbres prudent, sans mise à l'échelle
                self.scaled = mode is True
                self.best_iteration = min(300, int(self.lgb_params["n_estimators"]))
        X, y = self._design(P, list(range(warm, end - H + 1, step)), end)
        w = None
        if getattr(self, "scaled", False):       # absent des modèles enregistrés avant
            X, lvl = self._to_relative(X, inplace=True)
            y, w = y / lvl, lvl
        self.columns = list(X.columns)
        self.model = self._estimator(self.best_iteration)
        self.model.fit(X, y, sample_weight=w, categorical_feature=self.categorical)
        # contexte agrégé au dernier jour connu : sert quand on prévoit une seule série (simulation)
        self.cached = {"date": P.dates[end], "keys": keys, "agg": P.aggregates(end)}
        # totaux quotidiens (entreprise, magasins) pour les rapports « an dernier » d'une série seule
        self.ly_ref = ({"start": P.start, "CT": P.CT, "CS": P.CS,
                        "stores": list(np.unique([store_of[k] for k in keys]))} if self.yearly else None)
        self.trained_through = str(P.dates[end].date())
        self.info.update(rows=int(len(X)), origin_step=step, features=len(self.columns), yearly=self.yearly,
                         scaled=getattr(self, "scaled", False), seconds=round(time.time() - t0, 1))
        return self

    def refit(self, train: pd.DataFrame) -> "GlobalGBMForecaster":
        """Même nombre d'arbres, ré-appris sur plus de données."""
        return self.fit(train)

    # ------------------------------------------------------------------ prévision
    def predict(self, history: pd.DataFrame, future: pd.DataFrame) -> pd.Series:
        s = self.spec
        fut = future.copy()
        fut[s.target] = np.nan
        o_date = fut[s.date_col].min() - pd.Timedelta(days=1)
        hist = history[history[s.date_col] <= o_date]
        frame = pd.concat([hist, fut], ignore_index=True)
        keys, store_of, product_of = self._ids(frame)
        P = _Panel(frame, s, keys, fut[s.date_col].max(), store_of, product_of)
        o = P.idx(o_date)
        agg = P.aggregates(o)
        c = self.cached
        if c is not None and pd.Timestamp(c["date"]) == o_date and len(set(keys)) < len(c["keys"]):
            # une seule série (ou quelques-unes) : contexte produit / magasin connu à l'entraînement
            pos = {k: i for i, k in enumerate(c["keys"])}
            ii = [pos.get(k) for k in keys]
            for name, arr in c["agg"].items():
                agg[name] = np.array([arr[i] if i is not None else agg[name][j] for j, i in enumerate(ii)])
        hs = range(1, int((fut[s.date_col].max() - o_date).days) + 1)
        X = self._features(P, o, hs, agg)
        lvl = 1.0
        if getattr(self, "scaled", False):       # absent des modèles d'avant
            X, lvl = self._to_relative(X)
        pred = np.clip(self.model.predict(X[self.columns]), 0, None) * lvl
        t = np.repeat([o + h for h in hs], len(keys))
        si = np.tile(np.arange(len(keys)), len(hs))
        out = pd.Series(pred, index=pd.MultiIndex.from_arrays([np.array(keys)[si], P.dates[t]]))
        fkey = join_key(fut, s.series_cols)
        idx = pd.MultiIndex.from_arrays([fkey, fut[s.date_col]])
        return pd.Series(out.reindex(idx).to_numpy(float), index=future.index).fillna(0.0)

    def describe(self) -> Dict[str, Any]:
        imp = None
        if self.model is not None:
            gain = self.model.booster_.feature_importance("gain")
            tot = float(gain.sum()) or 1.0
            imp = sorted(((n, round(100 * float(g) / tot, 2)) for n, g in zip(self.columns, gain)), key=lambda t: -t[1])
        return {"name": self.name, "design": "origine (direct multi-horizon)", "params": self.lgb_params,
                "best_iteration": self.best_iteration, "n_features": len(self.columns),
                "feature_importance": imp, "carried_forward": self._carried_cols(),
                "trained_through": getattr(self, "trained_through", None), **self.info}
