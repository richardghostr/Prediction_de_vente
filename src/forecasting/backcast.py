"""Prévisions historiques hors échantillon glissantes (M05-L08-A-BIS, STK-19 ; extension additive de M04).

Pourquoi : un run M04 ne publie des prévisions hors échantillon que sur son bloc de validation (quelques origines).
L'étalonnage M05 (`src.inventory.protection`) exige des fenêtres antérieures à un bloc de contrôle d'un an. Cette
procédure reconstitue, origine par origine, ce que M04 **aurait émis** avec la seule information disponible.

Garanties (testées, `tests/module05/test_m05_l08a_bis_backcast.py`) :
- candidats M04 **sans état appris** seulement (`fit` non redéfini) : la prévision à l'origine o ne lit que
  l'historique ≤ o ; un GBM exigerait un réentraînement par origine et est refusé (`ModeleAvecEtat`) ;
- chemin M04 inchangé : `src.evaluation.backtest.backtest` (repli, Z1, calendrier connu à l'origine) ;
- sélection glissante sans futur : à l'origine o, weekly_WAPE M04 (semaines complètes h 1-7) sur les origines des
  `selection_days` jours précédents dont la semaine est close au plus tard à o ; départage par ordre de complexité ;
  moins de `min_selection_origins` origines : premier candidat, marqué `selection_par_defaut`. Le gagnant actuel
  n'est jamais appliqué rétroactivement ;
- provenance : `historique_simule` (reconstitution) ou `emise` (prévision de la décision), jamais confondues ; la
  vérité (`y_true`) n'est jamais mise en cache, elle est relue dans la version courante ;
- incrémental : un cache garde les prévisions déjà calculées avec l'empreinte des données ≤ dernière origine ; il est
  invalidé explicitement (motif publié) si la procédure ou les données antérieures changent.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

VERSION = 2                     # v2 : weekly_WAPE aligné sur M04 (jours inconnus absents)
SIMULATED, EMITTED = "historique_simule", "emise"
DEFAULT_CANDIDATES = ("naive", "seasonal_naive", "weekday_mean")
COLUMNS = ("series_key", "origin", "h", "date", "model", "y_pred", "fallback_method", "selection", "provenance")


class ModeleAvecEtat(ValueError):
    """Candidat dont l'apprentissage dépend des données : reconstitution honnête impossible sans réentraînement."""


@dataclass(frozen=True)
class Procedure:
    candidates: Tuple[str, ...] = DEFAULT_CANDIDATES
    horizon: int = 42
    step_days: int = 7
    warmup_days: int = 14
    selection_days: int = 182
    min_selection_origins: int = 8
    metric: str = "weekly_WAPE"
    version: int = VERSION
    # L08-B : cadence de réentraînement DÉCLARÉE du déploiement (jours) ; seule voie admise pour un modèle à état
    refit_every_days: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        d = {**asdict(self), "candidates": list(self.candidates)}
        if self.refit_every_days is None:          # empreintes v2 des procédures sans état inchangées
            d.pop("refit_every_days")
        return d

    def digest(self) -> str:
        return _digest(self.as_dict())


@dataclass
class Cache:
    """Prévisions des candidats déjà calculées (jamais la vérité) et empreinte des données qu'elles ont lues."""
    procedure_digest: str
    data_digest: str
    last_origin: Optional[pd.Timestamp]
    candidates: pd.DataFrame = field(default_factory=pd.DataFrame)
    models: Dict[Any, Any] = field(default_factory=dict)      # modèles à état par (nom, date de réentraînement)
    fits: List[Dict[str, Any]] = field(default_factory=list)  # trace des réentraînements (date, durée, refus)


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def stateless(model) -> bool:
    from src.models.base import Forecaster
    return type(model).fit is Forecaster.fit and type(model).refit is Forecaster.refit


def data_digest(panel: pd.DataFrame, spec, through) -> str:
    """Empreinte des données lues par les prévisions jusqu'à `through` (dates, séries, cible)."""
    if through is None:
        return _digest(None)
    s = spec
    p = panel[panel[s.date_col] <= pd.Timestamp(through)]
    cols = [s.date_col, *s.series_cols, s.target]
    p = p[cols].sort_values(cols[:-1], kind="stable")
    h = hashlib.sha256(pd.util.hash_pandas_object(p, index=False).to_numpy().tobytes()).hexdigest()
    return h[:16]


def origins(panel: pd.DataFrame, spec, proc: Procedure, through) -> List[pd.Timestamp]:
    first = pd.Timestamp(panel[spec.date_col].min()) + pd.Timedelta(days=proc.warmup_days)
    last = pd.Timestamp(through)
    if first > last:
        return []
    return list(pd.date_range(first, last, freq=f"{proc.step_days}D"))


def _extended(panel: pd.DataFrame, spec, horizon: int) -> pd.DataFrame:
    """Panel prolongé de `horizon` jours à cible inconnue : chaque origine a toujours ses H lignes (cache stable)."""
    s = spec
    last = pd.Timestamp(panel[s.date_col].max())
    keys = panel[list(s.series_cols)].drop_duplicates()
    days = pd.date_range(last + pd.Timedelta(days=1), periods=horizon)
    fut = keys.merge(pd.DataFrame({s.date_col: days}), how="cross")
    for c in panel.columns:
        if c not in fut.columns:
            fut[c] = np.nan
    return pd.concat([panel, fut[panel.columns]], ignore_index=True)


def _pad(panel: pd.DataFrame, spec, known_through) -> pd.DataFrame:
    """Période connue jusqu'à `known_through` dont les derniers jours n'ont aucune ligne (fermeture, rupture, jour
    sans information) : lignes à cible INCONNUE (NaN), jamais 0 — même représentation que l'import M03."""
    if known_through is None:
        return panel
    s = spec
    last = pd.Timestamp(panel[s.date_col].max())
    kt = pd.Timestamp(known_through)
    if kt <= last:
        return panel
    keys = panel[list(s.series_cols)].drop_duplicates()
    days = pd.date_range(last + pd.Timedelta(days=1), kt)
    gap = keys.merge(pd.DataFrame({s.date_col: days}), how="cross")
    for c in panel.columns:
        if c not in gap.columns:
            gap[c] = np.nan
    return pd.concat([panel, gap[panel.columns]], ignore_index=True)


def retrain_dates(anchor: pd.Timestamp, every: int, ors) -> Dict[pd.Timestamp, pd.Timestamp]:
    """Date du dernier réentraînement ≤ origine, sur une grille fixe ancrée au début de la procédure (le calcul
    incrémental retombe sur les mêmes dates que le calcul complet)."""
    out = {}
    for o in ors:
        k = int((pd.Timestamp(o) - anchor).days // every)
        out[pd.Timestamp(o)] = anchor + pd.Timedelta(days=k * every)
    return out


def _spaced(cfg, ext: pd.DataFrame, spec, name: str, ors, horizon: int, proc: "Procedure",
            cache_models: Dict[Any, Any], fits: List[Dict[str, Any]]) -> pd.DataFrame:
    """Modèle à état, cadence DÉCLARÉE : réentraîné aux dates de la grille sur les seules lignes ≤ cette date, puis
    réutilisé jusqu'au réentraînement suivant. Un entraînement impossible laisse les origines SANS prévision (jamais
    remplacées par un autre modèle)."""
    import time as _t
    from src.evaluation.backtest import backtest
    from src.models.registry import make_model
    anchor = pd.Timestamp(ext[spec.date_col].min()) + pd.Timedelta(days=proc.warmup_days)
    grid = retrain_dates(anchor, int(proc.refit_every_days), ors)
    end = pd.Timestamp(ext[spec.date_col].max())
    parts = []
    for r in sorted(set(grid.values())):
        block = [o for o in ors if grid[pd.Timestamp(o)] == r]
        key = (name, r)
        model = cache_models.get(key)
        if model is None:
            t0 = _t.time()
            train = ext[ext[spec.date_col] <= r]
            try:
                model = make_model(name, cfg)
                if getattr(model, "member_names", None) and not getattr(model, "members", None):
                    # ensemble : chaque membre entraîné sur les mêmes lignes ≤ r, comme `models.train` (moyenne
                    # simple, abstention si un membre s'abstient)
                    model.members = {m: make_model(m, cfg).fit(train) for m in model.member_names}
                else:
                    model = model.fit(train)
            except Exception as exc:                 # publié, jamais substitué
                fits.append({"model": name, "retrain": str(r.date()), "status": "refus",
                             "code": "entrainement_impossible",
                             "explication": "le modèle n'a pas pu être entraîné avec l'historique connu à cette date "
                                            "(souvent trop court) : ces origines restent sans prévision",
                             "historique_jours": int(train[spec.date_col].nunique()),
                             "motif": f"{type(exc).__name__}: {exc}"[:200], "origins": len(block)})
                cache_models[key] = False
                continue
            assert pd.Timestamp(train[spec.date_col].max()) <= r <= min(pd.Timestamp(o) for o in block)
            cache_models[key] = model
            fits.append({"model": name, "retrain": str(r.date()), "status": "ok", "seconds": round(_t.time() - t0, 1),
                         "trained_through": str(pd.Timestamp(train[spec.date_col].max()).date()),
                         "origins": len(block)})
        if model is False:
            continue
        parts.append(backtest(model, ext, block, horizon, end, spec))
    if not parts:
        return pd.DataFrame(columns=["series_key", "origin", "h", "date", "y_pred", "fallback_method", "model"])
    df = pd.concat(parts, ignore_index=True)
    out = df[["series_key", "origin", "h", spec.date_col, "y_pred", "fallback_method"]].rename(
        columns={spec.date_col: "date"})
    out["model"] = name
    out["retrained_at"] = out["origin"].map(lambda o: grid[pd.Timestamp(o)])
    return out


def _candidate(cfg, ext: pd.DataFrame, spec, name: str, ors, horizon: int, proc: Optional["Procedure"] = None,
               cache_models: Optional[Dict[Any, Any]] = None, fits: Optional[List[Dict[str, Any]]] = None
               ) -> pd.DataFrame:
    from src.evaluation.backtest import backtest
    from src.models.registry import make_model
    model = make_model(name, cfg)
    if not stateless(model):
        if proc is None or proc.refit_every_days is None:
            raise ModeleAvecEtat(f"{name} : modèle avec état appris ; reconstitution seulement avec une cadence de "
                                 "réentraînement déclarée (refit_every_days).")
        return _spaced(cfg, ext, spec, name, ors, horizon, proc,
                       cache_models if cache_models is not None else {}, fits if fits is not None else [])
    end = pd.Timestamp(ext[spec.date_col].max())
    # M05-L10-BIS (STK-23) : origines traitées par blocs. Chaque origine est prévue indépendamment par `backtest`
    # (historique ≤ origine, mêmes contrôles) : les lignes sont identiques à un appel unique, mais seules les colonnes
    # utiles d'un bloc sont gardées, avec des clés de série partagées au lieu d'une chaîne neuve par ligne.
    parts, pool = [], {}
    ors = list(ors)
    for i in range(0, len(ors), ORIGIN_BLOCK):
        try:
            df = backtest(model, ext, ors[i:i + ORIGIN_BLOCK], horizon, end, spec)
        except ValueError as exc:            # bloc sans aucune série connue : rien à prévoir dans CE bloc
            if "No objects to concatenate" not in str(exc):
                raise
            continue
        part = df[["series_key", "origin", "h", spec.date_col, "y_pred", "fallback_method"]].rename(
            columns={spec.date_col: "date"})
        del df
        part["series_key"] = _shared(part["series_key"], pool)
        part["fallback_method"] = _shared(part["fallback_method"], pool)
        parts.append(part)
    if not parts:                            # même erreur qu'un appel unique sur toutes les origines
        raise ValueError("No objects to concatenate")
    out = pd.concat(parts, ignore_index=True) if len(parts) != 1 else parts[0]
    out["model"] = name
    return out


ORIGIN_BLOCK = 12               # origines par appel de `backtest` (mémoire bornée, résultat identique)


def _shared(col: pd.Series, pool: Dict[Any, Any]) -> pd.Series:
    """Même colonne (mêmes valeurs, type objet) dont les chaînes égales sont un seul objet Python. Une colonne qui
    n'est pas entièrement textuelle (valeur manquante, nombre) est rendue telle quelle."""
    vals = col.to_numpy(object)
    if not len(vals) or pd.api.types.infer_dtype(vals, skipna=False) != "string":
        return col
    uniq, first, inv = np.unique(vals.astype(str), return_index=True, return_inverse=True)
    objs = np.empty(len(uniq), dtype=object)
    objs[:] = [pool.setdefault(u, vals[f]) for u, f in zip(uniq, first)]
    return pd.Series(objs[inv.reshape(-1)], index=col.index, dtype=object)


def _weekly_wape(rows: pd.DataFrame) -> Optional[float]:
    """weekly_WAPE de M04 sur la première semaine (h = 1 … 7) : semaine complète dans le temps (la prévision couvre
    h = 7), jours sans vérité connue ABSENTS des sommes comme dans `metrics.weekly_sums` (ML-31) ; même population
    pour tous les candidats. L08-A-BIS (mise au point 50588) : la version 1 exigeait 7 jours connus, ce qui écartait
    toutes les semaines d'un commerce fermé un jour par semaine (sélection toujours « par défaut »)."""
    from src.evaluation.metrics import wape
    w = rows[(rows["h"] >= 1) & (rows["h"] <= 7)]
    reach = w.groupby(["series_key", "origin"], sort=False)["h"].transform("max")
    w = w[reach >= 7].dropna(subset=["y_true", "y_pred"])
    if not len(w):
        return None
    wk = w.groupby(["series_key", "origin"], sort=False)[["y_true", "y_pred"]].sum()
    if float(wk["y_true"].sum()) <= 0:
        return None
    v = wape(wk["y_true"], wk["y_pred"])
    return float(v) if math.isfinite(v) else None


def _by_origin(ct: pd.DataFrame) -> pd.DataFrame:
    """`ct` trié (stable) par origine, pour découper une fenêtre d'origines sans refiltrer tout le tableau (L10-D)."""
    return ct.sort_values("origin", kind="stable").reset_index(drop=True)


def select(ct: pd.DataFrame, o: pd.Timestamp, proc: Procedure, *, sorted_by_origin: bool = False) -> Dict[str, Any]:
    """Candidat retenu à l'origine o, avec la seule information connue à o (semaines closes au plus tard à o).
    `ct` : prévisions des candidats jointes à la vérité (`y_true`) ; `sorted_by_origin` : `ct` vient de
    `_by_origin` (même résultat, fenêtre découpée par recherche dichotomique)."""
    lo = o - pd.Timedelta(days=proc.selection_days)
    hi = o - pd.Timedelta(days=7)                       # origine + 7 jours ≤ o
    if sorted_by_origin:
        org = ct["origin"].to_numpy()
        i0, i1 = org.searchsorted(lo.to_datetime64(), "left"), org.searchsorted(hi.to_datetime64(), "right")
        sub = ct.iloc[i0:i1]
        sub = sub[sub["date"] <= o]
    else:
        sub = ct[(ct["origin"] >= lo) & (ct["origin"] <= hi) & (ct["date"] <= o)]
    # population commune : (série, origine) prévues par TOUS les candidats (un refus d'entraînement ne favorise
    # jamais un candidat ; identique à avant pour des candidats sans état)
    if len(sub) and len(proc.candidates) > 1:           # un seul candidat : chaque (série, origine) est commune
        have = sub.groupby(["series_key", "origin"], sort=False)["model"].transform("nunique")
        sub = sub[have.to_numpy() == len(proc.candidates)]
    n_or = int(sub["origin"].nunique())
    if n_or < proc.min_selection_origins:
        return {"model": proc.candidates[0], "selection": "selection_par_defaut", "origins": n_or, "scores": {}}
    scores = {m: _weekly_wape(sub[sub["model"] == m]) for m in proc.candidates}
    ok = [(scores[m], i, m) for i, m in enumerate(proc.candidates) if scores[m] is not None]
    if not ok:
        return {"model": proc.candidates[0], "selection": "selection_par_defaut", "origins": n_or, "scores": scores}
    best = min(ok)[2]
    return {"model": best, "selection": "selection_glissante", "origins": n_or, "scores": scores}


class _SingleSelect:
    """`select` pour UN seul candidat (chemin de production M05), M05-L10-BIS (STK-23) : les sommes hebdomadaires
    (h = 1 … 7) de chaque (série, origine) sont calculées une fois au lieu d'une fois par fenêtre. Résultat identique
    à `select` : avec un seul candidat, `ct` ne contient que h = 1 … 7 (`build`), une fenêtre d'origines contient
    donc des groupes entiers (date ≤ origine + 7 ≤ o) ; mêmes groupes, mêmes lignes dans le même ordre, mêmes
    sommes, même `wape` (contrôlé contre `select`, `tests/module05/test_m05_l10bis_perf.py`)."""

    def __init__(self, ct: pd.DataFrame, proc: Procedure):
        if len(proc.candidates) != 1:
            raise ValueError("_SingleSelect : un seul candidat")
        h = ct["h"].to_numpy()
        if len(h) and (h.min() < 1 or h.max() > 7):
            raise ValueError("_SingleSelect : lignes h = 1 … 7 seulement")
        self.proc = proc
        self.origins = np.sort(pd.unique(ct["origin"].to_numpy()))
        w = ct
        reach = w.groupby(["series_key", "origin"], sort=False)["h"].transform("max")
        w = w[reach >= 7].dropna(subset=["y_true", "y_pred"])
        wk = w.groupby(["series_key", "origin"], sort=False)[["y_true", "y_pred"]].sum()
        org = wk.index.get_level_values("origin").to_numpy()
        if len(org) and not (np.diff(org.astype("datetime64[ns]").astype(np.int64)) >= 0).all():
            raise ValueError("_SingleSelect : `ct` doit être trié par origine (`_by_origin`)")
        self.wk, self.wk_origin = wk, org

    def __call__(self, o: pd.Timestamp) -> Dict[str, Any]:
        from src.evaluation.metrics import wape
        proc = self.proc
        lo = (o - pd.Timedelta(days=proc.selection_days)).to_datetime64()
        hi = (o - pd.Timedelta(days=7)).to_datetime64()
        n_or = int(((self.origins >= lo) & (self.origins <= hi)).sum())
        m = proc.candidates[0]
        if n_or < proc.min_selection_origins:
            return {"model": m, "selection": "selection_par_defaut", "origins": n_or, "scores": {}}
        i0, i1 = self.wk_origin.searchsorted(lo, "left"), self.wk_origin.searchsorted(hi, "right")
        wk = self.wk.iloc[i0:i1]
        score = None
        if len(wk) and float(wk["y_true"].sum()) > 0:
            v = wape(wk["y_true"], wk["y_pred"])
            score = float(v) if math.isfinite(v) else None
        if score is None:
            return {"model": m, "selection": "selection_par_defaut", "origins": n_or, "scores": {m: None}}
        return {"model": m, "selection": "selection_glissante", "origins": n_or, "scores": {m: score}}


def _truth(panel: pd.DataFrame, spec) -> pd.DataFrame:
    from src.evaluation.backtest import EVAL_TARGET, join_key
    col = EVAL_TARGET if EVAL_TARGET in panel.columns else spec.target
    return pd.DataFrame({"series_key": join_key(panel, spec.series_cols).to_numpy(),
                         "date": pd.to_datetime(panel[spec.date_col]).to_numpy(),
                         "y_true": panel[col].to_numpy(float)})


def build(cfg, panel: pd.DataFrame, *, through, proc: Procedure = Procedure(), cache: Optional[Cache] = None,
          known_through=None) -> Tuple[pd.DataFrame, Cache, Dict[str, Any]]:
    """Reconstitution jusqu'à l'origine `through` (incluse). Renvoie (prévisions retenues, cache, informations).
    `known_through` : fin de la période connue quand ses derniers jours n'ont pas de ligne (valeurs inconnues)."""
    from src.features.build import FeatureSpec
    spec = FeatureSpec.from_config(cfg)
    through = pd.Timestamp(through)
    panel = _pad(panel, spec, known_through)
    if pd.Timestamp(panel[spec.date_col].max()) < through:
        raise ValueError("Données antérieures à l'origine demandée : reconstitution impossible.")
    info: Dict[str, Any] = {"procedure": proc.as_dict(), "procedure_digest": proc.digest(), "cache": "absent",
                            "invalidation": None}
    reuse = pd.DataFrame()
    start_after = None
    models: Dict[Any, Any] = {}
    fits: List[Dict[str, Any]] = []
    if cache is not None:
        if cache.procedure_digest != proc.digest():
            info.update(cache="invalide", invalidation="procedure_modifiee")
        elif cache.last_origin is not None and data_digest(panel, spec, cache.last_origin) != cache.data_digest:
            info.update(cache="invalide", invalidation="donnees_anterieures_modifiees")
        else:
            info["cache"] = "reutilise"
            reuse, start_after = cache.candidates, cache.last_origin
            models, fits = dict(cache.models), list(cache.fits)
    ors = [o for o in origins(panel, spec, proc, through) if start_after is None or o > start_after]
    ext = _extended(panel[panel[spec.date_col] <= through + pd.Timedelta(days=proc.horizon)], spec, proc.horizon)
    new = [_candidate(cfg, ext, spec, m, ors, proc.horizon, proc, models, fits) for m in proc.candidates] if ors else []
    cand = pd.concat([reuse, *new], ignore_index=True) if (len(reuse) or new) else pd.DataFrame(
        columns=["series_key", "origin", "h", "date", "y_pred", "fallback_method", "model"])
    # une prévision ne lit jamais au-delà de son origine : seules les lignes d'origine ≤ through sont gardées
    keep = (cand["origin"] <= through).to_numpy()
    cand = cand.reset_index(drop=True) if keep.all() else cand[keep].reset_index(drop=True)
    info["origines_calculees"] = len(ors)
    last = pd.Timestamp(cand["origin"].max()) if len(cand) else None
    new_cache = Cache(proc.digest(), data_digest(panel, spec, last), last, cand, models, fits)
    info["reentrainements"] = sum(1 for f in fits if f["status"] == "ok")
    info["refus_entrainement"] = [f for f in fits if f["status"] != "ok"]
    # un seul candidat (chemin de production M05) : la population commune est toujours complète et le score ne lit
    # que h = 1 … 7 ; seules ces lignes sont jointes à la vérité (même résultat, 7/H du volume en mémoire, L10-D)
    src = cand[(cand["h"] >= 1) & (cand["h"] <= 7)] if len(proc.candidates) == 1 else cand
    ct = _by_origin(src.merge(_truth(panel, spec), on=["series_key", "date"], how="left"))
    # M05-L10-BIS (STK-23) : même résultat que la concaténation des groupes par origine (ordre des origines croissant,
    # ordre d'origine des lignes dans chaque groupe), sans copier chaque groupe.
    chosen = {}
    pick = _SingleSelect(ct, proc) if len(proc.candidates) == 1 else \
        (lambda o: select(ct, o, proc, sorted_by_origin=True))
    for o in sorted(pd.unique(cand["origin"])):
        sel = pick(pd.Timestamp(o))
        chosen[pd.Timestamp(o)] = (sel["model"], sel["selection"])
    if chosen:
        org = pd.to_datetime(cand["origin"])
        want = org.map({o: m for o, (m, _) in chosen.items()})
        mask = (cand["model"] == want).to_numpy()
        if mask.all() and org.is_monotonic_increasing:   # cas courant (un candidat) : aucune ligne à déplacer ;
            out = cand.copy(deep=False)                    # copie superficielle, le cache n'est jamais modifié
        else:
            out = cand[mask]
            out = out.iloc[np.argsort(org[mask].to_numpy(), kind="stable")].reset_index(drop=True)
        out["selection"] = pd.to_datetime(out["origin"]).map({o: v for o, (_, v) in chosen.items()}).to_numpy(object)
    else:
        out = pd.DataFrame(columns=list(COLUMNS))
    out["provenance"] = SIMULATED
    info["selection"] = out.groupby("selection")["origin"].nunique().to_dict() if len(out) else {}
    info["modeles"] = out.groupby("model")["origin"].nunique().to_dict() if len(out) else {}
    return out[_cols(out)], new_cache, info


def _cols(df: pd.DataFrame) -> List[str]:
    """Colonnes publiées ; `retrained_at` (date d'entraînement du modèle à état qui a servi) quand elle existe."""
    return list(COLUMNS) + (["retrained_at"] if "retrained_at" in df.columns else [])


def emit(cfg, panel: pd.DataFrame, origin, *, proc: Procedure = Procedure(), cache: Cache,
         known_through=None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Prévision émise à l'origine `origin` (fin du jour) par la MÊME procédure : sélection à `origin` sur le cache,
    prévision du candidat retenu par le chemin M04, données ≤ origin seulement."""
    from src.features.build import FeatureSpec
    spec = FeatureSpec.from_config(cfg)
    o = pd.Timestamp(origin)
    past = _pad(panel[panel[spec.date_col] <= o], spec, known_through)
    if pd.Timestamp(past[spec.date_col].max()) < o:
        raise ValueError("Données antérieures à l'origine demandée : émission impossible.")
    sel = select(cache.candidates.merge(_truth(past, spec), on=["series_key", "date"], how="left"), o, proc)
    ext = _extended(past, spec, proc.horizon)
    rows = _candidate(cfg, ext, spec, sel["model"], [o], proc.horizon, proc, cache.models, cache.fits)
    rows["selection"] = sel["selection"]
    rows["provenance"] = EMITTED
    return rows[_cols(rows)], {**sel, "origin": str(o.date()), "procedure_digest": proc.digest()}


def with_truth(rows: pd.DataFrame, panel: pd.DataFrame, cfg) -> pd.DataFrame:
    """Joint la vérité de la version COURANTE (jamais mise en cache)."""
    from src.features.build import FeatureSpec
    spec = FeatureSpec.from_config(cfg)
    return rows.merge(_truth(panel, spec), on=["series_key", "date"], how="left")
