"""Moteur de sélection des modèles, versionné et explicable (M04-L07 ; ML-03, ML-12, ML-01 volet marge).

Une décision suit TOUJOURS les mêmes étapes, publiées dans son résultat (aucun score composite) :

1. **Validité.** Un score absent, NaN, infini, négatif ou non numérique est exclu du classement, motif publié
   (ML-03). Aucun epsilon n'est ajouté.
2. **Admissibilité par la couverture.** Sur la population admissible (lignes à vérité connue), un candidat
   qui prévoit nettement moins de lignes que le mieux couvrant (écart > `coverage_gap`) n'est pas admissible :
   il ne peut pas gagner en s'abstenant sur les cas difficiles. Abstentions, abstentions partielles au sein
   d'une série × origine et replis sont publiés pour chaque candidat.
3. **Population commune.** Les candidats admissibles sont comparés sur les lignes que TOUS ont prévues.
4. **Métrique.** `metric` (weekly_WAPE par défaut) ; si elle est indéfinie pour tous les candidats admissibles
   (vérité entièrement nulle, par exemple), la métrique absolue `fallback_metric` (MAE), définie dès qu'il y a
   une vérité ; si aucune n'est définie : statut `non_evalue`, le candidat le plus simple est retenu PAR
   PRUDENCE et la raison le dit (jamais « meilleur score nan »).
5. **Départage explicable.** Tous les candidats à moins de `tolerance` (relative) du meilleur score sont
   équivalents ; le plus simple (`complexity_order`) est retenu. Égalité stricte : même règle, puis l'ordre
   alphabétique (déterministe).
6. **Référence (facultative).** Si une référence et une marge sont configurées, la référence n'est remplacée
   que par un candidat meilleur d'au moins `reference_margin`. Valeur re-décidée en L07 par simulation de la
   décision sur des origines distinctes (`PROTOCOLE_L07.md`).

Le même moteur décide au niveau global, par profil (classe L03 de la série à l'origine de chaque ligne) et par
série ; un routage (`Routing`) est un document JSON déterministe, avec empreinte, qui dit pour chaque groupe le
modèle, les alternatives et la raison. Les fonctions ne lisent que les prévisions qu'on leur donne : la
période (bloc de sélection) est choisie par l'appelant ; aucune n'ouvre le test, l'étalonnage ou le jeu final.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SELECTION_VERSION = 1
KEYS = ("origin", "series_key", "h")
GLOBAL = "global"
PROFILE = "profil"
SERIES = "serie"
PROFILE_DIMENSION = "demande"       # classe L03 utilisée pour le routage par profil (D-M04-53)


@dataclass(frozen=True)
class Policy:
    metric: str = "weekly_WAPE"
    fallback_metric: str = "MAE"
    tolerance: float = 0.01                  # relative au meilleur score (absolue si `relative` est faux)
    relative: bool = True                    # False : anciennes configurations (`tolerance` absolue)
    coverage_gap: float = 0.05               # part de lignes admissibles en moins tolérée
    reference: Optional[str] = None
    reference_margin: float = 0.0
    complexity_order: Tuple[str, ...] = ("naive", "seasonal_naive", "weekday_mean", "ets", "lightgbm", "ensemble")
    # routage : effectifs minimaux d'un groupe (sinon le niveau supérieur s'applique, motif publié)
    min_profile_series: int = 4
    min_profile_rows: int = 56
    min_series_origins: int = 3

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["complexity_order"] = list(self.complexity_order)
        return d


def policy_from_config(cfg) -> Policy:
    """Politique d'un `Config` (anciennes configurations : tolérance absolue conservée telle quelle)."""
    return Policy(metric=cfg.selection_metric, tolerance=float(cfg.selection_tolerance),
                  relative=bool(getattr(cfg, "selection_relative", True)),
                  reference=getattr(cfg, "selection_reference", None) or None,
                  reference_margin=float(getattr(cfg, "selection_reference_margin", 0.0) or 0.0),
                  complexity_order=tuple(cfg.complexity_order))


# --------------------------------------------------------------------------- validité (ML-03)
def valid_score(x: Any) -> Tuple[Optional[float], Optional[str]]:
    """(score, None) si `x` est un nombre réel fini ≥ 0 ; sinon (None, motif)."""
    if x is None:
        return None, "score absent"
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        return None, "score non numérique"
    v = float(x)
    if math.isnan(v):
        return None, "score indéfini (NaN)"
    if math.isinf(v):
        return None, "score infini"
    if v < 0:
        return None, "score négatif (invalide pour une erreur)"
    return v, None


def _fmt(v: Optional[float]) -> str:
    return "indéfini" if v is None else f"{v:.4f}"


def _order(names: Iterable[str], complexity: Sequence[str]) -> List[str]:
    rank = {m: i for i, m in enumerate(complexity)}
    return sorted(names, key=lambda m: (rank.get(m, len(rank)), m))


# --------------------------------------------------------------------------- décision sur des statistiques
def decide(stats: Mapping[str, Mapping[str, Any]], policy: Policy) -> Dict[str, Any]:
    """Décision à partir de statistiques déjà calculées sur la population commune.

    `stats[name]` : {metric: valeur, fallback_metric: valeur, "coverage": part prévue ou None, ...}.
    Retourne un document explicable (clés stables, sans NaN)."""
    names = list(stats)
    excluded: Dict[str, str] = {}
    cov = {n: valid_score(stats[n].get("coverage"))[0] for n in names}
    known = [c for c in cov.values() if c is not None]
    top = max(known) if known else None
    admissible = []
    for n in names:
        if top is not None and cov[n] is not None and cov[n] < top - policy.coverage_gap:
            excluded[n] = (f"couverture {cov[n]:.1%} des lignes admissibles, contre {top:.1%} pour le mieux couvrant "
                           f"(écart toléré {policy.coverage_gap:.0%}) : non admissible")
        else:
            admissible.append(n)

    used, scores, invalid = None, {}, {}
    for metric in (policy.metric, policy.fallback_metric):
        sc, bad = {}, {}
        for n in admissible:
            v, why = valid_score(stats[n].get(metric))
            if v is None:
                bad[n] = why
            else:
                sc[n] = v
        if sc:
            used, scores, invalid = metric, sc, bad
            break
        invalid = bad
    for n, why in invalid.items():
        excluded.setdefault(n, f"{used or policy.metric} : {why} — exclu du classement")

    rank = {m: i for i, m in enumerate(_order(scores, policy.complexity_order))}
    ranking = [{"model": n, "score": scores[n]} for n in sorted(scores, key=lambda m: (scores[m], rank[m]))]
    base = {"version": SELECTION_VERSION, "policy": policy.to_dict(), "metric": used or policy.metric,
            "metric_fallback_used": used is not None and used != policy.metric,
            "scores": {n: valid_score(stats[n].get(used or policy.metric))[0] for n in names},
            "coverage": {n: cov[n] for n in names}, "excluded": excluded, "ranking": ranking,
            "admissible": _order(admissible, policy.complexity_order)}
    if not scores:
        pool = _order(admissible or names, policy.complexity_order)
        chosen = pool[0] if pool else None
        return {**base, "status": "non_evalue", "selected": chosen, "best_score_model": None, "equivalent": [],
                "reason": ("Aucun score défini pour les candidats admissibles (ni " + policy.metric + " ni "
                           + policy.fallback_metric + ") : performance non évaluée. "
                           + (f"Le modèle le plus simple ({chosen}) est retenu par prudence, sans classement."
                              if chosen else "Aucun candidat : abstention."))}

    best = ranking[0]["model"]
    bscore = scores[best]
    limit = bscore * (1 + policy.tolerance) if policy.relative else bscore + policy.tolerance
    tol_txt = f"{policy.tolerance:.0%} du meilleur score" if policy.relative else f"{policy.tolerance:.2f}"
    equivalent = _order([n for n in scores if scores[n] <= limit], policy.complexity_order)
    chosen = equivalent[0]
    note = (" (métrique absolue de repli : " + policy.metric + " indéfinie pour tous les candidats, "
            "par exemple une vérité entièrement nulle)") if base["metric_fallback_used"] else ""
    reason = f"{used} de validation la plus faible : {best} ({_fmt(bscore)}){note}. "
    if chosen != best:
        reason += f"{chosen} ({_fmt(scores[chosen])}) est à moins de {tol_txt} et plus simple : retenu."
    else:
        reason += f"Aucun modèle plus simple à moins de {tol_txt} : retenu."
    ref, margin = policy.reference, policy.reference_margin
    if ref and margin > 0 and chosen != ref and ref in scores:
        rs = scores[ref]
        if rs == 0:
            reason = (f"{ref} est une référence parfaite ({used} = 0) : le gain relatif n'est pas défini, "
                      "référence conservée.")
            chosen = ref
        else:
            gain = 1 - scores[chosen] / rs
            if gain < margin:
                reason = (f"{ref} est le modèle de référence ({used} {_fmt(rs)}) : il n'est remplacé que par un "
                          f"modèle meilleur d'au moins {margin:.0%} ; gain de {chosen} {gain:+.0%}, insuffisant : "
                          "référence retenue.")
                chosen = ref
            else:
                reason += f" Gain de {gain:+.0%} sur la référence {ref}, au-delà des {margin:.0%} exigés."
    elif ref and margin > 0 and ref not in scores and ref in names:
        reason += f" Référence {ref} non classée ({excluded.get(ref, 'non admissible')}) : règle de référence inactive."
    if excluded:
        reason += " Exclus : " + "; ".join(f"{n} ({w})" for n, w in sorted(excluded.items())) + "."
    alternatives = [{"model": r["model"], "score": r["score"],
                     "gap": (r["score"] / bscore - 1) if bscore > 0 else (0.0 if r["score"] == 0 else None)}
                    for r in ranking if r["model"] != chosen]
    return {**base, "status": "evalue", "selected": chosen, "best_score_model": best, "equivalent": equivalent,
            "alternatives": alternatives, "reason": reason}


# --------------------------------------------------------------------------- statistiques sur des prévisions
def _weekly_wape(p: pd.DataFrame) -> Optional[float]:
    if p.empty:
        return None
    from src.evaluation.metrics import weekly_sums, with_closed_truth
    # M04-L08 (ML-31) : semaines de 7 jours complètes, jamais tout l'horizon ; ML-55 : jour fermé = réel nul
    w = weekly_sums(with_closed_truth(p).dropna(subset=["y_true", "y_pred"]))
    d = float(w["y_true"].abs().sum())
    return float((w["y_pred"] - w["y_true"]).abs().sum()) / d if d > 0 else None


def metrics(p: pd.DataFrame) -> Dict[str, Any]:
    """Métriques d'un ensemble de lignes prévues (indéfini → None, jamais NaN ni epsilon)."""
    weekly_wape = _weekly_wape(p)
    p = p[p["y_true"].notna()]          # ML-55 : un jour fermé n'entre jamais dans une erreur quotidienne
    if p.empty:
        return {"n": 0, "weekly_WAPE": weekly_wape, "WAPE": None, "MAE": None, "bias_pct": None}
    y, f = p["y_true"].to_numpy(float), p["y_pred"].to_numpy(float)
    s = float(np.abs(y).sum())
    return {"n": int(len(p)), "weekly_WAPE": weekly_wape,
            "WAPE": float(np.abs(f - y).sum()) / s if s > 0 else None,
            "MAE": float(np.mean(np.abs(f - y))),
            "bias_pct": float((f - y).sum()) / float(y.sum()) if y.sum() > 0 else None}


def coverage(p: pd.DataFrame) -> Dict[str, Any]:
    """Couverture d'un candidat sur la population admissible (lignes à vérité connue)."""
    t = p[p["y_true"].notna()]
    n = int(len(t))
    pred = t["y_pred"].notna()
    so = t.assign(_p=pred.to_numpy()).groupby(["series_key", "origin"], sort=False)["_p"].agg(["sum", "count"])
    partial = int(((so["sum"] > 0) & (so["sum"] < so["count"])).sum())
    methods = ({str(k): int(v) for k, v in t["fallback_method"].value_counts().items()}
               if "fallback_method" in t.columns else {})
    from src.forecasting import fallback as fb
    replis = sum(v for k, v in methods.items() if k not in fb.NOT_FALLBACK)      # ML-39 : non déclaré ≠ repli
    return {"rows": n, "predicted": int(pred.sum()), "share": (float(pred.mean()) if n else None),
            "abstentions": int((~pred).sum()), "partial_series_origins": partial,
            "fallback_rows": int(replis), "undeclared_rows": int(methods.get(fb.UNDECLARED, 0)), "methods": methods}


def common_population(preds: Mapping[str, pd.DataFrame], names: Optional[Iterable[str]] = None) -> pd.MultiIndex:
    """Lignes (origine, série, h) à vérité connue prévues par tous les candidats `names`."""
    ok = None
    for n in (names if names is not None else preds):
        p = preds[n]
        from src.evaluation.metrics import measurable      # ML-55 : jour fermé confirmé compris (semaines)
        k = pd.MultiIndex.from_frame(p.loc[measurable(p) & p["y_pred"].notna(), list(KEYS)])
        ok = k if ok is None else ok.intersection(k)
    return ok if ok is not None else pd.MultiIndex.from_tuples([], names=list(KEYS))


def select(preds: Mapping[str, pd.DataFrame], policy: Policy) -> Dict[str, Any]:
    """Décision complète sur des prévisions de backtest (colonnes `origin`, `series_key`, `h`, `y_true`,
    `y_pred`, `fallback_method` facultative). La couverture est mesurée sur la population admissible ; la
    comparaison sur la population commune des candidats admissibles. Lignes triées d'abord (ordre canonique :
    même décision et même empreinte quel que soit l'ordre d'entrée)."""
    preds = {n: p.sort_values(list(KEYS), kind="stable") for n, p in preds.items()}
    cov = {n: coverage(p) for n, p in preds.items()}
    top = max((c["share"] for c in cov.values() if c["share"] is not None), default=None)
    admissible = [n for n in preds if top is None or cov[n]["share"] is None
                  or cov[n]["share"] >= top - policy.coverage_gap]
    common = common_population(preds, admissible)
    stats = {}
    for n, p in preds.items():
        sub = p[pd.MultiIndex.from_frame(p[list(KEYS)]).isin(common)] if n in admissible else p.iloc[:0]
        stats[n] = {**metrics(sub), "coverage": cov[n]["share"]}
    out = decide(stats, policy)
    out["common_rows"] = int(len(common))
    out["coverage_detail"] = cov
    out["metrics"] = {n: {k: v for k, v in s.items() if k != "coverage"} for n, s in stats.items()}
    return out


# --------------------------------------------------------------------------- routage
def _rows_of(p: pd.DataFrame, mask_index: pd.MultiIndex) -> pd.DataFrame:
    return p[pd.MultiIndex.from_frame(p[["origin", "series_key"]]).isin(mask_index)]


def learn_routing(preds: Mapping[str, pd.DataFrame], classes: pd.DataFrame, policy: Policy,
                  level: str = PROFILE) -> Dict[str, Any]:
    """Routage appris sur les prévisions données (période choisie par l'appelant).

    `classes` : une ligne par (origine, série) avec la colonne `classe` = classe L03 de la série À CETTE
    ORIGINE. `level` : `global`, `profil` (groupes de classe) ou `serie` (une décision par série si elle a au
    moins `min_series_origins` origines, sinon son profil, sinon le global)."""
    glob = select(preds, policy)
    doc: Dict[str, Any] = {"version": SELECTION_VERSION, "level": level, "policy": policy.to_dict(),
                           "profile_dimension": PROFILE_DIMENSION, "global": _brief(glob), "profiles": {},
                           "series": {}}
    if level == GLOBAL:
        return _seal(doc)
    cl = classes[["origin", "series_key", "classe"]].drop_duplicates(["origin", "series_key"])
    for c, g in cl.groupby("classe", sort=True):
        idx = pd.MultiIndex.from_frame(g[["origin", "series_key"]])
        sub = {n: _rows_of(p, idx) for n, p in preds.items()}
        n_series = int(g["series_key"].nunique())
        n_rows = int(sum(len(s[s["y_true"].notna()]) for s in sub.values()) / max(len(sub), 1))
        if n_series < policy.min_profile_series or n_rows < policy.min_profile_rows:
            doc["profiles"][str(c)] = {"model": glob["selected"], "level": GLOBAL, "n_series": n_series,
                                       "n_rows": n_rows, "reason": (
                                           f"effectif insuffisant ({n_series} série(s), {n_rows} ligne(s) ; minimum "
                                           f"{policy.min_profile_series} et {policy.min_profile_rows}) : choix global")}
            continue
        d = select(sub, policy)
        doc["profiles"][str(c)] = {**_brief(d), "level": PROFILE, "n_series": n_series, "n_rows": n_rows,
                                   "model": d["selected"]}
    if level == SERIES:
        for key, g in cl.groupby("series_key", sort=True):
            n_or = int(g["origin"].nunique())
            if n_or < policy.min_series_origins:
                continue
            idx = pd.MultiIndex.from_frame(g[["origin", "series_key"]])
            d = select({n: _rows_of(p, idx) for n, p in preds.items()}, policy)
            if d["status"] != "evalue":
                continue
            doc["series"][str(key)] = {**_brief(d), "level": SERIES, "n_origins": n_or, "model": d["selected"]}
    return _seal(doc)


def _brief(d: Dict[str, Any]) -> Dict[str, Any]:
    return {"model": d["selected"], "status": d["status"], "metric": d["metric"],
            "best_score_model": d["best_score_model"], "reason": d["reason"],
            "alternatives": d.get("alternatives", []), "excluded": d["excluded"], "common_rows": d.get("common_rows")}


def _seal(doc: Dict[str, Any]) -> Dict[str, Any]:
    doc.pop("fingerprint", None)
    doc["fingerprint"] = hashlib.sha256(json.dumps(doc, sort_keys=True, ensure_ascii=False,
                                                   default=str).encode("utf-8")).hexdigest()
    return doc


def verify(doc: Dict[str, Any]) -> bool:
    """Empreinte d'un routage relu (document modifié → False)."""
    d = dict(doc)
    fp = d.pop("fingerprint", None)
    raw = json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return fp == hashlib.sha256(raw).hexdigest()


def route(doc: Dict[str, Any], series_key: str, classe: Optional[str]) -> Tuple[Optional[str], str, str]:
    """(modèle, niveau, raison) d'une série dont la classe à l'origine courante est `classe`."""
    s = doc.get("series", {}).get(str(series_key))
    if s is not None:
        return s["model"], SERIES, s["reason"]
    if classe is not None and str(classe) in doc.get("profiles", {}):
        p = doc["profiles"][str(classe)]
        return p["model"], p["level"], p["reason"]
    g = doc["global"]
    why = "choix global" if doc.get("level") == GLOBAL else (
        f"classe « {classe} » sans décision de profil : choix global" if classe is not None
        else "classe inconnue à l'origine : choix global")
    return g["model"], GLOBAL, f"{why} — {g['reason']}"


def apply_routing(doc: Dict[str, Any], preds: Mapping[str, pd.DataFrame], classes: pd.DataFrame) -> pd.DataFrame:
    """Prévision routée : pour chaque (origine, série), la ligne du modèle désigné par `route` (classe de la
    série À CETTE ORIGINE). Colonnes ajoutées : `route_model`, `route_level`. Un modèle absent → erreur."""
    cl = classes[["origin", "series_key", "classe"]].drop_duplicates(["origin", "series_key"])
    cmap = {(o, k): c for o, k, c in cl.itertuples(index=False)}
    first = next(iter(preds.values()))
    pairs = first[["origin", "series_key"]].drop_duplicates()
    chosen = {}
    for o, k in pairs.itertuples(index=False):
        m, lvl, _ = route(doc, k, cmap.get((o, k)))
        if m not in preds:
            raise KeyError(f"routage : modèle {m!r} absent des prévisions")
        chosen[(o, k)] = (m, lvl)
    out = []
    for m in sorted({v[0] for v in chosen.values()}):
        keys = [ok for ok, v in chosen.items() if v[0] == m]
        idx = pd.MultiIndex.from_tuples(keys, names=["origin", "series_key"])
        sub = _rows_of(preds[m], idx).copy()
        sub["route_model"] = m
        sub["route_level"] = [chosen[(o, k)][1] for o, k in sub[["origin", "series_key"]].itertuples(index=False)]
        out.append(sub)
    return pd.concat(out, ignore_index=True).sort_values(list(KEYS), kind="stable").reset_index(drop=True)


def classes_at(profiles: Mapping[str, Any], origin) -> pd.DataFrame:
    """Lignes (origine, série, classe) à partir d'un document `profile_panel` calculé à `origin`."""
    o = pd.Timestamp(origin)
    rows = [(o, k, (p.get("classes") or {}).get(PROFILE_DIMENSION)) for k, p in (profiles.get("series") or {}).items()]
    return pd.DataFrame(rows, columns=["origin", "series_key", "classe"])


@dataclass
class Simulation:
    """Résultat d'une simulation de décision (voir `nested`)."""
    predictions: pd.DataFrame
    decisions: List[Dict[str, Any]] = field(default_factory=list)


def nested(preds: Mapping[str, pd.DataFrame], classes: pd.DataFrame, policy: Policy, level: str, horizon: int,
           min_learning_origins: int = 2) -> Simulation:
    """Simulation honnête : pour chaque origine d'évaluation k, le routage est appris sur les seules origines
    o dont toute la période prévue est connue à k (o + horizon ≤ k), puis appliqué à k. Les origines sans au
    moins `min_learning_origins` origines d'apprentissage ne sont pas évaluées."""
    origins = sorted(pd.to_datetime(pd.concat([p["origin"] for p in preds.values()]).unique()))
    out, decisions = [], []
    for k in origins:
        learn = [o for o in origins if o + pd.Timedelta(days=horizon) <= k]
        if len(learn) < min_learning_origins:
            continue
        lp = {n: p[p["origin"].isin(learn)] for n, p in preds.items()}
        ep = {n: p[p["origin"] == k] for n, p in preds.items()}
        doc = learn_routing(lp, classes[classes["origin"].isin(learn)], policy, level)
        r = apply_routing(doc, ep, classes[classes["origin"] == k])
        out.append(r)
        decisions.append({"origin": str(pd.Timestamp(k).date()), "learning_origins": len(learn),
                          "global": doc["global"]["model"],
                          "profiles": {c: v["model"] for c, v in doc["profiles"].items()},
                          "series_routed": len(doc["series"]), "fingerprint": doc["fingerprint"]})
    preds_out = pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=list(KEYS))
    return Simulation(preds_out, decisions)
