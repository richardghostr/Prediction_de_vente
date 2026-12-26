"""Profilage des séries magasin × produit à une origine (M04-L03).

Le profil décrit ce que l'on sait d'une série **au soir de l'origine** : il ne lit jamais une ligne
postérieure (filtrage explicite, testé). Il lit la sortie de la couche cible L01 (`src.forecasting.target`) :
la colonne cible porte la valeur d'APPRENTISSAGE (NaN hors du masque de la politique) et `day_status` le
statut publié par M03. Un jour inconnu, fermé, en rupture, invalide ou imputé n'est donc jamais compté comme
un zéro observé.

Trois volets, séparés dans chaque profil :

- `statistique` : propriétés de la série observée (fréquence, ADI, CV², niveau, tendance, saisonnalités,
  changement de régime, anomalies, récence) ;
- `qualite` : couverture et jours non admissibles par statut (données manquantes, fermetures, ruptures,
  imputations, invalides, exclusions de la politique) ;
- `metier` : décisions de l'utilisateur ou de la politique (série exclue, politique de cible appliquée).

Les `classes` sont multidimensionnelles (historique, demande, saisonnalités, tendance, régime, activité,
anomalies) : aucune n'est forcée. Données insuffisantes → « indetermine » avec motif. Une valeur indéfinie
est `None` avec motif dans `motifs` (jamais NaN, jamais une division par epsilon). Aucune absence récente de
ventes n'est qualifiée d'abandon : la classe d'activité dit seulement « sans vente récente ».

Le profil **décrit** ; il ne choisit aucun modèle (décision L07).

Références (choix des indicateurs ; les seuils marqués « convention » ne viennent pas de la littérature et
sont à requalifier sur la validation en L07) :

- ADI et CV² et seuils 1,32 / 0,49 : Syntetos, Boylan & Croston (2005), *On the categorization of demand
  patterns*, JORS 56(5) ; même définition que `src.data.demand`.
- Force de saisonnalité F_S = max(0, 1 − Var(R)/Var(S+R)) : Wang, Smith & Hyndman (2006), *Characteristic-based
  clustering for time series data*, DMKD 13(3) ; Hyndman & Athanasopoulos, *Forecasting: Principles and
  Practice* (3e éd.), § 4.3.
- Au moins deux cycles complets pour estimer une saisonnalité : Hyndman & Kostenko (2007), *Minimum sample
  size requirements for seasonal forecasting models*, Foresight 6.
- Tendance : pente de Theil-Sen (Sen 1968, JASA 63) et test de Mann-Kendall (Mann 1945 ; Kendall 1975) ;
  l'autocorrélation gonfle la significativité (Hamed & Rao 1998, J. Hydrology 204) : seuils prudents.
- Changement de régime : un seul point de rupture par minimisation des carrés (segmentation binaire, Scott &
  Knott 1974 ; revue Killick, Fearnhead & Eckley 2012, JASA 107, PELT), segments d'au moins 8 semaines.
- Anomalies : score z modifié (médiane, MAD) > 3,5 : Iglewicz & Hoaglin (1993), *How to Detect and Handle
  Outliers*, ASQC ; calculé sur l'écart de log(1 + q) à la médiane du même jour de semaine (jours de vente),
  pour ne pas confondre le profil hebdomadaire avec une anomalie ; garde de magnitude pour les petits
  comptages (écart ≥ max(5 unités, médiane du jour) : convention), sans laquelle un « 3 » parmi des « 1 »
  serait signalé.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.demand import ADI_CUT, CV2_CUT
from src.data.keys import join_key

PROFILE_VERSION = 1

THRESHOLDS: Dict[str, Any] = {
    # historique (convention, cohérente avec la saisonnalité hebdomadaire : 4 puis 13 semaines)
    "min_admissible_days": 28, "young_age_days": 91,
    # demande (Syntetos-Boylan 2005 ; 5 jours de vente : même minimum que src.data.demand)
    "adi_cut": ADI_CUT, "cv2_cut": CV2_CUT, "min_sale_days": 5,
    # saisonnalité hebdomadaire : ≥ 8 cycles, ≥ 6 valeurs par jour de semaine ; classes (convention)
    "weekly_window_days": 364, "weekly_min_per_weekday": 6, "weekly_strong": 0.5, "weekly_moderate": 0.2,
    # saisonnalité annuelle : ≥ 2 cycles (Hyndman & Kostenko 2007) ; autocorrélation hebdomadaire au retard 52
    "yearly_min_weeks": 104, "yearly_acf": 0.3,
    # semaines : au moins 4 jours admissibles sur 7 pour une moyenne hebdomadaire (convention)
    "week_min_days": 4,
    # tendance : 26 dernières semaines, ≥ 20 valides ; |z| Mann-Kendall ≥ 1,96 et variation ≥ 10 % (convention)
    "trend_weeks": 26, "trend_min_weeks": 20, "trend_z": 1.96, "trend_min_change": 0.10,
    # régime : ≥ 16 semaines valides, segments ≥ 8, |t| de Welch ≥ 4 et rapport des niveaux ≥ 1,5 (convention)
    "regime_max_weeks": 104, "regime_min_weeks": 16, "regime_min_segment": 8, "regime_t": 4.0, "regime_ratio": 1.5,
    # anomalies (Iglewicz & Hoaglin 1993)
    "anomaly_z": 3.5, "anomaly_min_sale_days": 10, "anomaly_min_units": 5.0,
    # activité : aucune vente depuis max(28 j, 5 × ADI) (convention ; jamais « abandonné »)
    "recent_min_days": 28, "recent_adi_factor": 5.0,
    # niveau récent : 28 derniers jours, ≥ 14 admissibles
    "level_window_days": 28, "level_min_days": 14,
}

STATUSES = ("observed", "explicit_zero", "imputed", "unknown", "closed", "stockout", "invalid")


def fingerprint() -> str:
    doc = json.dumps({"version": PROFILE_VERSION, "thresholds": THRESHOLDS}, sort_keys=True, ensure_ascii=True,
                     separators=(",", ":"))
    return hashlib.sha256(doc.encode("ascii")).hexdigest()


def _f(x) -> Optional[float]:
    if x is None:
        return None
    x = float(x)
    return x if np.isfinite(x) else None


def _r(x, nd=4) -> Optional[float]:
    v = _f(x)
    return None if v is None else round(v, nd)


# --------------------------------------------------------------------------- indicateurs élémentaires
def _weekly_means(y: np.ndarray, min_days: int) -> np.ndarray:
    """Moyennes de semaines ALIGNÉES SUR L'ORIGINE (la dernière finit à l'origine), de la plus ancienne à la
    plus récente ; NaN si moins de `min_days` jours admissibles."""
    n = len(y)
    k = n // 7
    if k == 0:
        return np.empty(0)
    blk = y[n - 7 * k:].reshape(k, 7)
    cnt = (~np.isnan(blk)).sum(1)
    with np.errstate(invalid="ignore"):
        m = np.where(cnt > 0, np.nansum(blk, 1) / np.maximum(cnt, 1), np.nan)
    return np.where(cnt >= min_days, m, np.nan)


def _weekly_strength(y: np.ndarray, dow: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
    """F_S (Wang, Smith & Hyndman 2006) sur la fenêtre récente : tendance = moyenne mobile centrée sur 7 jours
    (fenêtre entièrement admissible), saison = moyenne par jour de semaine de l'écart, reste = le solde."""
    T = THRESHOLDS
    y, dow = y[-T["weekly_window_days"]:], dow[-T["weekly_window_days"]:]
    ok = ~np.isnan(y)
    if len(y) < 9:
        return None, "historique_insuffisant"
    v = np.where(ok, y, 0.0)
    c = np.convolve(ok.astype(float), np.ones(7), "valid")
    s = np.convolve(v, np.ones(7), "valid")
    ma = np.full(len(y), np.nan)
    full = c == 7
    ma[3:len(y) - 3] = np.where(full, s / 7.0, np.nan)
    det = y - ma
    good = ~np.isnan(det)
    counts = np.bincount(dow[good], minlength=7)
    if counts.min() < T["weekly_min_per_weekday"]:
        return None, "historique_insuffisant"
    seas = np.bincount(dow[good], weights=det[good], minlength=7) / counts
    S = seas[dow[good]]
    R = det[good] - S
    tot = np.var(S + R)
    if tot <= 0:
        return None, "variance_nulle"
    return float(max(0.0, 1.0 - np.var(R) / tot)), None


def _yearly_acf(w: np.ndarray) -> Tuple[Optional[float], Optional[str]]:
    T = THRESHOLDS
    if len(w) < T["yearly_min_weeks"]:
        return None, "historique_inferieur_a_deux_ans"
    a, b = w[52:], w[:-52]
    ok = ~np.isnan(a) & ~np.isnan(b)
    if ok.sum() < 52:
        return None, "semaines_valides_insuffisantes"
    a, b = a[ok], b[ok]
    sa, sb = a.std(), b.std()
    if sa == 0 or sb == 0:
        return None, "variance_nulle"
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)), None


def _trend(w: np.ndarray) -> Dict[str, Any]:
    T = THRESHOLDS
    w = w[-T["trend_weeks"]:]
    x = np.flatnonzero(~np.isnan(w)).astype(float)
    v = w[~np.isnan(w)]
    out: Dict[str, Any] = {"weeks": int(len(v)), "slope_per_week": None, "relative_change": None, "mk_z": None}
    if len(v) < T["trend_min_weeks"]:
        return {**out, "class": "indetermine", "motif": "semaines_valides_insuffisantes"}
    i, j = np.triu_indices(len(v), 1)
    slopes = (v[j] - v[i]) / (x[j] - x[i])
    slope = float(np.median(slopes))
    sgn = np.sign(v[j] - v[i]).sum()
    n = len(v)
    var = n * (n - 1) * (2 * n + 5) / 18.0
    z = 0.0 if sgn == 0 else (sgn - np.sign(sgn)) / np.sqrt(var)
    level = float(np.mean(v))
    out.update(slope_per_week=_r(slope), mk_z=_r(z, 3))
    if level <= 0:
        return {**out, "class": "indetermine", "motif": "volume_nul"}
    rel = slope * (x[-1] - x[0]) / level
    out["relative_change"] = _r(rel)
    if z >= T["trend_z"] and rel >= T["trend_min_change"]:
        c = "hausse"
    elif z <= -T["trend_z"] and rel <= -T["trend_min_change"]:
        c = "baisse"
    else:
        c = "sans_tendance_nette"
    return {**out, "class": c, "motif": None}


def _regime(w: np.ndarray, week_end: List[pd.Timestamp]) -> Dict[str, Any]:
    T = THRESHOLDS
    w, week_end = w[-T["regime_max_weeks"]:], week_end[-T["regime_max_weeks"]:]
    idx = np.flatnonzero(~np.isnan(w))
    v = w[idx]
    out: Dict[str, Any] = {"weeks": int(len(v)), "change_week_start": None, "level_ratio": None, "welch_t": None}
    m = T["regime_min_segment"]
    if len(v) < T["regime_min_weeks"]:
        return {**out, "class": "indetermine", "motif": "semaines_valides_insuffisantes"}
    cs, cs2 = np.cumsum(v), np.cumsum(v ** 2)
    n = len(v)
    best, kbest = None, None
    for k in range(m, n - m + 1):
        a, b = cs[k - 1], cs[-1] - cs[k - 1]
        sse = (cs2[k - 1] - a * a / k) + (cs2[-1] - cs2[k - 1] - b * b / (n - k))
        if best is None or sse < best - 1e-12:
            best, kbest = sse, k
    if kbest is None:
        return {**out, "class": "indetermine", "motif": "semaines_valides_insuffisantes"}
    left, right = v[:kbest], v[kbest:]
    ml, mr = left.mean(), right.mean()
    se = np.sqrt(left.var(ddof=1) / len(left) + right.var(ddof=1) / len(right))
    week_start = pd.Timestamp(week_end[idx[kbest]]) - pd.Timedelta(days=6)
    out["change_week_start"] = str(week_start.date())
    if se > 0:
        t = (mr - ml) / se
        out["welch_t"] = _r(t, 2)
    else:
        t = None
    lo, hi = min(ml, mr), max(ml, mr)
    ratio = hi / lo if lo > 0 else None
    out["level_ratio"] = _r(ratio, 3)
    if hi == lo:
        return {**out, "class": "aucun", "motif": None}
    strong = (t is None) or abs(t) >= T["regime_t"]           # t indéfini : deux segments constants différents
    big = ratio is None or ratio >= T["regime_ratio"]          # ratio indéfini : niveau nul d'un côté
    if strong and big:
        return {**out, "class": "hausse_de_niveau" if mr > ml else "baisse_de_niveau",
                "motif": None if ratio is not None else "niveau_nul_d_un_cote"}
    return {**out, "class": "aucun", "motif": None}


def _anomalies(pos: np.ndarray, pos_dates: np.ndarray, pos_dow: np.ndarray) -> Dict[str, Any]:
    T = THRESHOLDS
    if len(pos) < T["anomaly_min_sale_days"]:
        return {"class": "indetermine", "count": None, "share": None, "dates": [], "motif": "jours_de_vente_insuffisants"}
    med_wd = np.zeros(7)
    for k in range(7):
        sel = pos[pos_dow == k]
        med_wd[k] = np.median(sel) if len(sel) else np.median(pos)
    ref = med_wd[pos_dow]
    r = np.log1p(pos) - np.log1p(ref)
    med = np.median(r)
    mad = np.median(np.abs(r - med))
    if mad > 0:
        z = 0.6745 * (r - med) / mad
    else:                                   # Iglewicz & Hoaglin : écart absolu moyen × 1,2533
        mean_ad = np.mean(np.abs(r - med))
        if mean_ad == 0:
            return {"class": "aucune", "count": 0, "share": 0.0, "dates": [], "motif": "valeurs_constantes"}
        z = (r - med) / (1.253314 * mean_ad)
    flag = (np.abs(z) > T["anomaly_z"]) & (np.abs(pos - ref) >= np.maximum(T["anomaly_min_units"], ref))
    dates = [str(pd.Timestamp(d).date()) for d in pos_dates[flag][:10]]
    return {"class": "presentes" if flag.any() else "aucune", "count": int(flag.sum()),
            "share": _r(flag.mean()), "dates": dates, "motif": None}


# --------------------------------------------------------------------------- une série
def profile_series(dates: np.ndarray, y: np.ndarray, status: np.ndarray, origin: pd.Timestamp) -> Dict[str, Any]:
    """Profil d'une série. `dates` triées, ≤ origine, quotidiennes (calendrier complété par L01) ; `y` = valeur
    d'apprentissage (NaN = non admissible) ; `status` = statut du jour."""
    T = THRESHOLDS
    motifs: Dict[str, str] = {}
    origin = pd.Timestamp(origin)
    first = pd.Timestamp(dates[0])
    span = (origin - first).days + 1
    # calendrier complet de la première date à l'origine (jours absents des données = non admissibles)
    pos_idx = ((pd.DatetimeIndex(dates) - first).days).to_numpy()
    yy = np.full(span, np.nan)
    st = np.full(span, "unknown", dtype=object)
    yy[pos_idx] = y
    st[pos_idx] = status
    cal = pd.date_range(first, origin, freq="D")
    dow = cal.dayofweek.to_numpy()

    imputed = st == "imputed"
    adm = ~np.isnan(yy)
    real = adm & ~imputed                                    # admissible ET réellement observé
    n_adm, n_real = int(adm.sum()), int(real.sum())
    yr = np.where(real, yy, np.nan)
    pos_mask = real & (yy > 0)
    n_pos = int(pos_mask.sum())
    n_zero = int((real & (yy == 0)).sum())
    counts = {s: int((st == s).sum()) for s in STATUSES}
    policy_excluded = int((~adm & np.isin(st, ["observed", "explicit_zero"])).sum())

    qualite = {
        "calendar_days": span, "admissible_days": n_adm, "observed_days": n_real,
        "coverage": _r(n_real / span), "status_days": counts,
        "excluded_by_policy_days": policy_excluded,      # période non fiable, net négatif, retours inconnus…
        "imputed_days": counts["imputed"], "missing_days": counts["unknown"],
        "closed_days": counts["closed"], "stockout_days": counts["stockout"], "invalid_days": counts["invalid"],
    }

    # historique
    if n_real < T["min_admissible_days"]:
        hist = "insuffisant"
        motifs["historique"] = f"moins de {T['min_admissible_days']} jours observés admissibles"
    elif span < T["young_age_days"]:
        hist = "jeune"
    else:
        hist = "etabli"

    # demande (Syntetos-Boylan, jours réellement observés seulement)
    adi = cv2 = None
    if n_pos:
        adi = n_real / n_pos
        if n_pos >= 2:
            p = yy[pos_mask]
            cv2 = float((p.std() / p.mean()) ** 2)
        else:
            motifs["cv2"] = "un seul jour de vente"
    else:
        motifs["adi"] = motifs["cv2"] = "aucune vente observée"
    if hist == "insuffisant":
        demand = "indetermine"
    elif n_pos == 0:
        demand = "aucune_vente_observee"
    elif n_pos < T["min_sale_days"]:
        demand = "indetermine"
        motifs["demande"] = f"moins de {T['min_sale_days']} jours de vente"
    else:
        demand = ("regulier" if cv2 < T["cv2_cut"] else "erratique") if adi < T["adi_cut"] else \
            ("intermittent" if cv2 < T["cv2_cut"] else "sporadique_volumineux")

    # niveau
    lw = yr[-T["level_window_days"]:]
    recent = float(np.nanmean(lw)) if (~np.isnan(lw)).sum() >= T["level_min_days"] else None
    if recent is None:
        motifs["level_recent"] = f"moins de {T['level_min_days']} jours observés sur les {T['level_window_days']} derniers"
    level = {"mean_daily": _r(np.nanmean(yr)) if n_real else None,
             "mean_daily_recent": _r(recent),
             "median_positive": _r(np.median(yy[pos_mask])) if n_pos else None,
             "total": _r(np.nansum(yr), 2)}
    if not n_real:
        motifs["level"] = "aucun jour observé"

    # saisonnalités, tendance, régime
    fs, why = _weekly_strength(yr, dow) if hist != "insuffisant" else (None, "historique_insuffisant")
    if fs is None:
        weekly = "indetermine"
        motifs["weekly_strength"] = why
    else:
        weekly = "marquee" if fs >= T["weekly_strong"] else "moderee" if fs >= T["weekly_moderate"] else "faible_ou_absente"
    w = _weekly_means(yr, T["week_min_days"])
    week_end = list(pd.date_range(end=origin, periods=len(w), freq="7D"))
    acf, why = _yearly_acf(w)
    if acf is None:
        yearly = "non_identifiable"
        motifs["yearly_acf52"] = why
    else:
        yearly = "presente" if acf >= T["yearly_acf"] else "non_detectee"
    trend = _trend(w)
    regime = _regime(w, week_end)
    anomalies = _anomalies(yy[pos_mask], cal.to_numpy()[pos_mask], dow[pos_mask])

    # activité et récence (jamais « abandonné »)
    last_obs = cal[np.flatnonzero(real)[-1]] if n_real else None
    last_sale = cal[np.flatnonzero(pos_mask)[-1]] if n_pos else None
    since_sale = (origin - last_sale).days if last_sale is not None else None
    if hist == "insuffisant":
        activity = "indeterminee"
    elif n_pos == 0:
        activity = "jamais_vendue_sur_l_historique"
    else:
        limit = max(T["recent_min_days"], T["recent_adi_factor"] * adi)
        activity = "sans_vente_recente" if since_sale >= limit else "active"
    if last_sale is None:
        motifs["days_since_last_sale"] = "aucune vente observée"

    stat = {
        "age_days": span, "first_date": str(first.date()),
        "last_observed_date": str(last_obs.date()) if last_obs is not None else None,
        "last_sale_date": str(last_sale.date()) if last_sale is not None else None,
        "days_since_last_sale": since_sale,
        "sale_days": n_pos, "true_zero_days": n_zero,
        "sale_frequency": _r(n_pos / n_real) if n_real else None,
        "zero_share": _r(n_zero / n_real) if n_real else None,
        "adi": _r(adi), "cv2": _r(cv2), "level": level,
        "weekly_strength": _r(fs), "yearly_acf52": _r(acf),
        "trend": trend, "regime": regime, "anomalies": anomalies,
    }
    if not n_real:
        motifs["sale_frequency"] = motifs["zero_share"] = "aucun jour observé"
    classes = {"historique": hist, "demande": demand, "saisonnalite_hebdomadaire": weekly,
               "saisonnalite_annuelle": yearly, "tendance": trend["class"], "regime": regime["class"],
               "activite": activity, "anomalies": anomalies["class"]}
    return {"classes": classes, "statistique": stat, "qualite": qualite, "motifs": motifs}


# --------------------------------------------------------------------------- un espace
def profile_panel(df: pd.DataFrame, date_col: str, series_cols: Iterable[str], target: str, origin,
                  excluded: Iterable[Tuple[str, ...]] = (), target_report: Optional[Dict[str, Any]] = None
                  ) -> Dict[str, Any]:
    """Profils de toutes les séries d'UN espace à `origin`. `df` : sortie de `load_sales` (cible préparée,
    `day_status` si publié). Les lignes postérieures à l'origine sont ignorées ; `df` n'est pas modifié."""
    cols = list(series_cols)
    origin = pd.Timestamp(origin).normalize()
    d = df.loc[pd.to_datetime(df[date_col]) <= origin, [date_col, *cols, target]
               + (["day_status"] if "day_status" in df.columns else [])].copy()
    d[date_col] = pd.to_datetime(d[date_col]).dt.normalize()
    for c in cols:                                     # identifiants tels qu'écrits (Unicode, zéros initiaux)
        if not (pd.api.types.is_string_dtype(d[c]) or d[c].dtype == object):
            raise ValueError(f"identifiant {c} non textuel ({d[c].dtype}) : zéros initiaux non garantis")
    y = pd.to_numeric(d[target], errors="coerce").to_numpy(float)
    if "day_status" in d.columns:
        has = d["day_status"].notna() & (d["day_status"].astype(str) != "")
        derived = np.where(np.isnan(y), "unknown", np.where(y == 0, "explicit_zero", "observed"))
        status = np.where(has, d["day_status"].astype(str), derived)
    else:
        status = np.where(np.isnan(y), "unknown", np.where(y == 0, "explicit_zero", "observed"))
    d["_y"], d["_s"] = y, status
    d["_k"] = join_key(d, cols)
    d = d.sort_values(["_k", date_col], kind="stable")
    series: Dict[str, Any] = {}
    for key, g in d.groupby("_k", sort=True):
        if g[date_col].duplicated().any():
            raise ValueError(f"série {key} : dates en double à l'origine")
        p = profile_series(g[date_col].to_numpy(), g["_y"].to_numpy(float), g["_s"].to_numpy(object), origin)
        first = g.iloc[0]
        p["ids"] = {c: str(first[c]) for c in cols}
        p["metier"] = {"exclue_par_utilisateur": False}
        series[str(key)] = p
    excl = [{"ids": dict(zip(cols, map(str, k))), "key": " / ".join(map(str, k)),
             "metier": {"exclue_par_utilisateur": True}, "motif": "série exclue par l'utilisateur : non profilée"}
            for k in excluded]
    summary: Dict[str, Dict[str, int]] = {}
    for p in series.values():
        for dim, c in p["classes"].items():
            summary.setdefault(dim, {})
            summary[dim][c] = summary[dim].get(c, 0) + 1
    return {"version": PROFILE_VERSION, "fingerprint": fingerprint(), "origin": str(origin.date()),
            "thresholds": THRESHOLDS,
            "target_policy_sha256": (target_report or {}).get("policy_sha256"),
            "n_series": len(series), "series": series, "excluded": excl, "summary": summary,
            "note": "profil descriptif à l'origine ; aucune sélection de modèle n'en découle (L07)",
            # décisions de validation L03 (D-M04-32)
            "interpretation": {
                "profil": "description à cette origine, pas une preuve définitive ; toute décision qui l'utilise "
                          "le recalcule à sa propre origine",
                "seuils": "seuils marqués « convention » à requalifier sur la validation (L07)",
                "tendance": "mk_z est une statistique descriptive : significativité non confirmée (autocorrélation "
                            "des moyennes hebdomadaires non corrigée)",
                "anomalies": "observations à examiner, jamais supprimées ni corrigées automatiquement"}}
