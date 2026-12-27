"""Consommation sur la durée de protection et stock de sécurité théorique (M05-L03).

Contrat : `docs/module_05/CONTRAT_PROTECTION.md`. Sans FastAPI, déterministe, sans nouvelle dépendance.

- **Durée de protection** `P` (jours calendaires de consommation, à partir du jour de décision `t` inclus) : délai
  (révision continue) ou délai + période de révision (révision périodique). Le délai est converti en jours
  calendaires selon une convention **déclarée** (`jours_calendaires` ou `jours_de_livraison`, comptés sur le
  calendrier de livraison) ; sans convention, abstention. Délai variable : distribution observée (au moins
  `min_lead_observations` lignes entièrement reçues connues à `t`) ou scénarios déclarés (hypothèse).
- **Étalonnage direct des totaux** : pour chaque durée `P`, fenêtres cumulées h = 1 … P issues de prévisions hors
  échantillon (émises à l'origine, avant les observations). Jamais une somme de quantiles journaliers : le
  quantile porte sur le total. Méthode : rapport cumulé réel / prévu, statistique d'ordre prudente de M04
  (`uncertainty._order_stat`), effectif minimal n_min(τ) = ⌈5 / (1 − τ)⌉ et au moins 2 origines.
  Fenêtres disjointes seulement (chevauchement retiré), fenêtres censurées, incomplètes ou à jour inconnu exclues
  et **comptées**, fenêtres à prévision nulle exclues du rapport et comptées (dont celles avec des ventes).
- **Contrôle** chronologique séparé (origines postérieures à la fin de l'étalonnage) : couverture inclusive,
  critère discret C5-D, largeur relative, dispersion par série. Verdict à ±`tolerance` de la cible.
- **Stock de sécurité** = quantile étalonné − prévision centrale sur la même durée, seulement si la nature de la
  prévision centrale est déclarée (moyenne ou médiane, jamais convertie l'une en l'autre).

Le niveau τ est un **niveau nominal de service par cycle** : ce n'est ni une couverture garantie, ni un taux de
satisfaction des quantités (mesurés plus tard, L07-L08).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.evaluation.metrics import with_closed_truth
from src.models import uncertainty as U

CONTINUOUS, PERIODIC = "continue", "periodique"
CALENDAR_DAYS, DELIVERY_DAYS = "jours_calendaires", "jours_de_livraison"
MEAN, MEDIAN = "moyenne", "mediane"
LEAD_DECLARED, LEAD_MEASURED, LEAD_SCENARIOS, LEAD_HYPOTHESIS = (
    "declare", "mesure", "scenarios_declares", "hypothese")
SCOPE_SERIES, SCOPE_GROUP, SCOPE_GLOBAL = "serie", "profil", "global"
QUALIFIED, QUALIFIED_DISCRETE = "qualifie", "qualifie_discret"
EXCESSIVE, INSUFFICIENT, NOT_MEASURABLE = "couverture_excessive", "couverture_insuffisante", "non_mesurable"
HETEROGENEOUS = "etalonnage_heterogene"
METHOD = "rapport cumulé réel/prévu sur la durée de protection, statistique d'ordre prudente (étalonnage direct)"
VERSION = 1


@dataclass(frozen=True)
class Thresholds:
    """Seuils L03, fixés avant toute mesure de développement (`CONTRAT_PROTECTION.md` §5). Configurables :
    toute valeur différente change l'empreinte des décisions."""
    tolerance: float = 0.05            # couverture par profil à ±5 points de la cible (critère L00)
    min_origins: int = U.MIN_ORIGINS   # 2 origines au moins (lignes d'une origine dépendantes)
    min_group_series: int = 5          # un groupe d'une ou deux séries n'est pas un profil
    max_series_share: float = 0.5      # aucune série ne fournit plus de la moitié des fenêtres d'un groupe
    freshness_days: float = 1.0        # relevé de la fin de t − 1 (ou du début de t) au plus
    censored_share_max: float = 0.05   # part des jours en rupture ≤ 1 − τ pour τ ≤ 95 %
    censor_window_days: int = 364      # censure mesurée sur la dernière année connue à t
    min_lead_observations: int = 10    # distribution de délais « mesurée » : 10 lignes entièrement reçues
    short_history_days: int = 182      # historique de moins de 6 mois : B au mieux (ML-45, PLAN_VALIDATION §2)
    z1_days: int = 56                  # règle Z1 de M04 (`zero_rule.DAYS`)
    series_spread_gap: float = 0.10    # dispersion publiée : séries dont la couverture est < τ − 10 points
    series_spread_min_windows: int = 5
    # durcissement après la mesure de développement (D-M05-28) : la dispersion par série devient bloquante pour les
    # portées profil et global — séries sous τ − 10 points plus nombreuses que l'attendu binomial + 2 écarts-types
    heterogeneity_z: float = 2.0
    # M05-L06 (R1b, D-M05-50) : changement de régime récent → B. Exploratoire, vérifiée sur graines indépendantes.
    regime_recent_days: int = 28
    regime_base_days: int = 364
    regime_ratio: float = 1.5          # alerte si m28 / mb hors de [1/1,5 ; 1,5]
    regime_z: float = 3.0              # … et |m28 − mb| > 3 écarts-types des moyennes de 28 jours de la série
    regime_min_blocks: int = 6
    # M05-L08-A (STK-15, PROTOCOLE_L08_A §6) : règle de censure. « reference » (défaut) : tout jour censuré sur la
    # dernière année → B. « qualite_fenetres » (variante R15, évaluée, jamais le défaut sans décision) : B seulement si
    # part > censure_alt_share, rupture dans les censure_recent_days derniers jours ou série de censure_alt_run jours.
    censure_rule: str = "reference"
    censure_alt_share: float = 0.01
    censure_recent_days: int = 28
    censure_alt_run: int = 3

    def n_min(self, level: float) -> int:
        return U.n_min(level)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return digest(self.as_dict())


def digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ durée de protection
def _to_calendar_days(t: pd.Timestamp, lead: float, unit: Optional[str],
                      delivery: Optional[Mapping[pd.Timestamp, str]]) -> Tuple[Optional[int], List[str]]:
    if unit == CALENDAR_DAYS:
        if lead != int(lead) or lead < 0:
            return None, ["delai_non_entier"]
        return int(lead), []
    if unit == DELIVERY_DAYS:
        if lead != int(lead) or lead < 0:
            return None, ["delai_non_entier"]
        if not delivery:
            return None, ["calendrier_livraison_incomplet"]
        n, d = 0, t
        for _ in range(3 * 366):                     # borne : aucune boucle sans fin
            if n == int(lead):
                return int((d - t).days), []
            d = d + pd.Timedelta(days=1)
            st = delivery.get(d)
            if st is None:
                return None, ["calendrier_livraison_incomplet"]
            n += st == "ouvert"
        return None, ["calendrier_livraison_incomplet"]
    return None, ["convention_delai_inconnue"]


def protection_period(t, *, review: str, lead_unit: Optional[str], review_days: int = 0,
                      lead_days: Optional[float] = None, lead_source: Optional[str] = None,
                      observed_leads: Optional[Sequence[float]] = None,
                      lead_scenarios: Optional[Mapping[float, float]] = None,
                      delivery_calendar: Optional[Mapping[Any, str]] = None,
                      receipts_before_sales: Optional[bool] = True,
                      thresholds: Thresholds = Thresholds(),
                      delivery_postponement: Optional[str] = None) -> Dict[str, Any]:
    """Durées de protection (jours calendaires de consommation) et leurs probabilités.

    Priorité : distribution observée (≥ `min_lead_observations`), puis délai déclaré, puis scénarios déclarés,
    sinon abstention `delai_inconnu`. `lead_source="hypothese"` marque un délai saisi comme hypothèse (niveau B).
    `receipts_before_sales` : ordre du jour d'arrivée ; `False` ou `None` (conditionnel) ajoute ce jour à la durée.
    `delivery_calendar` : jour → ouvert | ferme du magasin ; un jour absent reste inconnu.
    `delivery_postponement="jour_ouvert_suivant"` (M05-L08-A, STK-17) : une arrivée un jour de livraison fermé est
    reportée au premier jour ouvert CONNU à t (même règle que la projection) ; la durée est alors déterminée par le
    calendrier, sans incertitude de délai ajoutée ; un jour inconnu avant un jour ouvert reste un motif."""
    if delivery_postponement not in (None, "jour_ouvert_suivant"):
        raise ValueError("Règle de report inconnue (seule « jour_ouvert_suivant » est reconnue).")
    if review not in (CONTINUOUS, PERIODIC):
        raise ValueError("révision : continue ou periodique")
    t = pd.Timestamp(t).normalize()
    deliv = {pd.Timestamp(k).normalize(): v for k, v in (delivery_calendar or {}).items()}
    reasons: List[str] = []
    obs = [float(x) for x in (observed_leads or []) if x is not None and not math.isnan(float(x))]
    if len(obs) >= thresholds.min_lead_observations:
        vals, counts = np.unique(np.asarray(obs), return_counts=True)
        leads, source = {float(v): float(c) / len(obs) for v, c in zip(vals, counts)}, LEAD_MEASURED
        unit = CALENDAR_DAYS                           # délais observés : dates de commande et de réception
    elif lead_days is not None:
        leads, source, unit = {float(lead_days): 1.0}, lead_source or LEAD_DECLARED, lead_unit
        if obs:
            reasons.append("delais_observes_insuffisants")
    elif lead_scenarios:
        tot = float(sum(lead_scenarios.values()))
        leads = {float(k): float(v) / tot for k, v in sorted(lead_scenarios.items())}
        source, unit = LEAD_SCENARIOS, lead_unit
    else:
        return {"durations": {}, "reasons": ["delai_inconnu"], "lead_source": None, "review": review}
    if source == LEAD_HYPOTHESIS:
        reasons.append("delai_hypothese")
    if source == LEAD_SCENARIOS:
        reasons.append("scenarios_delai_declares")
    extra = 0 if receipts_before_sales else 1
    if receipts_before_sales is None:
        reasons.append("ordre_intrajournalier_conditionnel")
    elif receipts_before_sales is False:
        reasons.append("ordre_ventes_avant_receptions_le_jour_d_arrivee")
    r = int(review_days) if review == PERIODIC else 0
    if review == PERIODIC and r <= 0:
        return {"durations": {}, "reasons": ["periode_revision_inconnue"], "lead_source": source, "review": review}
    durations: Dict[int, float] = {}
    arrivals: Dict[int, List[int]] = {}
    postponed: Dict[float, int] = {}

    def _shift(day: pd.Timestamp) -> Tuple[int, Optional[str]]:
        """Jours de report d'une arrivée à `day` (0 si ouvert) ; motif si le calendrier ne permet pas de conclure."""
        if delivery_postponement is None or deliv.get(day) != "ferme":
            return 0, None
        for k in range(1, 61):
            st_ = deliv.get(day + pd.Timedelta(days=k))
            if st_ is None:
                return 0, "calendrier_livraison_inconnu"
            if st_ == "ouvert":
                return k, None
        return 0, "calendrier_livraison_incomplet"

    for lead, prob in leads.items():
        lc, why = _to_calendar_days(t + pd.Timedelta(days=r), lead, unit, deliv) if r else \
            _to_calendar_days(t, lead, unit, deliv)
        if lc is None:
            return {"durations": {}, "reasons": sorted(set(reasons + why)), "lead_source": source,
                    "review": review}
        arrival = t + pd.Timedelta(days=r + lc)
        sh, why_sh = _shift(arrival)
        if why_sh:
            reasons.append(why_sh)
        if sh:
            postponed[float(lead)] = sh
            arrival = arrival + pd.Timedelta(days=sh)
        p = r + lc + sh + extra
        st = deliv.get(arrival)
        if st is None:
            reasons.append("calendrier_livraison_inconnu")
        elif st == "ferme":
            reasons.append("arrivee_jour_livraison_ferme")
        durations[p] = durations.get(p, 0.0) + prob
        # L04 : arrivée de la commande passée à t (décalage depuis t) ; la protection court jusqu'à l'arrivée de la
        # commande suivante (t + r + délai)
        now = _to_calendar_days(t, lead, unit, deliv)[0] if r else lc
        if now is not None and delivery_postponement is not None:
            now = now + _shift(t + pd.Timedelta(days=now))[0]
        arrivals.setdefault(p, []).append(now)                # None : arrivée non datable (calendrier)
    out = {"durations": dict(sorted(durations.items())), "reasons": sorted(set(reasons)), "lead_source": source,
           "review": review, "review_days": r, "lead_unit": unit, "leads": leads,
           "max_days": max(durations), "decision_date": str(pd.Timestamp(t).normalize().date()),
           "arrivals": {k: sorted(set(v), key=lambda x: (x is None, x or 0)) for k, v in arrivals.items()}}
    if delivery_postponement is not None:
        out["postponed_days"] = postponed
        out["delivery_postponement"] = delivery_postponement
    return out


def unambiguous_leads(rows: Iterable[Mapping[str, Any]], delivery_calendar: Optional[Mapping[Any, str]], *,
                      supplier_id: Optional[str] = None) -> Dict[str, Any]:
    """Délais observés (jours calendaires) des commandes entièrement reçues, sans les réceptions dont le délai nominal
    est indéterminable (M05-L08-A, STK-17) : une réception le premier jour ouvert après un jour de livraison fermé ou
    inconnu peut venir d'un report calendaire (délai nominal plus court, inconnu) → exclue et comptée. Autres
    fournisseurs et commandes non reçues exclus et comptés. `rows` : {placed, receipt, status, supplier_id}."""
    deliv = {pd.Timestamp(k).normalize(): v for k, v in (delivery_calendar or {}).items()}
    leads: List[int] = []
    excluded: Dict[str, int] = {}

    def skip(why: str) -> None:
        excluded[why] = excluded.get(why, 0) + 1

    for r in rows:
        if supplier_id is not None and r.get("supplier_id") not in (None, supplier_id):
            skip("autre_fournisseur")
            continue
        if r.get("status") != "recue" or r.get("receipt") is None:
            skip("non_recue")
            continue
        p0 = pd.Timestamp(r["placed"]).normalize()
        r0 = pd.Timestamp(r["receipt"]).normalize()
        prev = r0 - pd.Timedelta(days=1)
        if prev >= p0 and deliv.get(prev) != "ouvert":
            skip("report_calendaire_ambigu")
            continue
        leads.append(int((r0 - p0).days))
    return {"leads": leads, "excluded": excluded}


# --------------------------------------------------------------------------------------------- fenêtres cumulées
def windows(preds: pd.DataFrame, duration: int) -> pd.DataFrame:
    """Totaux réel / prévu sur h = 1 … `duration` par (série, origine), à partir de prévisions hors échantillon.

    `preds` : `series_key`, `origin`, `h`, `y_true` (vide = jour inconnu), `y_pred`, et facultativement `closed`
    (fermeture confirmée : réel nul), `censored` (rupture). Une fenêtre est retenue si ses `duration` jours sont
    présents, prévus, connus et non censurés ; les autres sont comptées par motif (`attrs["excluded"]`)."""
    d = int(duration)
    p = with_closed_truth(preds)
    p = p[p["h"].between(1, d)]
    cens = p["censored"].fillna(False).astype(bool) if "censored" in p.columns else pd.Series(False, index=p.index)
    p = p.assign(_n=1, _pred_ok=p["y_pred"].notna(), _true_ok=p["y_true"].notna(), _cens=cens)
    p = p.sort_values(["series_key", "origin", "h"], kind="stable")
    g = p.groupby(["series_key", "origin"], sort=True)
    a = g.agg(n=("_n", "sum"), nh=("h", "nunique"), pred_ok=("_pred_ok", "all"), true_ok=("_true_ok", "all"),
              censored=("_cens", "any"), y_cum=("y_true", "sum"), p_cum=("y_pred", "sum")).reset_index()
    incomplete = (a["nh"] < d) | (a["n"] != a["nh"]) | ~a["pred_ok"]
    censored = ~incomplete & a["censored"]
    unknown = ~incomplete & ~censored & ~a["true_ok"]
    keep = ~(incomplete | censored | unknown)
    out = a.loc[keep, ["series_key", "origin", "y_cum", "p_cum"]].copy()
    out["origin"] = pd.to_datetime(out["origin"]).dt.normalize()
    out["last_day"] = out["origin"] + pd.Timedelta(days=d)
    out = out.reset_index(drop=True)
    out.attrs["duration"] = d
    out.attrs["excluded"] = {"incompletes": int(incomplete.sum()), "censurees": int(censored.sum()),
                             "jour_inconnu": int(unknown.sum())}
    return out


def disjoint(w: pd.DataFrame, duration: int) -> pd.DataFrame:
    """Fenêtres disjointes par série (première origine, puis la suivante dont la fenêtre ne recouvre pas la
    précédente) : des totaux qui se recouvrent ne sont pas des observations indépendantes."""
    keep = []
    for _, g in w.sort_values(["series_key", "origin"], kind="stable").groupby("series_key", sort=True):
        last = None
        for i, o in zip(g.index, g["origin"]):
            if last is None or (o - last).days >= duration:
                keep.append(i)
                last = o
    out = w.loc[keep].reset_index(drop=True)
    out.attrs = dict(w.attrs)
    out.attrs["overlapping_removed"] = int(len(w) - len(out))
    return out


# --------------------------------------------------------------------------------------------- étalonnage
def _table(w: pd.DataFrame, level: float, th: Thresholds, group: bool) -> Dict[str, Any]:
    zero = w["p_cum"] <= 0
    ok = w[~zero]
    r = np.sort((ok["y_cum"] / ok["p_cum"]).to_numpy(float))
    n, n_series = int(len(r)), int(ok["series_key"].nunique())
    share = float(ok["series_key"].value_counts(normalize=True).max()) if n else None
    out: Dict[str, Any] = {
        "n": n, "n_series": n_series, "n_origins": int(ok["origin"].nunique()), "max_series_share": share,
        "excluded_zero_forecast": int(zero.sum()),
        "excluded_zero_forecast_with_sales": int((zero & (w["y_cum"] > 0)).sum()),
        "period": [str(w["origin"].min().date()), str(w["last_day"].max().date())] if len(w) else None,
        "ratio_quantile": None, "ratios": None, "motif": None}
    need = th.n_min(level)
    if n < need:
        out["motif"] = f"effectif insuffisant ({n} fenêtres, au moins {need})"
    elif out["n_origins"] < th.min_origins:
        out["motif"] = f"moins de {th.min_origins} origines"
    elif group and n_series < th.min_group_series:
        out["motif"] = f"groupe trop petit ({n_series} séries, au moins {th.min_group_series})"
    elif group and share is not None and share > th.max_series_share:
        out["motif"] = f"groupe non homogène : une série fournit {share:.0%} des fenêtres"
    else:
        out["ratio_quantile"] = U._order_stat(r, level)
        out["ratios"] = r.tolist()
    return out


def calibrate(w: pd.DataFrame, level: float, t, *, groups: Optional[Mapping[str, str]] = None,
              calibration_end=None, thresholds: Thresholds = Thresholds()) -> Dict[str, Any]:
    """Tables par série, par groupe (`groups` : série → profil connu à la fin de l'étalonnage) et globale.

    Seules les fenêtres dont le dernier jour est **antérieur à `t`** (et à `calibration_end` si fourni) sont lues :
    aucune observation postérieure à la décision. Les fenêtres doivent être disjointes (`disjoint`)."""
    t = pd.Timestamp(t).normalize()
    end = min(t, pd.Timestamp(calibration_end).normalize()) if calibration_end is not None else t
    cw = w[w["last_day"] < end]
    th = thresholds
    series = {str(k): _table(g, level, th, False) for k, g in cw.groupby("series_key", sort=True)}
    grp: Dict[str, Any] = {}
    if groups:
        gcol = cw["series_key"].map(lambda k: groups.get(str(k)))
        for name, g in cw.groupby(gcol, sort=True):
            grp[str(name)] = _table(g, level, th, True)
    tables = {"version": VERSION, "method": METHOD, "level": level, "duration": w.attrs.get("duration"),
              "calibration_end": str(end.date()), "series": series, "groups": grp,
              "global": _table(cw, level, th, True),
              "excluded": {**w.attrs.get("excluded", {}),
                           "chevauchement": int(w.attrs.get("overlapping_removed", 0)),
                           "posterieures_a_l_etalonnage": int(len(w) - len(cw))},
              "thresholds": th.as_dict()}
    tables["digest"] = digest({k: v for k, v in tables.items() if k != "digest"})
    return tables


def _binom_cdf(k: int, n: int, p: float) -> float:
    return float(sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(0, max(-1, k) + 1)))


def _cover(sub: pd.DataFrame, rq: float, level: float, th: Thresholds, pooled: bool = False) -> Dict[str, Any]:
    y = sub["y_cum"].to_numpy(float)
    p = sub["p_cum"].to_numpy(float)
    q = p * rq
    n = int(len(y))
    out: Dict[str, Any] = {"n": n, "coverage": float(np.mean(y <= q + U.DISCRETE_TOL)) if n else None,
                           "relative_width": float((q - p).sum() / p.sum()) if n and p.sum() > 0 else None,
                           "discrete": U.discrete_check(y, q, level), "verdict": None}
    if n < th.n_min(level):
        out["verdict"] = NOT_MEASURABLE
        return out
    c = out["coverage"]
    if abs(c - level) <= th.tolerance + 1e-12:
        out["verdict"] = QUALIFIED
    elif c > level:
        out["verdict"] = QUALIFIED_DISCRETE if out["discrete"]["ok"] else EXCESSIVE
    else:
        out["verdict"] = INSUFFICIENT
    per = sub.assign(_c=(y <= q + U.DISCRETE_TOL)).groupby("series_key")["_c"].agg(["mean", "size"])
    per = per[per["size"] >= th.series_spread_min_windows]
    out["series_measured"] = int(len(per))
    below = int((per["mean"] < level - th.series_spread_gap).sum())
    out["series_below_gap"] = below
    # attendu si chaque série était couverte au niveau τ : P(couverture < τ − écart) = P(X < (τ − écart)·n),
    # X ~ Binomiale(n, τ)
    probs = [_binom_cdf(int(math.ceil(round((level - th.series_spread_gap) * int(m), 9))) - 1, int(m), level)
             for m in per["size"]]
    exp = float(sum(probs))
    sd = float(math.sqrt(sum(x * (1 - x) for x in probs)))
    out["series_below_gap_expected"] = exp
    out["series_below_gap_limit"] = exp + th.heterogeneity_z * sd
    out["heterogeneous"] = bool(pooled and below > exp + th.heterogeneity_z * sd)
    if out["heterogeneous"] and out["verdict"] in (QUALIFIED, QUALIFIED_DISCRETE):
        out["verdict"] = HETEROGENEOUS
    return out


def control(tables: Dict[str, Any], w: pd.DataFrame, t, *, groups: Optional[Mapping[str, str]] = None,
            thresholds: Thresholds = Thresholds()) -> Dict[str, Any]:
    """Contrôle sur les fenêtres dont l'origine suit la fin de l'étalonnage et dont le dernier jour précède `t`.
    Fenêtres à prévision nulle : comptées, jamais couvertes ni non couvertes (le rapport ne s'y applique pas)."""
    t = pd.Timestamp(t).normalize()
    start = pd.Timestamp(tables["calibration_end"])
    cw = w[(w["origin"] >= start) & (w["last_day"] < t)]
    zero = cw["p_cum"] <= 0
    zero_info = {"excluded_zero_forecast": int(zero.sum()),
                 "excluded_zero_forecast_with_sales": int((zero & (cw["y_cum"] > 0)).sum())}
    cw = cw[~zero]
    level = tables["level"]
    out: Dict[str, Any] = {"period": [str(start.date()), str((t - pd.Timedelta(days=1)).date())], **zero_info,
                           "series": {}, "groups": {}, "global": None}
    for k, g in cw.groupby("series_key", sort=True):
        tb = tables["series"].get(str(k))
        if tb and tb["ratio_quantile"] is not None:
            out["series"][str(k)] = _cover(g, tb["ratio_quantile"], level, thresholds)
    if groups:
        gcol = cw["series_key"].map(lambda k: groups.get(str(k)))
        for name, g in cw.groupby(gcol, sort=True):
            tb = tables["groups"].get(str(name))
            if tb and tb["ratio_quantile"] is not None:
                out["groups"][str(name)] = _cover(g, tb["ratio_quantile"], level, thresholds, pooled=True)
    if tables["global"]["ratio_quantile"] is not None and len(cw):
        out["global"] = _cover(cw, tables["global"]["ratio_quantile"], level, thresholds, pooled=True)
    out["digest"] = digest(out)
    return out


def select_scope(series_key: str, group: Optional[str], tables: Dict[str, Any], ctrl: Dict[str, Any]
                 ) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]], List[str]]:
    """Règle fixée avant mesure : série si sa propre table est qualifiée au contrôle, sinon son profil, sinon le
    global (niveau B au mieux) ; aucune table qualifiée → aucune quantité. Renvoie (portée, table, contrôle,
    motifs)."""
    reasons: List[str] = []
    cands = [(SCOPE_SERIES, tables["series"].get(series_key), ctrl["series"].get(series_key))]
    if group is not None:
        cands.append((SCOPE_GROUP, tables["groups"].get(group), ctrl["groups"].get(group)))
    cands.append((SCOPE_GLOBAL, tables["global"], ctrl["global"]))
    seen_bad = None
    for scope, tb, ct in cands:
        if not tb or tb["ratio_quantile"] is None or not ct:
            continue
        if ct["verdict"] in (QUALIFIED, QUALIFIED_DISCRETE):
            if scope == SCOPE_GLOBAL:
                reasons.append("etalonnage_commun_seulement")
            if seen_bad:                      # un constat plus fin (série ou profil) n'est jamais effacé
                reasons.append(seen_bad)
            return scope, tb, ct, sorted(set(reasons))
        if ct["verdict"] in (EXCESSIVE, INSUFFICIENT, HETEROGENEOUS) and seen_bad is None:
            seen_bad = ct["verdict"]          # une table non mesurable n'est pas un constat : aucun motif
    if seen_bad == HETEROGENEOUS:
        reasons.append(HETEROGENEOUS)
    if seen_bad == EXCESSIVE or (ctrl["global"] or {}).get("verdict") == EXCESSIVE:
        reasons.append(EXCESSIVE)
    elif seen_bad == INSUFFICIENT or (ctrl["global"] or {}).get("verdict") == INSUFFICIENT:
        reasons.append(INSUFFICIENT)
    reasons.append("quantile_non_qualifie")
    return None, None, None, sorted(set(reasons))


# --------------------------------------------------------------------------------------------- résultat par série
def _weighted_quantile(values: np.ndarray, weights: np.ndarray, level: float) -> float:
    o = np.argsort(values, kind="stable")
    v, w = values[o], weights[o]
    c = np.cumsum(w) / w.sum()
    return float(v[min(len(v) - 1, int(np.searchsorted(c, level - 1e-12)))])


def protect(series_key: str, *, period: Dict[str, Any], central: Mapping[int, Optional[float]],
            central_kind: Optional[str], level: float, scoped: Mapping[int, Tuple],
            thresholds: Thresholds = Thresholds(),
            mixture_control: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Quantile étalonné de la consommation cumulée sur la durée de protection et stock de sécurité.

    `central` : durée → somme des prévisions centrales émises au plus tard à `t` pour les jours t … t + P − 1
    (`None` si un jour manque). `scoped` : durée → résultat de `select_scope`. Délai variable : mélange pondéré
    des rapports étalonnés de chaque durée (jamais une somme ni une moyenne de quantiles)."""
    durations: Dict[int, float] = period.get("durations") or {}
    reasons = list(period.get("reasons") or [])
    res: Dict[str, Any] = {"series_key": series_key, "level": level, "nominal_cycle_service": level,
                           "service_obtenu": None, "fill_rate": None,
                           "service_note": "niveau nominal de service par cycle : ni garantie, ni taux de "
                                           "satisfaction des quantités (mesurés en L07-L08)",
                           "method": METHOD, "durations": {str(k): v for k, v in durations.items()},
                           "review": period.get("review"), "lead_source": period.get("lead_source"),
                           "central": None, "central_kind": central_kind, "quantile": None, "target_stock": None,
                           "safety_stock": None, "safety_stock_definition": None, "scope": None,
                           "calibration": None, "control": None, "operational": False}
    if not durations:
        res["reasons"] = sorted(set(reasons))
        res["digest"] = digest(res)
        return res
    if any(central.get(p) is None for p in durations):
        reasons.append("prevision_indisponible")
    elif all(float(central[p]) <= 0 for p in durations):
        reasons.append("prevision_nulle_revue_humaine")
    picks = {p: scoped.get(p) for p in durations}
    if any(v is None or v[0] is None for v in picks.values()):
        for v in picks.values():
            reasons += list(v[3]) if v else ["quantile_non_qualifie"]
        reasons.append("quantile_non_qualifie")
    blocking = {"prevision_indisponible", "prevision_nulle_revue_humaine", "quantile_non_qualifie"}
    if not blocking & set(reasons):
        for v in picks.values():
            reasons += list(v[3])
        cen = {p: float(central[p]) for p in durations}
        mean_central = float(sum(durations[p] * cen[p] for p in durations))
        if len(durations) == 1:
            (p,) = durations
            q = cen[p] * picks[p][1]["ratio_quantile"]
        else:
            vals, wts = [], []
            for p, prob in durations.items():
                r = np.asarray(picks[p][1]["ratios"], float)
                vals.append(cen[p] * r)
                wts.append(np.full(len(r), prob / len(r)))
            q = _weighted_quantile(np.concatenate(vals), np.concatenate(wts), level)
            mc = mixture_control or {}
            if mc.get("kind") == "melange_delais" and mc.get("level") == level and \
                    mc.get("verdict") in (QUALIFIED, QUALIFIED_DISCRETE) and mc.get("period") and \
                    period.get("decision_date") and \
                    pd.Timestamp(mc["period"][1]) < pd.Timestamp(period["decision_date"]):
                res["mixture_control"] = {k: mc.get(k) for k in ("n", "coverage", "verdict", "period", "digest")}
            else:                                           # G1 absent ou non qualifié (D-M05-28, D-M05-51)
                reasons.append("melange_delais_non_controle")
        res.update(central=mean_central, quantile=q, target_stock=q,
                   scope=sorted({v[0] for v in picks.values()})[0] if len({v[0] for v in picks.values()}) == 1
                   else "mixte",
                   calibration={str(p): {k: picks[p][1][k] for k in ("n", "n_series", "n_origins", "period",
                                                                     "excluded_zero_forecast",
                                                                     "excluded_zero_forecast_with_sales")}
                                for p in durations},
                   control={str(p): {k: picks[p][2].get(k) for k in ("n", "coverage", "relative_width", "verdict",
                                                                     "series_measured", "series_below_gap")}
                            for p in durations})
        if central_kind in (MEAN, MEDIAN):
            res["safety_stock"] = q - mean_central
            res["safety_stock_definition"] = (f"quantile {level:.0%} de la consommation cumulée sur la durée de "
                                              f"protection − prévision centrale ({central_kind}) sur la même durée")
            if res["safety_stock"] < 0:
                reasons.append("stock_securite_negatif")
        else:
            reasons.append("nature_prevision_centrale_inconnue")
        res["operational"] = True
    res["reasons"] = sorted(set(reasons))
    res["digest"] = digest(res)
    return res


# --------------------------------------------------------------------------------------------- historique d'une série
def history_flags(dates: Iterable, y: Iterable, status: Iterable, t, thresholds: Thresholds = Thresholds()
                  ) -> Dict[str, Any]:
    """Faits d'historique connus à `t` (jours < t) : âge, part des jours en rupture sur la dernière année,
    règle Z1 (z1_days derniers jours observés et nuls) et reprise après une absence de vente d'au moins z1_days
    jours observés terminée dans les z1_days derniers jours.

    M05-L08-A (STK-15, STK-16) : `censored_recent` (rupture dans les `censure_recent_days` derniers jours),
    `censored_max_run` (plus longue série de jours de rupture), `inactivity_undetermined`. Un jour de rupture AVEC
    ventes est une vente ; un jour de rupture sans vente ou inconnu n'est jamais un zéro observé ; un jour fermé est
    sauté pour la reprise (ni zéro, ni inconnu). Z1 inchangé (règle M04 : 56 jours calendaires observés et nuls)."""
    t = pd.Timestamp(t).normalize()
    f = pd.DataFrame({"d": pd.to_datetime(list(dates)).normalize(), "y": pd.to_numeric(list(y), errors="coerce"),
                      "s": [str(s) for s in status]})
    f = f[f["d"] < t].sort_values("d")
    th = thresholds
    if f.empty:
        return {"age_days": 0, "observed_days": 0, "censored_share": None, "z1": False, "reprise": False,
                "inactivity_undetermined": False, "censored_recent": False, "censored_max_run": 0}
    age = int((t - f["d"].iloc[0]).days)
    lo = t - pd.Timedelta(days=th.censor_window_days)
    last = f[f["d"] >= lo]
    stock = int((last["s"] == "stockout").sum())
    obs = int(((last["s"] != "stockout") & last["y"].notna() & (last["s"] != "closed")).sum())
    share = stock / (stock + obs) if stock + obs else None
    rng = pd.date_range(f["d"].iloc[0], t - pd.Timedelta(days=1))
    full = pd.Series(np.nan, index=rng)
    ok = f[f["s"].isin(["observed", "explicit_zero"]) & f["y"].notna()]
    full.loc[ok["d"].to_numpy()] = ok["y"].to_numpy(float)
    # état de chaque jour calendaire : 0 zéro observé, 1 vente (observée ou pendant une rupture), 2 sans
    # information (rupture sans vente, inconnu, absent), 3 fermé
    state = np.full(len(rng), 2, dtype=np.int8)
    pos = rng.get_indexer(f["d"])
    sv, yv = f["s"].to_numpy(), f["y"].to_numpy(float)
    obs_m = np.isin(sv, ["observed", "explicit_zero"]) & ~np.isnan(yv)
    state[pos[obs_m]] = np.where(yv[obs_m] > 0, 1, 0)
    sale_cens = (sv == "stockout") & ~np.isnan(yv) & (yv > 0)
    state[pos[sale_cens]] = 1
    state[pos[sv == "closed"]] = 3
    cens_days = (rng >= lo)
    cs = np.zeros(len(rng), bool)
    cs[pos[sv == "stockout"]] = True
    cs &= cens_days
    run, best = 0, 0
    for v in cs:
        run = run + 1 if v else 0
        best = max(best, run)
    recent = bool(cs[rng >= t - pd.Timedelta(days=th.censure_recent_days)].any())
    k = th.z1_days
    tail = full.iloc[-k:]
    z1 = bool(len(tail) == k and tail.notna().all() and (tail == 0).all())
    reprise, undetermined = False, False

    def window_before(end: int) -> np.ndarray:
        """États des k derniers jours non fermés strictement avant l'indice `end`."""
        prev = state[:end]
        return prev[prev != 3][-k:]

    if not z1:
        sales = np.flatnonzero(state == 1)
        recent_sales = sales[rng[sales] >= t - pd.Timedelta(days=k)] if len(sales) else sales
        if len(recent_sales):
            w = window_before(int(recent_sales[0]))
            if len(w) == k and not (w == 1).any():
                reprise = bool((w == 0).all())
                undetermined = not reprise                 # aucune vente, au moins un jour sans information
        else:
            w = state[state != 3][-k:]
            if len(w) == k and not (w == 1).any() and (w == 2).any():
                undetermined = True                        # inactif ou en rupture : indéterminable
    return {"age_days": age, "observed_days": int(f["y"].notna().sum()), "censored_share": share,
            "censored_days": stock, "z1": z1, "reprise": reprise, "regime_change": regime_change(full, t, th),
            "inactivity_undetermined": bool(undetermined), "censored_recent": recent, "censored_max_run": int(best)}


def regime_change(full: pd.Series, t, thresholds: Thresholds = Thresholds()) -> Optional[bool]:
    """R1b (M05-L06, D-M05-50) : changement de niveau récent, avec le passé seulement. `full` : ventes quotidiennes
    observées (NaN = jour non observé : rupture, fermeture, inconnu) indexées par date, jours < t.

    m28 = moyenne des 28 derniers jours observés, mb = moyenne de [t − 364, t − 28) ; alerte si m28 / mb sort de
    [2/3 ; 3/2] et |m28 − mb| dépasse 3 écarts-types des moyennes de blocs de 28 jours de la série sur la même base
    (les ventes groupées ne sont pas poissonniennes). None : non évaluable (moins de 14 jours récents, 28 jours de
    base ou 6 blocs d'au moins 14 jours observés)."""
    th = thresholds
    t = pd.Timestamp(t).normalize()
    rd, bd = th.regime_recent_days, th.regime_base_days
    rec = full[(full.index >= t - pd.Timedelta(days=rd)) & (full.index < t)].dropna()
    base = full[(full.index >= t - pd.Timedelta(days=bd)) & (full.index < t - pd.Timedelta(days=rd))].dropna()
    if len(rec) < 14 or len(base) < 28:
        return None
    means = []
    for k in range((bd - rd) // rd):
        a = t - pd.Timedelta(days=bd - k * rd)
        b = base[(base.index >= a) & (base.index < a + pd.Timedelta(days=rd))]
        if len(b) >= 14:
            means.append(float(b.mean()))
    if len(means) < th.regime_min_blocks:
        return None
    m28, mb = float(rec.mean()), float(base.mean())
    if mb == 0:
        return bool(m28 > 0)
    out = not (1 / th.regime_ratio <= m28 / mb <= th.regime_ratio)
    sd = float(np.std(means, ddof=1))
    return bool(out if sd == 0 else out and abs(m28 - mb) / sd > th.regime_z)


def control_mixture(cases: pd.DataFrame, level: float, t, *, calibration_end,
                    thresholds: Thresholds = Thresholds()) -> Dict[str, Any]:
    """G1 (M05-L06, D-M05-51) : contrôle direct du mélange de délais. `cases` : une ligne par commande passée à une
    origine du bloc de contrôle — `series_key`, `origin`, `last_day` (dernier jour de la durée **réalisée**),
    `y_cum` (consommation sur la durée réalisée), `q` (quantile du mélange calculé à l'origine, avant observation).
    Seules les origines ≥ fin d'étalonnage et les durées réalisées terminées avant t sont lues ; une commande non
    reçue n'a pas de durée réalisée (son exclusion est publiée par l'appelant). Mêmes verdicts que `control`."""
    t = pd.Timestamp(t).normalize()
    start = pd.Timestamp(calibration_end).normalize()
    cw = cases[(pd.to_datetime(cases["origin"]) >= start) & (pd.to_datetime(cases["last_day"]) < t)]
    cw = cw[cw["q"].notna()]
    sub = pd.DataFrame({"series_key": cw["series_key"].to_numpy(), "y_cum": cw["y_cum"].to_numpy(float),
                        "p_cum": cw["q"].to_numpy(float)})
    out = _cover(sub, 1.0, level, thresholds, pooled=sub["series_key"].nunique() > 1)
    out.pop("relative_width", None)
    out.update(kind="melange_delais", level=level, period=[str(start.date()), str((t - pd.Timedelta(days=1)).date())])
    out["digest"] = digest(out)
    return out
