"""Adaptateurs de décision du simulateur (M05-L07, couche C).

Chaque décideur ne lit que `simulate.InfoView` (information connue au début du jour). Aucun ne lit la vérité.

- `HorizonDecider` : chaîne existante **sans recalcul parallèle** — prévision de développement (pas le moteur M04),
  projection L02 (`position.project`), durée et quantile de protection L03/L06 (`protection`), qualification A/B/C
  (`eligibility.qualify`), politique L04 (`policies.evaluate`), contraintes et faisabilité L05/L06
  (`constraints.propose`), scénario de stock minimal déclaré L06 (`scenarios.declared_minimum`). Une décision n'est
  **exécutée** par Horizon que si elle est A, conforme, et que sa faisabilité logistique est démontrée (ou si c'est
  une décision A de ne pas commander). Sinon : règle de continuité indépendante (`Fallback`), créditée au repli.
- `Fallback` : règle de continuité indépendante de la chaîne (réassort à couverture naïve, ou « vendu-remplacé »
  quand le stock n'est pas connu). Utilisée seule, c'est la référence (a) de `PLAN_VALIDATION.md` §5.
- `Stock90` : référence (b), recomplètement jusqu'au quantile empirique 90 % des ventes observées sur R + L jours.

Stratégies publiées séparément (`strategy`) : `horizon_plus_repli` (A exécutées, repli sinon), `horizon_plus_B`
(A exécutées, scénarios B conditionnels acceptés comme par un humain, repli sinon).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.forecasting import profile as M04P
from src.inventory import constraints as CS
from src.inventory import contract as C
from src.inventory import eligibility as E
from src.inventory import perishability as PE
from src.inventory import position as P
from src.inventory import protection as PR
from src.inventory import scenarios as SC
from src.inventory import simulate as S
from src.inventory.policies import base as BS
from src.inventory.policies import rules as RU

OBSERVED = ("observed", "explicit_zero")
H_PROJ = 42                # jours projetés (L02)
H_CAL = 35                 # horizon des prévisions d'étalonnage (durées de protection ≤ 35 jours)
H_EVAL = 28                # horizon évalué de la prévision de développement
RECALIBRATION_DAYS = 91    # réétalonnage trimestriel, avec l'historique observé de la trajectoire de la politique
CONTROL_DAYS = 365         # bloc de contrôle : la dernière année avant le réétalonnage
G1_UNRECEIVED_MAX = 0.05   # contrôle G1 refusé si plus de 5 % des commandes éligibles ne sont pas reçues
HORIZON_PLUS_FALLBACK, HORIZON_PLUS_B = "horizon_plus_repli", "horizon_plus_B"
HORIZON_PLUS_HUMAN = "horizon_plus_humain"   # L08-A : humain simulé (B conforme, jour de revue seulement)
FB_WEEKLY, FB_DAILY, FB_RISK = "hebdomadaire", "quotidien", "risque"     # secours F0, F1, F2 (PROTOCOLE_L08_A §4)
END = " 23:59:59"          # un fait du jour d est connu à la fin du jour d (visible à partir de d + 1)


# --------------------------------------------------------------------------------------------- prévision de dév.
def dev_forecast(y: np.ndarray, st: np.ndarray, dow: np.ndarray, o: int, horizon: int,
                 closed_future: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
    """Prévision émise au soir du jour d'indice `o` (passé ≤ o) pour o + 1 … o + horizon : moyenne des 28 derniers
    jours observés × facteurs de jour de semaine (84 jours). Moins de 14 jours observés : aucune prévision.
    `closed_future[i]` vrai : fermeture déclarée connue → 0. Même règle que les expériences L03/L06 (développement,
    ce n'est pas le moteur M04)."""
    ok = np.isin(st[:o + 1], OBSERVED) & ~np.isnan(y[:o + 1])
    idx = np.flatnonzero(ok)
    last28 = idx[idx > o - 28]
    if len(last28) < 14:
        return None
    m = float(y[last28].mean())
    w84 = idx[idx > o - 84]
    base = y[w84].mean()
    fac = np.ones(7)
    if base > 0:
        for d in range(7):
            sel = y[w84][dow[w84] == d]
            if len(sel) >= 6:
                fac[d] = sel.mean() / base
    f = m * fac[dow[o + 1:o + 1 + horizon]]
    if closed_future is not None:
        f = np.where(closed_future[:horizon], 0.0, f)
    return f


def _declared_calendar(view: S.InfoView, kind: str, store: str) -> Dict[pd.Timestamp, str]:
    """Calendrier déclaré connu au début du jour de `view`. Mémorisé sur la vue du jour (une vue par jour et par
    exécution : aucun état partagé entre politiques ni entre jours) ; une copie est rendue."""
    cache = view.__dict__.setdefault("_declared_calendar_cache", {})
    if (kind, store) not in cache:
        cache[(kind, store)] = _declared_calendar_uncached(view, kind, store)
    return dict(cache[(kind, store)])


def _declared_calendar_uncached(view: S.InfoView, kind: str, store: str) -> Dict[pd.Timestamp, str]:
    out: Dict[pd.Timestamp, str] = {}
    for k, st_, sup, day, status, known in sorted(view.calendar_rows(), key=lambda r: r[5]):
        if k == kind and st_ == store:
            out[view.start + pd.Timedelta(days=int(day))] = status
    return out


def _round_to_constraints(q: float, cons: Mapping[str, Optional[float]]) -> int:
    """Arrondi de la règle de continuité : au-dessus, au multiple, au moins le minimum, au plus le plafond."""
    if q <= 0:
        return 0
    step = cons.get("order_multiple") or cons.get("pack_size") or 1          # champ inconnu : pas de contrainte
    q = math.ceil(max(q, cons.get("min_order_quantity") or 0) / step) * step
    hi = cons.get("max_order_quantity")
    if hi is not None and q > hi:
        q = math.floor(hi / step) * step
    return int(q)


# --------------------------------------------------------------------------------------------- règle de continuité
def _forecast(view: S.InfoView, key: str, horizon: int) -> Optional[np.ndarray]:
    """Prévision de développement émise à la fin de t − 1 pour t … t + horizon − 1 (fermetures déclarées à 0)."""
    dates, y, st = view.history(key)
    if not len(y):
        return None
    store = view.series_ids[key][0]
    dow = np.concatenate([dates.dayofweek.to_numpy(), (dates[-1].dayofweek + 1 + np.arange(horizon)) % 7])
    opening = _declared_calendar(view, "ouverture", store)
    closed = np.array([opening.get(view.date + pd.Timedelta(days=i)) == "ferme" for i in range(horizon)])
    return dev_forecast(y, st, dow, len(y) - 1, horizon, closed)


def shelf_cap(view: S.InfoView, key: str, q: int) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Variante P1 (PROTOCOLE_L08_A §8) : plafond de la quantité exécutée à ce qui est consommable avant expiration
    (`perishability.shelf_life_cap`), arrondi au multiple inférieur ; sous le minimum de commande → 0. Tracé."""
    sl = view.shelf_life_declared
    if q <= 0 or not sl:
        return q, None
    lead = view.planned_lead if view.planned_lead is not None else 7
    f = _forecast(view, key, lead + int(sl) + 1)
    if f is None:
        return q, {"statut": "non_verifiable", "motif": "prevision_indisponible"}
    cons = {view.date + pd.Timedelta(days=i): float(v) for i, v in enumerate(f)}
    res = PE.shelf_life_cap(t=view.date, consumption=cons, lots=view.lots(key),
                            arrival=view.date + pd.Timedelta(days=lead), shelf_life_days=int(sl))
    if res["max_quantity"] is None:
        return q, {"statut": "non_verifiable", "manque": res["missing"]}
    cons_ = view.constraints
    step = cons_.get("order_multiple") or cons_.get("pack_size") or 1
    cap = int(math.floor(res["max_quantity"] / step) * step)
    if cap < (cons_.get("min_order_quantity") or 0):
        cap = 0
    return min(q, cap), {"statut": "verifie", "plafond": cap, "quantite_avant": q}


# --------------------------------------------------------------------------------------------- règle de continuité
class Fallback:
    """Règle de continuité indépendante, fixée avant mesure (protocole L07 §6) : aux jours de commande hebdomadaires,
    cible = moyenne des ventes observées non censurées des 28 derniers jours × (R + L + R) jours, commande =
    cible − position connue (disponible − attente + restes ouverts), arrondie aux contraintes. L = délai déclaré, sinon
    7 jours (hypothèse de la règle). Stock inconnu : « vendu-remplacé » (ventes observées des R derniers jours).

    M05-L08-A (`PROTOCOLE_L08_A.md` §4) : `mode` F0 `hebdomadaire` (référence L07 inchangée, sans condition
    d'admissibilité), F1 `quotidien` (les autres jours, si position ≤ m × (L + R)), F2 `risque` (les autres jours, si
    position < m × (j + L), j = jours jusqu'à la prochaine revue). F1/F2 ont leurs propres conditions d'admissibilité ;
    à défaut, alerte de revue humaine et aucune commande. Les commandes déjà émises sont dans la position."""
    name = "repli_seul"
    source = S.FALLBACK

    def __init__(self, mode: str = FB_WEEKLY, shelf_cap: bool = False):
        if mode not in (FB_WEEKLY, FB_DAILY, FB_RISK):
            raise ValueError("Secours inconnu.")
        self.mode, self.shelf_cap = mode, shelf_cap
        self.alerts: List[Dict[str, Any]] = []
        self.triggers: Dict[str, int] = {}
        if mode != FB_WEEKLY:
            self.name = f"repli_{mode}"

    def is_day(self, t: int, view: S.InfoView) -> bool:
        return self.mode != FB_WEEKLY or view.date.weekday() == view.review_weekday

    def _mean(self, view: S.InfoView, key: str) -> Optional[float]:
        _, y, st = view.history(key)
        for w in (28, 91):
            ok = np.isin(st[-w:], OBSERVED) & ~np.isnan(y[-w:].astype(float))
            if ok.sum() >= 7:
                return float(y[-w:][ok].mean())
        return None

    def position(self, view: S.InfoView, key: str) -> float:
        snap = view.snapshot(key)
        return snap["physical"] - snap["reserved"] - view.backlog(key) + sum(ln["remaining"] for ln in view.lines(key))

    def admissible(self, view: S.InfoView, key: str) -> Tuple[bool, Optional[str]]:
        cons = view.constraints
        lo, hi = cons.get("min_order_quantity"), cons.get("max_order_quantity")
        if lo is not None and hi is not None and lo > hi:
            return False, "secours_contraintes_incompatibles"
        if not view.stock_known:
            _, y, st = view.history(key)
            ok = np.isin(st[-view.review_days:], OBSERVED + ("stockout",))
            return (True, None) if ok.any() else (False, "secours_ventes_observees_insuffisantes")
        if self._mean(view, key) is None:
            return False, "secours_ventes_observees_insuffisantes"
        return True, None

    def trigger(self, t: int, view: S.InfoView, key: str) -> Optional[str]:
        if view.date.weekday() == view.review_weekday:
            return "revision_hebdomadaire"
        if self.mode == FB_WEEKLY or not view.stock_known:
            return None
        m = self._mean(view, key)
        if m is None:
            return None
        lead = view.planned_lead if view.planned_lead is not None else 7
        pos = self.position(view, key)
        if self.mode == FB_DAILY:
            return "quotidien_sous_seuil" if pos <= m * (lead + view.review_days) else None
        j = (view.review_weekday - view.date.weekday()) % 7 or 7
        return "risque_avant_prochaine_revision" if pos < m * (j + lead) else None

    def quantity(self, t: int, view: S.InfoView, key: str) -> int:
        _, y, st = view.history(key)
        r = view.review_days
        if not view.stock_known:
            tail_y, tail_s = y[-r:], st[-r:]
            sold = float(np.nansum(np.where(np.isin(tail_s, OBSERVED + ("stockout",)), tail_y, 0.0)))
            return _round_to_constraints(sold, view.constraints)
        ok = np.isin(st[-28:], OBSERVED) & ~np.isnan(y[-28:])
        if ok.sum() >= 7:
            m = float(y[-28:][ok].mean())
        else:
            ok91 = np.isin(st[-91:], OBSERVED) & ~np.isnan(y[-91:])
            m = float(y[-91:][ok91].mean()) if ok91.any() else 0.0
        lead = view.planned_lead if view.planned_lead is not None else 7
        target = m * (r + lead + r)
        q = _round_to_constraints(target - self.position(view, key), view.constraints)
        if self.mode != FB_WEEKLY and q > 0:                # F1/F2 : jamais au-delà de la capacité déclarée
            cap = (view.declared.get(key) or {}).get("capacity", view.capacity_declared)
            if cap is not None:
                snap = view.snapshot(key)
                room = cap - snap["physical"] - sum(ln["remaining"] for ln in view.lines(key))
                cons = view.constraints
                step = cons.get("order_multiple") or cons.get("pack_size") or 1
                if q > room:
                    q = int(max(0, math.floor(room / step) * step))
                    if q < (cons.get("min_order_quantity") or 0):
                        q = 0
        return q

    def act(self, t: int, view: S.InfoView, key: str, level: Optional[str] = None,
            detail: Optional[Mapping[str, Any]] = None) -> Optional[S.Decision]:
        """Décision du secours pour une série dont la chaîne n'a produit aucune action exécutable (None = aucune)."""
        if self.mode != FB_WEEKLY:
            ok, why = self.admissible(view, key)
            if not ok:
                self.alerts.append({"day": t, "key": key, "reason": why})
                return None
        trig = self.trigger(t, view, key)
        if trig is None:
            return None
        q = self.quantity(t, view, key)
        extra: Dict[str, Any] = {"fallback_trigger": trig}
        if self.shelf_cap:
            q, info = shelf_cap(view, key, q)
            if info:
                extra["peremption"] = info.get("statut")
        self.triggers[trig] = self.triggers.get(trig, 0) + 1
        return S.Decision(q, self.source, level, {**dict(detail or {}), **extra})

    def decide(self, t: int, view: S.InfoView) -> Dict[str, S.Decision]:
        if not self.is_day(t, view):
            return {}
        out = {}
        for k in view.keys:
            d = self.act(t, view, k)
            if d is not None:
                out[k] = d
        return out


class Stock90(Fallback):
    """Référence (b) : recomplètement hebdomadaire jusqu'au quantile empirique 90 % des sommes de ventes observées
    (non censurées) sur R + L jours glissants de la dernière année. Pas de qualification : c'est une référence."""
    name = "reference_stock90"
    source = S.REFERENCE

    def quantity(self, t: int, view: S.InfoView, key: str) -> int:
        if not view.stock_known:
            return super().quantity(t, view, key)
        _, y, st = view.history(key)
        lead = view.planned_lead if view.planned_lead is not None else 7
        p = view.review_days + lead
        # jour fermé = consommation nulle ; jour censuré ou inconnu = fenêtre exclue
        yy = np.where(np.isin(st[-364:], OBSERVED), y[-364:], np.where(st[-364:] == "closed", 0.0, np.nan))
        if len(yy) < p:
            return 0
        sums = pd.Series(yy).rolling(p, min_periods=p).sum().dropna().to_numpy()
        if len(sums) < 10:                 # pas assez de fenêtres complètes : règle de continuité (comptée)
            self.fallbacks = getattr(self, "fallbacks", 0) + 1
            return super().quantity(t, view, key)
        target = float(np.quantile(sums, 0.90, method="higher"))
        snap = view.snapshot(key)
        pos = snap["physical"] - snap["reserved"] - view.backlog(key) + sum(ln["remaining"] for ln in view.lines(key))
        return _round_to_constraints(target - pos, view.constraints)


# --------------------------------------------------------------------------------------------- chaîne Horizon
class HorizonDecider:
    """Chaîne L02-L06 appliquée jour après jour. `review` : `periodique` (décisions aux jours de révision) ou
    `continue` (chaque jour). `scope_fn(key, group, tables, ctrl, duration, ctx)` et `groups_fn(ctx)` permettent à
    une expérience d'injecter une méthode de mutualisation candidate (M2) sans la mettre dans le produit.
    `r1b=False` : variante de MESURE seulement (alerte de régime ignorée), jamais une configuration du produit."""

    def __init__(self, policy: str, params: Mapping[str, Any], *, review: str, level: float = 0.90,
                 strategy: str = HORIZON_PLUS_FALLBACK, thresholds: PR.Thresholds = PR.Thresholds(),
                 r1b: bool = True, g1: bool = True, fallback: Optional[Fallback] = None,
                 scope_fn: Optional[Callable] = None, groups_fn: Optional[Callable] = None, name: Optional[str] = None,
                 shelf_cap: bool = False):
        if strategy not in (HORIZON_PLUS_FALLBACK, HORIZON_PLUS_B, HORIZON_PLUS_HUMAN):
            raise ValueError("Stratégie inconnue.")
        self.policy, self.params, self.review, self.level = policy, dict(params), review, level
        self.strategy, self.th, self.r1b, self.g1 = strategy, thresholds, r1b, g1
        self.fallback = fallback or Fallback()
        self.scope_fn, self.groups_fn = scope_fn, groups_fn
        self.shelf_cap = shelf_cap
        self.name = name or f"{policy}|{strategy}"
        self._org: Optional[str] = None
        self._epoch: Optional[int] = None
        self._tables: Dict[int, Tuple[Dict, Dict]] = {}
        self._ctx: Dict[str, Any] = {}
        self._cases: List[Dict[str, Any]] = []     # G1 : quantiles du mélange calculés à l'origine
        self._frames: Dict[str, Any] = {}
        self._mc_cache: Dict[str, Any] = {}
        self.log: List[Dict[str, Any]] = []

    # -------------------------------------------------------------------------------- cadres contractuels
    def _static_frames(self, view: S.InfoView) -> None:
        org = view.organization_id
        if self._org == org:
            return
        self._org = org
        self._epoch, self._tables, self._cases, self._ctx = None, {}, [], {}
        rows = []
        for kind, store, sup, day, status, known in view._sim.env.calendar_rows:
            rows.append({"kind": kind, "store_id": store, "supplier_id": sup or "", "day_status": status,
                         "effective_date": str((view.start + pd.Timedelta(days=int(day))).date()),
                         "known_at": str((view.start + pd.Timedelta(days=int(known))).date()) + END,
                         "source": "simulation"})
        self._frames["calendars"] = (C.validate("calendar", pd.DataFrame(rows), org).frame if rows else None)
        sup = sorted({v[2] for v in view.series_ids.values()})
        cons = view.constraints
        crow = [{"supplier_id": s, "product_id": prod, "unit": view.unit,
                 **{f: ("" if cons.get(f) is None else str(cons.get(f))) for f in CS.FIELDS},
                 "review_period_days": "", "effective_date": str((view.start - pd.Timedelta(days=400)).date()),
                 "known_at": str((view.start - pd.Timedelta(days=400)).date()), "source": "simulation"}
                for s in sup for prod in sorted({v[1] for v in view.series_ids.values()})]
        self._frames["constraints"] = C.validate("order_constraint", pd.DataFrame(crow), org).frame
        unknown = set(cons.get("unknown_fields") or ())
        self._frames["none_declared"] = frozenset(f for f in CS.FIELDS if cons.get(f) is None and f not in unknown)

    def _dynamic_frames(self, t: int, view: S.InfoView):
        org, date = view.organization_id, view.date
        snaps, lines, recs = [], [], []
        for key in view.keys:
            store, prod, sup = view.series_ids[key]
            sn = view.snapshot(key)
            if sn is not None:
                d0 = str((date - pd.Timedelta(days=1)).date())
                avail = sn["physical"] - sn["reserved"]
                meas = [("final", sn["physical"]), ("disponible", avail)]
                if view.mode == S.BACKORDER:          # L08-A (STK-14a) : attente publiée à part, jamais déduite
                    meas.append(("attente_clients", view.backlog(key)))
                for m, q in meas:
                    snaps.append({"store_id": store, "product_id": prod, "measure": m, "quantity": str(q),
                                  "effective_date": d0, "known_at": d0 + END, "unit": view.unit,
                                  "source": "simulation", "organization_id": org})
            for ln in view.lines(key):
                if ln["status"] in ("recue", "annulee"):
                    continue
                od = str((view.start + pd.Timedelta(days=ln["placed"])).date())
                exp = (str((view.start + pd.Timedelta(days=ln["expected"])).date()) if ln["expected"] is not None
                       else "")
                lines.append({"order_id": ln["order_id"], "line_id": "1", "supplier_id": sup, "store_id": store,
                              "product_id": prod, "ordered_quantity": str(ln["quantity"]),
                              "cancelled_quantity": str(ln["cancelled"]), "unit": view.unit, "order_date": od,
                              "expected_receipt_date": exp, "status": ln["status"], "effective_date": od,
                              "known_at": od, "source": "simulation"})
                for i, (d, q) in enumerate(ln["receipts"]):
                    dd = str((view.start + pd.Timedelta(days=d)).date())
                    recs.append({"receipt_id": f"{ln['order_id']}-r{i}", "order_id": ln["order_id"], "line_id": "1",
                                 "store_id": store, "product_id": prod, "received_quantity": str(q),
                                 "unit": view.unit, "effective_date": dd, "known_at": dd + END,
                                 "source": "simulation"})
        f = {"snapshots": C.validate("stock_snapshot", pd.DataFrame(snaps), org).frame if snaps else None,
             "order_lines": C.validate("purchase_order_line", pd.DataFrame(lines), org).frame if lines else None,
             "receipts": C.validate("receipt", pd.DataFrame(recs), org).frame if recs else None}
        return f

    # -------------------------------------------------------------------------------- étalonnage (L03)
    def _forecasts(self, view: S.InfoView) -> Dict[str, Any]:
        out = {}
        for key in view.keys:
            dates, y, st = view.history(key)
            out[key] = (dates, y, st, dates.dayofweek.to_numpy())
        return out

    forecast_version = "dev-l07"

    def _central(self, view: S.InfoView, key: str, y, st, dow, closed) -> Optional[np.ndarray]:
        """Prévision centrale émise à la fin de t − 1 (développement ; remplacée par M04 dans la recette L08-A)."""
        return dev_forecast(y, st, dow, len(y) - 1, H_PROJ, closed) if len(y) else None

    def _calibration_preds(self, hist: Mapping[str, Any]) -> pd.DataFrame:
        """Prévisions hors échantillon (origines hebdomadaires) servant à l'étalonnage L03."""
        rows = []
        for key, (dates, y, st, dow) in hist.items():
            n = len(y)
            closed = st == "closed"
            for o in range(27, n - 1, 7):
                if o + H_CAL >= n:
                    break
                f = dev_forecast(y, st, dow, o, H_CAL, closed[o + 1:o + 1 + H_CAL])
                if f is None:
                    continue
                hh = np.arange(1, H_CAL + 1)
                rows.append(pd.DataFrame({"series_key": key, "origin": dates[o], "h": hh, "y_true": y[o + hh],
                                          "y_pred": f, "censored": st[o + hh] == "stockout",
                                          "closed": closed[o + hh]}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
            columns=["series_key", "origin", "h", "y_true", "y_pred", "censored", "closed"])

    def _calibrate(self, t: int, view: S.InfoView, durations: List[int]) -> None:
        """Tables et contrôle par durée, avec l'historique observé connu à t (trajectoire propre de la politique)."""
        hist = self._forecasts(view)
        date = view.date
        cal_end = date - pd.Timedelta(days=CONTROL_DAYS)
        preds = self._calibration_preds(hist)
        groups = {}
        for key, (dates, y, st, dow) in hist.items():
            m = (dates <= cal_end) & (st != "absent")
            if m.sum() == 0:
                groups[key] = "indetermine"
                continue
            yy = np.where(np.isin(st[m], ("stockout", "closed")), np.nan, y[m])
            groups[key] = M04P.profile_series(dates[m].to_numpy(), yy, st[m], cal_end)["classes"]["demande"]
        self._ctx = {"preds": preds, "groups": groups, "cal_end": cal_end, "date": date,
                     "classes": {}, "windows": {}, "hist": hist}
        for key, (dates, y, st, dow) in hist.items():
            m = st != "absent"
            if m.sum() == 0:
                self._ctx["classes"][key] = {"historique": "insuffisant", "demande": "indetermine"}
                continue
            yy = np.where(np.isin(st[m], ("stockout", "closed")), np.nan, y[m])
            self._ctx["classes"][key] = M04P.profile_series(dates[m].to_numpy(), yy, st[m],
                                                            date - pd.Timedelta(days=1))["classes"]
        if self.groups_fn is not None:
            self._ctx["groups"] = self.groups_fn(self._ctx)
        self._tables = {}
        for d in durations:
            self._table(d)

    def _table(self, d: int):
        if d in self._tables:
            return self._tables[d]
        ctx = self._ctx
        if d > H_CAL or ctx["preds"].empty:
            self._tables[d] = None
            return None
        w = PR.disjoint(PR.windows(ctx["preds"], d), d)
        ctx["windows"][d] = w
        tb = PR.calibrate(w, self.level, ctx["date"], groups=ctx["groups"], calibration_end=ctx["cal_end"],
                          thresholds=self.th)
        ct = PR.control(tb, w, ctx["date"], groups=ctx["groups"], thresholds=self.th)
        self._tables[d] = (tb, ct)
        return self._tables[d]

    def _scope(self, key: str, d: int):
        tc = self._table(d)
        if tc is None:
            return None, None, None, ["quantile_non_qualifie"]
        tb, ct = tc
        g = self._ctx["groups"].get(key)
        if self.scope_fn is not None:
            return self.scope_fn(key, g, tb, ct, d, self._ctx)
        return PR.select_scope(key, g, tb, ct)

    # -------------------------------------------------------------------------------- G1 (L06)
    def _mixture_control(self, t: int, view: S.InfoView, period: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.g1 or len(period.get("durations") or {}) < 2 or not self._cases:
            return None
        r = int(period.get("review_days") or 0)
        ck = (t, r, max(int(k) for k in period["durations"]))
        if self._mc_cache.get("key") != ck:
            self._mc_cache = {"key": ck, "value": self._mixture_compute(t, view, r, ck[2])}
        return self._mc_cache["value"]

    def _mixture_compute(self, t: int, view: S.InfoView, r: int, dmax: int) -> Optional[Dict[str, Any]]:
        """Contrôle G1 groupé (toutes séries), calculé une fois par jour de décision et par (R, durée maximale)."""
        hist = {}
        rows, unreceived = [], 0
        for c in self._cases:
            o = c["t"]
            if o + 2 * dmax >= t:
                continue                               # origine trop récente : sa durée n'est pas encore réalisable
            if c["key"] not in hist:
                hist[c["key"]] = (view.history(c["key"]), view.lines(c["key"]))
            (dates, y, st), all_lines = hist[c["key"]]
            n0 = len(y) - t
            lines = [ln for ln in all_lines if ln["placed"] == o + r]
            if not lines:
                continue                               # aucune commande passée à o + R : durée réalisée non observée
            ln = lines[0]
            if ln["status"] != "recue" or ln["cancelled"]:
                unreceived += 1
                continue
            realized = r + (max(d for d, _ in ln["receipts"]) - ln["placed"])
            seg = slice(n0 + o, n0 + o + realized)
            if np.any(st[seg] == "stockout") or np.any(np.isnan(np.where(st[seg] == "closed", 0.0, y[seg]))):
                continue                               # fenêtre censurée : exclue (comme les fenêtres L03)
            yc = float(np.nansum(np.where(st[seg] == "closed", 0.0, y[seg])))
            rows.append({"series_key": c["key"], "origin": view.start + pd.Timedelta(days=o),
                         "last_day": view.start + pd.Timedelta(days=o + realized - 1), "y_cum": yc, "q": c["q"]})
        eligible = len(rows) + unreceived
        if not rows or (eligible and unreceived / eligible > G1_UNRECEIVED_MAX):
            return None
        mc = PR.control_mixture(pd.DataFrame(rows), self.level, view.date, calibration_end=view.start,
                                thresholds=self.th)
        mc["unreceived_excluded"] = unreceived
        return mc

    # -------------------------------------------------------------------------------- décision
    def is_decision_day(self, t: int, view: S.InfoView) -> bool:
        return self.review == PR.CONTINUOUS or view.date.weekday() == view.review_weekday

    def decide(self, t: int, view: S.InfoView) -> Dict[str, S.Decision]:
        self._static_frames(view)
        fb_day = self.fallback.is_day(t, view)
        if not self.is_decision_day(t, view) and not fb_day:
            return {}
        epoch = t // RECALIBRATION_DAYS
        if epoch != self._epoch:
            self._epoch = epoch
            self._calibrate(t, view, [])
        chain = self._chain(t, view) if self.is_decision_day(t, view) else {}
        out: Dict[str, S.Decision] = {}
        for key, c in chain.items():           # journal complet de la chaîne (y compris sans action ce jour-là)
            self.log.append({"day": t, "key": key, "executable": c["executable"],
                             **{f"d_{k}": v for k, v in c["detail"].items()}})
        review_day = view.date.weekday() == view.review_weekday
        for key in view.keys:
            c = chain.get(key)
            if c is not None and c["executable"]:
                out[key] = self._capped(view, key, S.Decision(c["quantity"], S.HORIZON_A, c["level"], c["detail"]))
            elif c is not None and self.strategy == HORIZON_PLUS_B and c["scenario_quantity"] is not None:
                out[key] = self._capped(view, key, S.Decision(c["scenario_quantity"], S.SCENARIO_B, c["level"],
                                                              c["detail"]))
            elif c is not None and self.strategy == HORIZON_PLUS_HUMAN and review_day and c["level"] == E.B and \
                    c["scenario_quantity"] is not None:
                out[key] = self._capped(view, key, S.Decision(c["scenario_quantity"], S.HUMAN, c["level"],
                                                              c["detail"]))
            elif fb_day:
                d = self.fallback.act(t, view, key, c["level"] if c else None, c["detail"] if c else {"chain": False})
                if d is not None:
                    out[key] = d
        return out

    def _capped(self, view: S.InfoView, key: str, d: S.Decision) -> S.Decision:
        if not self.shelf_cap:
            return d
        q, info = shelf_cap(view, key, d.quantity)
        return S.Decision(q, d.source, d.level, {**dict(d.detail), "peremption": (info or {}).get("statut")})

    def _chain(self, t: int, view: S.InfoView) -> Dict[str, Dict[str, Any]]:
        org, date, th = view.organization_id, view.date, self.th
        frames = self._dynamic_frames(t, view)
        cons_rows, fc = [], {}
        for key in view.keys:
            store, prod, sup = view.series_ids[key]
            dates, y, st = view.history(key)
            dow = np.concatenate([dates.dayofweek.to_numpy(), (dates[-1].dayofweek + 1 + np.arange(H_PROJ)) % 7]) \
                if len(dates) else (date.dayofweek + np.arange(H_PROJ)) % 7
            opening = _declared_calendar(view, "ouverture", store)
            closed = np.array([opening.get(date + pd.Timedelta(days=i)) == "ferme" for i in range(H_PROJ)])
            f = self._central(view, key, y, st, dow, closed)
            fc[key] = f
            for i in range(H_PROJ):
                cons_rows.append({"organization_id": org, "store_id": store, "product_id": prod,
                                  "date": date + pd.Timedelta(days=i),
                                  "quantity": (float(f[i]) if f is not None else np.nan),
                                  "unit": self._unit(view, key),
                                  "issued_at": date - pd.Timedelta(days=1), "version": self.forecast_version,
                                  "source": "prévision"})
        cal = self._frames["calendars"]
        if cal is not None:                 # fenêtre utile seulement (mêmes lignes connues, coût réduit)
            cal = cal[(cal["effective_date"] >= date - pd.Timedelta(days=1)) &
                      (cal["effective_date"] <= date + pd.Timedelta(days=H_PROJ + 30))]
        self._frames["calendar_window"] = cal
        pr = P.project(date, H_PROJ, pd.DataFrame(cons_rows), org, snapshots=frames["snapshots"],
                       order_lines=frames["order_lines"], receipts=frames["receipts"],
                       calendars=cal, intraday=P.RECEIPTS_FIRST, mode=view.mode,
                       max_age_days=th.freshness_days, delivery_postponement="jour_ouvert_suivant")
        rows = {(r["store_id"], r["product_id"]): r for r in pr.series.to_dict("records")}
        out = {}
        for key in view.keys:
            out[key] = self._series(t, view, key, pr, rows.get(view.series_ids[key][:2]), fc[key])
        return out

    def _series(self, t: int, view: S.InfoView, key: str, pr, row, f) -> Dict[str, Any]:
        th, date = self.th, view.date
        store, prod, sup = view.series_ids[key]
        deliv = _declared_calendar(view, "livraison", store)
        # L08-A (STK-17) : délais observés sans les réceptions dont le délai nominal est indéterminable (report
        # calendaire), et report connu à t appliqué à la durée de protection (même règle que la projection)
        rows = self._lead_rows(view, key)
        ul = PR.unambiguous_leads(rows, deliv, supplier_id=sup)
        obs = self._history_leads(view, key) + ul["leads"]
        period = PR.protection_period(date, review=self.review, lead_unit=self._lead_unit(view, key),
                                      review_days=view.review_days if self.review == PR.PERIODIC else 0,
                                      lead_days=self._planned_lead(view, key), observed_leads=obs,
                                      delivery_calendar=deliv,
                                      receipts_before_sales=True, thresholds=th,
                                      delivery_postponement="jour_ouvert_suivant")
        durs = [int(k) for k in (period.get("durations") or {})]
        central = {d: (float(np.sum(f[:d])) if f is not None and d <= len(f) else None) for d in durs}
        self._ctx.setdefault("alt", {}).pop(key, None)       # portée de comparaison d'une expérience (M2)
        self._ctx["n_durations"] = len(durs)
        scoped = {d: self._scope(key, d) for d in durs}
        mc = self._mixture_control(t, view, period) if len(durs) > 1 else None
        prot = PR.protect(key, period=period, central=central, central_kind=PR.MEAN, level=self.level,
                          scoped=scoped, thresholds=th, mixture_control=mc)
        if len(durs) > 1 and prot.get("target_stock") is not None:
            self._cases.append({"key": key, "t": t, "q": float(prot["target_stock"])})
        dates, y, st = view.history(key)
        m = st != "absent"
        h = PR.history_flags(dates[m], y[m], st[m], date, th)
        if not self.r1b:
            h = dict(h, regime_change=None)
        cls = self._ctx["classes"].get(key) or {}
        dec = E.qualify(key, projection_row=row, projection_pins=pr.pins, protection=prot, history=h,
                        profile_classes=cls, open_orders_known=self._open_orders_known(view, key),
                        horizon_evaluated=self._horizon_evaluated(view, key), thresholds=th)
        unit = self._unit(view, key)
        x = BS.Inputs(key, store, prod, date, pr, period, prot, dec, unit, th)
        params = dict(self.params)
        declared = self._declared(view, key)
        params.update({k: v for k, v in declared.items() if k in ("Q", "gap", "max_level")})
        res = RU.REGISTRY[self.policy](x, params)
        cap = declared.get("capacity", view.capacity_declared)
        prop = CS.propose(res, x, constraints=self._frames["constraints"], calendars=self._frames["calendar_window"],
                          declarations=CS.Declarations(supplier_id=sup,
                                                       none_declared=self._none_declared(view, key),
                                                       storage_capacity=cap,
                                                       storage_capacity_unit=(declared.get("capacity_unit", unit)
                                                                              if cap is not None else None),
                                                       unit_kind=self._unit_kind(view, key)),
                          organization_id=view.organization_id)
        level = prop["level"]
        pst = prop["proposed"]["status"]
        log = prop["feasibility"]["logistics"]["status"]
        qty = prop["proposed"]["quantity"]
        ex = CS.executable(prop, integer_units=True)        # règle unique chaîne = simulateur (STK-14)
        executable, q_exec = ex["executable"], ex["quantity"]
        scen_q = None
        if level == E.B and pst == BS.ORDER and qty is not None and float(qty).is_integer() and \
                prop["feasibility"]["compliance"]["status"] == CS.COMPLIANT:
            scen_q = int(qty)
        mins = declared.get("minimum_stock")
        if mins is not None and (h.get("z1") or h.get("reprise")):
            sc = SC.declared_minimum(dec, row, t=date, series_unit=unit, minimum=mins,
                                     unit=declared.get("minimum_stock_unit", unit),
                                     declared_by=declared.get("minimum_stock_by",
                                                              "responsable (scénario synthétique)"),
                                     declared_at=declared.get("minimum_stock_at", str(view.start.date())))
            if sc.get("quantity") is not None:
                scen_q = int(math.ceil(float(sc["quantity"])))
        detail = {"chain_level": level, "qualification": dec.level, "primary": prop.get("primary_reason") or
                  dec.primary, "outcome": res.get("outcome"), "proposed_status": pst, "logistics": log,
                  "executable": executable, "scope": prot.get("scope"), "z1": bool(h.get("z1")),
                  "reprise": bool(h.get("reprise")), "regime": h.get("regime_change"),
                  "g1": "mixture_control" in prot, "durations": len(durs), "duration_days": sorted(durs),
                  "target": prot.get("target_stock"),
                  "control_n": _control_n(prot), "control_coverage": _control_coverage(prot),
                  "policy": self.policy, "profile_classes": {str(k): v for k, v in cls.items()
                                                             if isinstance(v, (str, int, float, bool)) or v is None},
                  "censure_ref_B": bool(h.get("censored_share") and h["censored_share"] <= th.censored_share_max),
                  "inactivite_indeterminee": bool(h.get("inactivity_undetermined")),
                  "leads_exclus": sum(ul["excluded"].values()),
                  "m0_qualified": self._ctx.get("alt", {}).get(key)}
        if pst == BS.NOT_REVIEW_DAY:
            executable = False
        self._record(key, {"projection": pr, "projection_row": row, "period": period, "protection": prot,
                           "qualification": dec, "history_flags": h, "policy_result": res, "proposal": prop,
                           "executable": ex, "scenario_quantity": scen_q, "unit": unit})
        return {"executable": executable, "quantity": q_exec, "level": level, "scenario_quantity": scen_q,
                "detail": detail}

    # -------------------------------------------------------------------------------- points d'extension (L09-B)
    # Comportement par défaut = simulateur (inchangé). La production (`src.inventory.recommend`) les redéfinit pour
    # lire les données réelles de l'espace, sans dupliquer aucune règle de la chaîne.
    def _unit(self, view, key: str):
        return view.unit

    def _lead_rows(self, view, key: str) -> List[Dict[str, Any]]:
        sup = view.series_ids[key][2]
        return [{"placed": view.start + pd.Timedelta(days=ln["placed"]),
                 "receipt": (view.start + pd.Timedelta(days=max(d for d, _ in ln["receipts"]))
                             if ln["receipts"] else None),
                 "status": ("recue" if ln["status"] == "recue" and ln["cancelled"] == 0 else "non_recue"),
                 "supplier_id": sup} for ln in view.lines(key)]

    def _history_leads(self, view, key: str) -> List[int]:
        return [int(x) for x in (view._sim.spec[key].history_leads or [])]

    def _lead_unit(self, view, key: str) -> Optional[str]:
        return PR.CALENDAR_DAYS

    def _planned_lead(self, view, key: str):
        return view.planned_lead

    def _open_orders_known(self, view, key: str) -> bool:
        return True

    def _horizon_evaluated(self, view, key: str) -> Optional[int]:
        return H_EVAL

    def _declared(self, view, key: str) -> Dict[str, Any]:
        return dict(view.declared.get(key) or {})

    def _none_declared(self, view, key: str):
        return self._frames["none_declared"]

    def _unit_kind(self, view, key: str) -> Optional[str]:
        return getattr(view._sim.env, "unit_kind", None)

    def _record(self, key: str, payload: Dict[str, Any]) -> None:
        """Résultats intermédiaires de la chaîne (aucun effet dans le simulateur)."""


def _control_coverage(prot: Mapping[str, Any]) -> Optional[float]:
    """Couverture statistique de contrôle la plus basse parmi les durées protégées (L08-B : publiée à côté du niveau
    nominal, du service et des cycles ; jamais substituée à eux)."""
    ctl = prot.get("control") or {}
    cs = [v.get("coverage") for v in ctl.values() if v and v.get("coverage") is not None]
    return float(min(cs)) if cs else None


def _control_n(prot: Mapping[str, Any]) -> Optional[int]:
    ctl = prot.get("control") or {}
    ns = [v.get("n") for v in ctl.values() if v and v.get("n") is not None]
    return int(min(ns)) if ns else None
