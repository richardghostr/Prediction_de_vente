"""Simulateur chronologique des décisions de stock (M05-L07).

Contrat : `docs/module_05/CONTRAT_SIMULATION.md`. Sans FastAPI, déterministe, sans nouvelle dépendance. Aucune
commande réelle : tout se passe dans un environnement synthétique.

Quatre couches strictement séparées :

- **A. Environnement** (`SeriesSpec`, `Environment`) : vérité synthétique tirée **avant** la simulation (demande
  vraie, ouvertures réelles, délais réalisés, réceptions partielles, annulations, démarque, réservations,
  péremption physique). Chaque tirage fournisseur est indexé par le **jour de passation**, jamais par le rang de la
  commande : une politique qui commande plus souvent ne change ni la demande ni les perturbations vues par une autre.
- **B. Information** (`InfoView`) : ce que le décideur connaît au début du jour `t` — ventes observées (censurées par
  ses propres ruptures en ventes perdues), relevés de fin de journée `t − 1`, commandes, réceptions et délais
  observés, calendriers et contraintes déclarés. La vérité future n'y figure pas : elle n'est pas encore calculée.
- **C. Décision** : un objet `decide(t, view) → {série: Decision}` (adaptateurs dans `sim_deciders.py`).
- **D. Évaluation** : `sim_metrics.py`, seul à lire la vérité (demande vraie, ventes perdues).

Ordre des événements d'un jour `d` (fixé, publié dans `EVENT_ORDER`) :

1. **décision** (début de journée, information ≤ fin de `d − 1`) ; une commande passée à `d` reçoit son délai
   réalisé `lead[d]` ; **délai nul** : arrivée le jour même, à l'étape 2, avant les ventes (convention déclarée) ;
2. **réceptions** dues à `d` ; un jour de livraison fermé interdit la réception, reportée au jour de livraison
   ouvert suivant (comptée) ;
3. **péremption** : les lots dont la date limite est atteinte sortent du physique (si la vérité en a une) ;
4. **demande** vraie, seulement les jours d'ouverture réelle (un jour fermé n'a pas de demande : rien n'est perdu) ;
5. **service** : disponible = max(0, physique − réservé), calculé **une fois** ; en mode commandes en attente,
   l'attente est servie d'abord (FIFO), puis la demande nouvelle ; le manque de la demande nouvelle est perdu
   (`ventes_perdues`) ou mis en attente (`commandes_en_attente`) ; une unité en attente n'est jamais une nouvelle
   demande ;
6. **démarque** exogène (au plus le physique non réservé) ;
7. **observation** : ventes enregistrées, relevé de fin de journée, réceptions et annulations connues.

Conservation vérifiée chaque jour et par série (`conservation_errors`) :
physique_fin = physique_début + réceptions − périmés − servis (attente + nouvelle) − démarque ;
attente_fin = attente_début − servie_attente + nouvelle_attente ; demande = servie_nouvelle + perdue +
nouvelle_attente ; lots = physique ; enchaînement physique_fin(d) = physique_début(d + 1) ; par ligne de commande :
commandé = reçu + annulé + reste. Quantités entières (unités « pièce ») : l'égalité est exacte.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.inventory import position as P

LOST, BACKORDER = P.LOST, P.BACKORDER
VERSION = 1
EVENT_ORDER = ("decision", "receptions", "peremption", "demande", "service", "demarque", "observation")
ZERO_LEAD = "delai_nul_arrivee_le_jour_meme_avant_les_ventes"
CENSORING = "fin_de_journee_a_zero_jour_ouvert_censure"
HORIZON_A, FALLBACK, REFERENCE, SCENARIO_B, SCRIPT = "horizon_A", "repli", "reference", "scenario_B", "script"
HUMAN = "humain_simule"            # M05-L08-A : intervention humaine simulée selon une règle fixée avant mesure
SOURCES = (HORIZON_A, FALLBACK, REFERENCE, SCENARIO_B, SCRIPT, HUMAN)


class SimulationError(ValueError):
    """Entrée de simulation invalide (jamais corrigée en silence)."""


# --------------------------------------------------------------------------------------------- A. environnement
@dataclass
class SeriesSpec:
    """Vérité synthétique d'une série (magasin × produit), indexée par jour absolu 0 … n − 1 de la simulation.

    `lead[d]`, `partial_share[d]`, `remainder_delay[d]`, `cancel_remainder[d]` : sort d'une commande **passée le
    jour d** (exogène). `history_y` / `history_status` : historique observé avant le jour 0 (connu du décideur)."""
    key: str
    store_id: str
    product_id: str
    supplier_id: str
    demand: np.ndarray
    store_open: np.ndarray
    delivery_open: np.ndarray
    lead: np.ndarray
    initial_stock: int
    partial_share: Optional[np.ndarray] = None
    remainder_delay: Optional[np.ndarray] = None
    cancel_remainder: Optional[np.ndarray] = None
    shrink: Optional[np.ndarray] = None
    reserved: int = 0
    shelf_life: Optional[int] = None
    capacity: Optional[int] = None
    history_y: Optional[np.ndarray] = None
    history_status: Optional[np.ndarray] = None
    history_leads: Optional[List[int]] = None          # délais réalisés des commandes passées (reçues avant le jour 0)
    labels: Dict[str, Any] = field(default_factory=dict)       # profil, événements : évaluation seulement

    def check(self, n: int) -> None:
        for name in ("demand", "store_open", "delivery_open", "lead"):
            a = getattr(self, name)
            if a is None or len(a) != n:
                raise SimulationError(f"{self.key} : {name} doit couvrir les {n} jours simulés.")
        if np.any(np.asarray(self.demand) < 0) or np.any(np.asarray(self.lead) < 0):
            raise SimulationError(f"{self.key} : demande et délais positifs ou nuls.")
        if not np.all(np.mod(np.asarray(self.demand, float), 1) == 0):
            raise SimulationError(f"{self.key} : demande en unités entières (pièces).")
        if self.initial_stock < 0 or self.reserved < 0:
            raise SimulationError(f"{self.key} : stock initial et réservé positifs ou nuls.")


@dataclass
class Environment:
    """Une organisation : séries, mode de manque, informations **déclarées** (connues du décideur).

    `calendar_rows` : (genre, magasin, fournisseur, jour, statut, jour de connaissance) ; un jour absent reste inconnu.
    `stock_known` : relevés de fin de journée publiés (faux pour « ventes seules »). `planned_lead` : délai déclaré
    (None = inconnu). `constraints`, `capacity_declared`, `costs`, `review_days`, `shelf_life_declared` : déclarations
    du scénario, jamais déduites de la vérité."""
    organization_id: str
    start: pd.Timestamp
    n_days: int
    series: List[SeriesSpec]
    mode: str = LOST
    stock_known: bool = True
    planned_lead: Optional[int] = None
    review_days: int = 7
    review_weekday: int = 0
    unit: str = "u"
    calendar_rows: List[Tuple[str, str, Optional[str], int, str, int]] = field(default_factory=list)
    constraints: Dict[str, Optional[float]] = field(default_factory=dict)
    capacity_declared: Optional[float] = None
    costs: Optional[Dict[str, Any]] = None
    shelf_life_declared: Optional[int] = None
    unit_kind: Optional[str] = None          # L08-A-BIS (STK-14) : denombrable | divisible | None
    lots_known: bool = False           # M05-L08-A (P1) : lots et dates limites publiés au décideur (fin de t − 1)
    history_days: int = 0
    declared: Dict[str, Dict[str, Any]] = field(default_factory=dict)      # paramètres déclarés par série
    labels: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in (LOST, BACKORDER):
            raise SimulationError("Mode : ventes_perdues ou commandes_en_attente.")
        self.start = pd.Timestamp(self.start).normalize()
        keys = [s.key for s in self.series]
        if len(set(keys)) != len(keys):
            raise SimulationError("Clés de série en double.")
        for s in self.series:
            s.check(self.n_days)

    def date(self, d: int) -> pd.Timestamp:
        return self.start + pd.Timedelta(days=int(d))


@dataclass(frozen=True)
class Decision:
    """Décision pour une série à un jour : quantité entière ≥ 0 (0 = aucune commande), source, niveau A/B/C publié par
    la chaîne (None pour une référence ou un repli), détail explicatif."""
    quantity: int
    source: str
    level: Optional[str] = None
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Line:
    order_id: str
    key: str
    placed: int
    quantity: int
    expected: Optional[int]
    source: str
    schedule: List[Tuple[int, int]] = field(default_factory=list)      # (jour dû, quantité) réalisés
    cancelled: int = 0
    cancel_day: Optional[int] = None
    receipts: List[Tuple[int, int]] = field(default_factory=list)       # (jour reçu, quantité)
    postponed_days: int = 0

    @property
    def received(self) -> int:
        return int(sum(q for _, q in self.receipts))

    def remaining(self) -> int:
        return int(self.quantity - self.received - self.cancelled)


# --------------------------------------------------------------------------------------------- B. information
class InfoView:
    """Information connue au **début** du jour `t` (événements des jours < t). Ne contient aucune vérité future."""

    def __init__(self, sim: "_Run", t: int):
        self._sim, self.t = sim, int(t)
        env = sim.env
        self.organization_id, self.mode, self.unit = env.organization_id, env.mode, env.unit
        self.date = env.date(t)
        self.keys = [s.key for s in env.series]
        self.planned_lead, self.review_days, self.review_weekday = env.planned_lead, env.review_days, \
            env.review_weekday
        self.stock_known = env.stock_known
        self.constraints = dict(env.constraints)
        self.capacity_declared = env.capacity_declared
        self.shelf_life_declared = env.shelf_life_declared
        self.lots_known = env.lots_known
        self.series_ids = {s.key: (s.store_id, s.product_id, s.supplier_id) for s in env.series}
        self.declared = {k: dict(v) for k, v in env.declared.items()}
        self.start = env.start

    def history(self, key: str) -> Tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
        """(dates, ventes observées, statut) pour tous les jours < t (historique initial compris). En ventes perdues,
        une fin de journée à zéro un jour ouvert censure l'observation ; en commandes en attente, la demande
        enregistrée (servie + mise en attente) est observée."""
        h = self._sim.hist[key]
        n0 = len(h[0])
        y = np.concatenate([h[0], self._sim.obs_y[key][:self.t]])
        st = np.concatenate([h[1], self._sim.obs_st[key][:self.t]])
        dates = pd.date_range(self._sim.env.start - pd.Timedelta(days=n0), periods=n0 + self.t, freq="D")
        return dates, y, st

    def snapshot(self, key: str) -> Optional[Dict[str, Any]]:
        """Relevé de fin de journée t − 1 (physique final, disponible, réservé), None si le stock n'est pas publié."""
        if not self.stock_known:
            return None
        s = self._sim
        if self.t == 0:
            spec = s.spec[key]
            phys = int(spec.initial_stock)
        else:
            phys = int(s.phys_end[key][self.t - 1])
        res = s.spec[key].reserved
        return {"day": self.t - 1, "physical": phys, "available": max(0, phys - res), "reserved": res}

    def lots(self, key: str) -> Optional[List[Dict[str, Any]]]:
        """Lots en stock au début de t (quantité, dernier jour vendable) si l'entreprise les publie, sinon None."""
        if not self.lots_known or not self.stock_known:
            return None
        out = []
        for exp, q in self._sim.lots[key]:
            if q <= 0:
                continue
            out.append({"quantity": int(q), "expiry_date": (None if exp >= 10 ** 9 else
                                                            str((self.start + pd.Timedelta(days=exp - 1)).date()))})
        return out

    def backlog(self, key: str) -> int:
        """Commandes clients en attente à la fin de t − 1 (connues du commerçant en mode commandes en attente)."""
        if self.mode != BACKORDER or self.t == 0:
            return 0
        return int(self._sim.backlog_end[key][self.t - 1])

    def lines(self, key: str) -> List[Dict[str, Any]]:
        """Lignes passées avant ou à t, avec ce qui en est connu au début de t : reçu (réceptions < t), annulé si
        l'annulation est connue (< t), reste, date prévue (déclarée à la passation)."""
        out = []
        for ln in self._sim.lines_by_key[key]:
            if ln.placed > self.t:
                continue
            rec = [(d, q) for d, q in ln.receipts if d < self.t]
            canc = ln.cancelled if ln.cancel_day is not None and ln.cancel_day < self.t else 0
            got = int(sum(q for _, q in rec))
            rem = ln.quantity - got - canc
            status = ("annulee" if canc and rem == 0 and got == 0 else "recue" if rem == 0
                      else "partiellement_recue" if got else "ouverte")
            out.append({"order_id": ln.order_id, "placed": ln.placed, "quantity": ln.quantity,
                        "expected": ln.expected, "received": got, "receipts": rec, "cancelled": canc,
                        "remaining": rem, "status": status, "source": ln.source})
        return out

    def observed_leads(self, key: str) -> List[int]:
        """Délais observés des lignes entièrement reçues avant t (sans annulation) : dernière réception − passation,
        précédés des délais des commandes antérieures au jour 0 (historique déclaré de l'entreprise)."""
        out = [int(x) for x in (self._sim.spec[key].history_leads or [])]
        for ln in self.lines(key):
            if ln["status"] == "recue" and ln["cancelled"] == 0 and ln["receipts"]:
                out.append(int(max(d for d, _ in ln["receipts"]) - ln["placed"]))
        return out

    def calendar_rows(self) -> List[Tuple[str, str, Optional[str], int, str, int]]:
        """Déclarations de calendrier connues au début de t (connaissance ≤ t − 1)."""
        return [r for r in self._sim.env.calendar_rows if r[5] <= self.t - 1]


# --------------------------------------------------------------------------------------------- moteur
@dataclass
class SimResult:
    organization_id: str
    days: pd.DataFrame
    lines: pd.DataFrame
    decisions: pd.DataFrame
    conservation: List[Dict[str, Any]]
    terminal: Dict[str, Dict[str, Any]]
    meta: Dict[str, Any]


class _Run:
    def __init__(self, env: Environment):
        self.env = env
        n = env.n_days
        self.spec = {s.key: s for s in env.series}
        self.hist = {}
        for s in env.series:
            hy = np.asarray(s.history_y if s.history_y is not None else np.zeros(0), float)
            hs = np.asarray(s.history_status if s.history_status is not None else np.array([], dtype=object),
                            dtype=object)
            if len(hy) != len(hs):
                raise SimulationError(f"{s.key} : historique et statuts de longueurs différentes.")
            self.hist[s.key] = (hy, hs)
        self.obs_y = {k: np.full(n, np.nan) for k in self.spec}
        self.obs_st = {k: np.array([None] * n, dtype=object) for k in self.spec}
        self.phys_end = {k: np.zeros(n, dtype=np.int64) for k in self.spec}
        self.backlog_end = {k: np.zeros(n, dtype=np.int64) for k in self.spec}
        self.lines_by_key: Dict[str, List[Line]] = {k: [] for k in self.spec}
        self.lots: Dict[str, List[List[int]]] = {}
        for k, s in self.spec.items():
            exp = (s.shelf_life if s.shelf_life is not None else None)
            self.lots[k] = [[exp if exp is not None else 10 ** 9, int(s.initial_stock)]] if s.initial_stock else []
        self.pending: Dict[str, List[Tuple[int, Line, int]]] = {k: [] for k in self.spec}
        self.seq = 0


def _take(lots: List[List[int]], q: int) -> None:
    """Retire q unités des lots les plus anciens (premier périmé, premier sorti)."""
    while q > 0:
        lot = lots[0]
        m = min(q, lot[1])
        lot[1] -= m
        q -= m
        if lot[1] == 0:
            lots.pop(0)


def _place(r: _Run, key: str, d: int, q: int, source: str) -> Line:
    s, env = r.spec[key], r.env
    r.seq += 1
    exp = d + env.planned_lead if env.planned_lead is not None else None
    ln = Line(order_id=f"{env.organization_id}-{r.seq:06d}", key=key, placed=d, quantity=int(q), expected=exp,
              source=source)
    a1 = d + int(s.lead[d])
    share = 1.0 if s.partial_share is None else float(s.partial_share[d])
    q1 = int(q) if share >= 1.0 else int(np.floor(q * share))
    rest = int(q) - q1
    if q1 > 0:
        ln.schedule.append((a1, q1))
    if rest > 0:
        if s.cancel_remainder is not None and bool(s.cancel_remainder[d]):
            ln.cancelled, ln.cancel_day = rest, a1                  # annulation connue au jour de la 1re arrivée
        else:
            delay = int(s.remainder_delay[d]) if s.remainder_delay is not None else 0
            ln.schedule.append((a1 + max(1, delay), rest))
    for due, qq in ln.schedule:
        r.pending[key].append((due, ln, qq))
    r.lines_by_key[key].append(ln)
    return ln


def run(env: Environment, decider: Any, *, eval_start: int = 0, eval_end: Optional[int] = None,
        on_day: Optional[Callable[[int], None]] = None) -> SimResult:
    """Simule les `n_days` jours de `env` avec `decider` (objet exposant `decide(t, view)`). `eval_start` /
    `eval_end` : fenêtre d'évaluation (initialisation et fin exclues des métriques, publiées à part)."""
    r = _Run(env)
    n = env.n_days
    eval_end = n if eval_end is None else int(eval_end)
    rows: List[Dict[str, Any]] = []
    dec_rows: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    phys = {k: int(s.initial_stock) for k, s in r.spec.items()}
    backlog = {k: 0 for k in r.spec}
    queue = {k: [] for k in r.spec}                 # attente FIFO : quantités par jour de demande
    for d in range(n):
        if on_day is not None:
            on_day(d)
        # 1. décision
        view = InfoView(r, d)
        decs = decider.decide(d, view) or {}
        for key, dec in decs.items():
            if key not in r.spec:
                raise SimulationError(f"Décision pour une série inconnue de l'organisation : {key}.")
            q = dec.quantity
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)) or q < 0:
                raise SimulationError(f"{key} : quantité entière ≥ 0 attendue ({q!r}).")
            if dec.source not in SOURCES:
                raise SimulationError(f"Source de décision inconnue : {dec.source}.")
            oid = _place(r, key, d, int(q), dec.source).order_id if q > 0 else None
            dec_rows.append({"day": d, "key": key, "quantity": int(q), "source": dec.source, "level": dec.level,
                             "order_id": oid, **{f"d_{k}": v for k, v in dict(dec.detail).items()}})
        for key, s in r.spec.items():
            p0, b0 = phys[key], backlog[key]
            # 2. réceptions (jour de livraison fermé : report au prochain jour ouvert)
            got, keep, postponed = 0, [], 0
            for due, ln, qq in r.pending[key]:
                if due <= d and bool(s.delivery_open[d]):
                    ln.receipts.append((d, qq))
                    got += qq
                    r.lots[key].append([d + s.shelf_life if s.shelf_life is not None else 10 ** 9, qq])
                else:
                    if due <= d:
                        ln.postponed_days += 1
                        postponed += qq
                    keep.append((due, ln, qq))
            r.pending[key] = keep
            r.lots[key].sort(key=lambda x: x[0])
            # 3. péremption
            expired = 0
            if s.shelf_life is not None:
                while r.lots[key] and r.lots[key][0][0] <= d:
                    expired += r.lots[key].pop(0)[1]
            ph = p0 + got - expired
            # 4. demande (jours d'ouverture réelle seulement)
            is_open = bool(s.store_open[d])
            dem = int(s.demand[d]) if is_open else 0
            ignored = int(s.demand[d]) if not is_open else 0
            # 5. service
            avail = max(0, ph - s.reserved)
            serv_b = 0
            if env.mode == BACKORDER and is_open:
                while queue[key] and avail - serv_b > 0:
                    m = min(queue[key][0], avail - serv_b)
                    queue[key][0] -= m
                    serv_b += m
                    if queue[key][0] == 0:
                        queue[key].pop(0)
            serv_n = min(dem, avail - serv_b)
            short = dem - serv_n
            lost = short if env.mode == LOST else 0
            new_b = short if env.mode == BACKORDER else 0
            if new_b:
                queue[key].append(new_b)
            _take(r.lots[key], serv_b + serv_n)
            ph -= serv_b + serv_n
            # 6. démarque exogène (au plus le physique non réservé)
            shr = 0
            if s.shrink is not None:
                shr = int(min(int(s.shrink[d]), max(0, ph - s.reserved)))
                if shr:
                    _take(r.lots[key], shr)
                    ph -= shr
            b1 = b0 - serv_b + new_b
            # 7. observation
            if not is_open:
                r.obs_y[key][d], r.obs_st[key][d] = np.nan, "closed"
            elif env.mode == BACKORDER:
                r.obs_y[key][d] = float(dem)
                r.obs_st[key][d] = "observed" if dem > 0 else "explicit_zero"
            else:
                r.obs_y[key][d] = float(serv_n)
                r.obs_st[key][d] = ("stockout" if ph - s.reserved <= 0 else
                                    "observed" if serv_n > 0 else "explicit_zero")
            r.phys_end[key][d], r.backlog_end[key][d] = ph, b1
            stock_kind = None
            if short > 0:
                stock_kind = "totale" if serv_n == 0 else "partielle"
            rows.append({"day": d, "key": key, "open": is_open, "delivery_open": bool(s.delivery_open[d]),
                         "physical_start": p0, "receipts": got, "postponed": postponed, "expired": expired,
                         "demand": dem, "demand_closed_ignored": ignored, "available_service": avail,
                         "served_backlog": serv_b, "served_new": serv_n, "lost": lost, "backlog_new": new_b,
                         "backlog_start": b0, "backlog_end": b1, "shrink": shr, "physical_end": ph,
                         "available_end": max(0, ph - s.reserved), "reserved": s.reserved,
                         "stockout": stock_kind,
                         "capacity_excess": (max(0, ph - s.capacity) if s.capacity is not None else None),
                         "lots_total": int(sum(x[1] for x in r.lots[key])),
                         "in_eval": eval_start <= d < eval_end})
            if sum(queue[key]) != b1:
                errors.append({"day": d, "key": key, "code": "file_attente_incoherente"})
            phys[key], backlog[key] = ph, b1
    days = pd.DataFrame(rows)
    days.insert(1, "date", env.start + pd.to_timedelta(days["day"], unit="D"))
    canc = lambda ln: ln.cancelled if ln.cancel_day is not None and ln.cancel_day < n else 0  # noqa: E731
    lines = pd.DataFrame([{"order_id": ln.order_id, "key": ln.key, "placed": ln.placed, "quantity": ln.quantity,
                           "expected": ln.expected, "source": ln.source, "received": ln.received,
                           "cancelled": canc(ln),
                           "cancel_day": (ln.cancel_day if canc(ln) else None),
                           "first_receipt": (min(x for x, _ in ln.receipts) if ln.receipts else None),
                           "last_receipt": (max(x for x, _ in ln.receipts) if ln.receipts else None),
                           "postponed_days": ln.postponed_days,
                           "open_remaining": ln.quantity - ln.received - canc(ln)}
                          for k in r.lines_by_key for ln in r.lines_by_key[k]],
                         columns=["order_id", "key", "placed", "quantity", "expected", "source", "received",
                                  "cancelled", "cancel_day", "first_receipt", "last_receipt", "postponed_days",
                                  "open_remaining"])
    errors += conservation_errors(days, lines)
    terminal = {k: {"physical": int(phys[k]), "backlog": int(backlog[k]),
                    "open_orders": int(sum(ln.quantity - ln.received - canc(ln) for ln in r.lines_by_key[k]))}
                for k in r.spec}
    meta = {"version": VERSION, "event_order": list(EVENT_ORDER), "zero_lead": ZERO_LEAD, "censoring": CENSORING,
            "mode": env.mode, "n_days": n, "eval_start": eval_start, "eval_end": eval_end,
            "decider": getattr(decider, "name", type(decider).__name__)}
    return SimResult(env.organization_id, days, lines, pd.DataFrame(dec_rows), errors, terminal, meta)


def conservation_errors(days: pd.DataFrame, lines: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
    """Violations exactes (quantités entières) des identités de conservation ; liste vide attendue."""
    out: List[Dict[str, Any]] = []
    if days.empty:
        return out
    d = days
    checks = {
        "physique": d["physical_start"] + d["receipts"] - d["expired"] - d["served_backlog"] - d["served_new"]
        - d["shrink"] - d["physical_end"],
        "attente": d["backlog_start"] - d["served_backlog"] + d["backlog_new"] - d["backlog_end"],
        "demande": d["demand"] - d["served_new"] - d["lost"] - d["backlog_new"],
        "lots": d["lots_total"] - d["physical_end"],
        "disponible": d["available_end"] - (d["physical_end"] - d["reserved"]).clip(lower=0),
    }
    for name, v in checks.items():
        for i in np.flatnonzero(v.to_numpy() != 0):
            out.append({"day": int(d["day"].iloc[i]), "key": d["key"].iloc[i], "code": name,
                        "ecart": int(v.iloc[i])})
    neg = d[(d["physical_end"] < 0) | (d["backlog_end"] < 0) | (d["lost"] < 0)]
    for row in neg.itertuples():
        out.append({"day": int(row.day), "key": row.key, "code": "negatif", "ecart": None})
    for key, g in d.groupby("key", sort=False):
        g = g.sort_values("day")
        br = np.flatnonzero(g["physical_end"].to_numpy()[:-1] != g["physical_start"].to_numpy()[1:])
        for i in br:
            out.append({"day": int(g["day"].iloc[i + 1]), "key": key, "code": "enchainement", "ecart": None})
    if lines is not None and not lines.empty:
        bad = lines[lines["quantity"] != lines["received"] + lines["cancelled"] + lines["open_remaining"]]
        bad = pd.concat([bad, lines[lines["open_remaining"] < 0]])
        for row in bad.itertuples():
            out.append({"day": int(row.placed), "key": row.key, "code": "ligne_commande", "ecart": None})
        rec = d.groupby("key")["receipts"].sum()
        got = lines.groupby("key")["received"].sum()
        for k in set(rec.index) | set(got.index):
            if int(rec.get(k, 0)) != int(got.get(k, 0)):
                out.append({"day": None, "key": k, "code": "receptions_double_compte", "ecart": None})
    return out


# --------------------------------------------------------------------------------------------- décideurs simples
class Scripted:
    """Décideur de test : quantités fixées à l'avance {jour: {série: quantité}} (aucune lecture de l'information)."""
    name = "script"

    def __init__(self, plan: Mapping[int, Mapping[str, int]]):
        self.plan = {int(k): dict(v) for k, v in plan.items()}

    def decide(self, t: int, view: InfoView) -> Dict[str, Decision]:
        return {k: Decision(q, SCRIPT) for k, q in self.plan.get(t, {}).items()}          # transmises telles quelles


class Recorder:
    """Enveloppe qui enregistre ce que le décideur a vu (tests de non-fuite) sans rien modifier."""

    def __init__(self, inner: Any, keys: Sequence[str]):
        self.inner, self.keys, self.seen = inner, list(keys), []
        self.name = getattr(inner, "name", "recorder")

    def decide(self, t: int, view: InfoView) -> Dict[str, Decision]:
        self.seen.append((t, {k: (view.history(k)[1].copy(), view.snapshot(k)) for k in self.keys}))
        return self.inner.decide(t, view)
