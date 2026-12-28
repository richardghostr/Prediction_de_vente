"""M05-L07 — dix entreprises synthétiques indépendantes pour le simulateur (`PLAN_VALIDATION.md` §2).

Couche A seulement : vérité synthétique et déclarations. Chaque entreprise reçoit ses propres flux aléatoires
(`SeedSequence(graine).spawn`), séparés par usage (demande, événements, fournisseur, démarque) : une politique ne
consomme aucun tirage. Les étiquettes (`labels`) décrivent les profils et événements pour l'évaluation seulement.

Graines de développement M05 uniquement (50501-50599) ; jamais les graines de sélection (52001-52020) ni finales.
"""
from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd

from src.inventory import simulate as S

N_HIST = 1095                         # historique observé avant le jour 0 (3 ans)
N_SIM = 210                           # jours simulés (30 semaines)
BURN_IN = 28                          # initialisation, exclue des métriques
START = pd.Timestamp("2027-02-01")    # un lundi ; révision et repli le lundi
COMPANIES = ("supermarche", "ecommerce", "reseau", "grossiste", "saisonnier", "pieces", "perissables",
             "historique_court", "fournisseur_variable", "ventes_seules",
             "historique_court_admis")        # L08-B : ajoutée EN FIN de liste (index des autres inchangés)
DOW = pd.date_range(START - pd.Timedelta(days=N_HIST), periods=N_HIST + N_SIM).dayofweek.to_numpy()
WD = np.array([0.8, 0.9, 1.0, 1.0, 1.2, 1.5, 0.6])


def _streams(seed: int, name: str):
    ss = np.random.SeedSequence([seed, COMPANIES.index(name)])
    d, e, s, k = ss.spawn(4)
    return (np.random.default_rng(d), np.random.default_rng(e), np.random.default_rng(s),
            np.random.default_rng(k))


def _series(key, mu, rng, *, store="S1", product=None, supplier="F1", lead, n_hist=N_HIST, open_=None,
            censor=None, kind="poisson", init_days=None, **kw) -> S.SeriesSpec:
    """Vérité sur [−N_HIST, N_SIM) : demande ~ Poisson(mu) (ou fournie) ; historique observé = demande, sauf jours
    fermés (statut closed), censure (statut stockout, valeur réduite) et absence (historique court)."""
    n = N_HIST + N_SIM
    if kind == "poisson":
        y = rng.poisson(np.maximum(mu, 0.0)).astype(np.int64)
    else:
        y = np.asarray(mu, dtype=np.int64)
    op = np.ones(n, bool) if open_ is None else open_
    y = np.where(op, y, 0)
    hy = y[:N_HIST].astype(float)
    hs = np.where(op[:N_HIST], np.where(hy > 0, "observed", "explicit_zero"), "closed").astype(object)
    hy[~op[:N_HIST]] = np.nan
    if censor is not None:
        c = censor[:N_HIST] & op[:N_HIST]
        hy[c] = np.floor(hy[c] * 0.3)
        hs[c] = "stockout"
    if n_hist < N_HIST:
        hy[:N_HIST - n_hist] = np.nan
        hs[:N_HIST - n_hist] = "absent"
    base = float(np.nanmean(np.where(np.isin(hs[-91:], ("observed", "explicit_zero")), hy[-91:], np.nan))) \
        if np.isin(hs[-91:], ("observed", "explicit_zero")).any() else 0.0
    init = int(math.ceil(base * (init_days if init_days is not None else 7 + lead.mean())))
    return S.SeriesSpec(key=key, store_id=store, product_id=product or key.split("|")[1], supplier_id=supplier,
                        demand=y[N_HIST:], store_open=op[N_HIST:], delivery_open=np.ones(N_SIM, bool),
                        lead=lead, initial_stock=init, history_y=hy, history_status=hs, **kw)


def _declare(specs: List[S.SeriesSpec], mult: int = 1) -> Dict[str, Dict]:
    """Paramètres déclarés par l'entreprise, fixés avec l'historique connu au jour 0 : Q = 14 jours de ventes
    moyennes observées, écart (s, S) = 7 jours, arrondis au multiple."""
    out = {}
    for s in specs:
        ok = np.isin(s.history_status[-91:], ("observed", "explicit_zero"))
        m = float(np.nanmean(s.history_y[-91:][ok])) if ok.any() else 0.0
        q = max(mult, int(math.ceil(14 * m / mult)) * mult)
        out[s.key] = {"Q": float(q), "gap": float(max(mult, int(math.ceil(7 * m / mult)) * mult))}
    return out


def _calendar(env_specs, n_days, *, closed_weekday=None, closures=(), notice=14, delivery_closed_weekday=None,
              gaps=(), stores=("S1",), supplier="F1"):
    """Déclarations : ouverture (magasin) et livraison (fournisseur) pour les jours 0 … n + 60, connues au jour −1,
    sauf fermetures exceptionnelles connues `notice` jours avant ; `gaps` : jours de livraison non déclarés."""
    rows = []
    horizon = n_days + 60
    days = pd.date_range(START, periods=horizon)
    for st in stores:
        for d in range(horizon):
            wd = days[d].weekday()
            op = "ferme" if closed_weekday is not None and wd == closed_weekday else "ouvert"
            rows.append(("ouverture", st, None, d, op, -1))
            if d not in gaps:
                dl = "ferme" if delivery_closed_weekday is not None and wd == delivery_closed_weekday else "ouvert"
                rows.append(("livraison", st, supplier, d, dl, -1))
        for (cst, a, b) in closures:
            if cst != st:
                continue
            for d in range(a, b):
                rows.append(("ouverture", st, None, d, "ferme", a - notice))
                rows.append(("livraison", st, supplier, d, "ferme", a - notice))
    return rows


def _apply_truth(specs, rows):
    """La vérité d'ouverture et de livraison suit la dernière déclaration (les fermetures exceptionnelles annoncées
    ont réellement lieu) ; jour non déclaré : livraison possible (la vérité existe, l'information manque)."""
    final = {}
    for kind, st, sup, d, status, known in sorted(rows, key=lambda r: r[5]):
        final[(kind, st, d)] = status
    for s in specs:
        for d in range(N_SIM):
            if final.get(("ouverture", s.store_id, d)) == "ferme":
                s.store_open[d] = False
            if final.get(("livraison", s.store_id, d)) == "ferme":
                s.delivery_open[d] = False


def _hist_closed(weekday=None):
    n = N_HIST + N_SIM
    op = np.ones(n, bool)
    if weekday is not None:
        op &= DOW != weekday
    return op


def build(name: str, seed: int, *, promotions: bool = True) -> S.Environment:
    """`promotions=False` (L08-A-BIS, scénario E0) : mêmes tirages, multiplicateur de promotion non appliqué."""
    rd, re_, rs, rk = _streams(seed, name)
    n = N_HIST + N_SIM
    i = np.arange(n)
    sim0 = N_HIST
    specs: List[S.SeriesSpec] = []
    kw: Dict = {}
    if name == "supermarche":
        op = _hist_closed(6)
        lead = np.full(N_SIM, 2)
        profs = [("regulier", 30), ("regulier", 20), ("regulier", 40), ("saisonnier_hebdo", 25),
                 ("hausse_durable", 20), ("baisse_durable", 30), ("rupture_niveau", 20), ("censure_forte", 25)]
        for j, (pf, m) in enumerate(profs):
            mu = m * WD[DOW]
            ev = {}
            if pf == "hausse_durable":
                mu = mu * np.where(i >= sim0 + 60, 1 + 0.5 * np.minimum(1, (i - sim0 - 60) / 60), 1)
            elif pf == "baisse_durable":
                mu = mu * np.where(i >= sim0 + 60, 1 - 0.5 * np.minimum(1, (i - sim0 - 60) / 60), 1)
            elif pf == "rupture_niveau":
                mu = mu * np.where(i >= sim0 + 100, 2.0, 1.0)
                ev = {"rupture_niveau": 100}
            cens = None
            if pf == "censure_forte":
                cens = np.zeros(n, bool)
                cens[sim0 - 200:sim0 - 140] = re_.random(60) < 0.5
            specs.append(_series(f"S1|P{j}", mu, rd, lead=lead, open_=op.copy(), censor=cens, capacity=int(m * 20),
                                 labels={"profil": pf, "evenements": ev}))
        rows = _calendar(specs, N_SIM, closed_weekday=6, closures=[("S1", 120, 125)], delivery_closed_weekday=6)
        kw = dict(mode=S.LOST, planned_lead=2, constraints={"order_multiple": 6, "min_order_quantity": 6},
                  costs={"currency": "EUR", "order_fixed": 25.0, "holding_per_unit_day": 0.02,
                         "stockout_per_unit": 1.5, "expiry_per_unit": None}, review="periodique")
        mult = 6
    elif name == "ecommerce":
        lead = np.where(rs.random(N_SIM) < 0.8, 1, 2)
        for j in range(8):
            m = [12, 8, 20, 5, 15, 10, 6, 9][j]
            mu = np.full(n, float(m))
            ev = {}
            if j < 4:                                   # promotions exceptionnelles inconnues de la prévision
                for st_ in np.flatnonzero(re_.random(n) < 6 / 365):
                    if promotions:
                        mu[st_:st_ + 5] *= 3.0
            elif j < 6:                                 # consommation corrélée sur plusieurs jours (chocs hebdo)
                shock = np.repeat(np.exp(0.4 * re_.standard_normal(n // 7 + 1) - 0.08), 7)[:n]
                mu = mu * shock
            pf = "promotions" if j < 4 else "correle" if j < 6 else "regulier"
            specs.append(_series(f"W1|E{j}", mu, rd, store="W1", lead=lead, reserved=2 if j % 2 else 0,
                                 capacity=int(m * 25), labels={"profil": pf, "evenements": ev}))
        rows = _calendar(specs, N_SIM, stores=("W1",))
        kw = dict(mode=S.BACKORDER, planned_lead=2, constraints={}, review="continue",
                  costs={"currency": "EUR", "order_fixed": 10.0, "holding_per_unit_day": 0.01,
                         "stockout_per_unit": 0.5, "expiry_per_unit": None})
        mult = 1
    elif name == "reseau":
        lead = np.full(N_SIM, 3)
        for st_ in ("S1", "S2", "S3"):
            for j, m in enumerate((15, 6, 25)):
                mu = m * WD[DOW] * (1.3 if st_ == "S2" else 1.0)
                ev = {}
                if st_ == "S3" and j == 2:
                    mu = mu * np.where(i >= sim0 + 90, 0.5, 1.0)
                    ev = {"rupture_niveau": 90}
                specs.append(_series(f"{st_}|R{j}", mu, rd, store=st_, product=f"R{j}", lead=lead,
                                     labels={"profil": "rupture_niveau" if ev else "regulier", "evenements": ev}))
        rows = _calendar(specs, N_SIM, stores=("S1", "S2", "S3"), closures=[("S2", 60, 70)])
        kw = dict(mode=S.LOST, planned_lead=3, constraints={}, review="periodique",
                  costs={"currency": "EUR", "order_fixed": 30.0, "holding_per_unit_day": 0.02,
                         "stockout_per_unit": None, "expiry_per_unit": None})
        mult = 1
    elif name == "grossiste":
        lead = np.full(N_SIM, 5)
        for j in range(6):
            p = [0.04, 0.03, 0.06, 0.05, 0.02, 0.08][j]
            size = rd.integers(30, 90, n)
            y = (rd.random(n) < p) * size
            specs.append(_series(f"G1|B{j}", y, rd, store="G1", kind="given", lead=lead, init_days=21,
                                 capacity=600, labels={"profil": "commandes_rares", "evenements": {}}))
        rows = _calendar(specs, N_SIM, stores=("G1",))
        kw = dict(mode=S.BACKORDER, planned_lead=5, constraints={"order_multiple": 10, "min_order_quantity": 20},
                  review="continue", costs=None)
        mult = 10
    elif name == "saisonnier":
        lead = np.full(N_SIM, 7)
        doy = i * 2 * np.pi / 365.0
        for j in range(6):
            mu = 10.0 * WD[DOW] * (1 + 0.5 * np.sin(doy + j)) * (1 + (0.4 * i / 365.0 if j < 3 else 0))
            specs.append(_series(f"S1|K{j}", mu, rd, lead=lead,
                                 labels={"profil": "saisonnier_tendance" if j < 3 else "saisonnier",
                                         "evenements": {}}))
        rows = _calendar(specs, N_SIM)
        kw = dict(mode=S.LOST, planned_lead=7, constraints={"unknown_fields": ["max_order_quantity"]},
                  review="periodique", costs=None)
        mult = 1
    elif name == "pieces":
        lead = np.full(N_SIM, 10)
        cases = [("intermittent", None), ("intermittent", None), ("intermittent", None),
                 ("z1_inactif", None), ("z1_reprise_progressive", None), ("z1_reprise_brutale", None),
                 ("tres_rare", None), ("z1_minimum_declare", 2)]
        for j, (pf, mins) in enumerate(cases):
            y = ((rd.random(n) < 0.08) * (1 + rd.poisson(1.0, n))).astype(np.int64)
            ev = {}
            if pf.startswith("z1"):
                y[sim0 - 120:] = 0                       # aucune vente depuis 120 jours avant le jour 0
                if pf == "z1_reprise_progressive":
                    ramp = np.clip((i - sim0 - 60) / 60.0, 0, 1)
                    size = 1 + rd.poisson(1.0, N_SIM - 60)
                    y[sim0 + 60:] = (rd.random(N_SIM - 60) < 0.08 * ramp[sim0 + 60:]) * size
                    ev = {"reprise": 60}
                elif pf == "z1_reprise_brutale":
                    y[sim0 + 60:] = (rd.random(N_SIM - 60) < 0.25) * (1 + rd.poisson(2.0, N_SIM - 60))
                    ev = {"reprise": 60}
                elif pf == "z1_minimum_declare":
                    y[sim0 + 90:] = (rd.random(N_SIM - 90) < 0.08) * (1 + rd.poisson(1.0, N_SIM - 90))
                    ev = {"reprise": 90}
            elif pf == "tres_rare":
                y = ((rd.random(n) < 0.01) * 1).astype(np.int64)
            specs.append(_series(f"S1|Z{j}", y, rd, kind="given", lead=lead, init_days=60,
                                 labels={"profil": pf, "evenements": ev, "minimum_stock": mins}))
        rows = _calendar(specs, N_SIM)
        kw = dict(mode=S.BACKORDER, planned_lead=10, constraints={}, review="continue", costs=None)
        mult = 1
    elif name == "perissables":
        lead = np.full(N_SIM, 1)
        for j in range(6):
            m = [20, 12, 30, 8, 16, 25][j]
            specs.append(_series(f"S1|F{j}", m * WD[DOW], rd, lead=lead, shelf_life=6, init_days=3,
                                 capacity=int(m * 20), labels={"profil": "perissable", "evenements": {}}))
        rows = _calendar(specs, N_SIM)
        kw = dict(mode=S.LOST, planned_lead=1, constraints={"order_multiple": 4},
                  review="continue", costs={"currency": "EUR", "order_fixed": 5.0, "holding_per_unit_day": 0.05,
                                            "stockout_per_unit": 1.0, "expiry_per_unit": None})
        mult = 4
    elif name in ("historique_court", "historique_court_admis"):
        # L08-B : « admis » = 160 jours, dans la plage 140-181 acceptée par M03 (plan_splits ≥ 140 jours)
        lead = np.full(N_SIM, 3)
        nh = 120 if name == "historique_court" else 160
        for j in range(6):
            m = [10, 15, 6, 20, 8, 12][j]
            specs.append(_series(f"S1|N{j}", np.full(n, float(m)), rd, lead=lead, n_hist=nh,
                                 labels={"profil": "historique_court", "evenements": {}}))
        rows = _calendar(specs, N_SIM, gaps=tuple(range(15, N_SIM, 30)))
        kw = dict(mode=S.LOST, planned_lead=3, constraints={}, review="periodique", costs=None)
        mult = 1
    elif name == "fournisseur_variable":
        lead = rs.choice([3, 4, 5, 6, 7, 9], size=N_SIM, p=[0.15, 0.25, 0.25, 0.15, 0.1, 0.1])
        lead[100:115] += 7                                # retard fournisseur (perturbation exogène)
        partial = np.where(rs.random(N_SIM) < 0.2, rs.uniform(0.3, 0.8, N_SIM), 1.0)
        cancel = rs.random(N_SIM) < 0.05
        delay = rs.integers(2, 8, N_SIM)
        for j in range(8):
            m = [15, 10, 25, 6, 18, 12, 30, 8][j]
            specs.append(_series(f"S1|V{j}", np.full(n, float(m)), rd, lead=lead, capacity=int(m * 30),
                                 partial_share=partial, remainder_delay=delay, cancel_remainder=cancel,
                                 shrink=(rk.random(N_SIM) < 0.03).astype(np.int64) * 2,
                                 labels={"profil": "regulier", "evenements": {"retard_fournisseur": [100, 115]}}))
        rows = _calendar(specs, N_SIM)
        kw = dict(mode=S.LOST, planned_lead=5, constraints={"order_multiple": 5, "min_order_quantity": 10},
                  review="continue", costs={"currency": "EUR", "order_fixed": 20.0, "holding_per_unit_day": 0.02,
                                            "stockout_per_unit": 1.0, "expiry_per_unit": None})
        mult = 5
    elif name == "ventes_seules":
        lead = np.full(N_SIM, 4)
        for j in range(6):
            m = [10, 20, 5, 15, 8, 12][j]
            specs.append(_series(f"S1|X{j}", m * WD[DOW], rd, lead=lead,
                                 labels={"profil": "regulier", "evenements": {}}))
        rows = []
        kw = dict(mode=S.LOST, planned_lead=None, constraints={}, review="periodique", costs=None,
                  stock_known=False)
        mult = 1
    else:
        raise ValueError(name)
    _apply_truth(specs, rows)
    # historique de commandes : 26 commandes hebdomadaires reçues avant le jour 0, délais tirés par le même processus
    # fournisseur (flux séparé) ; « ventes seules » : aucun historique de commande
    for s in specs:
        if name == "ventes_seules":
            break
        if name == "fournisseur_variable":
            s.history_leads = [int(x) for x in rs.choice([3, 4, 5, 6, 7, 9], size=26,
                                                         p=[0.15, 0.25, 0.25, 0.15, 0.1, 0.1])]
        elif name == "ecommerce":
            s.history_leads = [int(x) for x in np.where(rs.random(26) < 0.8, 1, 2)]
        else:
            s.history_leads = [int(kw["planned_lead"])] * 26
    review = kw.pop("review")
    declared = _declare(specs, mult)
    for s in specs:
        if s.capacity is not None:
            declared[s.key]["capacity"] = float(s.capacity)
        if s.labels.get("minimum_stock") is not None:
            declared[s.key]["minimum_stock"] = float(s.labels["minimum_stock"])
    env = S.Environment(f"org-{name}", START, N_SIM, specs, calendar_rows=rows, declared=declared,
                        history_days=N_HIST, review_days=7, review_weekday=0,
                        labels={"entreprise": name, "revision": review, "graine": seed}, **kw)
    return env
