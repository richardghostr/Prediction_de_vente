"""Scénarios métier synthétiques de DÉVELOPPEMENT pour la robustesse (M04-L12, `docs/module_04/PROTOCOLE_L12.md`).

Distincts du générateur historique `m04_synth` (qui reste inchangé) : lois binomiales négatives surdispersées,
saisonnalité annuelle multiplicative forte, rotations très faibles à tailles irrégulières, croissance et pics,
promotions fréquentes avec creux post-promotion, mêmes produits dans plusieurs magasins (multiplicateur de
magasin), lancements, fermetures (jours inconnus), reprises après dormance, unités mêlées.

Hypothèses et limites : ce sont des mécanismes simples et connus (aucune donnée réelle, aucun calage sur un jeu
réel) ; ils couvrent des formes de demande, pas la diversité réelle des entreprises. La vérité (`kind` de chaque
série) ne sert qu'à VENTILER les mesures, jamais d'entrée au moteur.

Graines : 30301 à 30308 (une par scénario), distinctes de toutes les graines de développement et du premier jeu
final.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

END = "2026-06-30"
SCENARIO_SEEDS = {"alimentaire": 30301, "saisonnier": 30302, "pieces_detachees": 30303, "ecommerce": 30304,
                  "promotions_frequentes": 30305, "reseau_lancements": 30306, "activite_recente": 30307,
                  "interruptions": 30308}
DAYS = {"saisonnier": 730, "activite_recente": 160}            # 365 jours sinon


def _nb(rng, mu, k):
    """Binomiale négative de moyenne mu et de forme k (variance mu + mu²/k)."""
    mu = np.clip(np.asarray(mu, float), 1e-9, None)
    return rng.negative_binomial(k, k / (k + mu)).astype(float)


def _dow(dates, weights):
    return np.asarray(weights, float)[dates.dayofweek.to_numpy()]


def _frame(store, product, dates, q, promo=None, price=10.0, unit="pièce", kind=""):
    n = len(dates)
    promo = np.zeros(n) if promo is None else promo
    return pd.DataFrame({"date": dates, "store_id": store, "product_id": product, "quantity": q,
                         "price": np.where(promo > 0, price * 0.8, price), "on_promo": promo,
                         "unit": unit}), kind


def _alimentaire(rng, dates):
    out = []
    w = _dow(dates, (0.9, 0.85, 0.9, 1.0, 1.3, 1.5, 0.55))
    for i in range(10):
        mu = rng.uniform(5, 60) * w
        out.append(_frame("A1", f"F{i:02d}", dates, _nb(rng, mu, 4), kind="surdispersee"))
    for i in range(3):                      # dormantes puis reprise en fin de période
        q = np.zeros(len(dates))
        start = len(dates) - int(rng.integers(20, 50))
        q[start:] = _nb(rng, 6 * w[start:], 4)
        out.append(_frame("A1", f"R{i:02d}", dates, q, kind="reprise_apres_dormance"))
    for i in range(3):                      # toujours nulles, bien observées
        out.append(_frame("A1", f"Z{i:02d}", dates, np.zeros(len(dates)), kind="toujours_nul"))
    return out


def _saisonnier(rng, dates):
    out = []
    doy = dates.dayofyear.to_numpy()
    for i in range(10):
        peak = rng.choice([180, 200, 350])                         # été ou fêtes
        season = np.exp(1.6 * np.cos(2 * np.pi * (doy - peak) / 365.25)) / np.exp(1.6)
        mu = rng.uniform(15, 40) * (0.15 + season) * _dow(dates, (1, 1, 1, 1, 1.1, 1.3, 0.8))
        out.append(_frame("B1", f"S{i:02d}", dates, _nb(rng, mu, 6), kind="saison_forte"))
    return out


def _pieces(rng, dates):
    out = []
    for i in range(16):
        p = rng.uniform(0.02, 0.08)
        sale = rng.random(len(dates)) < p
        size = rng.choice([1, 1, 1, 2, 4, 10], size=len(dates)).astype(float)
        out.append(_frame("C1", f"PD{i:02d}", dates, np.where(sale, size, 0.0), price=45.0,
                          kind="tres_faible_rotation"))
    return out


def _ecommerce(rng, dates):
    out, n = [], len(dates)
    t = np.arange(n) / n
    w = _dow(dates, (1.35, 1.15, 1.05, 1.0, 0.95, 0.75, 0.8))
    events = rng.choice(n, 4, replace=False)
    for i in range(10):
        mu = rng.uniform(8, 30) * w * (1 + 1.2 * t)
        spike = np.ones(n)
        spike[events] = rng.uniform(3, 6)                          # événements commerciaux
        q = _nb(rng, mu * spike, 3)
        q[rng.integers(0, n)] *= 8                                 # pic isolé
        out.append(_frame("E1", f"W{i:02d}", dates, q, kind="croissance_pics"))
    return out


def _promotions(rng, dates):
    out, n = [], len(dates)
    for i in range(10):
        promo = (rng.random(n) < 0.3).astype(float)
        after = np.r_[0, promo[:-1]] * (1 - promo)                 # creux le lendemain d'une promotion
        mu = rng.uniform(6, 25) * (1 + 0.8 * promo) * (1 - 0.25 * after)
        out.append(_frame("P1", f"PR{i:02d}", dates, _nb(rng, mu, 5), promo=promo, kind="promo_frequente"))
    return out


def _reseau(rng, dates):
    out, n = [], len(dates)
    stores = {f"N{s}": m for s, m in zip(range(1, 7), (0.5, 0.8, 1.0, 1.2, 1.8, 3.0))}
    w = _dow(dates, (0.9, 0.9, 1, 1, 1.2, 1.4, 0.6))
    for p in range(4):
        base = rng.uniform(4, 15)
        unit = "kg" if p == 0 else "pièce"
        for s, m in stores.items():
            mu = base * m * w
            q = _nb(rng, mu, 5)
            kind = "reseau_etabli"
            if s == "N6":                                          # magasin récent
                q[: n - 60] = np.nan
                kind = "magasin_recent"
            if p == 3 and s in ("N2", "N4"):                       # lancement du produit dans 2 magasins
                q[: n - 21] = np.nan
                kind = "lancement_meme_produit"
            if p == 0 and s == "N3":                               # même produit, autre unité dans un magasin
                unit_s = "pièce"
                q = np.round(q * 4)
            else:
                unit_s = unit
            out.append(_frame(s, f"G{p:02d}", dates, q, unit=unit_s, kind=kind))
    for i in range(3):                                             # produit sans comparable, très récent
        q = np.full(n, np.nan)
        q[n - 10:] = _nb(rng, 5 * w[n - 10:], 5)
        out.append(_frame("N1", f"NEW{i}", dates, q, kind="sans_comparable"))
    return out


def _recente(rng, dates):
    out = []
    w = _dow(dates, (1, 1, 1, 1, 1.2, 1.4, 0.7))
    for i in range(12):
        out.append(_frame("R1", f"RC{i:02d}", dates, _nb(rng, rng.uniform(3, 30) * w, 4), kind="historique_court"))
    return out


def _interruptions(rng, dates):
    out, n = [], len(dates)
    w = _dow(dates, (1, 1, 1, 1, 1.2, 1.3, 0.8))
    for i in range(12):
        mu = rng.uniform(8, 30) * w
        kind = ("fermeture_temporaire", "hausse_durable", "baisse_durable", "variation_progressive")[i % 4]
        if kind == "hausse_durable":
            mu = mu * np.where(np.arange(n) >= n - 100, 1.8, 1.0)
        elif kind == "baisse_durable":
            mu = mu * np.where(np.arange(n) >= n - 100, 0.5, 1.0)
        elif kind == "variation_progressive":
            mu = mu * np.linspace(0.7, 1.4, n)
        q = _nb(rng, mu, 5)
        if kind == "fermeture_temporaire":                         # 3 semaines fermées : jours INCONNUS
            a = n - 120
            q[a:a + 21] = np.nan
        out.append(_frame("I1", f"IN{i:02d}", dates, q, kind=kind))
    return out


BUILDERS: Dict[str, Callable] = {"alimentaire": _alimentaire, "saisonnier": _saisonnier,
                                 "pieces_detachees": _pieces, "ecommerce": _ecommerce,
                                 "promotions_frequentes": _promotions, "reseau_lancements": _reseau,
                                 "activite_recente": _recente, "interruptions": _interruptions}


def scenario(name: str) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """(ventes canoniques avec colonne `unit`, type de chaque série « magasin / produit » — mesure seulement)."""
    rng = np.random.default_rng(SCENARIO_SEEDS[name])
    dates = pd.date_range(end=pd.Timestamp(END), periods=DAYS.get(name, 365), freq="D")
    parts = BUILDERS[name](rng, dates)
    frames, truth = [], {}
    for df, kind in parts:
        # séries lancées (magasin récent, nouveau produit) : aucune ligne avant le lancement ; une fermeture garde
        # ses lignes (jours INCONNUS, quantité absente), jamais transformées en ventes nulles
        if name != "interruptions" and df["quantity"].notna().any():
            df = df[df["date"] >= df.loc[df["quantity"].notna(), "date"].min()]
        frames.append(df)
        truth[f"{df['store_id'].iloc[0]} / {df['product_id'].iloc[0]}"] = kind
    return pd.concat(frames, ignore_index=True), truth
