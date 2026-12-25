"""Entreprises synthétiques du module 04 (référence scientifique, M04-L00).

Chaque série a un PROFIL connu à l'avance (vérité du générateur), pour mesurer les modèles par profil :

  saison_tendance   niveau moyen, saison hebdomadaire et annuelle, tendance douce
  stable            niveau élevé, peu de bruit
  intermittent      ventes rares (25 % des jours) par petites quantités
  faible_volume     moins d'une vente par jour en moyenne
  rupture_regime    niveau multiplié par 2,5 aux deux tiers de l'historique
  ruptures_stock    jours de stock nul : la vente observée est censurée (cible inconnue pour le moteur)
  promotions        8 % de jours en promotion (prix -20 %), demande x 2
  nouveau_produit   lancé dans les 45 derniers jours d'entraînement
  toujours_nul      zéro vente explicite tous les jours
  aberrations       trois pics x 15 (pics réels gardés : le moteur ne les écrête pas)

Plusieurs magasins (S1 à S4) se partagent les produits. Une seconde entreprise « historique court »
(160 jours) reprend quatre profils. Les données sont entièrement synthétiques (graine fixée) : aucune
donnée réelle ni externe.

Jeux séparés (protocole, voir docs/module_04/PLAN_VALIDATION.md) :
- DEV  : graine 20261224 — développement, validation et test de développement des lots L01 à L10 ;
- FINAL : graines 91001 à 91005 — **scellées** : générées et évaluées une seule fois, au lot L11.
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd

DEV_SEED = 20261224
FINAL_SEEDS = (91001, 91002, 91003, 91004, 91005)     # ne pas utiliser avant M04-L11
PROFILES = ("saison_tendance", "stable", "intermittent", "faible_volume", "rupture_regime", "ruptures_stock",
            "promotions", "nouveau_produit", "toujours_nul", "aberrations")
SHORT_PROFILES = ("saison_tendance", "intermittent", "faible_volume", "promotions")
L11_AUTH_ENV = "HORIZON_M04_L11_AUTORISE"


def sealed_seeds(authorization: str) -> Tuple[int, ...]:
    """Seule porte vers les graines du jeu final, pour le runner L11 (`tests/validation/runner_m04_l11.py`) :
    refus sans référence d'autorisation écrite ET sans `HORIZON_M04_L11_AUTORISE=1` (M04-L10)."""
    if not authorization or not str(authorization).strip() or os.environ.get(L11_AUTH_ENV) != "1":
        raise PermissionError("jeu final scellé jusqu'à l'autorisation M04-L11 du propriétaire")
    return FINAL_SEEDS
STORES = ("S1", "S2", "S3", "S4")


def _series(profile: str, dates: pd.DatetimeIndex, rng: np.random.Generator, train_end: int) -> Dict[str, np.ndarray]:
    n = len(dates)
    t = np.arange(n)
    dow = dates.dayofweek.to_numpy()
    week = 1 + 0.35 * np.isin(dow, (4, 5)) - 0.3 * (dow == 6)
    year = 1 + 0.25 * np.sin(2 * np.pi * (dates.dayofyear.to_numpy() - 80) / 365.25)
    promo = np.zeros(n)
    stock = np.full(n, 100.0)
    start = 0
    lam = np.full(n, 8.0) * week
    if profile == "saison_tendance":
        lam = 12 * week * year * (1 + 0.6 * t / n)
    elif profile == "stable":
        lam = 40 * week
    elif profile == "intermittent":
        lam = np.where(rng.random(n) < 0.25, rng.poisson(3, n) + 1, 0).astype(float)
    elif profile == "faible_volume":
        lam = 0.6 * week
    elif profile == "rupture_regime":
        lam = 6 * week * np.where(t >= int(2 * n / 3), 2.5, 1.0)
    elif profile == "ruptures_stock":
        lam = 15 * week
        out = np.zeros(n, bool)
        for s in rng.choice(n - 5, 8, replace=False):
            out[s:s + rng.integers(2, 6)] = True
        stock = np.where(out, 0.0, 100.0)
    elif profile == "promotions":
        promo = (rng.random(n) < 0.08).astype(float)
        lam = 10 * week * (1 + promo)
    elif profile == "nouveau_produit":
        start = train_end - int(rng.integers(15, 45))
        lam = 9 * week
    elif profile == "toujours_nul":
        lam = np.zeros(n)
    elif profile == "aberrations":
        lam = 10 * week
    if profile == "intermittent":
        q = lam
    else:
        q = rng.poisson(np.clip(lam, 0, None)).astype(float)
    if profile == "aberrations":
        q[rng.choice(n, 3, replace=False)] *= 15
    if profile == "ruptures_stock":
        q = np.where(stock <= 0, np.floor(q * 0.3), q)       # vente censurée par la rupture
    price = np.where(promo > 0, 8.0, 10.0)
    return {"q": q, "promo": promo, "price": price, "stock": stock, "start": start}


def company(seed: int, days: int = 730, series_per_profile: int = 4, profiles=PROFILES,
            end: str = "2026-06-30") -> Tuple[pd.DataFrame, Dict[str, str]]:
    """(ventes au format canonique, profil de chaque série « magasin / produit »)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp(end), periods=days, freq="D")
    train_end = days - 182 if days >= 730 else days - 56
    frames, truth = [], {}
    for p_i, profile in enumerate(profiles):
        for k in range(series_per_profile):
            store, product = STORES[(p_i + k) % len(STORES)], f"P{p_i:02d}{k}"
            s = _series(profile, dates, rng, train_end)
            sl = slice(s["start"], None)
            frames.append(pd.DataFrame({
                "date": dates[sl], "store_id": store, "product_id": product, "quantity": s["q"][sl],
                "price": s["price"][sl], "on_promo": s["promo"][sl], "stock": s["stock"][sl]}))
            truth[f"{store} / {product}"] = profile
    df = pd.concat(frames, ignore_index=True)
    return df, truth


def splits(df: pd.DataFrame) -> Dict[str, Tuple[pd.Timestamp, pd.Timestamp]]:
    """Mêmes règles que `src.workspace.ingest.plan_splits` (profils long / moyen / court)."""
    from src.workspace.ingest import plan_splits
    p = plan_splits(df["date"].min(), df["date"].max())
    return {k: (pd.Timestamp(p[k][0]), pd.Timestamp(p[k][1])) for k in ("train", "validation", "test")} | \
        {"profile": p["profile"], "overrides": p["overrides"]}


def engine_view(df: pd.DataFrame) -> pd.DataFrame:
    """Ce que le moteur actuel lit : jours en rupture (stock <= 0) rendus inconnus, comme
    `src.data.load.censor_stockouts` ; aucune autre transformation."""
    out = df.copy()
    out.loc[out["stock"] <= 0, "quantity"] = np.nan
    return out.drop(columns=["stock"])
