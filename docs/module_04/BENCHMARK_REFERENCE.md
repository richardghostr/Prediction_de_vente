# Module 04 — Banc de référence du moteur actuel (L00)

Moteur mesuré : `main` `3b1f1b7`, sans modification. Résultats bruts : `benchmark/reference_l00.json`
(journal QA 223). Données **100 % synthétiques**, aucune donnée réelle ni externe.

## 1. Reproduire

```powershell
$PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
& $PY -X utf8 tests/performance/benchmark_m04_reference.py --save docs/module_04/benchmark/reference_l00.json
# --quick : une série par profil (mise au point du script, ~3 min)
```

Un modèle par sous-processus, séquentiel ; garde-fou : modèle « non mesuré (RAM) » si moins de 1 Gio est libre
(plus de 3 fois le pic mesuré le plus haut, 317 Mio). Dossier de travail `%TEMP%\horizon-qa-m04-bench-*`
marqué `.horizon-owner.json`, supprimé après la campagne.

## 2. Protocole figé

| Élément | Valeur |
|---|---|
| Générateur | `tests/performance/m04_synth.py`, graine `DEV_SEED = 20261224` ; graines finales 91001-91005 **non utilisées** |
| Entreprise longue | 730 j (2024-07-01 → 2026-06-30), 10 profils × 4 séries, magasins S1-S4 |
| Entreprise courte | 160 j, profils saison_tendance, intermittent, faible_volume, promotions × 4 séries |
| Découpage | `ingest.plan_splits` (identique à l'application) : long 91/91 j, court 28/28 j |
| Configuration | `spec_for` = configuration d'espace (`known_future [price, on_promo]`, `carried_forward [price]`, jours fériés FR, lags et fenêtres du profil) |
| Protocole | ajustement sur train → backtest validation (origines hebdomadaires) ; réajustement train + validation → backtest **test-dev** |
| Vue moteur | jours en rupture (stock ≤ 0) → quantité inconnue, comme `censor_stockouts` |
| Environnement | Python 3.14.1, pandas 2.3.3, numpy 2.4.6, LightGBM 4.7.0, statsmodels 0.15.0, 12 CPU, Windows 11 |

« Test-dev » = dernier bloc du jeu de **développement** : sert à comparer, jamais à régler (D-M04-01).

## 3. Résultats globaux (weekly_WAPE ; biais relatif test-dev)

| Modèle | Long val. | Long test-dev | Biais | Court val. | Court test-dev | Biais | Entr. long (s) | Pic RSS long (Mio) |
|---|---|---|---|---|---|---|---|---|
| naive | 0,220 | 0,215 | −7,7 % | 0,286 | 0,203 | −11,0 % | < 1 | 95 |
| seasonal_naive | 0,141 | 0,113 | −0,1 % | 0,132 | 0,121 | −2,5 % | < 1 | 98 |
| weekday_mean | 0,117 | 0,094 | −1,0 % | 0,133 | 0,104 | −1,6 % | < 1 | 98 |
| ets | 0,105 | 0,087 | −0,1 % | 0,109 | 0,098 | +3,1 % | 112 (prévision val.) | 171 |
| lightgbm | 0,105 | **0,084** | −0,8 % | 0,140 | 0,117 | +8,3 % | 17 + 9 (réajust.) | 317 |
| ensemble | 0,105 | 0,086 | −0,6 % | 0,114 | **0,086** | +3,3 % | (somme) | — |

Durées totales par processus (journal) : long naive 3 s, seasonal_naive 5 s, weekday_mean 8 s, ets 221 s,
lightgbm 56 s ; court 1 / 2 / 2 / 27 / 11 s. Inférence test-dev : ≤ 1,5 s sauf ETS (108 s long, 12 s court).

**Sélection actuelle** (`select_model`, configuration réelle) : LightGBM dans les deux cas. Long : cohérent
(meilleur test-dev). Court : ETS fait 22 % mieux en validation mais la marge de référence de 25 % garde
LightGBM, qui finit pire que weekday_mean, ETS et l'ensemble sur test-dev (ML-12).

## 4. Par profil (entreprise longue, test-dev, weekly_WAPE)

| Profil | naive | seasonal_naive | weekday_mean | ets | lightgbm |
|---|---|---|---|---|---|
| stable | 0,110 | 0,052 | 0,050 | 0,050 | 0,049 |
| saison_tendance | 0,185 | 0,112 | 0,086 | 0,083 | 0,082 (biais −4,6 %) |
| promotions | 0,326 | 0,170 | 0,124 | 0,115 | **0,089** |
| rupture_regime | 0,229 | 0,103 | 0,090 | 0,096 | 0,085 |
| ruptures_stock | 0,229 | 0,097 | 0,075 | **0,061** | 0,066 |
| nouveau_produit | 0,272 | 0,139 | 0,103 | **0,089** | 0,092 |
| aberrations | 0,332 | 0,226 | 0,201 | **0,163** | 0,165 |
| faible_volume | 0,945 | 0,451 | 0,406 | 0,377 | 0,376 |
| intermittent | 1,367 | 0,728 | 0,629 | **0,558** | 0,562 |
| toujours_nul | non mesuré (volume 0) | idem | idem | idem | idem (prévoit 7,8 unités au total) |

Entreprise courte, intermittent : biais +90 % (ETS) et +94 % (LightGBM) ; aucune méthode < 1,0 de weekly_WAPE.

## 5. Mesures différentielles

| Mesure | Long | Court | Défaut |
|---|---|---|---|
| LightGBM, promotion réelle vs sans plan (séries promo) | 0,089 vs 0,116 | 0,100 vs 0,095 | ML-02 |
| LightGBM, promotion réelle vs sans plan (global) | 0,084 vs 0,086 | 0,117 vs 0,115 | ML-02 |
| LightGBM graine 42 vs 7 | 0,084 vs 0,082 | 0,117 vs 0,106 | ML-11 |
| Récursif LightGBM, WAPE jour 1-7 / 8-14 / 15-28 / 29-90 (horizon 90, 1 origine) | 0,209 / 0,221 / 0,213 / 0,243 | non mesuré (test 28 j) | ML-04 |
| Récursif weekday_mean, idem | 0,239 / 0,217 / 0,222 / 0,244 | non mesuré | ML-04 |

Les horizons récursifs 14 et 28 sont dans le JSON (6 et 3 origines en long, 2 et 1 en court).

## 6. Limites

- Une seule graine de développement, deux entreprises : ordre de grandeur, pas d'intervalle de confiance.
- Horizons 28 et 90 mesurés sur 1 à 3 origines : non concluants.
- Générateur synthétique : relations simples (promotion multiplicative, saisonnalité hebdomadaire et annuelle) ;
  aucun résultat n'est transposable tel quel à une entreprise réelle.
- Le pic RSS d'ETS ne compte pas les processus enfants du pool (≥ 50 séries).
- Intervalles de prévision : couverture **non mesurée** en L00 (L09).
