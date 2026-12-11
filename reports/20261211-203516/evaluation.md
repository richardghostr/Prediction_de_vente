# Évaluation finale — run `20261211-203516`

- Modèle retenu (sur la validation, avant ce rapport) : **lightgbm**
- Périodes : train 2024-01-01 → 2025-06-30, validation 2025-07-01 → 2025-09-30, test 2025-10-01 → 2025-12-31
- Protocole : backtest à origine glissante, 14 origines hebdomadaires, horizon 7 jours, cible `quantity` (unités)
- Séries exclues (quarantaine) : S001 / P002

## 1. Résultat principal

| | WAPE | WAPE hebdo | MAE (unités) | RMSE | Biais | MASE |
|---|---|---|---|---|---|---|
| Validation | 10.2 % | 7.7 % | 3.30 | 5.39 | -2.4 % | 0.474 |
| **Test** | 15.6 % | 10.6 % | 4.42 | 7.63 | -6.1 % | 0.646 |

Par rapport à la prévision naïve saisonnière (même jour la semaine précédente), l'erreur est réduite de **15 %** sur le test (WAPE 18.3 % → 15.6 %).

## 2. Tous les candidats (même protocole)

La sélection a été figée sur la validation ; les scores de test ci-dessous sont informatifs.

| Modèle | WAPE validation | WAPE test | Écart | MAE test | Biais test | MASE test |
|---|---|---|---|---|---|---|
| xgboost | 9.8 % | 15.0 % | +5.2 pt | 4.23 | -4.3 % | 0.604 |
| lightgbm ✔ | 10.2 % | 15.6 % | +5.4 pt | 4.42 | -6.1 % | 0.646 |
| ets | 12.1 % | 13.6 % | +1.5 pt | 3.86 | 1.7 % | 0.550 |
| weekday_mean | 15.2 % | 15.9 % | +0.7 pt | 4.51 | -1.4 % | 0.660 |
| seasonal_naive | 16.1 % | 18.3 % | +2.2 pt | 5.18 | -0.1 % | 0.772 |
| naive | 23.5 % | 26.4 % | +2.9 pt | 7.47 | -20.3 % | 1.048 |

![](figures/wape_val_vs_test.png)

![](figures/test_total.png)

## 3. Analyse des erreurs du modèle retenu

### Par horizon

| h | WAPE | biais |
|---|---|---|
| 1 | 19.1 % | -10.6 % |
| 2 | 21.3 % | 0.7 % |
| 3 | 14.6 % | -9.2 % |
| 4 | 12.7 % | -6.1 % |
| 5 | 11.3 % | -4.4 % |
| 6 | 15.9 % | -5.7 % |
| 7 | 17.4 % | -6.8 % |

![](figures/wape_by_horizon.png)

### Par série (triées par volume)

| Série | Volume test | WAPE | Biais |
|---|---|---|---|
| S001 / P003 | 5 860 | 9.1 % | -4.2 % |
| S001 / P001 | 5 072 | 10.1 % | -1.3 % |
| S005 / P003 | 4 326 | 16.5 % | -2.6 % |
| S003 / P002 | 4 018 | 29.9 % | -17.7 % |
| S005 / P001 | 3 939 | 12.9 % | -4.5 % |
| S002 / P003 | 3 685 | 12.0 % | -6.1 % |
| S004 / P003 | 3 384 | 17.4 % | -14.2 % |
| S002 / P001 | 2 853 | 17.5 % | -1.1 % |
| S002 / P002 | 2 041 | 20.4 % | -6.4 % |
| S004 / P002 | 1 263 | 21.4 % | -2.4 % |
| S003 / P001 | 0 | n/a | n/a |
| S003 / P003 | 0 | n/a | n/a |
| S004 / P001 | 0 | n/a | n/a |
| S005 / P002 | 0 | n/a | n/a |

![](figures/test_by_series.png)

### Par jour de semaine

| Jour | WAPE | Biais |
|---|---|---|
| lun | 15.9 % | -5.7 % |
| mar | 17.4 % | -6.8 % |
| mer | 19.1 % | -10.6 % |
| jeu | 21.3 % | 0.7 % |
| ven | 14.6 % | -9.2 % |
| sam | 12.7 % | -6.1 % |
| dim | 11.3 % | -4.4 % |

### Promotion

| on_promo | jours×séries | WAPE | Biais |
|---|---|---|---|
| 0 | 1098 | 14.9 % | -5.0 % |
| 1 | 190 | 18.7 % | -11.0 % |

### Par mois

| Mois | WAPE | Biais |
|---|---|---|
| 2025-10 | 14.1 % | -2.1 % |
| 2025-11 | 11.9 % | -5.0 % |
| 2025-12 | 20.2 % | -10.5 % |

![](figures/residuals.png)

## 4. Lecture

- **WAPE** : part du volume vendu mal prévue (jour par jour). **WAPE hebdo** : même mesure sur le total de chaque semaine prévue, le niveau qui compte pour une commande hebdomadaire.
- **Biais** positif = surestimation (risque de surstock / gaspillage), négatif = sous-estimation (risque de rupture).
- **MASE** < 1 : meilleur que la prévision naïve saisonnière calculée sur l'entraînement.
- Le R² et le MAPE ne sont pas utilisés pour décider (voir docs/methodology.md).
