# Évaluation finale — run `20261211-204020`

- Modèle retenu (sur la validation, avant ce rapport) : **lightgbm**
- Périodes : train 2024-01-01 → 2025-06-30, validation 2025-07-01 → 2025-09-30, test 2025-10-01 → 2025-12-31
- Protocole : backtest à origine glissante, 14 origines hebdomadaires, horizon 7 jours, cible `quantity` (unités)
- Séries exclues (quarantaine) : S001 / P002

## 1. Résultat principal

| | WAPE | WAPE hebdo | MAE (unités) | RMSE | Biais | MASE |
|---|---|---|---|---|---|---|
| Validation | 9.9 % | 7.5 % | 3.23 | 5.21 | -2.2 % | 0.463 |
| **Test** | 15.1 % | 10.6 % | 4.29 | 7.08 | -5.8 % | 0.629 |

Par rapport à la prévision naïve saisonnière (même jour la semaine précédente), l'erreur est réduite de **17 %** sur le test (WAPE 18.3 % → 15.1 %).

## 2. Tous les candidats (même protocole)

La sélection a été figée sur la validation ; les scores de test ci-dessous sont informatifs.

| Modèle | WAPE validation | WAPE test | Écart | MAE test | Biais test | MASE test |
|---|---|---|---|---|---|---|
| xgboost | 9.6 % | 14.5 % | +4.8 pt | 4.10 | -4.6 % | 0.583 |
| lightgbm ✔ | 9.9 % | 15.1 % | +5.2 pt | 4.29 | -5.8 % | 0.629 |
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
| 1 | 18.6 % | -8.4 % |
| 2 | 17.7 % | -2.3 % |
| 3 | 14.7 % | -6.4 % |
| 4 | 13.2 % | -7.0 % |
| 5 | 11.3 % | -4.5 % |
| 6 | 15.8 % | -5.3 % |
| 7 | 17.1 % | -6.6 % |

![](figures/wape_by_horizon.png)

### Par série (triées par volume)

| Série | Volume test | WAPE | Biais |
|---|---|---|---|
| S001 / P003 | 5 860 | 8.7 % | -4.1 % |
| S001 / P001 | 5 072 | 9.9 % | -1.4 % |
| S005 / P003 | 4 326 | 15.9 % | -2.5 % |
| S003 / P002 | 4 018 | 28.8 % | -17.4 % |
| S005 / P001 | 3 939 | 12.8 % | -4.4 % |
| S002 / P003 | 3 685 | 11.8 % | -6.3 % |
| S004 / P003 | 3 384 | 16.3 % | -13.3 % |
| S002 / P001 | 2 853 | 16.7 % | 0.0 % |
| S002 / P002 | 2 041 | 20.9 % | -5.8 % |
| S004 / P002 | 1 263 | 21.3 % | -2.6 % |
| S003 / P001 | 0 | n/a | n/a |
| S003 / P003 | 0 | n/a | n/a |
| S004 / P001 | 0 | n/a | n/a |
| S005 / P002 | 0 | n/a | n/a |

![](figures/test_by_series.png)

### Par jour de semaine

| Jour | WAPE | Biais |
|---|---|---|
| lun | 15.8 % | -5.3 % |
| mar | 17.1 % | -6.6 % |
| mer | 18.6 % | -8.4 % |
| jeu | 17.7 % | -2.3 % |
| ven | 14.7 % | -6.4 % |
| sam | 13.2 % | -7.0 % |
| dim | 11.3 % | -4.5 % |

### Promotion

| on_promo | jours×séries | WAPE | Biais |
|---|---|---|---|
| 0 | 1098 | 14.7 % | -4.6 % |
| 1 | 190 | 17.3 % | -11.2 % |

### Par mois

| Mois | WAPE | Biais |
|---|---|---|
| 2025-10 | 13.9 % | -1.5 % |
| 2025-11 | 12.6 % | -4.6 % |
| 2025-12 | 18.5 % | -10.8 % |

![](figures/residuals.png)

## 4. Lecture

- **WAPE** : part du volume vendu mal prévue (jour par jour). **WAPE hebdo** : même mesure sur le total de chaque semaine prévue, le niveau qui compte pour une commande hebdomadaire.
- **Biais** positif = surestimation (risque de surstock / gaspillage), négatif = sous-estimation (risque de rupture).
- **MASE** < 1 : meilleur que la prévision naïve saisonnière calculée sur l'entraînement.
- Le R² et le MAPE ne sont pas utilisés pour décider (voir docs/methodology.md).
