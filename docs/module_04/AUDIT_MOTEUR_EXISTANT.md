# Module 04 — Audit scientifique du moteur existant (L00)

Base auditée : `main` `3b1f1b7` (24/12/2026). Lecture du code, sondes et banc synthétique ; aucune donnée
réelle, aucun fichier de `workspaces/`, `models/` ni `reports/` lu. Légende des preuves : **[code]** lecture
du code cité, **[test]** test xfail strict `tests/module04/test_m04_l00_defects.py`, **[banc]** mesure de
`tests/performance/benchmark_m04_reference.py` (voir `BENCHMARK_REFERENCE.md`). Les défauts sont numérotés
dans `REGISTRE_DEFAUTS_ML.md`.

## 0. Chaîne observée

`src/pipeline.py` : `run_training` → `evaluate_test` → `fit_production`.

| Étape | Code | Comportement |
|---|---|---|
| Chargement | `src/data/load.py` | ruptures (stock ≤ 0) → cible NaN (`censor_stockouts` l. 141) ; périodes peu fiables masquées (`mask_unreliable` l. 156) ; calendrier complété en NaN, rien d'inventé (`complete_calendar` l. 188) ; séries exclues retirées |
| Découpage | `src/workspace/ingest.py` (`PROFILES`, `plan_splits`) | long ≥ 730 j : validation 91 / test 91 ; moyen ≥ 365 j : 56 / 56 ; court ≥ 20 semaines : 28 / 28 (lags [7, 14], fenêtre [7], `inner_holdout` 14) |
| Candidats | `src/models/train.py` | chacun ajusté sur train, backtesté par origines hebdomadaires glissantes sur la validation, puis réajusté sur train + validation |
| Sélection | `train.select_model` l. 54 | `weekly_WAPE` ; tolérance relative 1 % en faveur du plus simple ; `lightgbm` = référence, remplacé seulement si un autre fait ≥ 25 % mieux |
| Incertitude | `uncertainty.fit_tables` (`train.py` l. 183) | quantiles = rapports réel / prévu par tranche de niveau, sur la validation du modèle retenu |
| Test | `pipeline.evaluate_test` | backtest du modèle réajusté sur le test (chargé seulement à cette étape) |
| Inférence | `src/inference/predict.py` | blocs récursifs de H jours (prévisions réinjectées) jusqu'à `MAX_HORIZON = 90` ; API `web.py` l. 1582 et 1620 : `le=56` ; sans plan : dernier prix, promotion 0 |

Modèles (`src/models/registry.py`) : `naive`, `seasonal_naive`, `weekday_mean`, `ets` (Holt-Winters amorti,
saisonnalité hebdomadaire, repli naïf saisonnier), `lightgbm` (`GlobalGBMForecaster`, direct multi-horizon
par origine, Tweedie, mise à l'échelle par niveau récent), `ensemble` (moyenne `weekday_mean`, `ets`,
`lightgbm`), `xgboost` (ancien `gbm.py`, hors candidats par défaut).

## A. Cible et données métier

| Point | Constat | Preuve | Défaut |
|---|---|---|---|
| Ventes observées / demande | La cible est la quantité vendue. Sur rupture (stock ≤ 0) la cible devient inconnue (censure) ; aucune reconstruction de demande. Les jours suivants une rupture longue restent biaisés vers le bas sans signal. | [code] `load.censor_stockouts` | ML-08 |
| Retours, ventes nettes | `quantity` = brut ; `quantity_returned` conservé à part par M03, jamais lu par l'entraînement. La décision brut / net n'est pas explicitée à l'utilisateur. | [code] `ingest.py` | ML-08 |
| Jours nuls, inconnus, imputés, fermés, invalides | `day_status` publié par M03 (observed, explicit_zero, unknown, imputed, closed, stockout, invalid) mais non lu par l'entraînement. Avec `missing_days="zero"` (choix explicite de l'utilisateur), les jours imputés à 0 sont appris comme des ventes nulles observées. Par défaut (`unknown`) ils restent NaN : correct. | [code] `ingest.py` l. 232, 730 | ML-08 |
| Ruptures | Censure uniquement ; le profil « ruptures_stock » du banc mesure l'effet. | [banc] | ML-08 |
| Historique court, nouveaux produits, séries interrompues | Profil « court » ≥ 20 semaines ; test de 28 jours = 4 origines (variance élevée). Série inconnue : 0 silencieux pour les baselines, contexte global pour LightGBM ; un avertissement existe à l'inférence, pas au backtest. | [test] [code] `baselines.py` l. 46, 54, 64 ; `global_gbm.py` l. 460 | ML-05 |
| Unités, devises, identifiants | Garantis par M03 (contrat `horizon.sales`, codes tels qu'écrits, une unité par série). Aucun écart constaté côté M04. | [code] | — |

## B. Fuites

| Point | Constat | Preuve | Défaut |
|---|---|---|---|
| Découpage train / validation / test | Chronologique, test non chargé pendant l'entraînement (`load_sales(splits=("train","validation"))`). Correct. | [code] `train.py` l. 112 | — |
| Lags et fenêtres | Caractéristiques calculées sur les données ≤ origine ; `wd{k} = Y[t-7k]` suppose h ≤ 7 (cohérent avec l'unique horizon supporté). Pas de fuite observée. | [code] `global_gbm.py` l. 246 | ML-04 |
| Imputation, normalisation, encodage | Mise à l'échelle par niveau récent ≤ origine ; interpolation ETS sur l'historique seul. Pas de fuite. | [code] | — |
| Prix reportés, catalogue, promotions futures | `price` reporté depuis l'origine : correct. `on_promo` est `known_future` non reporté : validation et sélection lisent la promotion **réelle** future, alors que la production suppose 0 sans plan. Mesure différentielle plan / sans plan dans le banc. | [banc] `backtest.ProductionDefaults` | ML-02 |
| Disponibilité à l'origine | `calendar_events` (jours fériés FR) : connus d'avance, légitimes. | [code] | — |
| Sélection de modèles et hyperparamètres | Marge de référence 0,25 « mesurée … test » ; `SCALING` choisi sur « validation ET test » ; `calendar_events` ajouté après consommation du test (`docs/audit.md`) ; paramètres LightGBM « validés sur Favorita ». Le test n'est plus indépendant pour ces choix. | [code] `configs/pipeline.yaml` l. 48, 70, 82 ; `global_gbm.py` l. 52 | ML-01 |
| Calibration des intervalles | Quantiles appris sur les prévisions de validation qui ont servi à choisir le modèle (biais du vainqueur), avec le modèle entraîné sur train seul, puis appliqués au modèle réentraîné. | [code] `train.py` l. 183 | ML-06 |
| Réutilisation historique du test | Voir ML-01. Toute performance « test » antérieure à M04 est à requalifier en « développement ». | [code] | ML-01 |

## C. Modèles et sélection

- Inventaire pertinent pour un supermarché (niveau, saisonnalité hebdomadaire, intermittence partielle via
  Tweedie). Aucun modèle d'intermittence dédié (Croston / TSB) ni de repli hiérarchique pour nouveau produit :
  à juger en L04 et L06 sur preuve, pas par principe.
- Coûts mesurés (banc) : baselines quelques secondes, ETS et LightGBM de l'ordre de la minute pour quelques
  dizaines de séries ; RSS < 250 Mio par processus.
- Sélection : NaN mal géré (ML-03) ; une seule fenêtre de validation, règle de référence 25 % réglée sur le
  test ; sur l'entreprise courte, la marge de 25 % garde LightGBM alors qu'ETS fait 22 % mieux en validation ; LightGBM est ensuite le pire modèle non naïf sur le test-dev (ML-12).
- Stabilité : LightGBM varie selon la graine sur historique court (ML-11).
- Replis : ETS → naïf saisonnier ; série inconnue → 0 (ML-05).

## D. Évaluation

| Point | Constat | Défaut |
|---|---|---|
| MAE, RMSE, WAPE, MASE, biais | Implémentés (`metrics.summarize`). WAPE NaN si dénominateur nul ; GAIN-NA traité (`relative_wape_gain` → None). MASE exclut en silence les séries d'échelle nulle. | ML-10 |
| Résultats par série, horizon, profil, agrégat | `by_group` existe ; pas de rapport par profil ni par niveau agrégé publié. | ML-09 |
| Horizons 7 / 14 / 28 / 90 | Seul h ≤ 7 est entraîné et évalué. L'entraînement direct à 14 échoue (KeyError `store_dow_8`). L'inférence récursive jusqu'à 90 j (API 56) n'a aucune précision mesurée ; le banc la mesure pour la première fois : sur l'entreprise synthétique longue, WAPE jour LightGBM 0,209 (1-7) → 0,243 (29-90), une seule origine ; mesure faible, non transposable à des données réelles. | ML-04 |
| Cohérence hiérarchique | Absente. | ML-09 |
| Couverture des intervalles | Non mesurée sur un bloc indépendant. | ML-06 |
| Validation vs résultats indépendants | Écarts documentés dans le banc. | ML-12 |

Règle conservée : une métrique indisponible n'est jamais affichée 0 ; une performance n'est jamais étendue à
un horizon non testé.

## E. Compatibilité applicative

| Point | Constat |
|---|---|
| Version de jeu | Entraînement épinglé à `dataset_version_id` (M03-L06) : à conserver tel quel. |
| Consentement | Politique « required » par version (M03-L10, D75) : tout nouveau protocole d'entraînement M04 doit la respecter. |
| Configuration | `config_migrations.py` capture les réglages personnalisés ; toute nouvelle clé M04 passe par une révision de configuration, jamais de défaut silencieux. |
| File, artefacts, rapports | `run.json`, `quantiles.json`, rapports de sélection : formats à étendre de façon rétrocompatible (lecture des anciens runs). |
| Multi-tenant | Les entraînements restent par espace ; aucune mémoire ou réglage partagé entre organisations (pas de « méta-apprentissage » inter-entreprises sans décision explicite). |
| LightGBM `eval_set` | Avertissement de dépréciation à chaque ajustement (ML-07). Migration vers `callbacks`/`valid_sets` seulement avec test différentiel (mêmes itérations retenues, mêmes prévisions à tolérance près), pas à l'aveugle. |

## Confinement

Aucun défaut ne justifie un confinement immédiat en production locale : les défauts P1 rendent les
performances affichées **optimistes** (ML-01, ML-02) et les horizons > 7 **non mesurés** (ML-04), sans perte de
données ni faille de sécurité. Recommandation au propriétaire (décision, pas d'action en L00) : jusqu'à L07,
présenter les prévisions au-delà de 7 jours comme « non évaluées ».
