# Module 04 — Rapport du lot L05 (Baselines et modèles statistiques)

Date : 25/12/2026. Branche `feature/module-04-data-science`, depuis `3943716` (L04 validé). PR #28.

Toutes les données sont synthétiques et de développement. Le test-dev n'a été consulté pour aucune décision, le
jeu final n'a pas été ouvert et le banc L00 n'a pas été relancé.

Commits :
- `83e6e7a` : tests avant correction. Les défauts ML-05, 07, 25 et 26 sont démontrés en xfail strict, et ML-25
  à 27 sont ajoutés au registre.
- `1250d86` : corrections.
- Le commit de ce rapport, avec la documentation.

## 1. Verdict

**L05 est livré, en attente de validation.**

Défauts résolus :
- **ML-05** : repli explicable ou abstention sur tous les chemins, LightGBM compris. Il n'y a plus de 0
  silencieux.
- **ML-07** : migration `eval_X` / `eval_y`, vérifiée par un différentiel.
- **ML-25** : les baselines saisonnières sont valides jusqu'à 90 jours.
- **ML-26** : ETS n'est ajusté que sur des jours observés en nombre suffisant, et ses échecs sont tracés.
- **ML-27** : les processus ETS sont bornés par la RAM.

Croston, SBA et TSB ont été implémentés, vérifiés à la main puis **rejetés**. Aucun ne bat ETS sur le profil
intermittent selon la règle fixée avant la mesure (D-M04-45).

Réserves :
- ML-01 reste partiel (L06/L07).
- ML-04 reste ouvert pour la précision au-delà de 7 jours (L08).
- Les seuils du repli (56 jours, 7 jours observés) et d'ETS (56 jours, 50 %) sont des conventions, à
  requalifier en L07.

## 2. Décisions L04 appliquées (partie A)

D-M04-39 :
- D-M04-37 est validée conditionnellement : les promotions réalisées pendant l'apprentissage forment un
  scénario rétrospectif ;
- arrêt anticipé, sélection et mesure principale restent sans plan ;
- la comparaison « réalisées / sans plan / mixte » est prévue en L06 ;
- aucun effet causal des promotions n'est revendiqué.

Un nouvel entraînement utilise le contrat v2. C'est vérifié par
`test_run_training_horizon_14_publishes_feature_contract` (L04) et par `run.json["feature_contract"]`. Les
modèles v1 sérialisés prévoient toujours à l'identique (`test_m04_l04_features.py`, fixtures figées), et ces
tests réussissent au `1250d86`.

## 3. Défauts reproduits et corrigés

| Id | Avant (`83e6e7a`) | Après (`1250d86`) | Preuve |
|---|---|---|---|
| ML-05 | `naive`, `seasonal_naive`, `weekday_mean` : `.fillna(0.0)` ; `global_gbm.predict` : `.fillna(0.0)` final. | Repli `src/forecasting/fallback.py` : niveau observé de la série, puis même produit dans d'autres magasins, puis abstention. Méthode, source et motif sont publiés par ligne. Le backtest compte les abstentions, et une absence non déclarée reste une erreur. | `test_ml05_*` (L00 et L05), `test_fallback_*`, `test_ensemble_abstains_when_a_member_abstains`, `test_forecast_removes_abstained_series_with_warning` |
| ML-07 | `eval_set=[(X, y)]` émet un `LGBMDeprecationWarning`. | `eval_X` / `eval_y` / `eval_sample_weight` si la signature les propose (`src/models/lgb_compat.py`). L'avertissement n'est jamais filtré. | `test_ml07_no_lightgbm_deprecation_warning`, `test_ml07_eval_xy_identical_to_legacy_eval_set`, `test_ml07_compat_falls_back_for_older_lightgbm` |
| ML-25 | Pour h > 7, t − 7 est après l'origine : la dernière vente est répétée sans trace. Un même jour inconnu est traité de la même façon. | Semaines k ≥ ⌈h/7⌉. Un jour inconnu est remplacé par la semaine observée précédente (4 au plus), sinon le repli est tracé. | `test_seasonal_naive_long_horizon_*`, `test_weekday_mean_long_horizon_*`, `test_seasonal_naive_unknown_same_weekday_*` |
| ML-26 | 28 jours **calendaires** suffisaient, puis interpolation. Une exception menait à `seasonal_naive` sans trace. | Il faut au moins 56 jours observés et au plus 50 % interpolés. Exception, non-convergence et prévision non finie donnent un repli tracé avec motif. | `test_ets_needs_enough_observed_days`, `test_ets_failure_is_traced`, `test_ets_unknown_days_are_not_zero_demand` |
| ML-27 | `os.cpu_count()` processus, quelle que soit la RAM. | `ets_workers` borne par la RAM disponible (réserve 1 Gio, 160 Mio par processus d'après les 151 Mio mesurés) et par le nombre de séries. RAM non mesurable : 2 processus au plus. | `test_ets_workers_bounded_by_available_memory` ; mesure §6.3 |

## 4. Stratégie de repli (ML-05)

Le repli n'utilise que l'information disponible à l'origine (D-M04-40 à 42).

1. **Historique de la série** : moyenne des jours **observés** des 56 derniers jours, s'il y en a au moins 7.
   Un niveau nul est un zéro justifié.
2. **Même produit dans les autres magasins** de l'espace : médiane des niveaux ci-dessus.
3. **Abstention** : prévision absente, avec un motif.

Il n'y a pas de niveau supérieur, car le contrat ne porte aucune hiérarchie produit (D-M04-41). Les ventes d'un
magasin ne sont jamais réparties entre produits nouveaux. C'est testé :
`test_fallback_never_borrows_another_product_of_the_store`.

Usage par chemin :
- **naive** : utilise le repli si la série n'a aucun jour observé.
- **seasonal_naive** et **weekday_mean** : utilisent le repli si aucun même jour de semaine n'est observable.
- **ETS** : se replie d'abord sur la naïve saisonnière de sa série, puis sur le repli ci-dessus.
- **LightGBM** : utilise le repli pour une série sans aucun jour observé avant l'origine.
- **Ensemble** : s'abstient si un membre s'abstient, et déclare `repli_membre` si un membre s'est replié.

Comptabilité :
- **Backtest.** Il garde les lignes en abstention, avec la vérité conservée, et ajoute les colonnes
  `fallback_method`, `fallback_source` et `fallback_motif`, plus `attrs["fallback"]`.
- **Sélection et test.** Les candidats sont comparés sur la **population commune** : lignes prévues par tous.
  Chaque candidat publie `coverage` : lignes, abstentions et méthodes. Un cas difficile n'est jamais retiré pour
  un seul candidat.
- **Étalonnage.** Il ignore les lignes en abstention.
- **Production.** La série en abstention est retirée de la réponse, avec un avertissement. `model_info` porte
  `fallback`, `abstained_series` et `fallback_warnings`.
- **Service.** Les décomptes sont recalculés quand un horizon court est découpé dans la prévision longue :
  `test_short_horizon_is_prefix` et `test_short_horizon_cut_recomputes_fallback_report`.

## 5. Modèles statistiques

### 5.1 ETS (audit)

| Point | Constat L05 | Traitement |
|---|---|---|
| Interpolation | Linéaire entre jours observés, pour l'ajustement seulement. Holt-Winters exige une grille régulière. | Ajustement refusé si plus de 50 % de la fenêtre serait interpolée, ou s'il y a moins de 56 jours observés. |
| Échecs de convergence | Aucun observé sur le bloc de sélection DEV : ni exception ni `ConvergenceWarning` (log 238). | Si un échec survient : repli tracé, motif « ajustement ETS non convergé ». |
| Jours censurés | Les ruptures masquées (L01) sont des jours inconnus, jamais une demande nulle. | `test_ets_unknown_days_are_not_zero_demand` |
| Fenêtre | Elle était bornée à la dernière date de la série. Elle l'est maintenant à l'**origine**, et l'historique au-delà est ignoré. | `test_ets_horizons_finite_non_negative_and_no_leak[7/14/28/90]` |
| Mémoire des processus | 151 Mio par processus enfant. 12 processus totalisent 1 805 Mio. | Borne RAM (ML-27). |

Effet mesuré : 119 lignes du profil `nouveau_produit` de l'entreprise longue, sur 2 520, passent d'un ETS
ajusté sur 16 à 52 jours à la naïve saisonnière de la série. Résultat sur ce profil :
- à h 1-7 : weekly_WAPE 0,1039 → 0,1019, mais WAPE journalière 0,2805 → 0,3017 ;
- à h 1-28 : weekly_WAPE 0,0964 → 0,0745.

C'est une règle de validité, pas un gain recherché.

### 5.2 Croston, SBA, TSB

Formules (Croston 1972 ; Syntetos et Boylan 2005 ; Teunter, Syntetos et Babai 2011) :
- les états sont mis à jour sur les jours **observés** seulement, avec α = β = 0,1 fixes ;
- l'initialisation se fait à la première vente ;
- au moins 28 jours observés et 2 ventes sont nécessaires, sinon le repli s'applique ;
- l'absence de toute vente sur 28 jours observés ou plus donne un zéro justifié.

Les exemples calculés à la main figurent dans `test_m04_l05_intermittent.py` :
- intermittent 0 0 3 0 5 : Croston 3,2 / 2,9, SBA 0,95 × 3,2 / 2,9, TSB 0,37 × 3,2 ;
- constante ;
- long intervalle : 5 / 3 ;
- taux changeant : Croston reste à 5, TSB tombe à 5 × 0,9³⁰ ;
- jours inconnus ;
- série entièrement nulle ;
- historique court.

Les résultats sont au §6.2. Les trois modèles sont **rejetés** et ne sont pas enregistrés dans le registre
(`CATALOGUE_MODELES.md`).

## 6. Résultats (bloc de sélection, développement, sans plan, population commune)

Source : `benchmark/probe_l05_models.json`, logs 234 à 240. L'entreprise longue compte 40 séries et
2 513 lignes à h 1-7 ; la courte, 16 séries et 336 lignes, sur 3 origines de sélection seulement (indicatif).

### 6.1 Avant / après, global (weekly_WAPE)

| Entreprise, horizon | naive | seasonal_naive | weekday_mean | ets | lightgbm |
|---|---|---|---|---|---|
| long, h 1-7 | 0,2154 → 0,2154 | 0,1349 → 0,1352 | 0,1135 → 0,1135 | 0,1049 → 0,1047 | 0,1035 → 0,1035 |
| court, h 1-7 | 0,3040 → 0,3040 | 0,1161 → 0,1161 | 0,1351 → 0,1351 | 0,1032 → 0,1032 | 0,1524 → 0,1524 |
| long, h 1-28 | 0,2016 → 0,2016 | **0,1652 → 0,1135** | 0,0906 → 0,0883 | 0,0770 → 0,0754 | 0,0793 → 0,0793 |
| court, h 1-28 | 0,3108 → 0,3108 | **0,2304 → 0,1147** | 0,1178 → 0,1269 | 0,0749 → 0,0749 | 0,1041 → 0,1041 |

Lecture :
- À h ≤ 7 les modèles sont inchangés, sauf l'effet de la règle « jour inconnu → semaine observée précédente » et
  la règle ETS.
- À 28 jours, seasonal_naive redevient une baseline saisonnière (ML-25).
- weekday_mean, sur l'entreprise courte à h 1-28, se dégrade (0,1178 → 0,1269). C'est le prix de la définition
  honnête : les semaines k ≥ ⌈h/7⌉ sont plus anciennes. Avant, des semaines plus récentes étaient lues pour
  une partie des jours.
- Aucune abstention ni aucun repli « même produit » n'apparaît dans ces données de développement : chaque
  série y a des jours observés avant chaque origine. Le comportement est couvert par les tests (§7), pas par la
  sonde.

### 6.2 Par profil (h 1-7, entreprise longue ; weekly_WAPE / biais relatif)

| Profil | seasonal_naive | weekday_mean | ets | lightgbm | croston | sba | tsb |
|---|---|---|---|---|---|---|---|
| intermittent | 0,770 / −4 % | 0,780 / −5 % | **0,704** / +9 % | 0,751 / +14 % | 0,756 / +6 % | 0,749 / +1 % | 0,729 / −4 % |
| faible_volume | 0,584 / +5 % | 0,449 / 0 % | **0,434** / −4 % | 0,445 / +7 % | 0,451 / +1 % | 0,449 / −4 % | 0,500 / +1 % |
| stable | 0,085 | 0,060 | **0,057** | 0,062 | 0,067 | 0,079 | 0,067 |
| saison_tendance | 0,112 | 0,101 | 0,105 | **0,092** | 0,103 | 0,120 | 0,103 |
| promotions | 0,207 | 0,158 | **0,134** | 0,135 | 0,159 | 0,163 | 0,159 |
| rupture_regime | 0,113 | **0,096** | 0,105 | 0,111 | 0,098 | 0,100 | 0,098 |
| ruptures_stock | 0,086 | 0,068 | **0,063** | 0,065 | 0,076 | 0,099 | 0,076 |
| nouveau_produit | 0,131 | 0,104 | 0,102 | **0,098** | 0,108 | 0,110 | 0,108 |
| aberrations | 0,300 | 0,301 | 0,241 | **0,211** | 0,302 | 0,289 | 0,302 |
| toujours_nul | indéfini (volume nul) | | | | | | |

Application de D-M04-45 :
- sur `intermittent`, la référence est ETS (0,704) ; le meilleur modèle intermittent, TSB, obtient 0,729, ce
  qui ne fait pas −5 % ;
- à h 1-28, ETS obtient 0,345 contre 0,481 au mieux pour les modèles intermittents.

**Croston, SBA et TSB sont rejetés.** Le détail par profil de l'entreprise courte et de l'horizon 28 figure
dans le JSON.

### 6.3 Coûts

| Mesure | Valeur |
|---|---|
| Baselines (apprentissage + backtest, long, h 1-7) | 0,8-0,9 s, pic RSS 92-93 Mio |
| Croston / SBA / TSB | 0,9 s, 84 Mio |
| ETS séquentiel (40 séries, sous le seuil parallèle de 50) | 33 s (32 s avant), 168 Mio |
| LightGBM | 4,8 s (h 1-7), 9,0 s (h 1-28) ; 256 / 413 Mio |
| ETS parallèle (120 séries, une origine), 2 processus | 7,7 s ; 151 Mio par enfant ; parent 108 Mio |
| ETS parallèle, borne automatique (4,15 Gio libres → 12) | 3,8 s ; 12 × 151 = 1 805 Mio pour les enfants |

Les durées et la mémoire sont inchangées pour les baselines et LightGBM. Avec 2 Gio libres, la borne donnerait
6 processus (environ 0,9 Gio).

## 7. Preuves (tests)

Commandes (venv unique, Python 3.14.1, Windows) :

```
& $PY -X utf8 -m pytest -o addopts="" -q -rxXf tests/module04
& $PY -X utf8 -m pytest -o addopts="" -q -rxXfEs tests/module04 tests/integration tests/unit/test_models_eval.py tests/unit/test_phase1.py tests/unit/test_import_limits.py
& $PY -m flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics
```

Résultats :
- **Au `83e6e7a`, avant correction :** `tests/module04` donne 170 réussis et 25 xfail. Les 22 xfail
  supplémentaires sont les défauts ML-05, 07, 25 et 26.
- **Au `1250d86` :** `tests/module04` donne **230 réussis, 3 xfail** (ML-01 ×1, ML-03 ×2, lots L06/L07)
  (log 243). Le fichier `test_m04_l05_baselines.py` compte 51 tests, `test_m04_l05_intermittent.py` en compte
  21.
- **Ensemble ciblé, sur un code identique au `1250d86` :** 379 réussis, 3 ignorés (spécifiques à Linux), 3 xfail
  (log 242).
  - Une première exécution a montré un échec, `test_short_horizon_is_prefix`, dû aux décomptes de repli non
    recalculés au découpage d'horizon. Il est corrigé et testé avant le commit.
- **Lint bloquant :** 0.
- **Suite complète :** non lancée localement (consigne) ; CI de la PR #28.

## 8. Limites et risques

- Les seuils sont conventionnels : 56 et 7 jours pour le repli, 56 jours et 50 % pour ETS, 4 semaines de
  recherche, 28 jours et 2 ventes pour les modèles intermittents. Ils sont à requalifier en L07.
- Le repli « même produit » suppose que la dernière colonne de série est le produit et la première le
  magasin, comme le modèle global.
  - Avec une seule colonne de série, il n'y a pas d'autre magasin, donc abstention.
- Abstention et repli « même produit » ne sont pas exercés par la sonde : les données de développement n'ont pas
  de série sans historique à l'origine. Ils sont couverts par les tests unitaires seulement.
- La règle ETS dégrade la WAPE **journalière** de `nouveau_produit` (§5.1), alors que la weekly_WAPE s'améliore.
- Le profil intermittent reste le plus difficile (weekly_WAPE d'environ 0,7 à h 1-7) ; aucun modèle
  statistique testé ne fait mieux qu'ETS.
- `xgboost`, hors candidats par défaut, ne déclare pas de repli (`non_declare`).
- La recette graphique manuelle n'a **pas été réalisée** (facultative).

## 9. Hors périmètre respecté

- Aucune sélection finale : la sélection adaptative appartient à L07.
- Aucun accès au test-dev pour décider, ni au jeu final ; banc L00 non relancé.
- Aucun Docker local, aucun nouveau venv, aucune nouvelle dépendance (numpy, pandas, statsmodels et lightgbm
  existants) ; un seul traitement lourd à la fois.
- Aucune fusion, aucun déploiement, L06 non démarré. Les réserves SEC-06 et SEC-07 sont maintenues.
