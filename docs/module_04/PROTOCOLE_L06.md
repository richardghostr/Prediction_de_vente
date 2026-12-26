# Module 04 — Protocole expérimental du lot L06 (fixé avant exécution)

Date : 25/12/2026. Ce document est commité **avant** toute mesure du lot L06. Les règles de décision ci-dessous
ne sont pas modifiées après lecture des résultats ; toute exception sera datée et justifiée dans le rapport.

## 1. Objet

Requalifier sur la validation de **développement** les réglages hérités du modèle global LightGBM (ML-01, volet
Machine Learning ; `protocol.SETTINGS_PROVENANCE`) et traiter la stabilité entre graines (ML-11) :

- `SCALING` (cible relative au niveau récent de la série, ou absolue) ;
- variables calendaires et événements (`calendar_events`, pays) ;
- paramètres LightGBM hérités (« validés sur Favorita ») ;
- stratégie d'apprentissage des promotions (D-M04-37, D-M04-39).

Hors périmètre : la marge de sélection de 25 % (L07), la sélection adaptative (L07), les horizons > 7 (L08).

## 2. Données, origines, scénario

- Entreprises DEV « long » (730 jours, 40 séries, 10 profils) et « court » (160 jours, 16 séries, 4 profils) du
  banc L00 (`tests/performance/benchmark_m04_reference.load`). Aucune graine finale ; le test-dev n'est pas lu.
- Apprentissage sur le train ; mesure sur les origines du **bloc de sélection** de la validation
  (`protocol.split_origins`), pas 7, horizon 7 (horizon du moteur), scénario `sans_plan`.
- Population : lignes à vérité connue prévues par toutes les configurations comparées (population commune ; aucune
  abstention attendue pour LightGBM sur ces données, vérifié et publié).
- « court » ne compte que 3 origines de sélection (sous le minimum de 4 du §4.2) : **indicatif**, utilisé
  seulement comme garde-fou de non-dégradation.
- Graines d'apprentissage 42 et 7 pour chaque configuration (mêmes données et populations). Threads LightGBM
  fixés à 4 pour toutes les configurations (déterminisme à nombre de threads constant).

## 3. Mesures

Par configuration, entreprise et graine : weekly_WAPE (métrique de sélection), WAPE jour, MAE, MASE, biais
relatif, effectifs, abstentions et méthodes de repli, nombre d'arbres retenu, mise à l'échelle retenue, durée
d'apprentissage et de backtest, pic RSS du processus, taille de l'artefact sérialisé ; globalement et par profil.
Stabilité (critère 6, §4.1) : |m₄₂ − m₇| / min(m₄₂, m₇) sur weekly_WAPE, par entreprise. Références : configuration
L05 (« REF ») et baselines (naive, seasonal_naive, weekday_mean, ETS) sur la même population.

## 4. Configurations (budget fixé)

Étape 1, ablations un facteur à la fois autour de REF (paramètres de `configs/pipeline.yaml`, `SCALING = True`,
promotions « realise », arrêt anticipé 100, événements FR) :

| Famille | Configurations |
|---|---|
| Mise à l'échelle | `A_abs` (cible absolue), `A_auto` (choix sur la réserve de fin de train) |
| Calendrier | `B_nocal` (sans événements), `B_cal_us` (calendrier d'un autre pays : test d'un calendrier inadapté) |
| Promotions | `C_sansplan` (apprentissage sans plan), `C_mixte` (une origine d'apprentissage sur deux sans plan) |
| Hyperparamètres | `H_leaves31`, `H_leaves15` (num_leaves), `H_depth6` (max_depth), `H_mcs20`, `H_mcs300` (min_child_samples), `H_lambda10` (reg_lambda), `H_lr10` (learning_rate 0,1), `H_es50` (patience 50), `H_nobag` (subsample et colsample 1,0) |

Étape 2 : au plus 3 combinaisons des facteurs adoptés à l'étape 1 (règle §5). Étape 3 : configuration retenue,
détail par profil, et mesure secondaire en scénario `oracle` (plan parfait) pour la famille promotions.

Arrêt anticipé d'une configuration : si weekly_WAPE « long » graine 42 > 1,10 × REF, la graine 7 n'est pas lancée
(« non compétitive »).

Budget : 17 configurations × 2 entreprises × 2 graines (environ 15 s chacune) + baselines une fois (ETS
≈ 40 s) + étapes 2-3 ; < 15 min de calcul, un processus à la fois, pic RSS attendu < 600 Mio, refus de démarrer
sous 1 Gio libre. Les matrices de caractéristiques ne sont pas mises en cache entre configurations : un
apprentissage complet prend ~5 s, le gain ne justifie pas le code ni le risque de réutiliser une matrice dans un
contexte différent (mise à l'échelle, calendrier, promotions changent la matrice).

Non lancé, avec justification : variantes locales (un modèle par série : ~500 lignes par série, ETS et les
baselines sont déjà les références locales) ; XGBoost (modèle historique d'une autre conception, aucune valeur
supplémentaire plausible démontrable sur ces données) ; Deep Learning (hors consigne).

## 5. Règles de décision (fixées avant mesure)

1. **Adoption d'un changement** par rapport au réglage hérité : sur « long », weekly_WAPE moyen des graines 42 et 7
   amélioré d'au moins **2 %** (relatif) **et** amélioré sur chacune des deux graines ; « court » (moyenne des
   graines) pas dégradé de plus de 5 % ; |biais| global « long » ≤ 5 % ; aucun profil de « long » (hors
   `toujours_nul`, indéfini) dégradé de plus de 10 %.
2. **Sinon le réglage hérité est maintenu**, et déclaré requalifié par cette décision fondée sur la validation
   (« non inférieur » si l'écart est dans ±2 %, « alternative moins bonne » sinon).
3. **Calendrier.** Les données DEV n'ont, par construction, aucun effet de jour férié ou d'événement
   (`m04_synth`) : l'expérience ne peut montrer qu'un **coût** des variables inutiles, pas un bénéfice. Si
   `B_nocal` est adopté par la règle 1, les événements sont désactivés par défaut ; sinon ils restent un choix
   explicite de l'entreprise (pays choisi à l'import, « none » possible), déclarés « neutres sur la validation DEV,
   bénéfice non démontré ». Aucune conclusion sur un pays réel n'est tirée.
4. **Promotions.** Critère principal : scénario `sans_plan` (règle 1). Critère secondaire publié : scénario `oracle`
   sur le profil `promotions`. Une stratégie à moins de 2 % de la meilleure sur le critère principal et qui garde la
   capacité d'utiliser un plan saisi (oracle `promotions` meilleur d'au moins 10 % que `C_sansplan`) est préférée.
   Aucun effet causal n'est revendiqué.
5. **Stabilité (ML-11).** La configuration retenue doit avoir un écart entre graines ≤ 5 % sur « long » et
   « court » (développement). Sinon, par ordre : suppression de l'échantillonnage (`H_nobag`), régularisation
   (`H_mcs300`, `H_lambda10`), la première qui respecte 5 % et reste à moins de 2 % de la meilleure précision ;
   à défaut, LightGBM est déclaré instable sur l'entreprise concernée et le modèle de référence (meilleure
   baseline ou ETS) est recommandé pour la sélection L07. Ce critère sur le développement ne préjuge pas du jeu
   final.
6. **Hyperparamètres.** Étape 2 = combinaison des facteurs adoptés (règle 1), au plus 3 ; la combinaison n'est
   retenue que si elle satisfait elle-même la règle 1 par rapport à REF et la règle 5.
