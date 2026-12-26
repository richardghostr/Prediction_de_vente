# Module 04 — Registre des défauts ML

Base : `main` `3b1f1b7`. Registre exécutable : `tests/module04/m04_defects.py` (un test vérifie que les deux
listes coïncident). Preuves : **test** = xfail strict dans `tests/module04/test_m04_l00_defects.py` (un XPASS
fait échouer la suite) ; **banc** = mesure différentielle de `tests/performance/benchmark_m04_reference.py`,
résultats dans `benchmark/reference_l00.json` ; **code** = citation ligne à ligne.

| Id | Prio. | Défaut | Preuve reproductible | Impact | Lot |
|---|---|---|---|---|---|
| ML-01 | P1 — **RÉSOLU L07** (protocole L02 ; `SCALING`, calendrier et paramètres LightGBM re-qualifiés en L06 ; marge supprimée en L07) | Règle de sélection et choix de conception réglés sur le test : `reference_margin: 0.25` justifiée par des mesures test (`configs/pipeline.yaml` l. 70), `calendar_events` ajouté après consommation du test (l. 48, `docs/audit.md`), `SCALING` choisi sur « validation ET test » (`global_gbm.py` l. 52), paramètres LightGBM « validés sur Favorita » (l. 82). | code ; L02 : `test_no_inherited_setting_decided_on_test` (xfail strict, provenance publiée par `protocol.SETTINGS_PROVENANCE`) | Les performances test historiques ne sont plus des estimations indépendantes ; risque d'optimisme. | L02 (protocole) ; L06 (SCALING, calendrier, paramètres) ; L07 (marge, ML-12) : **faits** |
| ML-02 | P1 — **RÉSOLU L02** | Validation et sélection lisent la promotion future réelle (`on_promo` `known_future`, non reporté) alors que la production suppose 0 sans plan. | test : `test_m04_l02_protocol.py` (promotions et prix futurs transmis) ; banc : `promotions_plan_vs_noplan` (LightGBM, test-dev, plan réel vs `ProductionDefaults`) : entreprise longue, séries promotionnelles weekly_WAPE 0,089 avec plan contre 0,116 sans plan (global 0,084 / 0,086) ; entreprise courte : pas d'écart (0,100 / 0,095) | Erreur publiée optimiste d'environ un quart sur les séries promotionnelles quand aucun plan n'est saisi ; sélection biaisée vers les modèles qui exploitent la promotion. | L02 |
| ML-03 | P2 — **RÉSOLU L07** | `select_model` classe des scores NaN : `min()` sur NaN renvoie le premier candidat (« la plus faible : naive (nan) ») ; dans le cas mixte, un NaN en tête bat des scores définis. | test : `test_ml03_nan_score_never_wins`, `test_ml03_all_undefined_reason_is_explicit` (xfail strict jusqu'au `31e1631`, réussis ensuite) ; L07 : `src/forecasting/selection.py` (score absent, NaN, infini, négatif ou non numérique exclu ; métrique absolue de repli ; statut `non_evalue` explicite), `test_m04_l07_selection.py` | Cas « tout NaN » atteignable (volume de validation nul) : choix arbitraire, raison trompeuse. Cas mixte non atteignable aujourd'hui (le backtest refuse les prévisions NaN). | L07 |
| ML-04 | P1 — **RÉSOLU L08** (caractéristiques : L04) | Horizons > 7 : précision non mesurée, inférence récursive jusqu'à 90 j sans mesure. | banc L08 `experiment_m04_l08.py` (protocole `PROTOCOLE_L08.md`, 4 origines à fenêtre complète, ré-apprentissage à chaque origine) : « long » `gbm_recursif` WAPE hebdomadaire J1-7 0,118 · J8-14 0,087 · J15-28 0,103 · J29-90 0,111 ; « large » 0,094 · 0,111 · 0,101 · 0,106 ; « court » 90 j **non évalué** ; run : `run.json` → `horizons` (`horizons.qualify`, D-M04-66) | Chaque horizon publié porte sa mesure ou « non évalué ». Direct par horizon rejeté (D-M04-67). | L08 |
| ML-05 | P2 — **RÉSOLU L05** | Série inconnue : 0 silencieux pour `naive`, `seasonal_naive`, `weekday_mean` (`baselines.py` l. 46, 54, 64) ; `GlobalGBMForecaster.predict` termine par `.fillna(0.0)` (l. 460), ce qui masque une prévision manquante au garde-fou du backtest. | test : `test_ml05_*` (xfail stricts au `83e6e7a`, réussis ensuite) ; L05 : repli explicable `src/forecasting/fallback.py` (série, même produit dans d'autres magasins, abstention), sur tous les chemins (baselines, ETS, LightGBM, ensemble, backtest, production) | Nouveau produit prévu à 0 sans repli déclaré ; erreurs silencieuses possibles. | L05 |
| ML-06 | P2 — **RÉSOLU L09** | Quantiles calibrés sur les prévisions de validation qui ont servi à sélectionner, avec le modèle train seul, appliqués au modèle réentraîné (`train.py` l. 183). | code + banc L09 : bloc d'étalonnage distinct depuis L02 (`train.calibration_tables`, ancien run sans bloc distinct → abstention dans `report.enrich_run`) ; couverture mesurée au test-dev du banc `experiment_m04_l09.py` (modèle ré-entraîné : 80 % = 86,3 % « long », 84,4 % « large » ; « court » en abstention) et publiée au test de chaque run (`quantile_coverage`, intervalles centraux) | Couverture désormais mesurée (empirique, aucune garantie théorique après ré-entraînement). | L09 |
| ML-07 | P2 — **RÉSOLU L05** | `eval_set` déprécié dans LightGBM 4.7 (`global_gbm.py` l. 363) : `LGBMDeprecationWarning` à chaque ajustement. | test : `test_ml07_no_lightgbm_deprecation_warning` (xfail strict au `83e6e7a`) ; différentiel `test_ml07_eval_xy_identical_to_legacy_eval_set` (même nombre d'arbres, prévisions à 1e-9, avertissement de l'ancienne forme non masqué) | Rupture future à la montée de version ; journaux bruyants. | L05 |
| ML-08 | P2 — **RÉSOLU L01** | Cible = quantité brute ; retours ignorés ; jours imputés à 0 (option `missing_days="zero"`) appris comme observés ; ruptures seulement censurées ; `day_status`, `price_source` non lus. | test : `test_m04_l01_target.py` (4 tests xfail stricts au commit `3c71e6a`, réussis ensuite) | Demande sous-estimée après rupture ; décision brut / net implicite. | L01 |
| ML-09 | P3 — **RÉSOLU L08** | Aucune cohérence hiérarchique (série / magasin / total). | code + banc L08 : `src/forecasting/hierarchy.py` (bottom-up, `check`), contrôles vrais sur toutes les origines × horizons × stratégies du banc ; tests `test_bottom_up_levels_are_coherent`, `test_partial_weeks_and_months_are_flagged`, `test_units_and_currencies_are_never_added_together`, `test_hierarchical_totals_stay_within_each_space` | Agrégats magasin / produit / entreprise, semaine / mois cohérents et partiels déclarés ; précision agrégée publiée (diagnostic). | L08 |
| ML-10 | P3 — **RÉSOLU L01** | `mase_scales` exclut en silence les séries d'échelle nulle. | test : `test_mase_exclusions_counted`, `test_mase_unavailable_reason`, `test_run_json_is_strict` (xfail au commit `3c71e6a`) | MASE moyenne calculée sur un sous-ensemble non déclaré. | L01 |
| ML-11 | P2 — **RÉSOLU L06 (développement)** | Instabilité de LightGBM selon la graine sur historique court. | banc : `lightgbm_seed_stability` (graines 42 et 7), weekly_WAPE test-dev : court 0,117 / 0,106 (écart relatif 9 %) ; long 0,084 / 0,082 (1,5 %). L06, bloc de sélection de développement, paramètres hérités : long 0,1035 / 0,1088 (5,1 %), court 0,86 % ; avec `min_child_samples` 300 : long 0,2 %, court 3,4 % (`benchmark/experiment_l06_etape1.json`, `experiment_l06_etape3.json`) | Résultat et sélection dépendants du hasard sur historique court. | L06 |
| ML-12 | P2 — **RÉSOLU L07** | La règle de référence (marge 25 %, ML-01) garde LightGBM contre un meilleur candidat de validation, qui est aussi meilleur hors échantillon. | banc, entreprise courte : validation ETS 0,109 contre LightGBM 0,140 (gain 22 % < 25 %) → LightGBM retenu ; test-dev LightGBM 0,117, ETS 0,098, ensemble 0,086, weekday_mean 0,104. Entreprise longue : choix cohérent (LightGBM meilleur sur les deux) | Historique court : modèle retenu moins bon que trois alternatives ; biais test-dev +8 %. | L07 |
| ML-13 | P2 — **RÉSOLU L02** | Cible nette : un retour inconnu (vide) ou invalide (négatif) est compté comme zéro retour (`target.prepare`, `fillna(0.0)`). Constat de la consolidation L01. | test : `test_net_unknown_returns_not_zero`, `test_net_invalid_returns_not_admitted` (`test_m04_l02_protocol.py`, xfail strict au commit `7f8ff1d`, réussis ensuite) | Ventes nettes surestimées en silence sur les jours aux retours inconnus. | L02 |
| ML-14 | P3 — **RÉSOLU L02** | La politique de cible d'un run est relue sans recalcul de son empreinte ni contrôle de version (`target.policy_of_run`). | test : `test_tampered_policy_refused`, `test_unknown_policy_version_refused` (xfail strict au commit `7f8ff1d`) | Un `run.json` altéré ou d'une version future serait appliqué en silence. | L02 |
| ML-15 | P3 — **RÉSOLU L02** | `target.prepare` reconnaît la provenance de prix « carried » alors que M03 publie « carried_forward » (`PriceSource`, ingest, delta). Constat de la consolidation L01 (concordance M03). | test : `test_price_source_values_match_m03_contract` (`test_m04_l02_consolidation.py`) ; observé avant correction sur le panneau synthétique : 490 jours « appris sans prix connu » publiés pour 4 réels | Rapport de cible faux sur les prix ; entrées du modèle inchangées. | L02 |
| ML-16 | P2 — **RÉSOLU L03** | Jours cibles communs aux blocs de sélection et d'étalonnage quand l'horizon dépasse le pas des origines (`protocol.split_origins` ignore l'horizon). Constat de la vérification L03. | test : `test_selection_and_calibration_targets_disjoint_long_horizon` (`test_m04_l03_checks.py`) ; horizon 14, pas 7 : dates cibles partagées | Étalonnage sur des jours déjà lus pour sélectionner. | L03 |
| ML-17 | P2 — **RÉSOLU L03** | Le backtest prévoit à l'origine une série apparue après elle (nouveau produit ou magasin) : son existence est connue d'avance. | test : `test_series_unknown_at_origin_not_forecast` | Validation plus favorable que la production (qui ne prévoit que les séries connues). | L03 |
| ML-18 | P3 — **RÉSOLU L03** | Versions successives d'un plan : la ligne gagnante dépend de l'ordre (`drop_duplicates(keep="last")`) ; versions contradictoires de même date acceptées. | test : `test_latest_plan_version_at_origin_wins_any_order[reversed/shuffled]`, `test_contradictory_plan_versions_refused` | Résultat non reproductible selon l'ordre du fichier de plan. | L03 |
| ML-19 | P2 — **RÉSOLU L03** | `known_future` non contrôlé : stock, cible, retours ou statut acceptés comme « connus d'avance » ; le scénario oracle transmet alors leurs valeurs futures réelles. | test : `test_observed_columns_refused_as_known_future[…]`, `test_observed_columns_never_transmitted_even_by_spec` | Fuite d'observations futures par configuration. | L03 |
| ML-20 | P1 — **RÉSOLU L04** | Lags « même jour de semaine » lus après l'origine quand h > 7 (`global_gbm._features` : `Y[:, t - 7k]`, k ≥ 1). Constat de l'audit L04. | test : `test_weekday_lags_never_after_origin` (`test_m04_l04_features.py`) | Vente future lue à l'apprentissage, NaN en prévision : fuite et incohérence apprentissage / prévision dès l'horizon 8. | L04 |
| ML-21 | P2 — **RÉSOLU L04** | Jour inconnu compté comme vente nulle dans les agrégats produit, magasin et entreprise (`np.nan_to_num`, division par 28 jours calendaires). | test : `test_aggregates_unknown_days_not_zero` | Niveau de contexte sous-estimé quand des jours manquent. | L04 |
| ML-22 | P2 — **RÉSOLU L04** | Divisions par epsilon (`max(…, 1e-6)`, `max(nz, 1e-3)`) dans `store_dow_ratio`, `tot_dow_ratio`, `nz_mean56`. | test : `test_no_epsilon_division` | Ratios arbitraires (10^6) pour un magasin sans vente récente. | L04 |
| ML-23 | P2 — **RÉSOLU L04** | Identifiants composites : magasin retrouvé par découpage de la clé sur « / » ; deux séries de clés confondues fusionnées en silence. | test : `test_store_code_with_separator`, `test_ambiguous_composite_keys_refused` | Code magasin perdu (−1) ; séries mélangées. | L04 |
| ML-24 | P3 — **RÉSOLU L04** | Réserve interne de l'arrêt anticipé lue avec les promotions réelles futures, alors que la sélection est « sans plan ». | test : `test_early_stopping_holdout_has_no_realized_promotions` | Nombre d'arbres choisi dans un scénario d'information différent de la sélection. | L04 |
| ML-25 | P2 — **RÉSOLU L05** | Baselines saisonnières dégradées en silence aux horizons > 7 : `seasonal_naive` et `weekday_mean` lisent t − 7k (k ≥ 1), absent de l'historique au-delà de l'origine → dernière vente répétée sans trace ; un même jour de semaine inconnu → idem. Constat de l'audit L05. | test : `test_seasonal_naive_long_horizon_uses_last_available_week[14/28/90]`, `test_weekday_mean_long_horizon_uses_last_available_weeks`, `test_seasonal_naive_unknown_same_weekday_uses_previous_observed_week` (`test_m04_l05_baselines.py`) | Baseline « saisonnière » qui n'en est plus une aux horizons longs : comparaison faussée. | L05 |
| ML-26 | P2 — **RÉSOLU L05** | ETS : minimum de 28 jours **calendaires** (inconnus compris) puis interpolation linéaire : ajustement possible sur une fenêtre surtout inventée ; toute exception → `seasonal_naive` sans trace. | test : `test_ets_needs_enough_observed_days`, `test_ets_failure_is_traced` | Prévision « ETS » qui n'en est pas une, sans que le rapport le dise. | L05 |
| ML-27 | P3 — **RÉSOLU L05** | Processus ETS parallèles : `os.cpu_count()` processus quelle que soit la mémoire libre. | code : `baselines._pool` ; L05 : `ets_workers` borne par la RAM disponible (151 Mio mesurés par processus), `test_ets_workers_bounded_by_available_memory` | Risque d'épuisement mémoire sur la machine locale (16 Go, souvent < 2 Go libres). | L05 |
| ML-28 | P1 — **RÉSOLU L08** | Prévisions réinjectées lues comme des ventes observées : au-delà de H, `predict.forecast` réinjecte chaque bloc comme cible ; ETS s'ajuste sur ses propres prévisions de repli, les replis (`recent_levels`) et la détection des séries sans historique (modèle global, naïf) comptent ces jours comme observés. | test L08 : `test_ml28_ets_not_fitted_on_reinjected_forecasts`, `test_ml28_fallback_never_counts_reinjected_days_as_observed`, `test_ml28_global_model_keeps_cold_series_cold_after_reinjection` (xfail stricts au commit du protocole L08) | Prévisions 8-90 j d'un modèle non ajustable ou d'un repli présentées comme « modèle » ; traçabilité fausse (« jours observés »). | L08 |
| ML-29 | P1 — **RÉSOLU L08** | Séries dont le dernier jour diffère : `_future_frame` part du dernier jour de chaque série, les blocs du premier jour futur global et `h` du dernier jour global : `h <= 0` pour une série arrêtée plus tôt, derniers jours des autres jamais prévus. | test L08 : `test_ml29_common_origin_for_series_ending_at_different_dates` | Prévision tronquée sans avertissement, horizons faux, totaux par jour incohérents. | L08 |
| ML-30 | P2 — **RÉSOLU L08** | Prix inconnu compté comme un chiffre d'affaires nul : somme pandas qui ignore les NaN (`predict.forecast` total par jour, `service` indicateurs et séries). | test L08 : `test_ml30_unknown_price_never_counts_as_zero_revenue` | Chiffre d'affaires prévu sous-estimé et présenté comme complet. | L08 |
| ML-31 | P2 — **RÉSOLU L08** | « weekly_WAPE » calculé sur tout l'horizon : `selection._weekly_wape` et `metrics.summarize` somment par série × origine sans découper en semaines ; à l'horizon 28, un bloc de 28 jours est appelé semaine et des erreurs de signe opposé se compensent. | test L08 : `test_ml31_selection_weekly_wape_uses_7_day_weeks`, `test_ml31_summarize_weekly_wape_uses_7_day_weeks` | Critère de sélection faux pour tout run entraîné au-delà de 7 jours ; inchangé à l'horizon 7 (une semaine par origine). | L08 |

Résolution L01 (détail : `RAPPORT_L01.md`) :

- **ML-08** : couche `src/forecasting/target.py` (politique par statut de jour, masques d'apprentissage et
  d'évaluation distincts, option nette, effectifs et empreinte publiés dans chaque run). La reconstruction de
  la demande censurée n'est **pas** faite (aucune méthode validée) : les ruptures restent censurées.
- **ML-10** : `MASE_coverage` (séries évaluées, exclues par motif `echelle_nulle`, `historique_insuffisant`,
  `sans_echelle`), motif `unavailable` des métriques indéfinies, JSON strict (`null`, jamais `NaN`).

Résolution L02, consolidation L01 (détail : `RAPPORT_L02.md`) :

- **ML-13** : en cible nette (politique v2), retour vide → motif `retours_inconnus`, retour négatif → motif
  `retours_invalides` ; jour ni appris ni évalué ; portée publiée (`target.scope`) : pas une évaluation
  exhaustive des ventes nettes. La politique v1 (L01) reste relisible telle quelle pour les runs L01.
- **ML-14** : `policy_of_run` reconstruit la politique, recalcule document et empreinte et refuse toute
  incohérence ou version inconnue (`DataValidationError`).
- **ML-15** : provenances connues = valeurs du contrat M03 (`observed`, `carried_forward`).

Résolution L02, protocole et scénario d'information (détail : `RAPPORT_L02.md`) :

- **ML-02** : scénario d'information unique (`src/forecasting/availability.py`) partagé par le backtest et
  l'inférence ; validation, sélection et métriques du test en scénario `sans_plan` ; `oracle` réservé à la
  mesure. Preuves : 3 tests xfail stricts au commit `7f8ff1d`, réussis ensuite, plus invariance aux prix
  futurs, plan daté, parité, test négatif.
- **ML-01 (partiel)** : protocole temporel unique (`src/evaluation/protocol.py`, blocs de sélection et
  d'étalonnage, garde-fous, publication dans `run.json`). Les réglages hérités décidés sur le test restent à
  re-décider (L06, L07) : ML-01 reste ouvert.
- **ML-06 (partiel)** : quantiles étalonnés sur le bloc d'étalonnage, distinct de la sélection ; couverture
  mesurée au test en L09.

- **ML-16 à ML-19 (L03)** : vérifications ciblées du protocole L02 demandées à l'autorisation L03. Les quatre
  défauts ont été reproduits par 10 tests xfail stricts au commit `7c192a4` (avant correction), résolus au
  `7dedc05` : purge des origines d'étalonnage (D-M04-25), séries connues à l'origine seulement (D-M04-26),
  versions de plan déterministes (D-M04-27), variables observées refusées comme connues d'avance (D-M04-28).
  Le scénario oracle ne peut plus transmettre une observation future par configuration.

- **ML-20 à ML-24 et volet caractéristiques de ML-04 (L04)** : 9 tests xfail stricts au commit `4904fe9` (avant
  correction), résolus au `1c4dfdb` (contrat de caractéristiques v2, D-M04-33 à 38). ML-04 reste ouvert pour la
  mesure de la précision au-delà de 7 jours (L08, preuve « banc »).
Résolution L06 (détail : `RAPPORT_L06.md`, protocole pré-enregistré `PROTOCOLE_L06.md`) :

- **ML-11** : critère gelé de 5 % entre les graines 42 et 7, appliqué sur le bloc de **sélection** de la
  validation de développement (jamais test-dev ni jeu final). Les paramètres hérités le dépassaient sur
  l'entreprise longue (5,1 %) ; `min_child_samples` 300, adopté par la règle 1 du protocole, le ramène à 0,2 %
  (longue) et 3,4 % (courte). La graine est publiée (`describe()["training"]["seed"]`). **Ce n'est pas une
  affirmation sur le jeu final** (mesure en L11). Preuve : banc `tests/performance/experiment_m04_l06.py`.
- **ML-01 (volet L06)** : `SCALING`, `calendar_events` et paramètres LightGBM re-décidés sur la validation de
  développement (D-M04-48 à 50), provenance publiée (`protocol.SETTINGS_PROVENANCE`, origine historique dans
  `history`) ; test `test_l06_settings_requalified_on_development_only`. ML-01 reste **partiel** : la marge de
  sélection (0,25) est à re-décider en L07 (le xfail `test_no_inherited_setting_decided_on_test` le prouve).

Résolution L07 (détail : `RAPPORT_L07.md`, protocole pré-enregistré `PROTOCOLE_L07.md`, commit `19428a0`) :

- **ML-03** : moteur `src/forecasting/selection.py` — score absent, NaN, infini, négatif ou non numérique jamais
  classé ; MAE quand weekly_WAPE est indéfini pour tous ; aucun score défini → statut `non_evalue` explicite,
  modèle le plus simple retenu par prudence. Preuve : xfail strict du L00 levé, `test_m04_l07_selection.py`.
- **ML-12** : la sélection est évaluée par **simulation de la décision** sur des origines distinctes (routage
  appris sur les seules origines closes). Les marges de 5, 10 et 25 % n'apportent rien sur les historiques longs
  et la marge de 25 % garde LightGBM à +48 % d'erreur sur l'historique court (indicatif) : référence supprimée
  (D-M04-55). Preuve : banc `tests/performance/experiment_m04_l07.py`, `benchmark/experiment_l07_selection.json`.
- **ML-01 (dernier volet)** : plus aucun réglage hérité du test ou d'un jeu externe ; provenance publiée
  (`protocol.SETTINGS_PROVENANCE`, origine historique dans `history`). Preuve : xfail strict
  `test_no_inherited_setting_decided_on_test` levé.

- Vérifications L04 sans défaut : lags `l0…l6`, moyennes glissantes et écart-type (jours ≤ o, absences NaN) ;
  calendrier (connu d'avance) ; prix lu à l'origine, reporté du passé, catalogue jamais recopié (M03) ; parité des
  vecteurs apprentissage / prévision (h = 7, 14, 28) ; `src/features/build.py` (xgboost) : invariance aux ventes
  futures pour h = 7, 14, 28 (lags ≥ horizon imposés par la configuration).

Défauts écartés après vérification : fuite par lags et fenêtres (aucune, caractéristiques ≤ origine) ;
fuite de normalisation (niveau récent ≤ origine) ; chargement du test pendant l'entraînement (non chargé).

Hors registre ML (rappel) : SEC-06, SEC-07 ouverts (aucune exposition publique) ; ING-16, ING-24 partiels.

## Défauts constatés et résolus en L09 (audit ciblé de l'incertitude et réserve L08 sur les unités)

Constatés au commit `7422106`, reproduits par `tests/module04/test_m04_l09_uncertainty.py` (xfail stricts au
commit du protocole `PROTOCOLE_L09.md`, avant toute correction).

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-32 | P1 — **RÉSOLU L09** | Unités et devises perdues entre l'import et la prévision (réserve L08) : `ingest.normalize` détecte la colonne d'unité et de devise (anomalies `units.several`, `prices.several_currencies`) puis ne la publie pas ; `hierarchy.aggregate` sait séparer les unités, mais ne les reçoit jamais. | test : `test_ml32_import_keeps_each_series_unit_and_currency`, `test_ml32_forecast_total_never_adds_different_units` | Total entreprise, tableau de bord et répartition par magasin additionnent des kg, des pièces et des litres. | L09 |
| ML-33 | P1 — **RÉSOLU L09** | Prévision manquante traitée comme une prévision nulle : `uncertainty.quantile` envoie une prévision NaN (abstention) vers le quantile des prévisions nulles ; `coverage` compte ces lignes. | test : `test_ml33_missing_forecast_gets_no_quantile`, `test_ml33_coverage_counts_abstentions_apart` | Fourchette inventée pour une série sans prévision ; couverture biaisée par les abstentions. | L09 |
| ML-34 | P2 — **RÉSOLU L09** | Quantiles publiés sur des effectifs insuffisants : quantile des prévisions nulles sans effectif minimal (une ligne suffit) ; quantile 90 % ou 95 % sur 20 lignes par tranche. | test : `test_ml34_zero_forecast_quantile_needs_enough_rows`, `test_ml34_tail_quantile_needs_enough_rows` | Bornes de queue estimées sur deux ou trois dépassements. | L09 |
| ML-35 | P2 — **RÉSOLU L09** | Rapports multiplicatifs instables près de zéro : q = p × rapport pour p > 0, quantile des zéros pour p = 0 ; le quantile saute en 0. | test : `test_ml35_quantile_is_continuous_near_zero` | Fourchette nulle pour une prévision de 0,001 et de plusieurs unités pour 0. | L09 |
| ML-36 | P2 — **RÉSOLU L09** | P95 unilatéral confondu avec un intervalle central à 95 % : niveaux 0,1 / 0,5 / 0,9 / 0,95 seulement ; couverture publiée = part y ≤ q. | test : `test_ml36_central_95_interval_is_calibrated`, `test_ml36_coverage_is_published_for_central_intervals` | Critère « 95 % ≥ 90 % » invérifiable ; lecture fausse d'un quantile unilatéral. | L09 |
| ML-37 | P1 — **RÉSOLU L09** | Fourchette tirée des erreurs du test quand l'étalonnage s'abstient : `service.day_band` retombe sur `service.bands` (résidus de `test_predictions.csv`) ; la fourchette du total du tableau de bord aussi. | test : `test_ml37_no_band_from_test_when_calibration_abstains` | Le test sert à étalonner ; fourchette affichée alors que l'étalonnage est insuffisant. | L09 |

Corrections (L09) : ML-32 — unité et devise publiées par l'import (`labels.json` de la version, `ingest._series_units`,
`_merge_units`), figées dans le run (`units.json`), rattachées aux prévisions (`predict.forecast`, colonnes `unit`,
`currency`), totaux par unité et chiffre d'affaires par devise (service, API, export, interface), « unité
inconnue » déclarée pour les anciens runs et imports ; ML-33 à ML-36 — `src/models/uncertainty.py` réécrit
(abstention = NaN comptée à part, effectif minimal par niveau et 2 origines, continuité en zéro, niveaux 2,5 à
97,5 % et intervalles centraux) ; ML-37 — `service.day_band` et la fourchette du total ne lisent plus jamais le
test (`null` + motif).

## Défauts constatés en L10 (intégration de bout en bout)

Constatés au commit `1849e8a`, reproduits par `tests/module04/test_m04_l10_defects.py` (xfail stricts au commit
de reproduction, avant toute correction).

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-38 | P2 — **RÉSOLU L10** | Devise inconnue ou non euro affichée en euros : `service._revenue_kpi` ne publie pas la devise d'un chiffre d'affaires mono-devise ; `ui.money` impose `currency: "EUR"`. | test : `test_ml38_single_currency_is_published_with_revenue`, `test_ml38_unknown_currency_is_declared_unknown`, `test_ml38_ui_money_format_does_not_force_euro` | Un espace en USD, ou sans devise déclarée, voit son chiffre d'affaires affiché en « € ». | L10 |
| ML-39 | P3 — **RÉSOLU L10** | Méthode non déclarée annoncée comme un repli : `predict.fallback_report` et `selection.coverage` comptent `fallback_method = non_declare` (modèle sans trace, par exemple XGBoost d'une ancienne configuration) parmi les replis. | test : `test_ml39_undeclared_method_is_not_announced_as_fallback`, `test_ml39_selection_coverage_does_not_count_undeclared_as_fallback` | Avertissement « prévision de repli pour N jour(s)-série » sans repli constaté ; décompte publié faux. | L10 |
| ML-41 | P2 — **RÉSOLU L10** | Synthèse de la page Prévisions : unités et devises additionnées, reste de ML-32 que L09 n'avait pas traité dans l'interface. `forecasts.js` l. 115-120 somme `r.forecast` et `r.revenue` de toutes les lignes filtrées sans regarder `r.unit` ni la devise. Correction (`1889c9f`) : synthèse groupée par `r.unit` et par `r.currency`, mention « plusieurs unités / devises : jamais additionnées ». Preuve : recette navigateur L10 (Edge headless, espace synthétique à unités kg et pièce). | code : `src/web/assets/js/views/forecasts.js` l. 115-120 (au `1849e8a`) ; vérification de la correction en recette navigateur (espace à unités mixtes) | « N unités prévues » mêle kg, pièces et litres ; le chiffre d'affaires additionne des devises. | L10 |
| ML-42 | P3 — **RÉSOLU L10** | Sentinelle « inconnue » publiée comme code de devise : une devise inconnue ou mêlée dans l'historique d'une série devient `units.UNKNOWN`, recopiée dans `revenue_currency`, le `currency` des lignes et du détail de série au lieu de `null` + motif (contrat L10, D-M04-75). Correction : `service.currency_code` (sentinelle, valeur absente ou vide → `null`), appliquée à `revenue_currency`, aux lignes et au détail de série ; xfail strict au `b81eebc`, non-régression ensuite. | test : `test_ml42_unknown_currency_sentinel_is_never_published_as_a_code` ; recette HTTP L10 (espace « intermittent », série B3) | Le code « inconnue » peut être affiché à côté d'un montant comme s'il s'agissait d'une devise. | L10 |
| ML-43 | P1 — **RÉSOLU L10** | Tableau de bord inutilisable quand les produits ont plusieurs unités. Le serveur publie une série totale vide (`units_mixed`, aucun total commun, introduit en L09 par `8b1cda5`). `charts.forecastChart` calcule `Array(nH - 1)` avec `nH = 0` : `RangeError: Invalid array length`, puis « Impossible d'afficher cette vue ». Correction : `forecastChart` accepte un historique vide (jamais `Array(-1)`) ; le tableau de bord ne trace aucun total commun quand `units_mixed` (totaux par unité conservés) ; xfail strict au `b81eebc`, non-régression ensuite, et recette navigateur rejouée. | test : `test_ml43_total_chart_without_history_does_not_crash` (Node) ; recette navigateur L10 (`console_errors`, capture `03-echec`) | Toute entreprise dont les produits sont vendus dans plusieurs unités (kg et pièce) perd son tableau de bord. | L10 |
| ML-44 | P3 — **RÉSOLU L10** | Deux gains contradictoires face à la méthode « de bon sens » sur la page Fiabilité : `explain.performance` calcule le gain sur la WAPE hebdomadaire, la lecture simple existante (`models.js`) sur la WAPE jour ; même libellé, chiffres différents (44 % et 34 % sur l'espace de recette). Correction : `performance.gain_vs_seasonal_naive_day` (jour, même chiffre et même libellé que la lecture simple), gain par semaine nommé à part ; xfail strict au `8254ef4`, non-régression ensuite. | test : `test_ml44_business_gain_matches_the_simple_view` ; recette navigateur L10 (capture `01-long-01-fiabilite-simple`) | L'utilisateur lit deux gains différents pour la même comparaison. | L10 |
| ML-40 | P2 — **RÉSOLU L10** | Changement de version des données à date égale non signalé : `service.alerts` ne compare que la date des dernières ventes à `production_trained_through`. | test : `test_ml40_version_change_without_new_dates_is_flagged` | Après une correction ou un retour arrière, le modèle paraît à jour alors qu'il a appris une autre version. | L10 |

## Défauts constatés en L11 (validation finale, ouverture unique du jeu scellé)

Constatés au SHA exécuté `e898445` ; preuve **banc** : `benchmark/l11_validation_finale.json` (log QA 277). Ils ne
sont pas reproduits en xfail : le jeu final est consommé et n'est jamais rejoué ; une correction exige un nouveau
jeu final (D-M04-80).

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-45 | P1 — **OUVERT** | Intervalles en abstention sur historique court : entreprise « court » (160 jours), une seule origine d'étalonnage (112 lignes) pour un minimum de 2 ; les niveaux 2,5 à 97,5 % sont `null` sur les 5 graines finales. | banc : `criteria.5_intervalles.by_company.court` (`abstained_levels`, motif « étalonnage en abstention ») | Aucune fourchette pour une entreprise à historique court ; critère gelé 5 non satisfait. | plan de correction `RAPPORT_L11.md` §9 ; **L11-BIS** : variantes `partage` et `anterieur` mesurées (graines 30101-30203), couverture 80 % moyenne 86,3 % et 86,2 % > 85 % (règle 2) → **non adoptées**, abstention conservée, options expérimentales (défaut `bloc`) ; `RAPPORT_L11_BIS.md` §3 ; **diagnostic du 26/12** (D-M04-87) : effet des valeurs discrètes (jours sans vente sur borne basse nulle), aucune variante justifiée, ML-45 reste ouvert, limite produit publiée (`RAPPORT_MISSION_ML45_UNITES.md` §2) |
| ML-46 | P2 — **OUVERT** | Profil `saison_tendance` (entreprise « long ») : weekly_WAPE M04 0,0832 contre 0,0790 pour `weekday_mean`, ratio 1,053 > 1,05 ; aucune baseline retenue sur la validation, donc aucun repli. Graine 3 : 0,0969 contre 0,0785. | banc : `criteria.2_par_profil.by_company.long.profiles.saison_tendance` | Sur les séries saisonnières à tendance, M04 fait légèrement moins bien que la moyenne par jour de semaine ; critère gelé 2 non satisfait. | plan de correction `RAPPORT_L11.md` §9 ; **L11-BIS** : C1 adoptée sur A, non confirmée sur B (global −0,9 %, `aberrations` +4,3 %) ; C2 et B1 rejetées ; moteur actuel 1,019 (A) et 0,967 (B) en moyenne, 0,93 à 1,09 par graine → à juger sur un nouveau jeu final ; `RAPPORT_L11_BIS.md` §4 |

## Défauts constatés en L11-BIS (audit avant consolidation)

Constatés au commit `68266a0`, reproduits par `tests/module04/test_m04_l11bis_defects.py` (xfail stricts au
commit `71e5252`), corrigés ensuite : `train.calibration_status` (statut dérivé des niveaux réellement étalonnés) ;
`interval_summary` (une seule population pour les 3 niveaux et les 2 moteurs, effectifs par niveau `n_by_level`).

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-47 | P3 — **RÉSOLU L11-BIS** | Statut d'étalonnage « évalué » publié alors qu'aucun niveau n'est étalonné : `train.calibration_tables` pose `status: "évalué"` dès qu'un bloc d'étalonnage existe ; avec une seule origine, tous les niveaux sont `null` ; la fiche explicative reprend ce statut. | test : `test_ml47_calibration_status_reflects_available_levels` | L'utilisateur lit « évalué » à côté de fourchettes absentes. | L11-BIS |
| ML-48 | P3 — **RÉSOLU L11-BIS** | Pinball du runner calculée sur des lignes différentes selon le niveau : `interval_summary` ne contrôle la population que sur le niveau 0,1 ; les niveaux 0,5 et 0,9 sont moyennés sur leurs propres lignes ; effectifs par niveau non publiés. **Sans effet sur L11** : les quantiles L00 (`3b1f1b7`) sont finis dès que la prévision l'est, et chaque niveau M04 est présent ou absent pour toute la table ; L11 publiait 18 131 lignes complètes. | test : `test_ml48_pinball_requires_the_same_rows_for_every_level_and_engine` | Un moteur peut être comparé sur des lignes plus faciles à un niveau donné. | L11-BIS |

## Défauts constatés en L12 (robustesse métier)

Reproduits par `tests/module04/test_m04_l12_defects.py` (xfail stricts au commit `8e250c1`), corrigés ensuite.

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-49 | P2 — **RÉSOLU L12 pour les appels directs de `fallback.resolve` seulement** : le 26/12, ML-53 montre que ni la validation ni la production ne transmettaient les unités (la note « production » était inexacte) ; chemin normal couvert depuis la correction de ML-53 | Repli « même produit, autres magasins » sans contrôle des unités : `fallback.resolve` prend la médiane des niveaux récents du même produit dans tous les autres magasins, quelle que soit leur unité ; une unité inconnue emprunte une unité déclarée. | test : `test_ml49_same_product_fallback_only_borrows_the_same_unit`, `test_ml49_unknown_unit_never_borrows_a_declared_unit` | Nouveau produit vendu en kg prévu à partir de ventes à la pièce : quantité sans signification. | L12 |

## Défauts constatés pendant la mission « parité des unités » (26/12/2026)

Reproduit par `tests/module04/test_m04_parite_unites.py` (xfail strict), corrigé ensuite.

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-53 | P2 — **RÉSOLU** (mission du 26/12) : `registry.make_model` porte les unités de la version (`units.key_map` sur `labels.json`) dans `series_units`, transmises à `fallback.resolve(units=…)` par les trois modèles ; un modèle antérieur sans cet attribut garde le comportement précédent sur les deux chemins | `fallback.resolve` ne lit l'unité que dans une colonne `unit` de l'historique. Le backtest (validation, test) ne la reçoit jamais, et `predict.forecast` la retire avant d'appeler le modèle. La règle de ML-49 (même unité seulement, unité inconnue jamais empruntée) ne s'appliquait donc sur aucun des deux chemins : les deux empruntaient la médiane toutes unités confondues (parité respectée, règle absente). | test : `test_ml53_unit_rule_applies_identically_on_the_normal_path[même_unité|incompatible|inconnue]` | Prévision empruntée à une unité incompatible (kg ← pièce) en validation comme en production. | parité des unités |

## Défauts constatés en L14 (résilience et compatibilité)

Reproduits par `tests/module04/test_m04_l14_resilience.py` (xfail strict au commit `35fa2cd`), corrigés ensuite.

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-52 | P3 — **RÉSOLU L14** (`journal.scan` compte les métadonnées illisibles ; fiche et page les signalent) | `journal.issues` saute une métadonnée d'émission illisible (écriture tronquée, disque) ou d'un autre schéma ; `tracking.journal_weeks` ne compte que les réels illisibles, donc `journal_unreadable` reste à 0. | test : `test_ml52_unreadable_journal_metadata_is_counted_not_silently_ignored` | Une émission perdue disparaît du suivi sans être signalée (la semaine retombe en rejeu). | L14 |

## Défauts constatés en L13 (surveillance des prévisions)

Reproduits par `tests/module04/test_m04_l13_monitoring.py` (xfail stricts au commit `ec9adc7`), corrigés ensuite.

| ID | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-50 | P2 — **RÉSOLU L13** (journal des prévisions émises ; semaines antérieures au journal : rejeu marqué) | Le suivi (`tracking.track`) rejoue le modèle en service sur le panel ACTUEL ; aucune prévision émise n'est conservée. Une vente corrigée avant l'origine change la « prévision passée » comparée au réel. | test : `test_ml50_tracking_keeps_the_issued_forecast_after_a_correction` | Le suivi peut juger une prévision que l'utilisateur n'a jamais vue. | L13 |
| ML-51 | P2 — **RÉSOLU L13** | `tracking.status` lit une semaine sans vente (WAPE indéfinie) comme une mesure et déclenche l'alerte « stock conseillé » sur quelques valeurs (n_min(0,9) = 50 non contrôlé). | test : `test_ml51_undefined_week_is_excluded_and_counted_not_read_as_a_measure`, `test_ml51_no_coverage_alert_on_an_insufficient_count` | Alerte manquée ou fausse alerte sur de petits effectifs. | L13 |

## Défauts constatés pendant la consolidation complémentaire (26/12/2026)

| Id | Gravité | Constat | Preuve | Effet | Lot |
|---|---|---|---|---|---|
| ML-54 | P2 — **RÉSOLU K2** : seuil de biais max(10 % ; 2,5·√(φ̂ / F₄)) (H-K2b, adoptée sur l'ajustement et confirmée sur la vérification : intermittent 99 % → 37 % et 65,5 % → 28 % de faux positifs, détections inchangées) | Lue semaine par semaine, la règle de biais de la surveillance (écart fixe de 10 % sur 4 semaines, `tracking.BIAS_GAP`) alerte sur du bruit ordinaire quand les volumes sont faibles. Sur des ventes intermittentes stables, elle alerte dans 171 et 114 tirages sur 200 (4 et 30 séries) ; la règle complète alerte dans 99 % et 65,5 % des tirages. | banc `experiment_m04_k2_monitoring.py` (`benchmark/k2_surveillance_ajustement.json`) ; test `test_ml54_small_volume_bias_within_noise_does_not_alert` | Alertes « prévisions trop hautes ou trop basses » répétées sans changement réel : l'alerte perd sa valeur. | K2 |
| ML-55 | P2 — **RÉSOLU (consolidation métier, lot A)** : calendrier d'activité déclaré (`src/forecasting/calendar.py`, `settings.yaml` 1.2, routes `/calendar`) ; fermeture confirmée et connue à l'origine prévue à 0 (`fermeture`) pour tout modèle et tout repli, quantiles nuls, semaine mesurable (jour fermé = réel nul et prévision effective), jours fermés exclus des erreurs quotidiennes, volume prévu sur jours fermés publié ; l'absence de transactions ne produit qu'une proposition à confirmer. Preuves : `test_m04_k5_closed_days.py` (xfail stricts au `f76bd20`, réussis ensuite), `test_m04_metier_calendar.py` (scénarios A1 à A11) | Un magasin fermé un jour par semaine (Online Retail II : aucune facture le samedi) n'a aucune vente connue ces jours-là ; l'option « closed » du module 03 les laisse aussi vides. Les modèles les prévoient comme des jours ouverts, par repli : 14,2 % du volume prévu par M04 tombe sur des jours fermés (L00 18,9 %). `uncertainty.weekly` exige 7 jours connus : aucune semaine n'est mesurable, la table d'étalonnage hebdomadaire est vide (motif « 0 origine(s) d'étalonnage », trompeur) et la couverture du stock conseillé du suivi est indisponible. Le weekly_WAPE de sélection (`metrics.weekly_sums`, jours connus) reste calculé. | banc `experiment_m04_k5_reel.py` (`benchmark/k5_online_retail_ii.json`, journal 318) ; tests `test_m04_k5_closed_days.py` (2 xfail stricts, 2 non-régressions). **Reformulé** par la consolidation métier (`PROTOCOLE_CONSOLIDATION_METIER.md` §1.4) : ces samedis sont des jours **inconnus**, pas des fermetures prouvées ; le défaut porte sur une fermeture **confirmée** (statut `closed` du module 03 ou calendrier déclaré), sans aucun moyen, avant correction, de la prévoir à 0 ni de rendre la semaine mesurable. | Total hebdomadaire prévu gonflé des jours fermés, invisible dans les métriques (jours fermés exclus des erreurs) ; fourchette hebdomadaire absente. Concerne tout commerce à fermeture hebdomadaire. | proposition K6 |
