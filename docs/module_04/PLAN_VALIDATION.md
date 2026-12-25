# Module 04 — Plan de validation

## 1. Jeux de données (synthétiques uniquement)

| Jeu | Source | Usage | Accès |
|---|---|---|---|
| Développement | `m04_synth.company(DEV_SEED)` : entreprise longue (730 j) et courte (160 j) | réglages, choix de conception, rapports de lot | libre |
| Validation de lot | origines internes du jeu de développement (validation du découpage `plan_splits`) | sélection et calibration | libre, jamais pour publier une performance finale |
| Test-dev | dernier bloc du découpage du jeu de développement | suivi entre lots | lecture seule, aucun réglage dessus (comparaison seulement) |
| Évaluation finale | `m04_synth.company(s)` pour `s` dans `FINAL_SEEDS` (91001-91005) | L11 uniquement, une seule fois | scellé : aucune référence dans les scripts de développement (test automatique) |

Aucune donnée réelle ni externe sans autorisation écrite du propriétaire.

## 2. Profils couverts

saison_tendance, stable, intermittent, faible_volume, rupture_regime, ruptures_stock, promotions,
nouveau_produit, toujours_nul, aberrations ; multi-magasin (S1-S4) ; historique court (entreprise « court »).

## 3. Mesures

Par modèle, profil, horizon (1-7, 8-14, 15-28, 29-90) et niveau (série, magasin, total) : MAE, RMSE, WAPE,
weekly_WAPE, MASE (séries exclues comptées), biais relatif ; couverture des intervalles 50/80/95 % ; temps
d'entraînement et d'inférence ; pic RSS ; écart entre graines. Une valeur non calculable est « non mesuré »
(`null` avec motif explicite dans le JSON, D-M04-13 ; jamais `NaN`, `Infinity` ni 0).

## 4. Critères de publication (fixés avant toute évaluation finale)

Statut : **GELÉS le 25/12/2026 (fin de L02, D-M04-24)**, avant toute lecture du jeu final. Toute
modification exige une décision datée avant L11 ; si un critère échoue en L11, il est publié comme échoué :
aucun seuil n'est assoupli après consultation du jeu final. Le jeu final est synthétique : le réussir ne prouve
pas, à lui seul, la généralisation à des entreprises réelles (à dire dans le rapport L11).

Un moteur M04 est publiable si, sur le jeu d'évaluation finale (5 graines × entreprises « long » et
« court », règles de calcul du §4.1, **chaque critère vérifié séparément pour « long » et pour « court »**) :

1. **Non-régression** : weekly_WAPE global à h 1-7 ≤ celui du moteur L00 (`BENCHMARK_REFERENCE.md`) mesuré sur
   les mêmes graines finales, et ≤ celui de `weekday_mean`.
2. **Par profil** : sur chaque profil, weekly_WAPE ≤ 1,05 × la meilleure baseline (naive, seasonal_naive,
   weekday_mean), ou repli documenté sur cette baseline.
3. **Biais** : |biais relatif| ≤ 5 % au global, ≤ 15 % par profil non nul.
4. **Horizons** : tout horizon proposé à l'utilisateur a une mesure ; sinon « non évalué ».
5. **Intervalles** : couverture empirique à 80 % dans [75 %, 85 %] au global, à 95 % ≥ 90 % ; **largeur
   moyenne** et **pinball loss** (quantiles 10/50/90) publiées et comparées à la référence L00 : la couverture
   seule ne suffit pas (un intervalle très large couvre tout).
6. **Stabilité** : écart relatif de weekly_WAPE entre deux graines ≤ 5 % (définition exacte au §4.1).
7. **Ressources** : entraînement de l'entreprise longue en ≤ 2 × le temps L00 et pic RSS ≤ 1 Gio.
8. **Scénario d'information** : métriques publiées dans le scénario sans plan, sauf plan saisi.
9. **Aucune régression** de la suite complète (CI Linux + Windows) ni des protections M02.

### 4.1 Règles de calcul (L01)

- **Comparabilité.** L00 et M04 sont comparés sur les **mêmes observations admissibles** (intersection des
  masques d'évaluation), la même cible (brute ou nette), les mêmes horizons et le même scénario d'information.
  Deux scores calculés sur des populations différentes ne sont jamais comparés directement.
- **Effectifs.** Chaque résultat publie ses effectifs : lignes admissibles, exclues par motif
  (`run.json` → `target`), séries évaluées et exclues de la MASE (`MASE_coverage`), par profil.
- **Métrique indéfinie.** Une métrique indisponible (`null` + motif) n'est ni une réussite ni un 0 : un
  critère qui en dépend est « non vérifiable » et compte comme non satisfait.
- **Stabilité entre graines.** Pour chaque entreprise, le modèle est entraîné avec les graines d'apprentissage
  42 et 7 sur les mêmes données ; écart = |m₄₂ − m₇| / min(m₄₂, m₇), m = weekly_WAPE test sur la population
  commune ; critère sur le maximum des écarts entre entreprises (pas leur moyenne). Les graines de données
  (`FINAL_SEEDS`) ne sont pas des graines d'apprentissage.

### 4.2 Règles gelées en L02 (précisions demandées à l'autorisation L02)

- **Population commune.** Pour chaque graine finale et chaque entreprise : période de test du découpage
  `plan_splits`, origines `rolling_origins(pas 7)`, horizons 1 à 7, lignes admissibles dans les masques
  d'évaluation de **tous** les moteurs comparés (L00, M04, baselines). Semaine = somme par série et origine
  des 7 jours h 1-7, retenue seulement si les 7 jours sont admissibles (`uncertainty.weekly`).
- **Agrégation.** Une métrique d'entreprise = moyenne, sur les 5 graines, de la métrique calculée graine par
  graine sur sa population ; aucun regroupement de lignes entre graines, sauf la couverture (critère 5), comptée
  sur l'union des lignes des 5 graines.
- **Effectifs minimaux.** Une métrique n'est calculée que si l'unité évaluée (entreprise × graine, ou profil ×
  entreprise × graine) compte au moins **4 origines de test**, **28 lignes admissibles** et, pour weekly_WAPE,
  **4 semaines complètes**. Sinon : « non vérifiable » (`null` + motif). Couverture : au moins 200 lignes par
  niveau et par entreprise.
- **Métriques indéfinies.** WAPE, weekly_WAPE ou biais relatif d'une unité au volume réel nul : indéfinis
  (`null`, motif `volume_nul`), jamais une division par epsilon. Critère dépendant d'une métrique indéfinie ou
  non vérifiable : **non satisfait**, sauf inapplicabilité déclarée ci-dessous.
- **Inapplicabilité (déclarée d'avance).** Critère 2 : profil absent de l'entreprise (« court » n'a que 4
  profils) ou profil `toujours_nul` (volume nul par construction ; publié : part de prévisions > 0). Critère 3
  par profil : profils au volume réel nul. Critère 6 : si min(m₄₂, m₇) = 0, critère inapplicable et publié.
- **Référence L00 (critère 1, intervalles du critère 5).** Moteur L00 = code `3b1f1b7` (`main` à l'ouverture
  de M04) et sa configuration, rejoué sur les graines finales à **cible brute, horizon 1-7 et scénario sans
  plan identiques** (dernier prix connu, aucune promotion ; `ProductionDefaults` du code L00, équivalent au
  scénario `sans_plan` de L02). Les chiffres L00 publiés en scénario oracle (`reference_l00.json`) ne servent
  à aucun critère.
- **Repli (critère 2).** Un profil satisfait le critère par repli **seulement** si la règle de sélection du
  moteur, appliquée sur la **validation** (bloc de sélection), a retenu cette baseline pour les séries du
  profil ; un repli choisi après lecture du test, ou d'un profil à l'autre a posteriori, ne compte pas.
- **Intervalles (critère 5).** Quantiles étalonnés sur le bloc d'étalonnage de la validation (jamais sur le
  bloc de sélection) et appliqués au modèle ré-entraîné ; mesurés au jour. Couverture 80 % = part de y dans
  [q10, q90] ; pinball = moyenne des pertes aux niveaux 0,1 / 0,5 / 0,9. Exigence supplémentaire : pinball
  moyenne M04 ≤ pinball L00 sur la même population. Largeur relative moyenne (q90 − q10) / ȳ publiée. Étalonnage
  en abstention (historique trop court) : critère non satisfait pour l'entreprise concernée, abstention publiée.
- **Ressources (critère 7).** Référence = temps d'apprentissage + prévision de validation et de test du moteur
  L00 sur l'entreprise longue de développement (`reference_l00.json`), même machine ; pic RSS du processus.
- **Scénario (critère 8).** Vérifié par `run.json` (`protocol.information_scenario`, `availability`) et
  `metrics_test.json` (`information_scenario`) ; le scénario « oracle » n'est publié que comme borne optimiste.
- **Ce qui n'est pas permis.** Choisir le modèle, un réglage, un repli ou un seuil après lecture du test-dev ou
  du jeu final ; relancer le jeu final ; retirer une graine ou un profil défavorable.

Toute modification de ces critères : décision datée dans `DECISIONS_ARCHITECTURE.md`, avant L11.

## 5. Contrôles automatiques

- `tests/module04/test_m04_l00_defects.py` : défauts connus en xfail strict ; un XPASS fait échouer la suite
  et impose de mettre à jour le registre.
- `test_final_seeds_sealed`, `test_final_seeds_unreachable_from_dev_scripts` : aucune graine finale dans les
  scripts de banc et de sonde (`tests/performance/*.py`, générateur excepté).
- `test_registry_matches_document` : registre Python = registre documentaire.
- `tests/module04/test_m04_l01_target.py` : politique de cible (statuts, masques, net, exclusions,
  conservation des quantités et dates, sources M03 inchangées, reproductibilité, traçabilité du run, JSON
  strict, MASE comptée).
- `tests/module04/test_m04_l02_protocol.py` : anti-fuite (ventes, promotions réelles, prix observés après
  l'origine sans effet ; plan daté pris en compte ou ignoré selon `known_since` ; test négatif oracle),
  parité backtest / inférence avec et sans plan, protocole (blocs chronologiques disjoints, abstention,
  test jamais chargé à l'entraînement, test disjoint de la validation), reproductibilité.
- `tests/module04/test_m04_l02_consolidation.py` : politique de cible par défaut `exclude`, runs anciens,
  intégrité de l'empreinte, concordance des provenances de prix avec M03.
- `tests/module04/test_m04_l03_checks.py` : dates cibles de sélection et d'étalonnage disjointes (horizon >
  pas), série apparue après l'origine non évaluée, versions de plan indépendantes de l'ordre, variables
  observées refusées dans `known_future` (configuration et spécification).
- `tests/module04/test_m04_l03_profile.py` : profils synthétiques attendus, invariance au futur et à l'ordre,
  série entièrement nulle sans division invalide, intermittente distincte d'incomplète, séries jeunes et
  insuffisantes, politique L01 et exclusions, identifiants préservés, aucun mélange, `series_profiles.json`.
- `tests/module04/test_m04_l04_features.py` : caractéristiques inchangées par les ventes futures (h = 7, 14, 28, 90,
  contrôle négatif de fuite), promotions futures sans plan, plan disponible à l'origine, parité apprentissage /
  prévision, jours manquants contre zéros vrais, séries courtes / inconnues / intermittentes / nulles, agrégats,
  divisions, identifiants composites, indépendance des espaces, contrat des caractéristiques, anciens modèles
  sérialisés (prévisions identiques), apprentissage de bout en bout à l'horizon 14.
- `tests/module04/test_m04_l05_baselines.py` : baselines aux horizons 7 à 90 (semaines observables k ≥ ⌈h/7⌉), aucune
  lecture après l'origine (même si transmise), zéro justifié, jour inconnu ≠ zéro, replis tracés (série, même
  produit, abstention ; jamais d'emprunt à un autre produit), ETS (jours observés minimaux, échec tracé, horizons,
  fuite), LightGBM sans `fillna(0)`, ensemble en abstention, backtest et `summarize` comptant les abstentions,
  population commune, bornage RAM des processus ETS, différentiel `eval_set` / `eval_X`, production (série en
  abstention retirée et signalée, découpage d'horizon cohérent).
- `tests/module04/test_m04_l05_intermittent.py` : Croston, SBA, TSB sur exemples calculés à la main (constante,
  intermittente, nulle, long intervalle, jours inconnus, taux changeant), historiques courts, aucune fuite.
- `tests/module04/test_m04_l06_ml.py` : stratégies d'apprentissage des promotions (`realise` inchangée, `sans_plan`
  et `mixte` ne touchent que les colonnes planifiables des lignes d'apprentissage ; inconnue refusée), réglages
  publiés (`describe()["training"]`, valeurs par défaut des anciens modèles), patience d'arrêt anticipé, graine sans
  effet sans sous-échantillonnage, totaux partiels (`forecast()`, alerte du tableau de bord), provenance des réglages
  re-qualifiés en L06 (marge toujours L07), paramètres LightGBM identiques entre code et configuration livrée,
  ancienne valeur par défaut suivie / choix de l'utilisateur conservé. Banc L06 (hors pytest) :
  `tests/performance/experiment_m04_l06.py` et `probe_m04_l06_coldstart.py`, protocole `PROTOCOLE_L06.md`.
- `tests/module04/test_m04_l07_selection.py` : moteur de sélection (candidat et référence parfaits, scores invalides,
  métrique absolue de repli, `non_evalue` explicite, égalités et ordre, tolérance, référence facultative ou inactive),
  couverture (abstention sur les cas difficiles non récompensée, abstentions partielles, replis, vérité nulle),
  routage par profil et par série (effectifs, changement de profil, sérialisation scellée et reproductible),
  simulation imbriquée sans fuite et purge d'horizon, repli entre magasins limité à l'espace, règle par défaut
  re-décidée et migration des espaces. Banc L07 (hors pytest) : `tests/performance/experiment_m04_l07.py`,
  `probe_m04_l07_thresholds.py`, protocole `PROTOCOLE_L07.md`.
- **L08** (`test_m04_l08_horizons.py`, `test_run_publishes_measured_horizon_qualification`,
  `test_hierarchical_totals_stay_within_each_space`) : ML-28 à ML-31 (xfail stricts au `31aee5e`), stratégies × horizons
  7/14/28/90 et préfixes, futur sans effet, nouveaux produits, abstention jamais 0, mois de longueurs différentes et
  périodes partielles, qualification (3 origines, 200 lignes par tranche), cohérence bottom-up, unités et devises,
  prix inconnu, anciens runs, isolation entre espaces, sonde d'abstention. Banc (hors pytest) :
  `tests/performance/experiment_m04_l08.py` (`produce`, `analyse`, `probe`), protocole `PROTOCOLE_L08.md`.
- **L09** (`test_m04_l09_uncertainty.py`) : quantiles et intervalles centraux 50 / 80 / 95 %, abstention sans
  effectif (`null` et motif), intervalles au-delà de la fenêtre d'étalonnage à `null`, agrégats étalonnés
  directement (jamais une somme de quantiles), unités et devises tracées, test jamais utilisé pour étalonner
  (ML-37), anciennes tables lisibles. Banc (hors pytest) : `tests/performance/experiment_m04_l09.py`, protocole
  `PROTOCOLE_L09.md`.
- **L10** :
  - `test_m04_l10_explain.py` : fiche explicative en JSON strict, lue dans les artefacts, lecture métier sans
    jargon, anciens runs expliqués sans recalcul, alignement sur la version des données, modèle entraîné ≠ modèle
    actif, entraînement interrompu jamais promu, promotions ignorées signalées, importance ≠ cause, abstentions
    et méthodes non déclarées qui ne sont pas des replis, intervalles non étalonnés jamais présentés, unités.
  - `test_m04_l10_defects.py` : non-régression de ML-38 à ML-40.
  - `test_m04_l10_runner.py` : runner L11 (graines finales scellées, refus sans autorisation, aucun rejeu, dossier
    de travail hors du dépôt, population commune, seuils gelés franchis un à un, mesure réelle du pic mémoire).
  - Recettes hors pytest : `tests/e2e/recette_m04_l10.py` (HTTP, API + worker persistant) et
    `tests/e2e/browser_recette_m04_l10.mjs` (Edge headless).
