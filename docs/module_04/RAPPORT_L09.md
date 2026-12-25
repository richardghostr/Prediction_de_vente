# Module 04 — Rapport du lot L09 : prévisions probabilistes et étalonnage de l'incertitude

| | |
|---|---|
| Départ | `7422106` (L08 validé avec une réserve sur les unités) |
| Protocole | `PROTOCOLE_L09.md`, committé avec les tests de reproduction avant toute mesure (`1f2d8de`) ; addendum daté |
| Implémentation | `8b1cda5` (première version), puis le commit de ce rapport : méthode retenue, banc, documents |
| Banc | `tests/performance/experiment_m04_l09.py` ; résultats bruts `benchmark/experiment_l09_intervals.json` (retenu) et `benchmark/experiment_l09_intervals_v1_tranches_additives.json` (première variante, addendum 3) |
| Données | entreprises synthétiques de développement « court », « long », « large » ; graines finales 91001-91005 **scellées** ; aucune donnée réelle |
| Recette graphique manuelle | **non réalisée** (facultative) |

## 1. Verdict

**L09 livré.** ML-06 et les six défauts reproduits par l'audit (ML-32 à ML-37) sont résolus ; leurs tests
étaient des xfail stricts au `1f2d8de` et passent désormais. Après L09, `KNOWN_DEFECTS` est vide.

- **Méthode publiée** : rapport réel / prévu par tranche, **corrigé**. C'est le résultat de la règle
  pré-enregistrée (§7) : la méthode additive ne gagne que pour 1 entreprise sur 3. Les agrégats sont étalonnés
  directement, avec la méthode additive.
- **Couverture empirique au test-dev** (modèle ré-entraîné, comme en production ; lecture seule, aucune décision
  n'en découle) :

  | Entreprise | 80 % jour | 95 % jour | Statut |
  |---|---|---|---|
  | « long » | 86,3 % | 97,3 % | 80 % au-dessus de la bande gelée [75, 85] |
  | « large » | 84,4 % | 96,0 % | dans la bande |
  | « court » | abstention | abstention | une seule origine d'étalonnage |

- **Critères finaux non déclarés** : ils seront mesurés en L11 (graines finales, référence L00 rejouée).
- **Unités** : elles sont tracées de l'import jusqu'aux totaux. Aucun total n'additionne deux unités, ni aucun
  chiffre d'affaires deux devises.

## 2. Réserve L08 sur les unités → ML-32 (partie A)

**Constat au `7422106`.**
- `ingest.normalize` détecte la colonne d'unité et de devise (anomalies `units.several`,
  `prices.several_currencies`) puis ne la publie nulle part.
- `hierarchy.aggregate` sait séparer les unités mais ne les reçoit jamais : le total entreprise, le tableau de
  bord et la répartition par magasin additionnaient des kg, des pièces et des litres.
- Reproduit par `test_ml32_import_keeps_each_series_unit_and_currency` et
  `test_ml32_forecast_total_never_adds_different_units`.

**Correction (D-M04-71).**

| Étape | Ce qui est fait |
|---|---|
| Import | `ingest._series_units` publie l'unité et la devise de chaque série, telles qu'écrites, dans `labels.json` (fichier de métadonnées de la **version**, donc restauré au retour arrière). Une devise mêlée dans une série est inconnue. |
| Ajout ou correction | `_merge_units` reprend les unités de la version active ; une unité changée entre deux imports devient inconnue. |
| Remplacement | seules les unités du dépôt sont gardées. |
| Entraînement | fige `units.json` dans le run et publie `run.json` → `units`. |
| Prévision | le service rattache les unités du **run** à l'historique ; `predict.forecast` les retire des entrées du modèle et les reporte sur les lignes et les totaux, avec un total par jour et par unité. |
| Service | ventes prévues par unité. Sans total commun, la courbe totale n'est pas tracée et un motif est affiché. La répartition est faite par magasin et par unité, le chiffre d'affaires par devise. |
| API | `unit` et `currency` facultatifs dans `Record`, `ForecastRow`, `TotalRow`. |
| Export et interface | colonnes `unite` et `devise` dans l'export, `unit` dans les lignes de l'interface. |

**Anciens espaces et anciens runs.** Leur statut est « unité inconnue », avec un motif publié :
- import antérieur à L09 ou sans colonne : les totaux supposent une seule unité ;
- modèle entraîné avant L09 : unités non enregistrées.

Aucun run ni aucune version n'est réécrit. Un nouvel import enregistre les unités ; un nouvel entraînement les
fige.

## 3. Audit de `src/models/uncertainty.py` et de son branchement (partie B)

| Risque demandé | Verdict | Preuve |
|---|---|---|
| Prévisions manquantes traitées comme zéro | **Reproduit** : `quantile` envoyait NaN vers le quantile des prévisions nulles ; `coverage` comptait ces lignes ; `tracking.per_origin` sommait NaN comme 0 ; le stock conseillé faisait `fillna(0)` | ML-33 : `test_ml33_missing_forecast_gets_no_quantile`, `test_ml33_coverage_counts_abstentions_apart` |
| Couverture biaisée par les abstentions | **Reproduit** (même cause) | ML-33 |
| Quantiles sur échantillons insuffisants | **Reproduit** : quantile des prévisions nulles estimé sur une ligne ; queue 90 % sur 20 lignes par tranche | ML-34 : `test_ml34_zero_forecast_quantile_needs_enough_rows`, `test_ml34_tail_quantile_needs_enough_rows` |
| Rapports instables près de zéro | **Reproduit** : saut entre q(0), qui vaut le quantile des zéros, et q(10⁻⁹), qui vaut 10⁻⁹ × rapport | ML-35 : `test_ml35_quantile_is_continuous_near_zero` |
| P95 confondu avec un intervalle central à 95 % | **Reproduit** : niveaux 0,1 / 0,5 / 0,9 / 0,95, couverture unilatérale seulement | ML-36 : `test_ml36_central_95_interval_is_calibrated`, `test_ml36_coverage_is_published_for_central_intervals` |
| Étalonnage sur un modèle différent du modèle ré-entraîné | **Confirmé, par conception** (résidus du modèle A appliqués au modèle B). Ce n'est pas un défaut de code mais une limite : étudiée au banc (§6) et publiée comme couverture empirique | `coverage_note`, `run.json` → `uncertainty` |
| (constat supplémentaire) Fourchette tirée du test | **Reproduit** : en abstention, `service.day_band` retombait sur `service.bands`, c'est-à-dire sur les résidus de `test_predictions.csv` ; la fourchette du total du tableau de bord aussi | ML-37 : `test_ml37_no_band_from_test_when_calibration_abstains` |
| (constat supplémentaire) Ancien run sans bloc d'étalonnage | `report.enrich_run` étalonnait sur toute la validation, sélection comprise | ML-06 : abstention motivée désormais |

## 4. Méthodes comparées et décision (parties C et D)

Décision sur le **bloc C de la validation**, avec un étalonnage sur le bloc S (antérieur). Valeurs au jour :

| Entreprise | Méthode | Couverture 50 % | 80 % | 95 % | Largeur 80 % | Pinball 0,1/0,5/0,9 |
|---|---|---|---|---|---|---|
| court (1 origine C) | multiplicative (référence) | 62,5 % | 83,9 % | 95,5 % | 6,52 | 0,662 |
| | additive | 57,1 % | 83,9 % | 98,2 % | 7,05 | 0,674 |
| long (4 origines C) | multiplicative | 57,8 % | 82,3 % | 95,4 % | 8,45 | 0,986 |
| | additive | 50,8 % | 78,3 % | 95,0 % | 8,39 | 1,006 |
| | multiplicative corrigée (publiée) | 58,6 % | 82,9 % | 95,7 % | 8,61 | 0,986 |
| large (4 origines C) | multiplicative | 59,4 % | 82,9 % | 95,9 % | 8,22 | 0,832 |
| | additive | 51,1 % | 80,0 % | 95,4 % | 8,29 | 0,850 |
| | multiplicative corrigée (publiée) | 59,6 % | 83,8 % | 96,3 % | 8,30 | 0,832 |

**Règle §7.** L'additive gagne pour « court ». Elle échoue sur la pinball pour « long » (1,0202 × référence) et
« large » (1,0216), au-dessus du seuil de 1,02. Elle n'est donc **pas retenue**, et la méthode multiplicative
corrigée est publiée.

La méthode complémentaire par tranche d'horizon **n'est pas évaluée** : les écarts de couverture 80 % entre
h 1-3 et h 4-7 valent 2,6, 0,1 et 1,5 points, sous le seuil de 5 points.

**Écart déclaré (addendum 3).** La première implémentation de la méthode corrigée reprenait la règle de
tranches de la méthode additive, au plus 5 tranches. À la semaine, cela donnait une seule tranche :
- pinball au bloc C de 1,019 pour « long », contre 0,986 pour la référence ;
- largeur 80 % hebdomadaire ×4,6 au test-dev.

La variante retenue reprend la règle de la référence (au plus 10 tranches), avec n_min(τ) lignes par tranche.
L'écart a été constaté après lecture des résultats ; les deux variantes sont publiées.

Garanties vérifiées au banc :
- quantiles finis, positifs et ordonnés après réarrangement ;
- réarrangements comptés : 0 au jour, 102 et 105 lignes à la semaine pour « long » et « large », car les
  tranches diffèrent par niveau.

## 5. Mesures au test-dev (partie F ; descriptif, aucune décision)

Méthode publiée, modèle B (ré-entraîné sur train + validation, comme en production). 13 origines × 7 jours
pour « long » et « large ».

| Entreprise | Niveau | Lignes | 50 % | 80 % | 95 % | Largeur 80 % | Largeur relative 80 % | Pinball 0,1/0,5/0,9 |
|---|---|---|---|---|---|---|---|---|
| long | jour | 3 635 | 62,8 % | 86,3 % | 97,3 % | 9,41 | 0,71 | 0,876 |
| long | semaine (série × 7 j) | 517 | 66,7 % | 86,7 % | non étalonné (157 < 200) | 34,2 | 0,37 | 2,90 |
| large | jour | 7 248 | 61,0 % | 84,4 % | 96,0 % | 8,35 | 0,64 | 0,862 |
| large | semaine | 1 030 | 61,0 % | 85,6 % | 98,3 % | 30,4 | 0,33 | 2,68 |
| court | tous | — | abstention | abstention | abstention | — | — | — |

« court » s'abstient : une seule origine d'étalonnage, motif publié. Au sens du critère gelé, cela signifie
« non satisfait, abstention publiée ».

Comparaisons au même test-dev, au jour, modèle B :

| Entreprise | Méthode | 80 % | 95 % | Pinball |
|---|---|---|---|---|
| long | référence multiplicative | 85,6 % | 95,8 % | 0,876 |
| long | additive | 82,5 % | 96,5 % | 0,880 |
| long | corrigée | 86,3 % | 97,3 % | 0,876 |
| large | référence multiplicative | 84,0 % | 94,9 % | 0,862 |
| large | additive | 81,8 % | 94,6 % | 0,875 |
| large | corrigée | 84,4 % | 96,0 % | 0,862 |

La méthode corrigée est un peu plus large que la référence : c'est la statistique d'ordre prudente. Cette
largeur couvre davantage sans réduire la pinball.

**Contrôle négatif (fuite délibérée).** Un étalonnage sur les lignes évaluées elles-mêmes donne 84,5 % et
84,2 % au niveau 80 % pour « long » et « large ». C'est la borne optimiste. Le test
`test_negative_control_detects_a_leaking_calibration` vérifie que le détecteur (vérité future modifiée) signale
un étalonnage qui lit l'avenir et ne signale pas l'étalonnage du passé.

**Dispersion par origine** (couverture 80 %, jour, modèle B) : de 83,6 % à 89,6 % pour « long », de 82,0 % à
86,4 % pour « large ». Les lignes d'une même origine sont dépendantes : l'effectif indépendant approché est de
13 origines, pas de 3 635 lignes.

**Par tranche d'horizon** (80 %) : h 1-3 / h 4-7 = 87,2 % / 85,6 % pour « long », 85,2 % / 83,8 % pour
« large ».

**Par profil** (≥ 200 lignes ; 80 % / 95 %) :

| Entreprise | Profil | 80 % | 95 % |
|---|---|---|---|
| long | régulier | 83,7 % | 97,6 % |
| long | intermittent | 89,2 % | 95,2 % |
| long | sporadique | 100 % | 100 % (ventes nulles couvertes par un quantile nul) |
| large | régulier | 80,1 % | 94,8 % |
| large | erratique | 81,5 % | 96,9 % |
| large | intermittent | 91,0 % | 97,3 % |
| large | sporadique | 100 % | 100 % |

**Agrégats** (étalonnage direct, additif, bloc C) :

| Niveau | Effectif d'étalonnage | Niveaux étalonnés | Couverture au test-dev |
|---|---|---|---|
| magasin × jour | 104 (« long ») et 107 (« large ») | 10 à 90 % | 80 % : 84,7 % et 80,2 % |
| entreprise × jour | 20 et 23 | 25 à 75 % seulement | 50 % : 61,6 % et **20,3 %** |
| entreprise sur 7 jours cumulés | 1 ou 2 valeurs | aucun | abstention |
| produit × jour | identique au niveau série (un magasin par produit dans ces jeux) | — | — |

Le 50 % entreprise de « large » sous-couvre nettement sur 23 points d'étalonnage. Ces petits effectifs sont
instables : le tableau de bord n'affiche que l'intervalle 80 %, qui est `null` à ce niveau, avec un motif.

**Seuils gelés** (indicatifs, entreprises de développement) :
- 80 % jour dans [75 %, 85 %] : « large » oui, « long » non (86,3 %, au-dessus), « court » en abstention ;
- 95 % ≥ 90 % : « long » et « large » oui ;
- pinball ≤ L00 : **non mesuré** (référence L00 rejouée en L11).

**Lecture du critère « 95 % ≥ 90 % ».** L09 le mesure sur l'intervalle **central** [q2,5, q97,5], par
analogie avec la définition gelée du 80 % ([q10, q90]). Cette lecture est à confirmer par le
propriétaire avant L11 ; le texte gelé n'est pas modifié.

## 6. Effet du ré-entraînement final

Couverture 80 %, modèle A (train seul, celui des résidus) puis modèle B (ré-entraîné), au même test-dev :

| Entreprise | Jour A | Jour B | Semaine A | Semaine B |
|---|---|---|---|---|
| long | 85,7 % | 86,3 % | 87,4 % | 86,7 % |
| large | 84,8 % | 84,4 % | 84,9 % | 85,6 % |

L'écart reste inférieur à 0,8 point. Ce n'est pas une garantie : la couverture est publiée comme **empirique**
(`coverage_note`, rapport de test, interface experte), et aucune garantie théorique n'est démontrée.

## 7. Intégration (partie G)

- `run.json` → `uncertainty` (résumé) et `units` ; `quantiles.json` version 2 (jour, semaine, agrégats, motifs).
- Rapport de test : couverture unilatérale par niveau, intervalles centraux, largeur, abstentions
  (`metrics_test.json` → `quantile_coverage`, `report.md`).
- Service :
  - fourchette 80 % de chaque série [q10, q90], `null` au-delà de la fenêtre étalonnée ;
  - quantiles de la semaine (q50, q90, q97,5 ; q95 lu pour les anciens runs) ;
  - fourchette du total étalonnée sur l'agrégat ;
  - export : médiane, 80 %, 95 %, statut, unité, devise.
- Interface :
  - « non étalonnée » à la place d'une fourchette ;
  - motif de la fourchette du total ;
  - ventes et chiffre d'affaires par unité et par devise ;
  - mention « ventes, pas demande réelle » ;
  - vue experte des intervalles centraux.
- Aucune recommandation de stock nouvelle. `stock_90` existait déjà et devient `null` si le niveau 90 %
  hebdomadaire n'est pas étalonné.

## 8. Tests et validations

- Tests L09 : `tests/module04/test_m04_l09_uncertainty.py`, 25 tests. Ils couvrent :
  - données futures modifiées sans effet (entraînement réel) ;
  - contrôle négatif ;
  - quantiles croisés ;
  - séries nulles, intermittentes et nouvelles ; historique insuffisant ; abstention partielle ;
  - unités et devises incompatibles ;
  - agrégats ;
  - reproductibilité ; isolation entre espaces ;
  - ancien run ; JSON strict ;
  - fusion des unités à l'import ;
  - horizon non étalonné.
- Tests existants adaptés aux nouveaux niveaux et à l'abstention par niveau, sans assertion affaiblie :
  - `tests/unit/test_phase2.py`, `test_uncertainty_regression.py` : 97,5 % remplace 95 % ; abstention vérifiée
    par niveau avec motif ;
  - `tests/integration/test_phase2_flow.py` : table injectée à effectif minimal abaissé, test seulement ;
  - `test_tracking_flow.py` ;
  - `test_web_api.py` : fourchette du total `null` + motif accepté ; nouvel en-tête d'export.
- Campagne locale ciblée, sur le SHA du commit de ce rapport : voir §11.
- Lint bloquant `flake8 --select=E9,F63,F7,F82` : 0.

## 9. Ressources

| Étape | Durée | Pic mémoire |
|---|---|---|
| Sonde « court » | 2,8 s | — |
| Banc « long » + « large » | 21,1 s | 286 Mio pour « long », 391 Mio pour « large » |
| Analyse | 7,6 s | — |

- Budget de 30 min largement respecté ; un seul travail lourd à la fois ; au moins 3,7 Gio libres avant chaque
  campagne.
- Journaux : `Horizon-QA/maintenance/logs/257` à `264`.
- Prévisions conservées dans `%TEMP%\horizon-qa-l09` (marqueur de propriété).

## 10. Limites et réserves

- **Couverture empirique** : sur des entreprises synthétiques, après ré-entraînement, avec des lignes
  dépendantes. Elle ne vaut pas garantie, et les critères finaux restent à mesurer en L11.
- **Petits historiques** :
  - une seule origine d'étalonnage (« court ») donne une abstention complète ;
  - le total entreprise à 80 % s'abstient faute d'effectif ;
  - le 50 % entreprise sous-couvre sur 23 points (« large »).
- **Sur-couverture de « long » au jour** (86,3 %) : l'estimateur est prudent, et l'intervalle 80 % sort de la
  bande gelée sur cette entreprise.
- **Écart déclaré** au protocole : tranches de la méthode corrigée (addendum 3).
- **Unités** : connues seulement pour les imports postérieurs à L09 et les runs entraînés ensuite. Avant :
  « unité inconnue », déclarée.
- **Recette graphique manuelle non réalisée.**
- Réserves maintenues : SEC-06, SEC-07 (bloquants pour une exposition publique), ING-16 et ING-24 (partiels).

## 11. État du registre et validations finales

`KNOWN_DEFECTS` est vide. ML-06 et ML-32 à ML-37 sont dans `RESOLVED_DEFECTS` et
`REGISTRE_DEFAUTS_ML.md`. Les décisions D-M04-68 à D-M04-72 sont dans `DECISIONS_ARCHITECTURE.md`. Le contrat
est dans `CONTRAT_PREVISION.md` §6-7.

Validations (complétées au commit) : voir la description de la PR #28.
