# Module 04 — Rapport du lot L08 : multi-horizons et hiérarchies

Date : 25/12/2026. Branche `feature/module-04-data-science`, PR #28 (brouillon). Point de départ : `774abf2`
(L07 validé).

**Ordre des commits :**

1. `31aee5e` : protocole pré-enregistré `PROTOCOLE_L08.md`, avec les tests qui reproduisent ML-28 à ML-31 en
   xfail strict. Il précède toute mesure.
2. `5643fcd` : corrections et banc `experiment_m04_l08.py`, commités avant l'exécution du banc.

Toutes les mesures portent sur `5643fcd`. Pendant le banc, seuls des documents ont été modifiés, jamais le code
mesuré.

**Données :**

- jeux synthétiques de **développement** uniquement, lus jusqu'à la fin de leur validation ;
- test-dev et jeu final non lus ; le jeu final reste scellé jusqu'à L11 ;
- aucune donnée réelle ou externe.

## 1. Verdict

- **ML-04 résolu.** Les horizons 7, 14, 28 et 90 sont mesurés séparément sur « long » et « large » : 4 origines
  à fenêtre complète, ré-apprentissage à chaque origine, toutes les tranches « évalué ».
  - « court » : 7, 14 et 28 mesurés ; **90 « non évalué »** (aucune origine admissible).
  - Chaque run publie désormais sa propre qualification mesurée par horizon (`run.json` → `horizons`). Elle
    n'est jamais déduite de l'horizon d'entraînement.
- **ML-09 résolu.** Les agrégats sont construits par somme des séries (bottom-up), avec des contrôles exacts.
  - Les contrôles sont vrais sur **toutes** les origines × horizons × stratégies du banc.
  - Les agrégats partiels sont déclarés : abstention, période incomplète, prix inconnu.
- **Audit de `predict.py` : quatre défauts reproduits puis corrigés.**
  - **ML-28.** Une prévision réinjectée était lue comme une vente observée.
  - **ML-29.** Les séries dont le dernier jour diffère étaient désalignées.
  - **ML-30.** Un prix inconnu comptait comme un chiffre d'affaires nul.
  - **ML-31.** Le « weekly_WAPE » était calculé sur tout l'horizon.
- **Stratégie.**
  - La récursion **corrigée** est conservée pour LightGBM au-delà de 7 jours.
  - Le modèle direct par horizon est **rejeté** par la règle D2 : il est moins bon partout sur « long » et
    « large ».
  - Références et ETS sont désormais **directs** sur tout l'horizon.
- **Sélection.** Le critère gelé (semaine h1-7) est inchangé : écart maximal de 2,8e-17 sur les 21 jeux de
  prévisions L07. La sonde D5 confirme qu'aucun candidat ne gagne en s'abstenant.

## 2. Décisions L07 enregistrées (partie A)

D-M04-60 :

- aucune préférence LightGBM ;
- sélection globale ;
- routage adaptatif gardé comme outil expérimental, non appliqué en production ;
- seuils conservateurs conservés : ETS 56 jours, repli 7 jours ;
- aucun modèle imposé pour la simulation promotionnelle (avertissement D-M04-59) ;
- étude d'un modèle de simulation distinct reportée à L10.

ML-01, ML-03 et ML-12 sont validés résolus.

## 3. Audit de `src/inference/predict.py` (parties C et F)

| Défaut | Reproduction (xfail strict au `31aee5e`) | Correction (`5643fcd`) |
|---|---|---|
| ML-28 réinjection lue comme observée | ETS s'ajustait au 2e bloc sur ses propres replis ; le naïf et le modèle global traitaient un nouveau produit comme observé au 2e bloc | `predict_path` (D-M04-61) : modèles directs en un appel ; modèles à décalages par blocs avec `observed_through` ; replis ancrés à la vraie origine |
| ML-29 dernières dates décalées | h ≤ 0 pour la série arrêtée plus tôt ; derniers jours de l'autre jamais prévus | origine commune, jours inconnus jusqu'à l'origine (D-M04-62) |
| ML-30 prix inconnu | total de chiffre d'affaires présenté complet sans le prix manquant | `null` + somme connue + nombre sans prix : prévision, API, indicateurs, séries, interface (D-M04-63) |
| ML-31 « semaine » de 28 jours | à 14 jours, des erreurs opposées des deux semaines se compensaient : weekly_WAPE 0 au lieu de 0,286 | semaines de 7 jours complètes (D-M04-64) |

**Vérifié sans défaut :**

- **Abstention jamais convertie en 0.** Une abstention réinjectée reste inconnue ; la série est retirée et
  comptée (`test_abstention_is_never_a_zero_on_long_horizons`).
- **Futur sans effet.** Changer les ventes et les prix après l'origine ne change aucune prévision, à 90 jours,
  pour `seasonal_naive`, `ets`, `lightgbm` et `ensemble`.
- **Préfixes.** La prévision à 7, 14 ou 28 jours est exactement le début de celle à 90 jours, pour les six
  stratégies (`naive`, `seasonal_naive`, `weekday_mean`, `ets`, `lightgbm`, `ensemble`).
- **Scénario.** Les variables futures restent limitées au scénario connu à l'origine : le prix est reporté, et
  la promotion vaut 0 sans plan (inchangé depuis L02).

**Effet de ML-28 mesuré (D3, diagnostic).** On compare ETS « ancien » (blocs réinjectés) à ETS direct :

- l'erreur moyenne bouge peu (+0,1 % à +1,0 %) ;
- mais l'ancien chemin **présentait comme « modèle »** des lignes qu'ETS ne pouvait pas ajuster :
  - « long » à 90 jours : 13 461 lignes « modèle » et 8 abstentions, contre 12 960 et 52 en direct ;
  - « large » à 90 jours : 27 143 contre 25 920 ;
- ce défaut porte sur l'intégrité et la traçabilité, pas sur la précision.

## 4. Métriques par horizon (parties B et D)

**Protocole.**

- Origines « long » et « large » : 2025-11-19, 2025-12-03, 2025-12-17, 2025-12-31. Origines « court » :
  2026-04-07, 2026-04-21, 2026-05-05.
- Population commune des stratégies comparées, scénario `sans_plan`, graine 42.
- La WAPE hebdomadaire porte sur des semaines de 7 jours complètes. À 90 jours, la semaine j85-90 est partielle :
  154 semaines exclues et comptées sur « long », 311 sur « large ».
- Détail complet : `benchmark/experiment_l08_horizons.json`.

**WAPE hebdomadaire par tranche, horizon 90 :**

| « long » | J1-7 | J8-14 | J15-28 | J29-90 | cumulée 90 j | mois complets |
|---|---|---|---|---|---|---|
| `gbm_recursif` (production) | 0,118 | 0,087 | 0,103 | 0,111 | 0,055 | 0,069 |
| `ensemble` | 0,115 | 0,084 | 0,102 | 0,111 | 0,056 | 0,069 |
| `ets` direct | 0,113 | 0,093 | 0,108 | 0,122 | 0,065 | 0,080 |
| `weekday_mean` (meilleure référence) | 0,124 | 0,085 | 0,111 | 0,119 | 0,070 | 0,081 |
| `gbm_direct_90` | 0,152 | 0,122 | 0,131 | 0,129 | 0,079 | 0,086 |

| « large » | J1-7 | J8-14 | J15-28 | J29-90 | cumulée 90 j | mois complets |
|---|---|---|---|---|---|---|
| `gbm_recursif` | 0,094 | 0,111 | 0,101 | 0,106 | 0,055 | 0,070 |
| `ensemble` | 0,092 | 0,108 | 0,097 | 0,105 | 0,055 | 0,070 |
| `ets` direct | 0,093 | 0,109 | 0,096 | 0,111 | 0,059 | 0,076 |
| `weekday_mean` | 0,099 | 0,114 | 0,104 | 0,113 | 0,067 | 0,079 |
| `gbm_direct_90` | 0,119 | 0,137 | 0,121 | 0,125 | 0,077 | 0,090 |

**« court », horizon 28 (indicatif) :**

| Stratégie | J1-7 | J8-14 | J15-28 |
|---|---|---|---|
| `ets` | 0,099 | 0,118 | 0,127 |
| `gbm_recursif` | 0,105 | 0,127 | 0,142 |
| `gbm_direct_28` | 0,134 | 0,124 | 0,130 |
| meilleure référence | 0,118 | 0,144 | 0,183 |

L'horizon 90 de « court » est **non évalué** : aucune origine n'a 90 jours de vérité avant la fin de validation
avec au moins 56 jours d'historique.

**Lecture.**

- La dégradation avec l'horizon est faible sur ces jeux (« long » : 0,118 → 0,111 entre J1-7 et J29-90). Les
  jeux synthétiques sont stationnaires par construction : c'est une **limite**, pas une promesse sur des données
  réelles.
- L'erreur cumulée et l'erreur mensuelle sont nettement plus basses que l'erreur hebdomadaire, par compensation
  des écarts. Elles sont publiées **séparément**, jamais à la place de l'erreur hebdomadaire.
- **D1, écart à la meilleure référence.** Aucune tranche où `gbm_recursif` ou `ensemble` fait plus de 5 % moins
  bien que la meilleure référence. Exceptions : ETS sur J8-14 de « long » (0,093 contre 0,085, +8 %), `naive`,
  et `gbm_direct_*` presque partout. Les mesures sont publiées.
- **Mois** : aux horizons 7, 14 et 28, aucun mois civil n'est entièrement couvert (origines en milieu de mois).
  La WAPE mensuelle y est `null` et les mois partiels sont comptés : par exemple, 230 sur « long » à 28 jours.

**D2, direct contre récursif.** WAPE hebdomadaire des semaines J8+ :

| | 14 j | 28 j | 90 j | J1-7 du direct |
|---|---|---|---|---|
| « long » : gain du direct | −8,5 % | −21,7 % | −20,6 % | +0,7 % à +29 % |
| « large » : gain du direct | −2,0 % | −12,1 % | −18,7 % | +6 % à +27 % |
| « court » (indicatif) | −0,3 % | +6,7 % | non évalué | +7 % à +28 % |

La règle exigeait au moins 5 % de gain sur « long » **et** « large ». Le direct est **rejeté** (D-M04-67).

## 5. Cohérence hiérarchique (partie E)

**Contrôles exacts (`hierarchy.check`).** Ils sont vrais pour chaque origine, chaque horizon et chacune des
stratégies `gbm_recursif`, `ets` et `ensemble`, sur les trois entreprises :

- Σ produits = Σ magasins = Σ séries = entreprise, chaque jour ;
- jours = semaines = mois.

**Précision agrégée (diagnostic, agrégats complets seulement), horizon 90 :**

| `gbm_recursif` | magasin/semaine | magasin/mois | entreprise/semaine | entreprise/mois |
|---|---|---|---|---|
| « long » | 0,046 (120 complets, 88 partiels) | 0,032 (24, 36) | 0,038 (24, 28) | 0,022 (5, 10) |
| « large » | 0,040 (132, 76) | 0,033 (26, 34) | 0,035 (24, 28) | 0,031 (5, 10) |

- Les agrégats partiels (série en rupture ou abstention, semaine ou mois incomplet) ne sont jamais mesurés comme
  complets.
- Les quantiles ne sont pas additionnés : les intervalles agrégés relèvent de L09.
- Unités et devises font partie de la clé d'agrégation quand elles sont transmises.

## 6. Couverture

- **Abstentions et replis** sur la population admissible, à 90 jours :
  - ETS et ensemble : 52 abstentions et 848 lignes de repli sur « long » ; 78 et 1 992 sur « large » ;
  - `gbm_recursif` : 0 abstention ;
  - « court » : aucune.
- **Seuils** : au moins 3 origines et au moins 200 lignes par tranche, atteints partout, sauf « court » à
  90 jours.
- **Sonde D5** (`benchmark/probe_l08_abstention.json`), sur les prévisions L07 de « long ». On rend LightGBM
  abstentionniste sur les séries les plus difficiles :
  - **1 série (2,5 %)** : admissible ; comparé sur la population commune, son score est identique à
    l'original ; il n'est pas retenu.
  - **4 séries (10 %)** : non admissible (couverture 90 % contre 100 %).
  - **Écart d'application** : le protocole parlait de 4 % et 12 % des séries ; avec 40 séries, cela donne 1 et
    4 séries, soit 2,5 % et 10 %. Les deux cas restent de part et d'autre de l'écart de 5 points.

## 7. Coûts (partie G)

- **Banc** : 656 s au total, sous le budget de 45 min, une entreprise à la fois.
  - Pic mémoire par sous-processus : 779 Mio (« long »), 1 257 Mio (« large »), 201 Mio (« court »).
  - 41 apprentissages LightGBM.
  - Apprentissage pour les 4 origines de « long » : récursif à 7 jours 14 s ; direct 14 j 23 s, 28 j 33 s,
    90 j 73 s.
  - ETS direct 14 s contre 164 s par blocs (ancien chemin) sur « long » : la correction est **aussi** 10 fois
    plus rapide.
- **Production** : la qualification des horizons à l'entraînement ajoute des prévisions de validation (sans
  apprentissage) pour 14, 28 et 90 jours, quand au moins 3 origines ont une fenêtre complète.

## 8. Tests et validations

- **Lint bloquant** `flake8 src tests --select=E9,F63,F7,F82` : 0.
- **`tests/module04 tests/integration tests/unit`** sur l'arbre final : **727 réussis, 9 ignorés, 0 échec**
  (journal QA 256).
- **`tests/module03`** : 1 005 réussis.
- **Nouveaux tests** :
  - `tests/module04/test_m04_l08_horizons.py` (32) :
    - ML-28 à ML-31 ;
    - stratégies × horizons et préfixes ;
    - futur sans effet ;
    - nouveaux produits ;
    - abstention ;
    - mois de longueurs différentes et périodes partielles ;
    - qualification et fenêtres ;
    - hiérarchie, unités, prix inconnu ;
    - anciens runs ;
    - sonde d'abstention à horizon 28 ;
  - `test_run_publishes_measured_horizon_qualification` ;
  - `test_hierarchical_totals_stay_within_each_space` (deux espaces).
- **Test modifié** : `test_forecast_beyond_horizon_is_recursive_and_flagged`. L'avertissement disait
  « récursive » pour tous les modèles, ce qui était faux pour un modèle direct. Le test vérifie maintenant la
  stratégie réelle du modèle chargé.
- **Suite complète** : par la CI de la PR #28.
- **Recette graphique** : non réalisée (facultative). L'affichage « CA partiel » est couvert par le code et les
  tests de service, pas par une observation à l'écran.

## 9. Limites

- Jeux synthétiques stationnaires ; origines en fin d'année, toutes le même jour de semaine ; fenêtres de 90 jours
  qui se recouvrent (pas de significativité revendiquée).
- Une seule graine LightGBM (42). La stabilité entre graines a été mesurée en L06, à h = 7.
- La qualification de chaque run s'appuie sur ses origines de validation. Avec une validation de 91 jours, une
  seule origine a une fenêtre de 90 jours : l'horizon 90 sera **« non évalué »** dans un run ordinaire, ce qui
  est voulu.
- **Unités** : le chemin de prévision ne reçoit pas de colonne `unit`. L'import bloque les unités mélangées au
  sein d'une série, mais des unités différentes **entre** séries restent additionnées dans les totaux quantité.
  Elles sont signalées à l'import (`units.several`). La transmission de l'unité jusqu'aux agrégats reste à faire
  (réserve).
- Les intervalles agrégés ne sont pas publiés (L09). ML-06 reste ouvert (L09).

## 10. État du registre

- Résolus en L08 : ML-04, ML-09, ML-28, ML-29, ML-30, ML-31.
- Reste ouvert : **ML-06** (L09).
- Réserves maintenues : SEC-06 et SEC-07, aucune exposition publique.
