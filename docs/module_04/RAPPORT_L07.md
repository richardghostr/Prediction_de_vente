# Module 04 — Rapport du lot L07 : sélection adaptative

Date : 25/12/2026. Branche `feature/module-04-data-science`, PR #28 (brouillon). Point de départ : `31e1631`
(L06 validé).

Le protocole a été pré-enregistré **avant toute mesure** (`PROTOCOLE_L07.md`), dans le même commit que le
moteur, le banc et les tests (`19428a0`). Toutes les mesures portent sur ce commit, avec un arbre source propre
(`src_modified: []`).

Données : jeux synthétiques de **développement** uniquement, et bloc de **sélection** de la validation seulement :

- le bloc d'étalonnage, test-dev et le jeu final ne sont pas lus ;
- aucune donnée réelle ou externe n'est utilisée.

## 1. Verdict

- **ML-03 résolu.** Un score absent, NaN, infini, négatif ou non numérique n'est jamais classé.
  - La métrique absolue (MAE) prend le relais quand weekly_WAPE est indéfini pour tous les candidats, par
    exemple une vérité entièrement nulle.
  - Si aucun score n'est défini, le statut est `non_evalue` : le modèle le plus simple est retenu **par prudence**,
    et la raison le dit.
- **ML-12 et dernier volet de ML-01 résolus.** La marge de référence de 25 % en faveur de LightGBM est re-décidée
  par simulation de la décision sur des origines distinctes.
  - Elle n'apporte **rien** sur les historiques longs : marges de 5, 10 et 25 % identiques à l'absence de
    référence.
  - Elle garde LightGBM sur l'historique court alors qu'il y est 48 % moins bon (indicatif).
  - **La référence est supprimée** : aucun modèle n'est privilégié.
- **Sélection adaptative non adoptée.**
  - Le routage par profil gagne seulement 0,4 % et 0,3 %, sous le seuil de 2 % fixé d'avance, et il est instable
    selon la graine de LightGBM.
  - Le routage par série est moins bon (+6 à +8 %).
  - La **meilleure stratégie globale démontrée** est conservée et intégrée. Le moteur de routage reste
    disponible et testé, comme outil de mesure.
- **Seuils.** ETS reste à 56 jours observés (résultat mixte). Le repli à 7 jours ne s'applique à aucune ligne
  des données de développement. Ce sont des conventions conservatrices, publiées.

## 2. Décisions L06 appliquées (partie A)

- `min_child_samples: 300` validé comme réglage retenu sur le développement. Les autres décisions L06 sont
  conservées.
- ML-11 est résolu en développement seulement.
- « court » reste indicative : elle ne peut que bloquer une décision, jamais la justifier (protocole §5).
- LightGBM n'est jamais présumé meilleur : la suppression de la référence découle directement de cette consigne
  et de la mesure.
- Aucun tuning L06 n'a été relancé.

## 3. Moteur de sélection (`src/forecasting/selection.py`, version 1)

Une décision suit toujours les mêmes étapes, publiées dans `selection.json`. Il n'y a **aucun score
composite** :

1. **Validité.** Les scores invalides sont exclus, avec leur motif.
2. **Admissibilité par la couverture.** Un candidat qui prévoit plus de 5 points de lignes admissibles de moins
   que le mieux couvrant n'est pas admissible. Il ne peut donc pas gagner en s'abstenant sur les cas difficiles.
3. **Population commune des candidats admissibles.** Un candidat non admissible ne réduit pas la population
   des autres.
   - Audit de `_common_rows` : avant L07, l'intersection portait sur **tous** les candidats. Un candidat qui
     s'abstenait beaucoup réduisait donc la population de tous, et pouvait gagner sur les cas faciles.
4. **Métrique.** weekly_WAPE ; MAE si weekly_WAPE est indéfini pour tous ; sinon `non_evalue`.
5. **Départage.** Les candidats à moins de 1 % (relatif) du meilleur sont équivalents, et le plus simple est
   retenu. En cas d'égalité stricte, l'ordre de complexité puis l'ordre alphabétique départagent ; la décision
   ne dépend pas de l'ordre d'entrée (testé).
6. **Référence facultative.** Toujours prise en charge par configuration, mais désactivée par défaut.

**Couverture publiée par candidat** (`validation_metrics.json`) :

- lignes à vérité connue, lignes prévues et abstentions ;
- abstentions **partielles** au sein d'une même série × origine ;
- lignes en repli, et méthodes de repli ;
- admissibilité.

Les avertissements sur les totaux partiels (L06) sont inchangés.

**Routage par profil et par série.**

- Chaque série est rangée selon sa classe L03 `demande`, calculée **à l'origine de chaque ligne**.
- Un groupe d'au moins 4 séries et 56 lignes reçoit sa propre décision ; sinon, le choix global s'applique,
  avec un motif publié.
- Une série d'au moins 3 origines peut recevoir sa propre décision.
- Le routage est un document JSON déterministe et scellé (empreinte SHA-256, vérification `verify`).
- Pour chaque groupe, il dit le modèle, les alternatives et la raison.
- `nested` simule la décision : à chaque origine k, elle apprend sur les seules origines closes (o + h ≤ k).

## 4. Stratégies comparées (simulation imbriquée)

**Ce qui est évalué.**

- Les origines de sélection 3 à 9 pour « long » (40 séries) et « large » (80 séries), et seulement l'origine 3
  pour « court » (16 séries).
- Chaque origine est évaluée avec une décision apprise **avant** elle.
- Toutes les stratégies sont comparées sur les mêmes lignes communes : 1 953 lignes (long), 3 911 (large),
  112 (court).
- Aucune stratégie ne s'est abstenue.

### 4.1 weekly_WAPE réalisé (biais entre parenthèses)

| Stratégie | long | large | court (indicatif) |
|---|---|---|---|
| `G_ref25` (règle héritée, marge 25 %) | 0,1017 (+0,3 %) | 0,0968 (−0,8 %) | **0,1747 (−13,7 %)** |
| `G_ref10`, `G_ref05` | 0,1017 | 0,0968 | 0,1181 |
| **`G_m0` (aucune référence, tolérance 1 %)** | **0,1017 (+0,3 %)** | **0,0968 (−0,8 %)** | **0,1181 (−5,7 %)** |
| `G_tol0` / `G_tol3` | 0,1017 / 0,1017 | 0,0976 / 0,0975 | 0,1181 |
| `P_demande` (par profil) | 0,1013 (−0,3 %) | 0,0965 (−1,1 %) | 0,1208 |
| `S_serie` (par série) | 0,1099 (−1,5 %) | 0,1026 (−1,0 %) | 0,1208 |
| repère : toujours `lightgbm` | 0,1017 | 0,0968 | 0,1747 |
| repère : toujours `ets` | 0,1039 | 0,0975 | 0,1181 |
| repère : toujours `ensemble` | 0,1029 | 0,0961 | 0,1352 |
| *diagnostic : meilleur candidat après coup, par série* | *0,0937* | *0,0886* | *0,0651* |
| *diagnostic : meilleur candidat après coup, par série × origine* | *0,0595* | *0,0538* | *0,0651* |

Les lignes en italique sont des **diagnostics de regret**, calculés après coup : ce ne sont **pas** des
performances réalisables. Regret de `G_m0` par rapport au meilleur candidat par série :

- long : 0,0080 ;
- large : 0,0082 ;
- court : 0,0530.

Choix effectivement faits par `G_m0` :

- long et large : `lightgbm` aux 7 origines ;
- court : `ets`.

### 4.2 Application des règles pré-enregistrées

1. **Marge (ML-01, ML-12).** Gain de `G_ref{25,10,05}` sur `G_m0` : 0 % sur long et sur large, donc la référence
   est supprimée. Sur « court », la marge de 25 % dégrade le weekly_WAPE de 48 % (0,1747 contre 0,1181) : c'est
   exactement le défaut ML-12.
2. **Tolérance.** `G_tol0` et `G_tol3` ne font pas mieux (0 % sur long ; +0,8 % et +0,7 % sur large). La
   tolérance reste à 1 %.
3. **Sélection adaptative.**
   - `P_demande` gagne +0,4 % (long) et +0,3 % (large), sous les 2 % exigés. Elle dégrade aussi `faible_volume`
     de +13,6 % sur long, et « court » de +2,3 %. **Non adoptée.**
   - `S_serie` est moins bonne de 8 % (long) et 6 % (large). **Non adoptée.**
4. **Stabilité (graine 7 de LightGBM).**
   - `G_m0` : 100 % de routes identiques ; weekly_WAPE 0,1020 (long), 0,0955 (large).
   - `P_demande` : 66 % (long) et 88 % (large) de routes identiques. Elle aurait de toute façon été refusée
     (seuil de 80 %).
   - `S_serie` : 82 % et 81 %.
5. **Intégration.** La stratégie globale `G_m0` est déjà le chemin de l'entraînement (`train.select_model` →
   moteur), en validation, en test (même modèle) et en inférence.
   - Aucun routage n'est enregistré dans les runs : aucun coût supplémentaire de modèles chargés.
   - Les runs écrits avant L07 restent lisibles, car `selection.json` garde ses clés.

### 4.3 Par profil synthétique, entreprise longue (weekly_WAPE ; `toujours_nul` en MAE)

| Profil | `G_m0` | `P_demande` | `S_serie` | toujours `ets` | toujours `ensemble` |
|---|---|---|---|---|---|
| stable | 0,0619 | 0,0597 | 0,0670 | **0,0582** | 0,0599 |
| saison_tendance | **0,0878** | 0,0901 | 0,0912 | 0,0988 | 0,0930 |
| promotions | **0,1303** | 0,1346 | 0,1639 | 0,1324 | 0,1386 |
| intermittent | 0,7269 | 0,7074 | 0,8664 | **0,6404** | 0,6750 |
| faible_volume | 0,4171 | 0,4740 | 0,4686 | 0,4088 | **0,3954** |
| nouveau_produit | **0,1034** | 0,1073 | 0,1185 | 0,1089 | 0,1062 |
| rupture_regime | 0,1055 | 0,1018 | 0,1081 | 0,1037 | **0,0957** |
| ruptures_stock | 0,0532 | **0,0519** | 0,0546 | 0,0555 | 0,0533 |
| aberrations | 0,2169 | **0,2165** | 0,2181 | 0,2402 | 0,2382 |
| toujours_nul (MAE) | 0,0258 | **0,0** | **0,0** | **0,0** | 0,0086 |

Lecture :

- **Intermittence.** ETS est le meilleur modèle fixe sur l'intermittence (0,640 contre 0,727 pour la stratégie
  globale). Le routage par profil n'en capte qu'une partie (0,707), car les classes L03 à l'origine ne
  coïncident pas exactement avec les profils générés.
- **Séries entièrement nulles.** La stratégie globale (LightGBM) prévoit de petites quantités sur les séries
  entièrement nulles (MAE 0,026) ; les modèles statistiques prévoient 0.
- **Gain global.** Ces écarts par profil se compensent au niveau global, d'où des gains de 0,3 à 0,4 % : ils ne
  justifient pas la complexité ni l'instabilité du routage.
- Effectifs par profil : 196 lignes (long), 392 (large), 28 (court). Détail complet, y compris « large » et
  « court » : `benchmark/experiment_l07_selection.json`.

### 4.4 Conséquence produit : simulation de promotions (D-M04-59)

La CI de `0a352db` a révélé une conséquence de la suppression de la référence
(`test_series_detail_and_simulation`). Sur le panel de test, ETS est désormais retenu, parce qu'il est meilleur.

**Le problème.** ETS ne lit pas les variables planifiées : un plan promotionnel simulé ne changeait pas la
prévision, et rien ne le signalait.

**La correction.**

- Chaque modèle déclare `uses_planned_variables`.
- La simulation publie `plan_used`.
- Si le modèle retenu ignore le plan, un avertissement explicite s'affiche dans l'API et dans l'interface.
- Aucun modèle n'est imposé pour rendre la simulation possible.

**Tests.**

- `test_models_declare_whether_they_read_planned_variables` ;
- `test_series_detail_and_simulation` : effet du plan si `plan_used`, sinon prévision inchangée **et**
  avertissement.

**Limite.** Une entreprise dont le modèle retenu est statistique ne peut plus simuler l'effet d'une promotion
tant qu'un modèle qui lit le plan n'est pas retenu. C'est le prix d'une sélection sans préférence, à arbitrer par
le propriétaire (par exemple, un réglage explicite par espace).

## 5. Requalification ciblée des seuils (partie E)

Sonde : `probe_m04_l07_thresholds.py`, journal 251, `benchmark/probe_l07_thresholds.json`.

| Convention | Application mesurée | Décision |
|---|---|---|
| ETS : au moins 56 jours observés, au plus 50 % interpolés | 119 lignes (long) et 203 (large), toutes de profil `nouveau_produit`, repli sur la naïve saisonnière tracé | ETS à 28 jours, alternative unique fixée d'avance : long 0,0906 → 0,0948 (**+4,6 %**), large 0,1245 → 0,1049 (−15,7 %). La règle exige un gain sur chaque entreprise : **56 jours conservé**. Résultat mixte publié (en WAPE journalier, 28 jours fait mieux sur les deux). |
| Repli : 7 jours observés sur 56 | 0 ligne en repli « historique de la série » sur un niveau de 7 à 13 jours, pour tous les candidats | **Non requalifiable** sur ces données : convention conservatrice conservée. |
| Classification L03 | Seuils `demande` de Syntetos et Boylan (littérature) | **Conservés.** |
| Historique (28 jours admissibles, 91 jours « jeune ») | « insuffisant » : 3 série-origines (long), 2 (large) ; « jeune » : 31 et 65 | **Conservés** : trop peu de lignes concernées pour un contraste mesurable. |
| Tolérance de sélection (1 %) | règle 2 | **Conservée.** |
| Marge de référence (25 %) | règle 1 | **Supprimée.** |
| Couverture (5 points) | aucun candidat sous 100 % de couverture sur les données de développement (replis tracés, sans abstention) | Conservée comme garde-fou **conservateur**. Elle n'a pas été mise à l'épreuve sur ces données ; ses tests unitaires la démontrent. |
| Repli entre magasins | contrat M03 : une seule unité par produit dans un espace (erreur bloquante `unit_mixed`) ; un espace appartient à une organisation ; le repli ne lit que l'historique passé en argument | Vérifié par lecture du code et par `test_cross_store_fallback_reads_only_the_given_space`. |

## 6. Coûts

| Élément | Mesure |
|---|---|
| Production des prévisions (journal 249) | long 41,5 s, large 32,0 s, court 7,2 s ; pic RSS 281 / 364 / 192 Mio |
| ETS (backtest) | 30,6 s (long, séquentiel), 14,9 s (large, processus parallèles bornés) |
| LightGBM (apprentissage) | 3,8 s (long), 5,8 s (large) |
| Profils L03 aux 9 origines | 0,9 s (long), 1,7 s (large) |
| Simulation (journal 250, sans entraînement) | 32 s (long), 54 s (large), 1 s (court) ; pic RSS 99 Mio |
| Coût d'une décision | globale : 0,4 s pour 7 origines simulées ; par profil : 1,9 s ; par série : 12,8 à 22,4 s |
| Sonde des seuils (journal 251) | ETS à 28 jours sur long et large, pic RSS 184 Mio |
| Coût du routage en production | **nul** : routage non intégré ; un seul modèle chargé, comme avant |

**Exécution.**

- Un seul traitement lourd à la fois. Pas de Docker, pas de nouvel environnement virtuel, pas de dépendance.
- Dossier temporaire QA marqué `.horizon-owner.json`.
- Un incident d'exécution s'est produit, sans aucun résultat lu. Au premier lancement (journal 248),
  l'ensemble a échoué faute de deux colonnes de traçabilité du repli dans les prévisions conservées. La liste
  des colonnes a été corrigée, puis la production a été relancée (journal 249).

## 7. Preuves (tests)

**`tests/module04/test_m04_l07_selection.py` (29 tests)** :

- candidat parfait et référence parfaite ;
- scores invalides : NaN, infini, négatif, absent, texte, booléen ;
- tout indéfini → MAE ; puis `non_evalue` explicite ;
- égalités et ordre d'entrée ; tolérance ; référence facultative ou inactive ;
- abstention sur les cas difficiles → non admissible ;
- abstentions partielles et replis comptés ;
- vérité entièrement nulle ;
- routage par profil, petit groupe → global, changement de profil, routage par série et effectifs ;
- sérialisation reproductible et scellée ;
- simulation imbriquée sans fuite (la vérité de l'origine évaluée ne change aucune décision) et purge
  d'horizon ;
- repli entre magasins limité à l'espace ;
- clés historiques de `selection.json` ;
- règle par défaut re-décidée ;
- ancienne règle suivie par les espaces non modifiés, règle de l'utilisateur conservée ;
- déclaration de l'usage des variables planifiées par modèle (D-M04-59).

**Registre.**

- ML-03 : xfail strict levé (tests du L00 réussis).
- ML-01 : xfail strict `test_no_inherited_setting_decided_on_test` levé (réussi).
- ML-12 : preuve « banc », résolu par la simulation.
- `tests/unit/test_models_eval.py` : la valeur par défaut testée passe à « aucune référence » (décision
  D-M04-55) ; le mécanisme de référence reste testé.

**Exécutions locales et CI.** Les commandes et résultats exacts sont dans la description de la PR #28.

## 8. Limites

- **Données.** Toutes les conclusions portent sur des données synthétiques de développement :
  - 7 origines évaluées sur « long » et « large » ;
  - une seule sur « court », donc indicative.
  Aucune performance sur le jeu final n'est affirmée (L11).
- **Ce que la simulation ne montre pas.** La sélection adaptative n'apporte pas de gain démontrable **sur ces
  données**. Cela ne prouve pas qu'elle serait inutile sur des données réelles, avec des profils plus contrastés
  ou plus d'historique ; le moteur reste disponible pour une ré-évaluation.
- **Modèles statistiques sous-exploités.** ETS reste nettement meilleur sur l'intermittence. Le gain potentiel
  par série mesuré après coup (regret ≈ 0,008) n'est **pas atteignable** avec les effectifs actuels : le routage
  par série dégrade le résultat.
- **Garde-fou de couverture non éprouvé.** Le seuil de 5 points n'a pas été mis à l'épreuve sur ces données,
  faute d'abstentions.
- **Hors périmètre.**
  - Horizons > 7 : ML-04, L08.
  - Étalonnage des intervalles : ML-06, L09.
- **Réserves maintenues.** SEC-06 et SEC-07. La recette graphique manuelle n'est pas réalisée (facultative).
- **Rien d'autre n'a été fait.** L08 n'est pas commencé ; aucune fusion ; aucun déploiement.
