# Module 04 — Protocole expérimental L07 : sélection adaptative

Pré-enregistré avant toute mesure, dans le même commit que le moteur `src/forecasting/selection.py` et le banc
`tests/performance/experiment_m04_l07.py`. Une règle n'est jamais modifiée après lecture d'un résultat ; un
écart au protocole serait publié comme tel dans `RAPPORT_L07.md`.

## 1. Objet

- **ML-03.** Scores indéfinis jamais classés : ce volet est résolu par le moteur, avec des tests.
- **ML-12.** Re-décider la règle de sélection par une **simulation de la décision** sur plusieurs origines.
- **ML-01, dernier volet.** Re-décider la marge de référence héritée (25 %, décidée sur le test).
- **Sélection adaptative.** Comparer les sélections globale, par profil et par série, puis intégrer la
  meilleure seulement si son bénéfice est démontré.

## 2. Données et période

- **Entreprises de développement** (`tests/performance/m04_synth.py`, graines `DEV_SEED + k`, jamais les graines
  finales) :

  | Entreprise | Séries | Horizon de données | Origines de sélection | Statut |
  |---|---|---|---|---|
  | « long » | 40 (4 par profil) | 730 jours | 9 | principale |
  | « large » | 80 (8 par profil), `DEV_SEED + 2` | 730 jours | 9 | principale, nouvelle en L07 |
  | « court » | 16 | 160 jours | 3 | indicative |

  « large » est un second jeu de développement indépendant, ajouté pour que le routage par profil ait des
  effectifs. Il ne sert qu'au développement.
- **Prévisions.** Uniquement le bloc de **sélection** de la validation (`protocol.split_origins`), à h = 7, en
  scénario `sans_plan`.
  - Le bloc d'étalonnage n'est pas lu.
  - Test-dev et jeu final ne sont pas lus.
- **Candidats.** `naive`, `seasonal_naive`, `weekday_mean`, `ets`, `lightgbm` (réglages L06, graine 42 ;
  graine 7 pour la stabilité), et `ensemble` (moyenne de `weekday_mean`, `ets` et `lightgbm`). Croston, SBA et
  TSB restent hors catalogue (D-M04-47).
- **Prédictions L06.** Elles ne sont pas réutilisables : elles n'ont pas été conservées, et leurs candidats
  diffèrent (pas d'ensemble ni de profils). Les prévisions sont donc produites une seule fois, puis toutes les
  stratégies sont simulées sur ces prévisions, sans nouvel entraînement.

## 3. Évaluation honnête (simulation imbriquée)

Pour chaque origine de sélection k :

1. la stratégie apprend sa décision (choix global ou routage) sur les seules origines o **closes** à k, soit
   o + h ≤ k ;
2. elle l'applique à l'origine k, avec le profil L03 de chaque série calculé **à l'origine k** ;
3. une origine qui a moins de 2 origines d'apprentissage n'est pas évaluée.

Conséquences :

- « long » et « large » : origines évaluées 3 à 9 ;
- « court » : seule l'origine 3 est évaluée (indicatif).

Les stratégies sont comparées sur les lignes évaluées que toutes ont prévues. La couverture de chaque stratégie
est publiée séparément.

Le meilleur candidat choisi après coup, par série ou par série × origine, est calculé **comme diagnostic de
regret seulement**. Il n'est jamais présenté comme une performance réalisable.

## 4. Stratégies

Toutes les stratégies utilisent le moteur `selection.select`. Ses étapes :

1. scores invalides exclus ;
2. couverture : un candidat qui prévoit plus de 5 points de lignes admissibles de moins que le mieux couvrant
   n'est pas admissible ;
3. population commune des admissibles ;
4. weekly_WAPE, ou MAE si weekly_WAPE est indéfini pour tous ;
5. tolérance relative, puis le plus simple ;
6. référence facultative.

| Nom | Niveau | Politique |
|---|---|---|
| `G_ref25` | global | référence `lightgbm`, marge 25 % (règle actuelle) |
| `G_ref10`, `G_ref05` | global | référence `lightgbm`, marge 10 % ou 5 % |
| `G_m0` | global | aucune référence, tolérance 1 % |
| `G_tol0`, `G_tol3` | global | aucune référence, tolérance 0 % ou 3 % |
| `P_demande` | profil | classe L03 `demande` à l'origine ; groupe d'au moins 4 séries et 56 lignes, sinon choix global ; politique de `G_m0` |
| `S_serie` | série | série avec au moins 3 origines d'apprentissage, sinon son profil, sinon le global ; politique de `G_m0` |

Les modèles fixes (« toujours_X ») sont publiés comme repères sur les mêmes lignes.

Pas de variantes à deux dimensions de profil : la dimension `demande` est fixée **a priori**. Les seuils de
Syntetos et Boylan sont publiés, et cette dimension sépare les comportements où les modèles diffèrent le plus
(intermittence).

## 5. Règles de décision (fixées avant la mesure)

Pour toutes les règles :

- **Gain** = baisse relative du weekly_WAPE sur les lignes communes.
- **Entreprises principales** : « long » et « large ».
- **« court »** est indicative. Elle ne peut que bloquer, via une dégradation de plus de 5 %, jamais justifier.

1. **Marge de référence (ML-01, ML-12).**
   - La règle par défaut est `G_m0` : aucune préférence pour un modèle.
   - Une marge m > 0 est retenue seulement si `G_ref{m}` bat `G_m0` d'au moins 2 % sur **chacune** des deux
     entreprises principales. Si plusieurs marges passent, la plus petite est retenue.
   - Sinon, la référence est supprimée (`reference: null`, `reference_margin: 0`).
2. **Tolérance.** Elle reste à 1 %, sauf si `G_tol0` ou `G_tol3` bat `G_m0` d'au moins 2 % sur chacune des
   deux entreprises principales.
3. **Sélection adaptative.** `P_demande` ou `S_serie` est adoptée si, par rapport à la stratégie globale retenue
   par les règles 1 et 2, toutes ces conditions sont réunies :
   - gain d'au moins 2 % sur chacune des deux entreprises principales ;
   - aucun profil synthétique dégradé de plus de 10 % (profils de moins de 50 lignes exclus de ce critère,
     `toujours_nul` évalué en MAE) ;
   - abstentions non supérieures ;
   - « court » non dégradée de plus de 5 %.

   Si les deux sont adoptées, `P_demande` est préférée (plus simple, plus d'effectifs par décision), sauf si
   `S_serie` la bat elle-même d'au moins 2 % sur chacune des deux entreprises principales.
4. **Stabilité.** La stratégie retenue est rejouée avec `lightgbm` en graine 7. Les routes identiques et le
   weekly_WAPE sont publiés.
   - Si moins de 80 % des routes sont identiques, ou si l'écart de weekly_WAPE dépasse 5 %, une stratégie
     adaptative est **refusée** au profit de la stratégie globale retenue.
   - Une stratégie globale reste retenue même instable, mais l'instabilité est publiée.
5. **Intégration.**
   - Si une stratégie adaptative est adoptée, elle est intégrée (routage enregistré dans le run, même politique
     en validation, test et inférence) et son coût est mesuré.
   - Sinon, seule la stratégie globale retenue est intégrée, et le routage reste un outil de mesure.

## 6. Requalification ciblée des seuils (partie E)

Pas de recherche exhaustive. Pour chaque convention, on mesure **combien de fois elle s'applique** sur les
données de développement : lignes en repli et en abstention par candidat, classes « historique » et
« demande » aux origines.

- **Seuils de sélection** (tolérance, marge, couverture de 5 points) : requalifiés par les règles 1 et 2. Le
  seuil de couverture est conservateur, et publié avec les couvertures observées.
- **Classification L03** (seuils de Syntetos et Boylan, `min_admissible_days` 28, `young_age_days` 91) :
  - les seuils de Syntetos et Boylan viennent de la littérature et sont conservés ;
  - les conventions d'historique sont conservées si elles ne s'appliquent à aucune série évaluée ;
  - sinon, leur effet est publié, sans modification faute de contraste mesurable.
- **Repli** (7 jours observés sur 56) et **admissibilité ETS** (56 jours observés, au plus 50 % interpolés) :
  - modifiés seulement si les lignes concernées sont au moins 100 sur les entreprises principales, et qu'une
    alternative unique, fixée ici, fait mieux d'au moins 2 % sur ces lignes ;
  - alternatives fixées ici : repli à 14 jours observés ; ETS à 28 jours observés ;
  - sinon, ils restent des conventions conservatrices, déclarées « non requalifiables sur ces données ».
- **Repli entre magasins** : contrôlé par lecture du code et par un test.
  - Unités homogènes par produit dans un espace (contrat M03, erreur `unit_mixed`).
  - Un espace appartient à une organisation, et le repli ne lit que l'historique de l'espace.

## 7. Budget

- **Phase `produce`.** Un sous-processus par entreprise, l'un après l'autre, 4 fils. Budget : moins de
  10 minutes et moins de 800 Mio de RSS, avec refus de démarrer sous 1 Gio libre.
- **Phase `simulate`.** Sans entraînement, moins de 5 minutes.
- **Environnement.** Aucun Docker, aucun nouveau venv, aucune dépendance.
- **Interdits.** Pas de second passage de réglage après lecture des résultats, sauf erreur d'exécution, qui
  serait alors publiée.
