# Module 04 — Rapport du lot L03 (vérifications L02 et profilage des séries)

Date : 25/12/2026. Branche `feature/module-04-data-science`, depuis `2d5feb1` (L02 validé conditionnellement).
Données exclusivement synthétiques (entreprises M04, graine de développement ; jeu final non rouvert, L00 non
relancé). Commits : `7c192a4` (tests avant correction), `7dedc05` (corrections ML-16 à 19), `c6bab0b`
(profilage), puis benchmark et ce rapport.

## 1. Verdict

**L03 livré, en attente de validation — GO conditionnel.**
- Les quatre vérifications ciblées de L02 ont reproduit **quatre défauts réels**, ML-16 à ML-19. Ils sont
  corrigés, et prouvés par des tests stricts écrits avant la correction.
- Le profilage des séries est implémenté, publié par chaque run, testé et mesuré.
- **ML-01 reste partiel** : la requalification des réglages hérités est prévue en L06 et L07.
- Aucun réglage lourd n'a été fait ; aucun modèle n'est choisi selon le profil.

Conditions de validation :
- les seuils conventionnels (§4.2) restent à requalifier en L07 ;
- les confusions documentées au §5 sont acceptées comme limites descriptives.

## 2. Vérifications ciblées de L02 (partie A)

| Vérification | Résultat avant correction (`7c192a4`) | Correction (`7dedc05`) |
|---|---|---|
| Dates cibles de sélection et d'étalonnage, horizon > pas | **défaut ML-16** : horizon 14 et pas de 7 jours, des jours cibles sont communs aux deux blocs | origines d'étalonnage purgées (`< max(sélection) + horizon`), publiées dans `purged_origins` ; garde `check_disjoint` sur les dates cibles (D-M04-25) |
| Nouveaux produits ou magasins | **défaut ML-17** : une série apparue après l'origine est prévue et notée | une série est évaluée seulement si elle est connue à l'origine ; ses lignes sont comptées dans `series_unknown_at_origin_rows` (D-M04-26) |
| Versions successives d'un plan | **défaut ML-18** : le résultat dépend de l'ordre des lignes, et des versions contradictoires de même date sont acceptées | le dernier `known_since` ≤ origine l'emporte, quel que soit l'ordre ; les versions contradictoires sont refusées (D-M04-27) |
| Covariables abusives | **défaut ML-19** : stock, cible, retours et statut acceptés dans `known_future` ; le scénario oracle transmettait alors leur valeur future | refus au chargement de la configuration et dans `future_frame` (D-M04-28) |

Avant correction : 10 échecs, tous des `AssertionError`, pour 3 réussites. Après correction : 13 réussites.

## 3. Architecture du profilage

`src/forecasting/profile.py`, version 1, sans nouvelle dépendance (numpy, pandas) :

- `profile_series(dates, y, status, origin)` calcule le profil d'une série. `profile_panel(...)` traite
  toutes les séries d'un espace.
- **Origine stricte.** Seules les lignes ≤ origine sont lues. Le calendrier va de la première date à
  l'origine, et un jour absent du fichier compte comme inconnu.
- **Entrée.** La sortie de la couche cible L01 : la cible vaut NaN hors du masque d'apprentissage, et le
  `day_status` M03 est conservé. Un jour inconnu, fermé, en rupture, invalide ou imputé n'est **jamais** un
  zéro observé ; les jours vrais sont les jours admissibles et non imputés.
- **Trois volets distincts par série.**
  - `statistique` : propriétés observées.
  - `qualite` : couverture et jours par statut.
  - `metier` : exclusion décidée par l'utilisateur.
- **Classes multidimensionnelles**, chacune pouvant être indéterminée avec un motif. Les dimensions sont :
  historique, demande, saisonnalité hebdomadaire, saisonnalité annuelle, tendance, régime, activité,
  anomalies.
- **Sérialisation.** Toute valeur indéfinie est `null` avec un motif ; JSON strict.
- **Versionnement.** Le document publie sa version, l'empreinte SHA-256 des seuils, l'origine et l'empreinte
  de la politique de cible.
- **Exclusions et identifiants.** Les séries exclues sont listées à part et ne sont pas profilées. Les
  identifiants doivent être du texte : une colonne numérique est refusée, car elle perdrait les zéros
  initiaux.
- **Publication.** `run_training` écrit `series_profiles.json`, avec pour origine la fin de la validation.
  Le document précise qu'aucune sélection de modèle n'en découle (L07).

## 4. Indicateurs, seuils et références

### 4.1 Indicateurs

| Volet | Indicateurs |
|---|---|
| historique | âge, première et dernière date observées, jours admissibles |
| demande | fréquence de vente, part des zéros vrais, ADI, CV² (tailles non nulles), niveau moyen, niveau récent (28 j), médiane positive |
| saisonnalité | force hebdomadaire F_S (moyenne mobile centrée sur 7 jours, au moins 6 valeurs par jour de semaine) ; autocorrélation à 52 semaines des moyennes hebdomadaires |
| tendance | pente de Theil-Sen et Mann-Kendall sur les 26 dernières semaines, avec la variation relative |
| régime | une rupture de niveau par minimum des carrés, t de Welch, rapport des niveaux, semaine de rupture |
| anomalies | z modifié (médiane, MAD) sur log(1+q), écart à la médiane du même jour de semaine, garde de magnitude |
| activité | jours depuis la dernière vente, comparés à max(28 j, 5 × ADI) |
| qualité | jours calendaires, admissibles, observés, couverture, effectifs par statut, exclus par la politique |

### 4.2 Seuils

Les seuils sont publiés dans chaque document et couverts par son empreinte. Leur origine est l'une de deux :
- **littérature** : ADI 1,32 et CV² 0,49 (Syntetos, Boylan & Croston 2005) ; deux cycles complets exigés
  pour une saisonnalité (Hyndman & Kostenko 2007), soit 104 semaines pour la saisonnalité annuelle ;
  z modifié 3,5 (Iglewicz & Hoaglin 1993) ;
- **conventions**, à requalifier en L07 :
  - 28 jours admissibles minimum, et « jeune » avant 91 jours ;
  - 5 jours de vente pour ADI et CV² (repris de `src/data/demand.py`) ;
  - F_S 0,2 et 0,5 ; ACF annuelle 0,3 ;
  - tendance : 26 semaines dont au moins 20 valides, |z| 1,96 et variation d'au moins 10 % ;
  - régime : segments d'au moins 8 semaines, |t| 4 et rapport 1,5 ;
  - anomalies : garde de max(5 unités, médiane) ;
  - récence : 28 jours.

Les références complètes figurent dans l'en-tête du module :
- Wang, Smith & Hyndman 2006 et FPP3 §4.3 pour F_S ;
- Sen 1968 et Mann-Kendall pour la tendance ;
- Hamed & Rao 1998 pour l'effet de l'autocorrélation ;
- Scott & Knott 1974 et Killick et al. 2012 pour la rupture.

Conditions minimales : sous chaque seuil, la classe vaut « indéterminé » (ou « non identifiable » pour la
saisonnalité annuelle), avec un motif. **Moins de 28 jours admissibles donne un historique insuffisant**,
jamais une classe de demande forcée.

## 5. Profils détectés (jeu de développement, 4 séries par profil)

Origine : fin de la validation (31/03/2026). La dernière colonne utilise la fin des données (30/06/2026),
seule origine qui couvre deux années complètes.

| Profil synthétique | Demande | Hebdo. | Régime / tendance | Anomalies | Annuelle (fin des données) |
|---|---|---|---|---|---|
| stable | régulier 4/4 | marquée 4/4 | aucun ; sans tendance nette 4/4 | aucune | non détectée 4/4 |
| saison_tendance | régulier 4/4 | modérée | hausse 3/4 | aucune | **présente 4/4** |
| intermittent | intermittent 4/4 | faible | aucun | aucune | non détectée 3/4, **présente 1/4** |
| faible_volume | intermittent 4/4 | faible | aucun | aucune (1 jour sur une série avec 2 séries par profil) | non détectée 4/4 |
| rupture_regime | régulier 4/4 | modérée | **hausse de niveau 4/4** | aucune | non détectée 4/4 |
| ruptures_stock | régulier 4/4, jours de rupture > 0 4/4, jamais comptés comme zéros | modérée | aucun | aucune | non identifiable 3/4 (semaines censurées) |
| promotions | régulier 4/4 | modérée | aucun | **présentes 1/4** (doublement promotionnel) | non détectée 4/4 |
| nouveau_produit | à la fin du train : **insuffisant 2/4, jeune 2/4** ; à la fin de la validation : établi | — | indéterminé | aucune | non identifiable |
| toujours_nul | aucune vente observée 4/4 ; « jamais vendue sur l'historique » | indéterminée (variance nulle) | tendance indéterminée | indéterminées | non identifiable |
| aberrations | erratique 4/4 | faible | aucun | **présentes 4/4** (3 jours chacune) | non détectée 4/4 |

Confusions constatées, documentées et non corrigées (pas de réglage en L03) :
- **Saisonnalité annuelle et tendance.** Sur moins de deux ans, la tendance sur 26 semaines reflète la phase
  du cycle annuel. Sur saison_tendance, on lit « baisse » 4/4 à la fin du train (juillet à décembre).
- **Saisonnalité annuelle et régime.** À la fin des données, saison_tendance montre une « hausse de niveau »
  4/4.
- **Faux positif intermittent.** Une série intermittente est détectée avec une saisonnalité annuelle
  « présente » (ACF > 0,3 sur des moyennes hebdomadaires très bruitées).
- **Promotions.** Le profil ne lit pas les promotions : un doublement promotionnel peut apparaître comme une
  anomalie.

Ces classes décrivent la série sans la qualifier pour un modèle. L07 les requalifiera sur la validation.

## 6. Garanties et preuves anti-fuite

`tests/module04/test_m04_l03_profile.py` : 18 tests (paramètres compris), tous réussis.
- **Futur modifié.** Ventes multipliées, statuts rendus inconnus, nouvelle série ajoutée après l'origine :
  le profil à l'origine antérieure est **identique**.
- **Reproductibilité.** Le document est identique après mélange des lignes ; empreinte et version stables.
- **Série entièrement nulle.** Aucun avertissement ni erreur numérique sous `np.errstate(all="raise")` avec
  les avertissements traités comme erreurs. ADI, CV² et F_S valent `null` avec un motif ; JSON strict.
- **Intermittente contre incomplète.**
  - Une série intermittente complète est classée intermittente, couverture 1.
  - Une série vendue chaque jour connu mais inconnue 70 % du temps est classée **régulière**, avec une
    couverture < 0,4 et 0 zéro vrai.
- **Jeune et insuffisante.** 20 jours donnent un historique insuffisant (demande et activité
  indéterminées) ; 60 jours donnent « jeune » ; 200 jours donnent « établi ».
- **Statuts non observés.** Inconnu, fermé, rupture, invalide et imputé, 2 jours chacun : 0 zéro vrai,
  chaque statut compté.
- **Politique L01.** Testé avec `exclude` et `train_only`, via `load_sales` :
  - la série exclue (S2/P2) est listée dans `excluded` et n'est pas profilée ;
  - les jours imputés, en rupture et fermés sont comptés à part ;
  - les zéros vrais ne changent pas ;
  - l'empreinte de politique est celle du run.
- **Identifiants.** « 007 », « 0042 », « 00 » et « Épicerie-東京 » sont conservés. Des identifiants
  numériques sont refusés.
- **Aucun mélange.** Le profil d'un espace est identique, profilé seul ou avec un autre espace. Le profil
  est calculé série par série ; le moteur traite un seul espace par run.
- **Aucune modification.** Le DataFrame d'entrée est inchangé ; aucun dataset M03 n'est écrit (le profil
  est un artefact du run).
- **Activité.** Une série arrêtée depuis 60 jours est classée « sans vente récente ». Le mot « abandon »
  n'apparaît nulle part.
- **Publication.** `run_training` produit `series_profiles.json` : JSON strict, origine = fin de validation,
  mêmes séries et même empreinte de politique que `run.json`.

## 7. Tests

Résultats au commit `c6bab0b` (Windows, Python 3.14.1) :

- **`tests/module04`** : **119 réussis, 7 xfail**. Les xfail sont les défauts connus du registre (ML-01,
  ML-03, ML-04, ML-05 ×2, ML-07) ; aucun XPASS.
  ```
  pytest -o addopts="" -q -rxXf tests/module04
  ```
- **Tests ciblés unit et integration** des modules touchés (`train`, `config`, `backtest`, suivi) :
  **147 réussis**, en 224 s. Journal QA 228. Fichiers : `test_clean`, `test_config_data`,
  `test_config_paths`, `test_fast_paths`, `test_import_atomicity`, `test_models_eval`, `test_phase1`,
  `test_service_empty_state`, `test_tracking` ; integration `test_phase1_flow`, `test_pipeline`,
  `test_plan_flow`, `test_tracking_flow`, `test_workspace_flow`.
- **Lint bloquant** (`flake8 --select=E9,F63,F7,F82`) : **0**.
- **Suite complète** : déléguée à la CI de la PR #28 (Linux 3.11 + Windows). Le résultat sur le SHA final
  est reporté dans la description de la PR.

## 8. Benchmark

Lancé par `tests/performance/benchmark_profile.py 100 500 2000 5000 --save` (un palier par processus,
garde-fou RAM). Résultats dans `docs/module_04/benchmark/profile_l03.json` (journal QA 229). Machine locale,
4,4 Gio libres. Entreprise synthétique sur 730 jours, profilage à la fin de la validation :

| Séries | Lignes | Profilage | ms / série | RSS de crête (processus entier) | Document |
|---:|---:|---:|---:|---:|---:|
| 100 | 67 820 | 0,64 s | 6,4 | 102 Mio | 155 Kio |
| 500 | 339 111 | 2,14 s | 4,3 | 206 Mio | 771 Kio |
| 2 000 | 1 356 093 | 8,94 s | 4,5 | 597 Mio | 3,0 Mio |
| 5 000 | 3 390 653 | 21,07 s | 4,2 | 1 379 Mio | 7,5 Mio |

Lecture :
- le temps croît linéairement avec le nombre de séries (environ 4,3 ms par série) ;
- la mémoire croît linéairement, environ 400 octets par ligne, génération des données comprise ;
- la sérialisation prend moins de 0,2 s.

Ces chiffres décrivent cette machine. Aucun seuil universel n'en est tiré.

## 9. Risques et limites

- **Seuils conventionnels** (§4.2) : à requalifier sur la validation en L07.
- **Mann-Kendall** suppose l'indépendance. L'autocorrélation des moyennes hebdomadaires gonfle sa
  significativité (Hamed & Rao 1998), d'où un seuil de variation de 10 % en plus du test ; aucune correction
  de variance n'est appliquée.
- **Saisonnalité annuelle** non identifiable sous deux ans. Elle est confondue avec la tendance ou le régime
  (§5) ; un faux positif est observé sur une série intermittente.
- **Promotions** non modélisées par le profil : un doublement peut être signalé comme une anomalie.
- **Rupture de niveau** : un seul point de rupture est recherché ; plusieurs régimes ne sont pas décrits.
- **Taille de `series_profiles.json`** : environ 1,5 Kio par série, soit 7,5 Mio pour 5 000 séries. Le
  fichier n'est lu par aucune page en L03.
- **Profil à une seule origine** (fin de validation) dans le run. Le profil par origine de backtest n'est pas
  publié ; il est calculable avec la même fonction.
- **Hors registre ML** : SEC-06 et SEC-07 restent ouverts (aucune exposition publique) ; ING-16 et ING-24
  restent partiels.

## 10. Hors périmètre respecté

- Aucune nouvelle dépendance ; aucun Docker local ; un seul traitement lourd à la fois.
- Jeu final non rouvert, L00 non relancé, aucun réglage lourd, aucune sélection de modèle selon le profil.
- Aucune donnée réelle ; aucun dataset M03 modifié.
- Aucune fusion, aucun déploiement, L04 non commencé.
