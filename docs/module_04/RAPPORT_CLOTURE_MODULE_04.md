# Module 04 — Rapport de clôture : Data Science et moteur de prévision

> **Mise à jour du 02/01/2027.** Le module est intégré dans `main` depuis le 26/12/2026, par la PR #29, qui contient #28
> (`RAPPORT_INTEGRATION_MAIN.md`). Verdicts scientifiques inchangés. Le texte ci-dessous garde son état d'origine.

| | |
|---|---|
| Branche | `feature/module-04-data-science`, PR brouillon #28 vers `main` (**non fusionnée**) |
| Base | `main` `3b1f1b7` (moteur L00, référence de comparaison) |
| SHA de la validation finale | `e898445` (CI 6/6, run 51848245003) |
| Lots | L00 à L11 (`PLAN_IMPLEMENTATION.md`) ; rapports `RAPPORT_L00.md` à `RAPPORT_L11.md` |
| Date | 25/12/2026 |

> **Clôture finale du 26/12/2026 : voir l'addendum §7**, qui actualise les verdicts, les risques et la
> transmission au module 05. Les §1 à §6 restent l'état du 25/12.

## 1. Verdicts de clôture

| | Verdict |
|---|---|
| Validation scientifique du moteur | **NO GO** — 7 critères gelés sur 9 ; C2 (`saison_tendance` « long ») et C5 (« court ») non satisfaits (`RAPPORT_L11.md`) |
| Intégration dans `main` (développement local) | **favorable sous conditions, à décider par le propriétaire** ; rien n'est fusionné |
| Exposition publique | **NO GO** (SEC-06, SEC-07 ; moteur non validé) |

Le module est **clôturé en développement local avec un verdict scientifique négatif**. Les livrables techniques
sont en place et testés ; le moteur n'a pas atteint tous les critères gelés sur le jeu final.

## 2. Ce que M04 a livré (implémenté et testé)

- **Protocole sans fuite** (L01-L02) : cible déclarée (brut / net, jours inconnus exclus), blocs sélection /
  étalonnage / test, scénario d'information unique `sans_plan`, aucun réglage hérité du test (ML-01, ML-02, ML-08).
- **Profils, caractéristiques, replis** (L03-L05) : profil explicable de chaque série, contrat de caractéristiques
  v2 sans fuite, repli déclaré (jamais un zéro silencieux, ML-05), migration `eval_set` (ML-07).
- **Réglage et sélection** (L06-L07) : réglage sur le seul développement, stabilité multi-graines (ML-11),
  sélection globale sans marge privilégiée et sans NaN classé (ML-03, ML-12).
- **Horizons et hiérarchie** (L08) : qualification mesurée par horizon ou « non évalué » motivé ; agrégats
  bottom-up cohérents, unités et devises jamais additionnées (ML-04, ML-09, ML-28 à ML-31).
- **Incertitude** (L09) : étalonnage sur bloc dédié, intervalles centraux, abstention explicite (ML-06, ML-32 à
  ML-37).
- **Explicabilité et intégration** (L10) : fiche explicative lue dans les artefacts, deux lectures, corrections
  ML-38 à ML-44, recette HTTP et navigateur.
- **Validation finale** (L11) : runner scellé, ouverture unique, verdict automatique publié tel quel.

Défauts : ML-01 à ML-44 **résolus** ; **ML-45 (P1) et ML-46 (P2) ouverts** (L11).

## 3. Résultat de la validation finale (observé)

M04 bat L00 en moyenne : weekly_WAPE h1-7 0,0925 contre 0,0948 (« long »), 0,0998 contre 0,1088 (« court »), sans
abstention supplémentaire ; biais global −0,9 % et +1,2 % ; écart de graines ≤ 0,2 % ; 135,5 s et 362 Mio pour
« long ». Échecs : `saison_tendance` 1,053 × `weekday_mean` ; intervalles « court » en abstention (une seule
origine d'étalonnage). Détail, tableaux par profil et horizon, limites : `RAPPORT_L11.md`.

## 4. Registre des risques (mis à jour)

| Id | Risque | Gravité | État | Traitement proposé |
|---|---|---|---|---|
| ML-45 | Aucune fourchette sur historique court (C5) | P1 | ouvert | étalonnage qualifié sur historique court ou règle dédiée décidée, puis nouveau jeu final |
| ML-46 | `saison_tendance` légèrement moins bon que `weekday_mean` (C2) | P2 | ouvert | caractéristiques saisonnières, ensemble, routage par profil qualifiés sur le développement |
| GEN-REEL | Généralisation aux données réelles non démontrée | P1 | ouvert | évaluation sur données réelles **autorisées** par leur propriétaire, protocole scellé |
| JEU-FINAL | Jeu 91001-91005 consommé | — | définitif | nouvelle validation = nouvelles graines scellées, décision datée (D-M04-80) |
| COURT | Historiques courts : sélection instable (ETS / ensemble / LightGBM), horizons 28-90 j non évalués | P2 | publié | message utilisateur existant ; seuil d'historique à revoir avec ML-45 |
| INTERM | Erreurs élevées sur intermittent et faible volume (0,41 à 0,61) | P2 | publié | M05 doit en tenir compte (stocks de sécurité, pas de point unique) |
| NUL | `toujours_nul` : prévisions positives sur 100 % des lignes | P3 | constat | règle d'arrêt ou de seuil à étudier |
| COUV80 | 80 % « long » à 84,6 %, proche de la borne haute | P3 | sous surveillance | suivi de la couverture empirique par run |
| PROTO-L09 | Écart de protocole L09 (tranches changées après le test-dev) | P2 | documenté | D-M04-73 ; jeu final non vu, mais méthode non indépendante du développement |
| RESS | Ressources mesurées sur une seule machine | P3 | documenté | remesurer sur la cible de production |
| SEC-06 / SEC-07 | Charge réelle, streaming ; HTTPS et domaine | P1 | ouverts (M02) | bloquants pour toute exposition publique |
| ING-16 / ING-24 | Réserves d'ingestion partielles | P2 | partiels (M03) | inchangées |
| GAIN-NA, PASSWORD-RESET | Hérités M02 | P3 | ouverts | inchangés |

## 5. Transmission au module 05 (stocks et décisions)

**Contrat utilisable par M05** (implémenté) :

- prévisions par série × jour avec `unit` et `currency`, médiane et quantiles 2,5 à 97,5 % **ou `null` + motif**
  (abstention) : M05 ne doit **jamais** remplacer une fourchette `null` par une valeur inventée ;
- statut de qualification de l'horizon demandé (`horizon_qualification`) : au-delà d'un horizon « non évalué »,
  aucune recommandation chiffrée sans avertissement ;
- agrégats bottom-up (produit, magasin, entreprise ; semaine, mois) avec drapeau « partiel » ; agrégats d'intervalles
  étalonnés directement, jamais sommés ;
- prix inconnu ≠ chiffre d'affaires nul ; aucune conversion d'unité ou de devise ;
- fiche explicative et version de données épinglée (`dataset_version_id`) pour la traçabilité des décisions.

**Ce que M05 doit savoir** (limites) : moteur **non validé** scientifiquement ; pas de fourchette sur historique
court (ML-45) ; erreurs élevées sur les ventes intermittentes ; stock, commandes et délais absents du contrat de
données actuel (ING-18, champs facultatifs à introduire par M05) ; aucune recommandation de stock n'a été créée en
M04 (D-M04-72). Une politique de stock doit être explicable et prudente quand l'incertitude est absente.

M05 **n'est pas commencé** ; il requiert l'autorisation du propriétaire.

## 6. Ce qui n'a pas été fait

Aucune fusion, aucun déploiement, aucune donnée réelle, aucune migration réelle ; recette graphique manuelle non
réalisée (facultative) ; aucune correction de ML-45 / ML-46 (plan proposé seulement, `RAPPORT_L11.md` §9).

## 7. Addendum — clôture finale du 26/12/2026

**Travaux après le 25/12.** Tous sont sur la branche `feature/module-04-consolidation-complementaire` (PR #29,
qui contient #28) :

- consolidation finale : L11-BIS, L12, L13, L14 ;
- mission ML-45 et unités ;
- consolidation complémentaire : K1 à K6 ;
- consolidation métier : lots A à E ;
- arbitrage final de Z1 et précision sur la surveillance.

Rapports : `RAPPORT_CONSOLIDATION_FINALE.md`, `RAPPORT_MISSION_ML45_UNITES.md`,
`RAPPORT_CONSOLIDATION_COMPLEMENTAIRE.md`, `RAPPORT_CONSOLIDATION_METIER.md` ; risques : `REGISTRE_RISQUES.md`.

### 7.1 Verdicts actualisés

| | Verdict |
|---|---|
| Validation scientifique | **NO GO, inchangé** : L11 (`e898445`), 7 critères gelés sur 9, résultat historique. Le jeu 91001-91005 est consommé. L15 est préparée, **non ouverte**. |
| Module 04 | **Clôture conditionnelle pour le développement local** (D-M04-107) |
| Intégration dans `main` | **Autorisée par le propriétaire** (26/12/2026), après la sauvegarde à froid vérifiée `avant-m04-20261226-091605` ; fusion de #29 par commit de fusion (`RAPPORT_INTEGRATION_MAIN.md`) |
| Exposition publique | **NO GO** (SEC-06, SEC-07 ; moteur non validé intégralement) |
| Données réelles | Online Retail II et Iowa mesurés en développement. Les parties finales restent **scellées**. |

### 7.2 Réserves maintenues

| Réserve | État |
|---|---|
| ML-45 (P1) | Fourchettes sur historique court en abstention (diagnostic : valeurs discrètes) |
| ML-46 (P2) | `saison_tendance` proche de 1,05 × la meilleure baseline |
| REEL-BIAIS (P2) | −36,6 % sur les commandes d'Iowa. Aucune correction adoptée (lot B), et Z1 n'en est pas la cause principale (D-M04-105). |
| REEL-Z1 (P3) | Z1 conservée, désactivable par espace, avertissement explicite |
| SUIVI-SIGNAL (P3) | « Stable » sur de faibles volumes : l'écart toléré est affiché (D-M04-106) |
| SEC-06, SEC-07, ING-16, ING-24, GAIN-NA, PASSWORD-RESET | Inchangées |

ML-55 est **résolu** (calendrier d'activité déclaré). ML-47 à ML-54 sont résolus.

### 7.3 Transmission au module 05 (actualisée)

Le contrat du §5 reste valable. Il s'enrichit de :

- **Fermetures** (`CONTRAT_PREVISION.md` §8). Un jour fermé confirmé a une prévision 0 avec la méthode
  `fermeture`, et ses quantiles valent 0. M05 ne doit **jamais** recommander une livraison ou un stock pour un
  jour fermé. Il ne doit pas non plus traiter un jour sans vente comme fermé : seule la déclaration fait foi.
- **Z1** (`zero_observe`). Une prévision 0 après 56 jours sans vente est une **hypothèse**, pas l'arrêt du
  produit. M05 doit garder un stock de sécurité ou une revue humaine pour les séries à commandes rares (REEL-Z1).
- **Biais connu sur les commandes intermittentes** (REEL-BIAIS). Il faut raisonner à la semaine, avec des
  quantiles, jamais sur un point unique. Un biais −36,6 % a été mesuré sur Iowa.
- **Surveillance.** `bias_threshold` indique l'écart que la règle ne signale pas. Une absence d'alerte n'est pas
  une preuve de stabilité.
- **Journal des prévisions émises.** C'est la base d'audit des décisions. L'archivage se fait par
  `python -m src.evaluation.journal_cli archive` (simulation par défaut, aucune purge).
- **Critères commerciaux pré-enregistrés.** Ils servent de référence pour toute validation future :
  `PROTOCOLE_L15.md` §8 et `PROTOCOLE_VALIDATION_REELLE.md`.

**Limites que M05 doit connaître** :

- moteur non validé intégralement ;
- pas de fourchette sur historique court ;
- erreurs élevées sur l'intermittent ;
- stock, commandes et délais absents du contrat de données (ING-18).

Le module 05 **n'est pas commencé** ; il requiert l'autorisation du propriétaire.
