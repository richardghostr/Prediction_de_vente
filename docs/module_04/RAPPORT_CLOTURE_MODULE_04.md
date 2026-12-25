# Module 04 — Rapport de clôture : Data Science et moteur de prévision

| | |
|---|---|
| Branche | `feature/module-04-data-science`, PR brouillon #28 vers `main` (**non fusionnée**) |
| Base | `main` `3b1f1b7` (moteur L00, référence de comparaison) |
| SHA de la validation finale | `e898445` (CI 6/6, run 51848245003) |
| Lots | L00 à L11 (`PLAN_IMPLEMENTATION.md`) ; rapports `RAPPORT_L00.md` à `RAPPORT_L11.md` |
| Date | 25/12/2026 |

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
