# M05-L09 — Rapport : intégration professionnelle du module Stocks

Date : 27/12/2026. Branche `feature/module-05-inventory-optimization`, PR brouillon #31 (base `main`).
Validation du propriétaire en entrée : L08-B sur `162958c` ; R15 rejetée ; H_F0 conservée pour le supermarché au
niveau expérimental ; aucune recommandation globale ; STK-14, 15, 18, 21 au registre ; verdict M04 inchangé.

## 1. SHA et CI

| Étape | Commit | Contenu |
|---|---|---|
| L09-A protocole | `eb53ffc` | `PROTOCOLE_TRANSFERT_L09.md` gelé, runner `tests/performance/transfer_m05_l09.py` |
| L09-A mesures | `8821efd` | `benchmark/l09/transfert/` (50594-50596, diagnostic par modèle) |
| L09-B | `b55f465` | contrat 1.1, recommandations, API |
| L09-C | `491fb34` | interface, recettes, banc |
| Documents | `3b6219f` | rapport, contrats, guide, décisions |

CI sur `3b6219f` : run 52186807027, **6/6 verte** (test Linux 3.11 13 min 18 s, Windows import worker 3.11 et 3.14, Windows training, script QA, GitGuardian). Ce commit-ci n'ajoute que ce paragraphe.

## 2. Transfert vers le véritable M04 (L09-A)

Protocole gelé avant mesure (D-M05-81). T0 = secours F0 seul ; T1 = H_F0 avec le moteur simplifié ; T2 = H_F0 avec
le véritable M04 (prévisions reconstituées, censure). Supermarché, graines de développement 50594-50596
(consommées), 0 incident, unités de 213 à 224 s.

| Graine | Satisfaction T0 / T1 / T2 | Δ T2 − T1 | Rupture T1 → T2 | A positives exécutées T1 / T2 | Cycles T2 (sans rupture) | Stock moyen T0 / T1 / T2 |
|---|---|---|---|---|---|---|
| 50594 | 1,000 / 0,9986 / 0,9988 | +0,02 pt | 0,50 % → 0,58 % | 83 / 90 | 69 (0,928) | 314 / 234 / 237 |
| 50595 | 1,000 / 0,9991 / 0,9989 | −0,02 pt | 0,41 % → 0,58 % | 56 / 82 | 60 (0,917) | 313 / 264 / 241 |
| 50596 | 1,000 / 0,9986 / 0,9980 | −0,07 pt | 0,50 % → 0,50 % | 93 / 100 | 78 (0,936) | 309 / 226 / 221 |

**Verdict (règles gelées) : transfert observé en développement.** Règles 1 à 6 satisfaites sur les trois graines.

Ce que cela veut dire, et ne veut pas dire :

| Niveau de preuve | État |
|---|---|
| Compatibilité technique (la chaîne M03 → M04 → M05 tourne) | **établie** (L08-A-BIS, L08-B, L09) |
| Faisabilité (des A positives exécutables avec le vrai M04) | **établie** en développement (82 à 100 par graine) |
| Transfert observé (T2 ne se dégrade pas face à T1) | **observé** sur 3 graines de développement, supermarché seul |
| Validation scientifique indépendante | **non réalisée** (graines finales 95001-95010 fermées) |
| Adoption commerciale | **non autorisée** |

Face au secours seul (T0) : satisfaction −0,11 à −0,20 pt pour un stock moyen inférieur de 23 à 29 %. Publié sans
règle de choix.

## 3. Compatibilité par modèle M04 (graine 50594, diagnostic sans sélection)

| Modèle | Satisfaction | A positives exécutées | Chaîne A / B / C | Réentraînements | Durée | Pic mémoire |
|---|---|---|---|---|---|---|
| naive | 0,9970 | 135 | 60 % / 30 % / 10 % | 0 | 84 s | 268 Mio |
| seasonal_naive | 0,9982 | 66 | 29 % / 61 % / 10 % | 0 | 87 s | 271 Mio |
| weekday_mean | 0,9993 | 90 | 41 % / 48 % / 10 % | 0 | 85 s | 271 Mio |
| ETS | 0,9988 | 81 | 38 % / 52 % / 10 % | 0 | 360 s | 280 Mio |
| LightGBM | 0,9992 | 89 | 41 % / 48 % / 10 % | 15 (cadence déclarée) | 415 s | 557 Mio |
| ensemble | 0,9992 | 89 | 41 % / 48 % / 10 % | 15 | 765 s | 564 Mio |

Lecture : tous admissibles ; aucun n'est choisi (ce n'est pas une campagne de sélection). Les motifs non A sont
d'abord des motifs de données (`censure_partielle` 46 à 125, `censure_excessive` 25, `changement_de_regime_recent`
14, `commande_en_retard_date_inconnue` 7), pas des motifs de modèle : STK-15 reste la limite principale. Les
répartitions identiques de weekday_mean, LightGBM et ensemble montrent que la qualification dépend surtout des
données ; ce n'est pas une preuve d'équivalence des modèles. LightGBM et ensemble exigent une cadence de
réentraînement déclarée (D-M05-75), sans quoi ils donnent C.

## 4. Fonctionnalités livrées (L09-B/C)

- **Import** des tables `horizon.inventory` par l'interface : aperçu (CSV / XLSX, lecteur M03 : Unicode, zéros
  initiaux, conventions décimales), correspondance des colonnes proposée et confirmée, constantes, date de
  connaissance, publication transactionnelle ; historique des lots. Un fichier de ventes est refusé comme inventaire ;
  un réimport identique ne crée aucun doublon ; une réception partielle ne ferme pas la commande ; une correction
  antidatée ne réécrit pas le passé (date de connaissance posée par le serveur).
- **Contrat 1.1** : table `item_setting` (connu / inconnu / explicitement inexistant ; D-M05-83).
- **Saisie manuelle** tracée (date de connaissance serveur, auteur, origine `saisie`).
- **Réglages de décision** déclarés (révision, mode de rupture, cadence) ; niveau de service qualifié imposé par le
  serveur (un autre niveau = 422).
- **Recommandations** : jeu immuable, empreint, versionné (organisation, espace, version des données, version
  d'inventaire, run, modèle actif, politique, réglages) ; vérification de fraîcheur ; refus d'un jeu périmé (409).
- **Interface** (onglet Stocks) : vue d'ensemble (indicateurs avec périmètre et date, cliquables), liste paginée
  côté serveur (recherche, filtres, tri), fiche (que me reste-t-il, graphique relevés / projection / scénario,
  quelle action, pourquoi, date, risque, ce qui pourrait changer, ce que le système ignore), simulateur sans
  écriture, fournisseurs, préparation des données (motifs, formulaires, « ne garantit pas une A »), imports.
- **Exports** confinés (STK-09, D-M05-88).

Contrats : `CONTRAT_API_INVENTAIRE.md`, `CONTRAT_RECOMMANDATIONS.md`, `CONTRAT_INVENTAIRE.md` (addendum v1.1) ;
guide : `GUIDE_UTILISATEUR_STOCKS.md` ; profils : `MATRICE_PROFILS_L09.md`.

## 5. Contrats et protections

- Aucune règle métier dans `web.py`, `inventory_api.py` ni le JavaScript : la production est une sous-classe du
  décideur du simulateur (`recommend.ProductionDecider`, D-M05-82) ; équivalence vérifiée sur la graine de mise au
  point 50598 (seule différence : format d'un champ de rapport).
- L'interface ne peut imposer ni niveau, ni qualification, ni quantile, ni quantité (422).
- M02 : rôles lecture / écriture / simulation / export, 404 hors organisation, CSRF, limites de corps. Seul
  changement : le dépôt d'inventaire suit la limite des dépôts du middleware, plus un plafond de 64 Mio en flux
  (D-M05-84). Aucune protection abaissée.
- Verrous : un calcul à la fois par espace (`calcul_en_cours`), publication sous le verrou M03 ; caches indexés par
  organisation.
- Aucune commande transmissible ; aucun appel à un fournisseur.

## 6. Scénarios (recette HTTP, graine 50597)

53 contrôles sur 53. Espace principal : 600 jours, 8 séries.

| Série | Niveau | Situation / motif |
|---|---|---|
| PROMO-1 | A | proposition calculée (multiple du conditionnement) |
| 007, YAOURT | B | action à examiner (`commande_en_retard_date_inconnue`) |
| FROM-KG (kg) | B | quantité conditionnelle (`reservations_inconnues`, `etalonnage_commun_seulement`) |
| INCOMPAT | C | contraintes incompatibles, aucune quantité |
| LAIT-001 (M1, M2) | C | `fournisseur_non_determine` (deux fournisseurs, aucun choix arbitraire) |
| PIECE-RARE | C | Z1 / prévision nulle, revue humaine |

A à O couverts : ventes seules (aucune A, stock jamais 0) ; promotions et manques ; multi-fournisseurs ; réceptions
partielles et retards ; intermittent ; péremption ; unités et devises (kg conservé, unité différente refusée, aucune
conversion) ; contraintes incompatibles et minimum > plafond rejeté ; deux organisations aux mêmes identifiants
(404) ; lecteur (403 sur calcul, simulation, export, réglages) ; prévision obsolète (409) ; import interrompu et
concurrent ; simulation sans écriture ; inventaire vide et historique court (35 jours refusés par M03, 150 jours →
aucune A).

Limite honnête du scénario C : PROMO-1 obtient un **A** ; le contrôle est passé parce que des avertissements sont
publiés. Les pics de la série synthétique ne sont pas déclarés comme plan promotionnel ; la recette ne démontre donc
pas un traitement spécifique des promotions.

## 7. Niveau de preuve

| Affirmation | Niveau |
|---|---|
| Chaîne de production = décideur du simulateur | testé (`tests/module05`, 50598) |
| API, sécurité, idempotence, péremption | testé (`test_m05_l09_api.py`, 14 tests) et observé (recette HTTP) |
| Interface lisible aux trois largeurs | observé (Edge headless, 43 contrôles, captures) |
| Recette graphique manuelle | **non réalisée** (facultative) |
| Qualité des recommandations | observée en développement seulement (§2) ; aucune validation finale |

## 8. Tests HTTP et navigateur

- `tests/module05/test_m05_l09_api.py` : 14 réussis. Données courtes : toutes les recommandations y sont C
  (`quantile_non_qualifie`, horizon non évalué), ce qui est attendu.
- `tests/module05` complet : 367 réussis (84 s) ; sécurité et import (`test_import_limits`, `test_security_middleware`, `test_security_authorization`, `test_production_security_config`) et `tests/module03` : 1 045 réussis, 3 ignorés.
- Recette HTTP `tests/e2e/recette_m05_l09.py` : 53/53 (entraînement 3,9 s, calcul 3,2 s, simulation 287 ms).
- Recette navigateur `tests/e2e/browser_recette_m05_l09.mjs` (Edge headless) : 43/43, 0 erreur JavaScript, 0 erreur
  de console ; aucun débordement horizontal à 375, 768 et 1 366 px ; aucun « NaN / undefined / null », aucun score
  ni probabilité affiché ; accessibilité de base (noms accessibles, étiquettes, langue).
- Lint bloquant (`flake8 --select=E9,F63,F7,F82`) : 0 ; lint de module (120) : 0.

## 9. Performances et mémoire

Banc `tests/performance/benchmark_inventory_l09.py --save` (un palier par processus, dossier QA possédé supprimé,
graine 20261228, 196 jours d'historique) ; résultats : `benchmark/l09/performance.json`. Temps en millisecondes.

| Mesure | 100 réf. (avec recommandations) | 1 000 réf. (avec recommandations) | 10 000 réf. (inventaire seul) |
|---|---|---|---|
| Vue d'ensemble, froide / chaude | 78 / 26 | 365 / 132 | 2 110 / 35 |
| Liste page 1 / recherche / filtre / tri / page lointaine | 30 / 31 / 30 / 32 / 30 | 324 / 337 / 291 / 290 / 328 | 8 / 5 / 4 / 5 / 6 |
| Fiche produit | 116 | 755 | 61 |
| Fournisseurs | 39 | 142 | 69 |
| Export inventaire / recommandations | 17 / 18 | 124 / 122 | 55 / — |
| Simulation (un produit) | 99 | 248 | — |
| Calcul des recommandations | 4 545 | 54 886 | non mesuré |
| Entraînement M04 préalable (s, hors page) | 6,4 | 32,1 | — |
| Pic mémoire du processus (Mio) | 296 | 901 | 141 |

Corrections de performance faites pendant L09 (L09-3, avant publication) : vue d'ensemble froide à 10 000
références 44,3 s → 2,1 s (regroupement unique par série, dernier relevé par mesure vectorisé) ; simulation à
1 000 références 12,1 s → 0,25 s (projection restreinte à la série simulée). Aucun résultat fonctionnel modifié
(tests et recettes rejoués).

Limites mesurées, non corrigées :
- **Calcul des recommandations** : 55 s et 0,9 Gio pour 1 000 références ; non mesuré à 10 000 (garde-fou mémoire
  de la machine, environ 2 Gio libres). Le calcul est une action explicite, verrouillée, jamais déclenchée à
  l'ouverture d'une page ; un calcul par lots ou en tâche de fond reste à faire avant un usage à grande échelle.
- La liste et la fiche sont plus lentes avec un jeu de recommandations chargé (≈ 0,3 s et 0,75 s à 1 000) qu'avec
  l'inventaire seul ; elles restent sous la seconde.
- Avec 196 jours d'historique, les 1 100 recommandations du banc sont toutes C (étalonnage impossible sans année de
  contrôle, STK-12/19) : le banc mesure le coût, pas la qualité.

## 10. Captures

`benchmark/l09/recette/captures/` : 8 captures retenues sur 16 (vue d'ensemble, fiche, simulation, préparation à
1 366 px ; produits à 768 px ; produits et fiche à 375 px ; lecteur), plus les 16 textes extraits. Résultats
complets : `recette_http.json`, `recette_navigateur.json`. Aucun identifiant archivé.

## 11. Défauts

- **Résolus pendant L09** : L09-1 à L09-5 (`REGISTRE_DEFAUTS_STOCK.md`, section L09).
- **En partie traités / confinés** : STK-01, 05, 06, 09, 10 (aucun déclaré résolu sur la seule présence d'une
  interface).
- **Ouverts** : STK-02, 03, 08 pour l'ancien affichage `stock_90` (non retiré en L09) ; STK-11 (L10) ; STK-14,
  15, 18, 21 (décision du propriétaire) ; STK-12 (limite assumée).

## 12. Décisions restantes (propriétaire) et préparation de L10

1. Retrait de l'ancien affichage `stock_90` au profit de l'onglet Stocks (fermerait STK-02, 03, 08 pour l'existant).
2. Déclaration du traitement des promotions dans la décision de stock (scénario C, §6).
3. Autorisation de L10 (suivi : décisions émises puis issues observées, par profil, effectif minimal, mention
   « non évalué », STK-11). Préalables disponibles : jeu de recommandations immuable et empreint, journal des
   prévisions M04 (D-M04-85).
4. Ouverture des graines finales 95001-95010 (L11) : non demandée.

Graines : 50594-50597 et 50598 consommées ; réserve 50586, 50599. L10 non commencé ; rien fusionné ; rien déployé.
