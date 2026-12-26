# Module 04 — Registre consolidé des risques (après L11-BIS à L14)

Date : 26/12/2026, mis à jour après la consolidation métier (`RAPPORT_CONSOLIDATION_METIER.md`). Ce registre remplace la table de `RAPPORT_CLOTURE_MODULE_04.md` §4, qui reste figée comme état
de la clôture du 25/12.

Gravité :
- **P1** : bloque une décision (exposition publique, validation finale) ;
- **P2** : limite l'usage ;
- **P3** : à surveiller.

## Risques ouverts

| Id | Risque | Gravité | État après consolidation | Traitement proposé | Décision attendue |
|---|---|---|---|---|---|
| ML-45 | Aucune fourchette sur historique court (critère C5) | P1 | **ouvert**. Les variantes V1 et V2 (L11-BIS) sur-couvrent : 86,3 % et 86,2 % pour 80 % visés. Abstention conservée (D-M04-81). Diagnostic du 26/12 (D-M04-87) : l'excès vient des valeurs discrètes (jours sans vente sur une borne basse nulle) ; séries sans zéro 81,7 %, séries intermittentes 92,1 % ; aucune variante justifiée. Consolidation complémentaire (D-M04-94) : C5-D publié ; H-K3 (`anterieur`) rejetée sur l'ajustement ; abstention conservée. | Abstention assumée comme limite produit, ou décision datée sur la lecture de C5 pour les données discrètes avant tout nouveau jeu final. Sans décision, C5 « court » reste non satisfait en L15. | propriétaire |
| ML-46 | `saison_tendance` proche de 1,05 × la meilleure baseline (critère C2) | P2 | **ouvert**. Rapport moyen 1,019 (A) et 0,967 (B), de 0,93 à 1,09 selon la graine. Aucune variante adoptée (D-M04-82). H-S1 (an dernier dès 421 jours) rejetée par r4 (D-M04-95). | Jugé par L15 sur de nouvelles graines, sans ajustement. | L15 |
| GEN-REEL | Généralisation aux données réelles non démontrée | P1 | **partiel** (K5, D-M04-96) : Online Retail II et Iowa Liquor Sales (publics, CC BY 4.0) mesurés en développement ; M04 ≤ L00 (−0,4 % et −4,3 % de weekly_WAPE) ; parties finales scellées non ouvertes | Évaluation sur des données réelles **autorisées** par leur propriétaire, avec un protocole scellé | propriétaire |
| SEC-06 / SEC-07 | Charge réelle et streaming ; HTTPS et domaine | P1 | ouverts (M02), inchangés | Bloquants pour toute exposition publique | — |
| ING-16 / ING-24 | Réserves d'ingestion partielles | P2 | partiels (M03), inchangés | — | — |
| INTERM | Erreurs élevées sur l'intermittent et le faible volume | P2 | publié (L12) : weekly_WAPE > 100 % sur le scénario « pièces » pour tous les modèles | M05 : stocks de sécurité, jamais de point unique | M05 |
| ECOM | Couverture à 80 % de 74,6 % sur le scénario e-commerce (L12) | P2 | publié | Pas de correction : mesure sur un scénario de développement | — |
| SUIVI-HAUSSE | Une hausse durable de la demande est mal détectée : 5,5 % d'alertes à 30 séries, et à 4 séries la couverture ne contribue plus (14,5 % au lieu de 30,5 %) | P2 | **requalifié** (K2, D-M04-93) : lue chaque semaine, la hausse ×1,5 est détectée à 100 % (délai médian 2 semaines) ; le 5,5 % était un artefact de lecture unique. Reste : à 4 séries intermittentes, une hausse n'est détectée qu'à 23-26 % sous H-K2b | Limite documentée (D-M04-91) ; nouvelle fonction de surveillance hors périmètre M04 | propriétaire (après M04) |
| SUIVI-GLOBAL | Statut de suivi global, pas par produit | P3 | publié (guide de lecture §6) | Statut par produit ou par magasin (M05) | M05 |
| JOURNAL-TAILLE | Le journal grandit d'une émission par (origine, horizon, scénario, version) consultée ; aucune purge. Mesure : 54 octets par ligne, soit 250 à 550 Mo par an pour 1 000 séries et un import par semaine | P2 | **atténué** (K1, D-M04-92) : archivage mensuel vérifié, ×2,45 (150,5 → 61,3 octets par ligne avec fourchettes) ; déclenchement explicite seulement ; commande `python -m src.evaluation.journal_cli archive` (lot D, D-M04-100) : simulation par défaut, portée d'un espace, verrous, conflits détectés | Purge hors périmètre M04 (D-M04-91) ; jamais de réécriture d'une émission | propriétaire (après M04) |
| REEL-BIAIS | Biais fortement négatif sur des données réelles : −36,6 % sur les commandes intermittentes de détaillants d'Iowa, −11,5 % sur Online Retail II ; couverture 80 % à 97,9 % sur Iowa | P2 | **diagnostiqué, aucune correction adoptée** (lot B, D-M04-101) : H-B1, H-B2, H-B3 réduisent le biais mais dégradent toutes le weekly_WAPE de plus de 2 % (vérification : de 1,013 à 1,254 contre 0,912) ; Z1 n'en est pas la cause principale : sans Z1, le biais passe seulement à −31,9 % et l'erreur augmente (D-M04-105). Critère R-biais probablement non satisfait sur Iowa, dit avant mesure (`PROTOCOLE_VALIDATION_REELLE.md` §5) | Lecture à la semaine et quantités de sécurité (M05) ; jamais un point unique | M05 |
| REEL-Z1 | Z1 (56 jours observés sans vente → 0) prévoit 0 sur des séries de **commandes** espacées qui recommandent : sur Iowa, 11,9 % des lignes, 20 % du volume réel du test | P3 | **arbitré** (D-M04-105) : sans Z1, le modèle ne prévoit que 735 unités sur ces lignes pour 3 183 vendues ; weekly_WAPE 0,912 → 0,934, MAE +2,4 %, biais −36,6 % → −31,9 %. Z1 conservée par défaut, désactivable par espace ; avertissement explicite (« une longue période sans vente ne prouve pas l'arrêt du produit ») | Stocks de sécurité et revue humaine des séries à commandes rares (M05) | M05 |
| SUIVI-SIGNAL | À 4 séries intermittentes, le statut « stable » peut s'afficher alors que l'écart de biais minimal détectable avoisine 47 % | P3 | **candidat « signal insuffisant » non adopté** (lot C, D-M04-102), sans amendement (décision du propriétaire du 26/12) ; **atténué** (D-M04-106) : au statut « Stable », l'interface affiche l'écart toléré par la règle (« aucune alerte ne garantit pas la stabilité ») | Statut par produit et seuils de stock (M05) | M05 |
| JOURNAL-COURSE | Deux processus qui émettent la même prévision au même instant écrivent chacun leur fichier ; le dernier `os.replace` gagne (contenu identique au champ `issued_at` près) | P3 | documenté (L14) | Création exclusive si nécessaire ; sans effet sur les valeurs | — |
| LATENCE-90 | Prévision à 90 jours : 4,6 s pour 40 séries (L00 : 0,6 s). Mise en cache et préchauffée, mais à mesurer sur un gros catalogue | P3 | mesuré (L14) | Mesure sur un catalogue réel autorisé ; calcul par lots si nécessaire | — |
| COURT | Historiques courts : sélection instable, horizons de 28 à 90 jours non évalués | P2 | publié | Message utilisateur existant | — |
| PROTO-L09 | Écart de protocole L09 | P2 | documenté (D-M04-73) | — | — |
| PROTO-L11BIS | R1 corrigé dans `runner_m04_l11.py` (48188e4), et non dans un runner séparé | P3 | déclaré (`RAPPORT_L11_BIS` §5) ; JSON et sceau L11 inchangés | L15 utilise son propre runner | — |
| RESS | Ressources mesurées sur une seule machine (Windows, 16 Go) | P3 | remesuré en L14 (`benchmark/l14_performance.json`) | Remesurer sur la cible de production | — |
| CI-TEMPS-M03 | `test_m03_l08_queue.py::test_async_wait_does_not_hold_api_threads` dépend du temps d'exécution : échec ponctuel sur la CI Linux (7732dfa, 12 échantillons sur 40 à 8 jetons, au plus 10 admis) | P3 | constaté (L14), test non modifié | Rendre la mesure indépendante de la charge de l'exécuteur, sans relâcher la propriété | — |
| GAIN-NA, PASSWORD-RESET | Hérités de M02 | P3 | ouverts, inchangés | — | — |

## Risques traités pendant la consolidation

| Id | Traitement | Preuve |
|---|---|---|
| NUL (séries toujours nulles prévues positives) | Règle Z1 (D-M04-83) : faux positifs de 67 % à 0 % sur A, confirmé sur B | `RAPPORT_L12.md` |
| ML-47, ML-48 | Résolus en L11-BIS | `RAPPORT_L11_BIS.md` |
| ML-49 (repli sans contrôle d'unité) | Résolu en L12 | `test_m04_l12_defects.py` |
| ML-50 (prévision passée reconstruite) | Journal des prévisions émises (D-M04-85) | `test_m04_l13_monitoring.py` |
| ML-51 (alerte sur effectif insuffisant) | Garde-fous (D-M04-86) | idem |
| ML-52 (émission illisible ignorée en silence) | Résolu en L14 | `test_m04_l14_resilience.py` |
| ML-53 et UNITES-VAL (règle d'unité absente des chemins de validation et de production) | Unités de la version portées par le modèle (D-M04-88), mission du 26/12 | `test_m04_parite_unites.py` |
| ML-55 (fermeture hebdomadaire prévue comme un jour ouvert) | **Résolu** par le calendrier d'activité déclaré (lot A, D-M04-98, D-M04-99) : 0 prévision positive sur les jours fermés confirmés, semaines évaluables ; aucune fermeture déduite des données | `test_m04_k5_closed_days.py`, `test_m04_metier_calendar.py` |

## Définitif

- **JEU-FINAL** : jeu 91001-91005 consommé. Une nouvelle validation exige de nouvelles graines tirées à
  l'ouverture et scellées (`PROTOCOLE_L15.md`).
- **L11** : 7/9, NO GO. Résultat historique inchangé.
