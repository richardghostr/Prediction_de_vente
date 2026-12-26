# Module 04 — Plan de consolidation finale (L11-BIS à L15)

Document central et **état de reprise**. Mis à jour à la fin de chaque lot.
Autorisation : mission « Consolidation finale du module 04 » du propriétaire (25/12/2026) — L11-BIS, L12, L13, L14
et **préparation** de L15. Non autorisés : exécution de L15, fusion, push sur `main`, déploiement, données réelles,
module 05.

## Invariants

- Résultat L11 historique inchangé : 7/9, C2 et C5 non satisfaits, NO GO (`RAPPORT_L11.md`, `l11_validation_finale.json`,
  sceau `l11_ouverture.json`). Graines finales du premier jeu consommées, jamais relues.
- Seuils gelés (`PLAN_VALIDATION.md` §4) et arbitrages a-i (`PROTOCOLE_L11.md` §4) inchangés.
- Expériences : graines de développement nouvelles, séparées en **A (ajustement)** et **B (vérification)** ; profil du
  générateur jamais transmis au moteur.
- Ressources : un traitement lourd à la fois, ≥ 2 Gio libres, threads bornés, aucun processus QA résiduel.

## Lots

| Lot | Objet | Protocole | Rapport | État |
|---|---|---|---|---|
| L11-BIS | ML-45 (étalonnage court), ML-46 (saison et tendance), intégrité du runner, ML-47 | `PROTOCOLE_L11_BIS.md` | `RAPPORT_L11_BIS.md` | **terminé** : ML-45 et ML-46 ouverts (aucune variante adoptée), ML-47 et ML-48 résolus |
| L12 | robustesse métier : séries nulles, intermittence, démarrage à froid, ruptures, sélection adaptative, promotions, campagne multi-scénarios | `PROTOCOLE_L12.md` | `RAPPORT_L12.md`, `ROBUSTESSE_METIER.md` | **terminé** : Z1 adoptée et implémentée (D-M04-83), H1 et autres rejetées (D-M04-84), ML-49 résolu |
| L13 | surveillance des prévisions, dégradation, fiche de fiabilité, cohérence des interfaces | — | `RAPPORT_L13.md`, `CONTRAT_SURVEILLANCE.md`, `GUIDE_LECTURE_PERFORMANCE.md` | **terminé** : ML-50 et ML-51 résolus (D-M04-85, D-M04-86) ; navigateur reporté en L14 |
| L14 | performances, résilience, compatibilité, recette E2E, risques | — | `RAPPORT_L14.md`, `REVUE_PERFORMANCE_L14.md`, `COMPATIBILITE_L14.md`, `RECETTE_E2E_L14.md`, `REGISTRE_RISQUES.md` | **terminé** : ML-52 résolu ; recette HTTP 81/81, navigateur 35/35 |
| L15 | **préparation seulement** : protocole, runner, scellement, tests de refus | `PROTOCOLE_L15.md` | — | **préparé, non exécuté** : runner, sceau, refus, rapport automatique (12 tests) |
| Synthèse | — | — | `RAPPORT_CONSOLIDATION_FINALE.md` | **rédigé** |
| Mission 26/12 | diagnostic ML-45, parité des unités (ML-53), décisions figées | script `experiment_m04_ml45_diag.py` (règles pré-enregistrées, `75ff081`) | `RAPPORT_MISSION_ML45_UNITES.md` | **terminé** : D (valeurs discrètes), aucune variante, ML-45 ouvert ; ML-53 et UNITES-VAL résolus ; D-M04-87 à 91 |

## Journal des décisions

| Date | Décision | Référence |
|---|---|---|
| 25/12/2026 | Protocole L11-BIS pré-enregistré avant mesure (variantes V1/V2 pour ML-45, familles B/C pour ML-46, règles d'adoption, graines A/B) | `PROTOCOLE_L11_BIS.md` |
| 25/12/2026 | ML-45 : aucune variante adoptée, abstention conservée (D-M04-81) ; ML-46 : aucune variante adoptée (D-M04-82) | `RAPPORT_L11_BIS.md` |
| 25/12/2026 | Protocole L12 pré-enregistré (Z1, H1, C2, niveau relatif au magasin, ruptures, promotions ; graines 30301-30308) | `PROTOCOLE_L12.md` |
| 26/12/2026 | Z1 adoptée (D-M04-83) ; H1, niveau relatif, adaptation aux régimes, modèle de simulation rejetés (D-M04-84) | `RAPPORT_L12.md` |
| 26/12/2026 | Journal des prévisions émises (D-M04-85) ; garde-fous d'alerte sans changement de seuil (D-M04-86) | `RAPPORT_L13.md` |
| 26/12/2026 | ML-52 corrigé ; critère 7 de L11 non modifié ; registre des risques consolidé | `RAPPORT_L14.md` |
| 26/12/2026 | Décision du propriétaire : L11-BIS à L14 validés, L15 scellée ; diagnostic ML-45 = D, aucune variante (D-M04-87) ; ML-53 corrigé (D-M04-88) ; Z1, ML-46 et limites de suivi figées (D-M04-89 à 91) | `RAPPORT_MISSION_ML45_UNITES.md` |

## État de reprise

- Mission terminée jusqu'à la préparation de L15 (code et tests figés à `9c9adae`). Synthèse :
  `RAPPORT_CONSOLIDATION_FINALE.md` (addendum : suite complète et CI).
- Mission courte du 26/12 terminée (`RAPPORT_MISSION_ML45_UNITES.md`).
- Prochaine action : **décision du propriétaire sur L15** (§4 du rapport de mission : différer, redéfinir la
  lecture de C5 pour les données discrètes, ou ouvrir tel quel). Rien d'autre n'est autorisé (fusion, `main`,
  déploiement, données réelles, module 05, jeux finaux, `HORIZON_M04_L15_AUTORISE`).
- Journaux QA : `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\` jusqu'à 299 (296 invalide : aucun test lancé).
