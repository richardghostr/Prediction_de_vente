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
| L13 | surveillance des prévisions, dégradation, fiche de fiabilité, cohérence des interfaces | — | `RAPPORT_L13.md` | à faire |
| L14 | performances, résilience, compatibilité, recette E2E, risques | — | `RAPPORT_L14.md` | à faire |
| L15 | **préparation seulement** : protocole, runner, scellement, tests de refus | `PROTOCOLE_L15.md` | — | à faire |
| Synthèse | — | — | `RAPPORT_CONSOLIDATION_FINALE.md` | à faire |

## Journal des décisions

| Date | Décision | Référence |
|---|---|---|
| 25/12/2026 | Protocole L11-BIS pré-enregistré avant mesure (variantes V1/V2 pour ML-45, familles B/C pour ML-46, règles d'adoption, graines A/B) | `PROTOCOLE_L11_BIS.md` |
| 25/12/2026 | ML-45 : aucune variante adoptée, abstention conservée (D-M04-81) ; ML-46 : aucune variante adoptée (D-M04-82) | `RAPPORT_L11_BIS.md` |
| 25/12/2026 | Protocole L12 pré-enregistré (Z1, H1, C2, niveau relatif au magasin, ruptures, promotions ; graines 30301-30308) | `PROTOCOLE_L12.md` |
| 26/12/2026 | Z1 adoptée (D-M04-83) ; H1, niveau relatif, adaptation aux régimes, modèle de simulation rejetés (D-M04-84) | `RAPPORT_L12.md` |

## État de reprise

- Dernier lot terminé : L11-BIS (voir `git log` pour le SHA). CI de `5bf93a6` verte (run 51858742513).
- Prochaine action : L12 — lancer `tests/performance/experiment_m04_l12.py produce --work %TEMP%\horizon-qa-l12`
  (8 scénarios, un à la fois), puis `analyse --l11bis %TEMP%\horizon-qa-l11bis --save
  docs/module_04/benchmark/l12_robustesse.json`, appliquer les règles Z1 et H1 de `PROTOCOLE_L12.md`.
- L13 préparé hors commit : `src/evaluation/journal.py`, branchement dans `service.py` et `tracking.py`,
  `tests/module04/test_m04_l13_monitoring.py` (à reproduire sur le code d'avant avant de commiter la correction).
- Journaux QA : `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\` jusqu'à 281.
