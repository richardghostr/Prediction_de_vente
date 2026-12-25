# Module 04 — Plan de consolidation finale (L11-BIS à L15)

Document central et **état de reprise**. Mis à jour à la fin de chaque lot.
Autorisation : mission « Consolidation finale du module 04 » du propriétaire (26/12/2026) — L11-BIS, L12, L13, L14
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
| L11-BIS | ML-45 (étalonnage court), ML-46 (saison et tendance), intégrité du runner, ML-47 | `PROTOCOLE_L11_BIS.md` | `RAPPORT_L11_BIS.md` | en cours |
| L12 | robustesse métier : séries nulles, intermittence, démarrage à froid, ruptures, sélection adaptative, promotions, campagne multi-scénarios | à écrire avant mesure | `RAPPORT_L12.md`, `ROBUSTESSE_METIER.md` | à faire |
| L13 | surveillance des prévisions, dégradation, fiche de fiabilité, cohérence des interfaces | — | `RAPPORT_L13.md` | à faire |
| L14 | performances, résilience, compatibilité, recette E2E, risques | — | `RAPPORT_L14.md` | à faire |
| L15 | **préparation seulement** : protocole, runner, scellement, tests de refus | `PROTOCOLE_L15.md` | — | à faire |
| Synthèse | — | — | `RAPPORT_CONSOLIDATION_FINALE.md` | à faire |

## Journal des décisions

| Date | Décision | Référence |
|---|---|---|
| 26/12/2026 | Protocole L11-BIS pré-enregistré avant mesure (variantes V1/V2 pour ML-45, familles B/C pour ML-46, règles d'adoption, graines A/B) | `PROTOCOLE_L11_BIS.md` |

## État de reprise

- Dernier SHA poussé : voir `git log` ; dernier lot terminé : L11 (`68266a0`).
- Prochaine action : implémenter l'option `validation.calibration_strategy` (défaut `bloc`), reproduire ML-47 et le
  défaut R1 du runner, puis lancer le banc `tests/performance/experiment_m04_l11bis.py`.
