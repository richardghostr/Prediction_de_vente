# Module 04 — Rapport L14 (performances, résilience, compatibilité, recette, risques)

Date : 26/12/2026. Branche `feature/module-04-data-science`.

Commits :
- `35fa2cd` : reproduction de ML-52 en xfail strict.
- `0fe2196` : correction de ML-52.
- `7732dfa` : banc de performance.
- `9c9adae` : recette E2E et rapport automatique L15.

Données : synthétiques uniquement. Graines de développement nouvelles : 31401 et 31402 pour le banc,
graines fixes pour la recette. Aucune donnée réelle, aucune graine finale.

## 1. Synthèse

| Volet | Résultat | Document |
|---|---|---|
| Performance (L00 / `e898445` / consolidé) | Consolidé ≈ L11 (+2,4 % sur « long », dans le bruit) ; ×1,8 par rapport à L00 ; mémoire identique (≈ 364 Mio) ; une émission du journal = 54 octets par ligne | `REVUE_PERFORMANCE_L14.md`, `benchmark/l14_performance.json` |
| Résilience | 9 cas testés (journal corrompu, autre schéma, écriture interrompue, temporaires, réels illisibles, émission jamais réécrite, absence de journal, modèle d'avant Z1) ; **ML-52 reproduit puis corrigé** | `test_m04_l14_resilience.py` |
| Compatibilité historique | Artefacts d'avant L12 et L13 lus sans migration, avec un motif ; un seul recalcul du suivi à la première consultation | `COMPATIBILITE_L14.md` |
| Recette E2E, deux organisations | HTTP 81/81 ; navigateur 35/35 (Edge headless, ordinateur et mobile) ; 0 erreur JS | `RECETTE_E2E_L14.md` |
| Non-régression M01 à M03 | voir §5 | — |
| Risques | Registre consolidé ; nouveaux : SUIVI-HAUSSE, JOURNAL-TAILLE, JOURNAL-COURSE, latence de la prévision à 90 jours | `REGISTRE_RISQUES.md` |

Critère 7 de L11 : **non modifié**. Le banc L14 n'est pas un critère d'acceptation.

## 2. Défaut reproduit et corrigé : ML-52 (P3)

- **Constat.** `journal.issues` sautait une métadonnée d'émission illisible (JSON tronqué) ou d'un autre
  schéma sans la compter : `journal_unreadable` restait à 0. L'émission disparaissait du suivi, et la semaine
  retombait en rejeu sans signalement.
- **Reproduction.** `test_ml52_unreadable_journal_metadata_is_counted_not_silently_ignored[corrompu|autre_schema]`,
  en xfail strict au commit `35fa2cd`, avec échec vérifié (2 xfailed).
- **Correction** (`0fe2196`). `journal.scan` renvoie les émissions lisibles et le nombre de métadonnées
  illisibles : JSON invalide, schéma inconnu, champs obligatoires absents, identifiant différent du nom de
  fichier, ou lignes absentes. Le compteur est publié à trois endroits :
  - `tracking.journal_weeks` ;
  - `explain.monitoring` (`journal_unreadable`) ;
  - la page Fiabilité (note « prévision(s) émise(s) illisible(s) »).
- **Suivi du défaut.** Le marqueur xfail a été retiré et ML-52 est passé dans `RESOLVED_DEFECTS` dans le même
  commit. Registre : RÉSOLU L14.

## 3. Performance (résumé)

Le détail est dans `REVUE_PERFORMANCE_L14.md`. Les mesures sont uniques par moteur, faites sur une seule
machine.

| « long » (40 séries, 730 j) | L00 | M04 L11 | M04 consolidé |
|---|---|---|---|
| Apprentissage (s) | 55,3 | 90,9 | 93,8 |
| Test (s) | 52,2 | 95,0 | 96,3 |
| Prévision 90 j (s) | 0,57 | 4,41 | 4,64 |
| Pic de l'arbre de processus (Mio) | 360,9 | 362,8 | 363,6 |
| Run et rapports (Mo) | 2,70 + 2,76 | 3,34 + 2,99 | 3,56 + 3,20 |

## 4. Recette E2E (résumé)

La recette L10 est réutilisée et étendue d'un parcours de suivi dans l'organisation B :
- import et entraînement ;
- prévision montrée, donc émise ;
- ventes d'avril ajoutées sans réentraînement ;
- semaine du 31/03 comparée à l'émission, trois semaines rejouées et marquées ;
- suivi invisible pour l'organisation A ;
- côté navigateur, carte de suivi sur ordinateur et sur mobile.

Un seul KO au premier passage, dû à une expression de la recette (`\b` devant « é ») ; corrigé et rejoué en
entier, sans affaiblir l'assertion (`RECETTE_E2E_L14.md` §4).

## 5. Tests

La suite complète locale (journal 294) et la CI sont rapportées dans l'addendum ci-dessous.

## 6. Ce qui n'a pas été fait

- **Remesure sur la machine cible de production** (RESS).
- **Purge ou rétention du journal** : décision du propriétaire (JOURNAL-TAILLE).
- **Charge réelle et streaming** (SEC-06), **HTTPS et domaine** (SEC-07) : inchangés, toujours bloquants
  pour une exposition publique.
- **Recette graphique manuelle** : non réalisée (facultative).
