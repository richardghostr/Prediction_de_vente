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

Suite complète locale sur `9c9adae` (code et tests figés) :

```
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 python -X utf8 -m pytest -o addopts="" -q -rxXfs -p no:cacheprovider tests
1879 passed, 10 skipped, 2 warnings in 889.53s (0:14:49)   (journal 294)
```

- Défauts connus : 0 xfail, 0 XPASS, 0 échec.
- Comparaison avec la référence d'avant L13 (journal 285, 1 850 réussis, 10 ignorés) : 29 tests de plus
  (L13, L14, L15).
- Lint bloquant (`flake8 --select=E9,F63,F7,F82`) : 0.

CI GitHub (Linux 3.11 et Windows) :
- **succès** sur `43fc3d1`, `69cc1dc`, `35fa2cd` et `9c9adae` ;
- **échec** sur `7732dfa`, au premier passage, sur un test M03 sensible au temps
  (`test_m03_l08_queue.py::test_async_wait_does_not_hold_api_threads`, `assert 12 <= 40 // 4`, job Linux).
  Ce commit ne touche qu'un script de banc et son JSON ; le commit suivant (`9c9adae`), avec le même `src`,
  passe. La relance du job est rapportée dans `RAPPORT_CONSOLIDATION_FINALE.md` (addendum). Le test n'a pas
  été modifié. Le risque est inscrit au registre (CI-TEMPS-M03).

## 6. Ce qui n'a pas été fait

- **Remesure sur la machine cible de production** (RESS).
- **Purge ou rétention du journal** : décision du propriétaire (JOURNAL-TAILLE).
- **Charge réelle et streaming** (SEC-06), **HTTPS et domaine** (SEC-07) : inchangés, toujours bloquants
  pour une exposition publique.
- **Recette graphique manuelle** : non réalisée (facultative).
