# Module 03 — Synthèse de validation (clôture L10)

> **État courant consolidé (19/12/2026)** : ce rapport reste l'historique de sa date. Statuts à jour de SEC-06, SEC-07, Docker non root et GitGuardian : [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

SHA validé `81defb9` (code identique à `e7ea8ab` ; les commits suivants ne touchent que la documentation et les
résultats de mesure). Données exclusivement synthétiques. Journaux : `%LOCALAPPDATA%\Horizon-QA\maintenance\logs`.

| Preuve | Résultat | Environnement | Journal |
|---|---|---|---|
| Suite complète | 1 408 réussis, 0 échec, 9 ignorés (raisons : [RAPPORT_L10.md](RAPPORT_L10.md) § 12) | Windows 11, Python 3.14.1 | 197 |
| CI Linux (suite complète, lint) | 1 404 réussis, 13 ignorés (tests propres à Windows), lint vert | Ubuntu, Python 3.11 | 204 |
| CI Windows | worker 3.11 et 3.14 (imports CSV/XLSX/ZIP réels, natif et venv), cycle de vie, nettoyage (10/10), PowerShell 5.1 et 7 (29 + 29) | windows-latest | 204 |
| GitGuardian (PR) | pass ; 4 incidents historiques non classifiés, distincts | GitHub | — |
| Recette HTTP | 144/144, dont pipeline ML réel en 14 étapes | serveur isolé, port 8017 | 199 |
| Recette Edge L08 | 60/60 | Edge headless | 200 |
| Recette Edge L09 | 45/45 | Edge headless | 201 |
| Accessibilité et mobile | 171/171 (375, 768, 1 366 px ; arbre d'accessibilité, pas de lecteur d'écran) | Edge headless | 202 |
| Indépendance de l'ordre | deux ordres : mêmes résultats | Edge, HTTP | 183-191 |
| Benchmark | 10 k → 500 k lignes, ancien et guidé, empreintes identiques, totaux exacts, sans régression vs L09 | arbre figé `231fb2b` | 193-196 |
| Sonde `FutureWarning` (ING-28) | aucune pandas ; LightGBM `eval_set` transmis au module 04 | Windows | 192 |

Critères de clôture ([PLAN_VALIDATION.md](PLAN_VALIDATION.md) § 6) :

| Critère | État |
|---|---|
| 1. ING P1 corrigés, sonde verte et test dédié | atteint, sauf ING-16 (P1) **partiel**, documenté avec plan |
| 2. Entreprises synthétiques vertes de bout en bout | atteint (A à CL, L08/L09 ; A, C, F, H au navigateur) |
| 3. Conservation prouvée | atteint (totaux exacts à chaque scénario et volume) |
| 4. Suite sans nouvel échec, Windows et Linux, Python 3.11 | atteint |
| 5. Isolation M02 étendue aux nouvelles routes | atteint |
| 6. Benchmark publié, SEC-06 mis à jour | atteint ; SEC-06 ouvert |
| 7. Documentation à jour, contradictions résolues | atteint |

Non validé : Docker et cgroup, Linux natif pour les performances, charge HTTP soutenue, proxy HTTPS cible, lecteur
d'écran réel, 1 M lignes en L10.
