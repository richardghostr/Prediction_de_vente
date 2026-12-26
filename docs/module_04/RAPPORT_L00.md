# Module 04 — Rapport du lot L00 (audit scientifique, architecture cible, banc de référence)

Date : 24/12/2026. Branche `feature/module-04-data-science`, issue de `main` `3b1f1b7`. Moteur de production
**non modifié**. Données exclusivement synthétiques.

## 1. Verdict

**L00 livré, en attente de validation.** Aucun défaut n'exige de confinement immédiat (pas de perte de données
ni de faille). Les défauts P1 rendent les performances affichées optimistes ou non mesurées.

## 2. Défauts confirmés (détail : `REGISTRE_DEFAUTS_ML.md`)

| Id | Prio. | Résumé | Preuve |
|---|---|---|---|
| ML-01 | P1 | Réglages (marge 25 %, mise à l'échelle, jours fériés) choisis sur le test | code |
| ML-02 | P1 | Promotion future réelle utilisée en validation ; sans plan, séries promo 0,089 → 0,116 | banc |
| ML-04 | P1 | Horizons > 7 : KeyError à l'entraînement, inférence 8-90 j non mesurée | test + banc |
| ML-03, 05, 06, 07, 08, 11, 12 | P2 | NaN en sélection, 0 silencieux, calibration sur la sélection, `eval_set`, cible et statuts, graine, marge de référence | test / banc / code |
| ML-09, 10 | P3 | Hiérarchie absente, MASE silencieuse | code |

## 3. Banc initial

Voir `BENCHMARK_REFERENCE.md` §3 à §5. Faits saillants : long, LightGBM 0,084 de weekly_WAPE au test-dev
(meilleur, retenu) ; court, LightGBM retenu par la marge de référence alors qu'ETS (0,098) et l'ensemble (0,086)
font mieux hors échantillon ; intermittent et faible volume > 0,37 pour toutes les méthodes.

## 4. Tests et contrôles

| Contrôle | Commande | Résultat |
|---|---|---|
| Ensemble M04 | `pytest -o addopts="" -q -rxX tests/module04` | 7 réussis, 6 xfail stricts (ML-03 ×2, ML-04, ML-05 ×2, ML-07) |
| Lint bloquant | `flake8 src tests --select=E9,F63,F7,F82` | 0 |
| Banc complet | `benchmark_m04_reference.py --save …` | code de sortie 0, 0 modèle « non mesuré », journal QA 223 |
| Suite complète | CI de la PR (Linux 3.11 + Windows) | voir l'état de la PR |

## 5. Décisions proposées

D-M04-01 à D-M04-10 (`DECISIONS_ARCHITECTURE.md`) ; notamment jeu final scellé, requalification des
anciennes mesures test, critères de publication fixés d'avance (`PLAN_VALIDATION.md` §4), scénario sans plan
par défaut, horizon non mesuré = « non évalué ».

## 6. Ressources

Banc complet ≈ 6 min (ETS long 221 s, le plus long) ; pic RSS 317 Mio (LightGBM) ; un processus à la fois ;
RAM libre au départ 2,06 Go. Garde-fou ramené de 2 à 1 Gio, justifié par le pic mesuré. Dossiers temporaires
supprimés ; aucun processus QA actif.

## 7. Risques et décisions du propriétaire

1. Valider les critères de publication (`PLAN_VALIDATION.md` §4) **avant** toute évaluation finale.
2. Décider si l'interface doit afficher dès maintenant « non évalué » au-delà de 7 jours (recommandé, hors L00).
3. Cible par défaut brute (D-M04-10) ou nette.
4. Le banc est synthétique : la transposition à des données réelles exige une autorisation explicite.
5. Réserves maintenues : SEC-06, SEC-07 (aucune exposition publique), ING-16, ING-24.

## 8. Recette graphique

Non réalisée (facultative, aucun changement d'interface en L00).
