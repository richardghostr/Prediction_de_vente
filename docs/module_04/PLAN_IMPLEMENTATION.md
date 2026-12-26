# Module 04 — Plan d'implémentation (L00 à L11)

Chaque lot : branche `feature/module-04-data-science`, tests ciblés en local, suite complète par la CI,
rapport `RAPPORT_Lxx.md`, push, mise à jour de la PR brouillon. Un lot ne commence qu'après validation du
précédent par le propriétaire.

| Lot | Objet | Défauts | Livrables principaux | Critère d'acceptation (résumé, détail dans `PLAN_VALIDATION.md`) |
|---|---|---|---|---|
| L00 | Audit, registre, banc de référence, architecture | — | ce dossier, `benchmark_m04_reference.py`, `m04_synth.py`, `tests/module04/` | documents livrés, défauts reproduits, banc enregistré |
| L01 | Cible et données | ML-08, ML-10 | `target.py`, lecture de `day_status`, options brut / net, comptes MASE publiés | aucun jour inconnu ou imputé appris comme observé sans décision ; comptes publiés |
| L02 | Validation temporelle et fuites | ML-01, ML-02 | `protocol.py`, `availability.py`, blocs sélection / calibration / test, scénario sans plan | test différentiel plan / sans plan ; aucun réglage lisant le jeu final |
| L03 | Profilage des séries | — | `profile.py` | profils stables et explicables sur le jeu de développement |
| L04 | Caractéristiques | ML-04 (partie features) | caractéristiques valables pour h > 7 | aucune caractéristique postérieure à l'origine (test de permutation du futur) |
| L05 | Baselines et modèles statistiques | ML-05, ML-07 | replis déclarés, Croston/TSB seulement si gain mesuré, migration `eval_set` différentielle | gain par profil ≥ seuil ou modèle non ajouté |
| L06 | ML et réglage | ML-11 | réglage sur développement seul, stabilité multi-graines | écart entre graines borné |
| L07 | Sélection adaptative et replis | ML-03, ML-12 | `selection.py` | NaN jamais classé ; regret de sélection mesuré |
| L08 | Horizons et hiérarchies | ML-04, ML-09 | entraînement direct ou récursif mesuré à 7/14/28/90 ; agrégats | chaque horizon publié a une mesure ; sinon « non évalué » — **livré** (`RAPPORT_L08.md` : récursion corrigée retenue, direct rejeté, hiérarchie bottom-up, ML-28 à ML-31 résolus) |
| L09 | Incertitude et calibration | ML-06 (+ ML-32 à ML-37) | calibration sur bloc dédié | couverture empirique dans la tolérance — **livré** (`RAPPORT_L09.md`) : couverture 80 % jour au test-dev 86,3 % « long », 84,4 % « large », abstention « court » |
| L10 | Explicabilité et intégration | — | rapports, API, SPA, migrations de configuration, compatibilité des anciens runs | recette e2e synthétique, aucune régression M01-M03 — **livré** (`RAPPORT_L10.md`) : fiche explicative, ML-38 à ML-41 résolus, runner L11 préparé (essai sur données de développement seulement) |
| L11 | Validation finale | — | ouverture unique du jeu scellé | critères fixés en L00-L02, résultat publié tel quel — **exécuté** (`RAPPORT_L11.md`, 25/12/2026, `e898445`) : 7/9 critères satisfaits, C2 et C5 non satisfaits, **validation scientifique NO GO** ; ML-45, ML-46 ouverts |

Consolidation complémentaire (26/12/2026, `PROTOCOLE_CONSOLIDATION_COMPLEMENTAIRE.md`, lots K1 à K6) : bilan dans
`RAPPORT_CONSOLIDATION_COMPLEMENTAIRE.md` (D-M04-92 à 97) ; aucune validation finale ouverte.

Ordre ajusté par rapport à la consigne : la validation temporelle (L02) précède profilage et modèles, car
toute mesure ultérieure en dépend.

Traité en L07 (D-M04-53 à 58, `RAPPORT_L07.md`) — transmis à L07 par L05-L06 (D-M04-47, D-M04-52) : re-décider la marge de sélection (ML-01, ML-12) sur la validation de
développement ; pondérer couverture, abstentions et replis de chaque candidat (y compris l'abstention partielle au
sein d'une série) ; re-qualifier les seuils du repli (7 jours observés sur 56) et d'ETS (56 jours observés, ≤ 50 %
interpolés) ; tenir compte du constat L06 : LightGBM moins bon qu'ETS sur l'historique court, avance faible sur le long.

Transmis par L07 : la sélection adaptative (moteur `selection.py`, routage scellé) peut être ré-évaluée par la même
simulation imbriquée si de nouvelles données de développement le justifient ; garde-fou de couverture non éprouvé
(aucune abstention en développement) ; ETS 28 jours à réexaminer si d'autres jeux de développement sont ajoutés.
