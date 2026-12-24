# Module 04 — Plan de validation

## 1. Jeux de données (synthétiques uniquement)

| Jeu | Source | Usage | Accès |
|---|---|---|---|
| Développement | `m04_synth.company(DEV_SEED)` : entreprise longue (730 j) et courte (160 j) | réglages, choix de conception, rapports de lot | libre |
| Validation de lot | origines internes du jeu de développement (validation du découpage `plan_splits`) | sélection et calibration | libre, jamais pour publier une performance finale |
| Test-dev | dernier bloc du découpage du jeu de développement | suivi entre lots | lecture seule, aucun réglage dessus (comparaison seulement) |
| Évaluation finale | `m04_synth.company(s)` pour `s` dans `FINAL_SEEDS` (91001-91005) | L11 uniquement, une seule fois | scellé : aucune référence dans les scripts de développement (test automatique) |

Aucune donnée réelle ni externe sans autorisation écrite du propriétaire.

## 2. Profils couverts

saison_tendance, stable, intermittent, faible_volume, rupture_regime, ruptures_stock, promotions,
nouveau_produit, toujours_nul, aberrations ; multi-magasin (S1-S4) ; historique court (entreprise « court »).

## 3. Mesures

Par modèle, profil, horizon (1-7, 8-14, 15-28, 29-90) et niveau (série, magasin, total) : MAE, RMSE, WAPE,
weekly_WAPE, MASE (séries exclues comptées), biais relatif ; couverture des intervalles 50/80/95 % ; temps
d'entraînement et d'inférence ; pic RSS ; écart entre graines. Une valeur non calculable est « non mesuré »
(ou NaN dans le JSON), jamais 0.

## 4. Critères de publication (fixés avant toute évaluation finale)

Un moteur M04 est publiable si, sur le jeu d'évaluation finale (moyenne des 5 graines) :

1. **Non-régression** : weekly_WAPE global à h 1-7 ≤ celui du moteur L00 (`BENCHMARK_REFERENCE.md`) mesuré sur
   les mêmes graines finales, et ≤ celui de `weekday_mean`.
2. **Par profil** : sur chaque profil, weekly_WAPE ≤ 1,05 × la meilleure baseline (naive, seasonal_naive,
   weekday_mean), ou repli documenté sur cette baseline.
3. **Biais** : |biais relatif| ≤ 5 % au global, ≤ 15 % par profil non nul.
4. **Horizons** : tout horizon proposé à l'utilisateur a une mesure ; sinon « non évalué ».
5. **Intervalles** : couverture empirique à 80 % dans [75 %, 85 %] au global, à 95 % ≥ 90 %.
6. **Stabilité** : écart relatif de weekly_WAPE entre deux graines ≤ 5 %.
7. **Ressources** : entraînement de l'entreprise longue en ≤ 2 × le temps L00 et pic RSS ≤ 1 Gio.
8. **Scénario d'information** : métriques publiées dans le scénario sans plan, sauf plan saisi.
9. **Aucune régression** de la suite complète (CI Linux + Windows) ni des protections M02.

Toute modification de ces critères : décision datée dans `DECISIONS_ARCHITECTURE.md`, avant L11.

## 5. Contrôles automatiques

- `tests/module04/test_m04_l00_defects.py` : défauts connus en xfail strict ; un XPASS fait échouer la suite
  et impose de mettre à jour le registre.
- `test_final_seeds_sealed` : aucune graine finale dans le script de banc.
- `test_registry_matches_document` : registre Python = registre documentaire.
