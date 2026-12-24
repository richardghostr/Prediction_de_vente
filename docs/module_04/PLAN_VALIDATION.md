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
(`null` avec motif explicite dans le JSON, D-M04-13 ; jamais `NaN`, `Infinity` ni 0).

## 4. Critères de publication (fixés avant toute évaluation finale)

Statut : **objectifs d'acceptation provisoires**, validés le 24/12/2026 ; à préciser définitivement **avant la
clôture de L02**, puis gelés (D-M04-03). Si un critère échoue en L11, il est publié comme échoué : aucun seuil
n'est assoupli après consultation du jeu final.

Un moteur M04 est publiable si, sur le jeu d'évaluation finale (moyenne des 5 graines) :

1. **Non-régression** : weekly_WAPE global à h 1-7 ≤ celui du moteur L00 (`BENCHMARK_REFERENCE.md`) mesuré sur
   les mêmes graines finales, et ≤ celui de `weekday_mean`.
2. **Par profil** : sur chaque profil, weekly_WAPE ≤ 1,05 × la meilleure baseline (naive, seasonal_naive,
   weekday_mean), ou repli documenté sur cette baseline.
3. **Biais** : |biais relatif| ≤ 5 % au global, ≤ 15 % par profil non nul.
4. **Horizons** : tout horizon proposé à l'utilisateur a une mesure ; sinon « non évalué ».
5. **Intervalles** : couverture empirique à 80 % dans [75 %, 85 %] au global, à 95 % ≥ 90 % ; **largeur
   moyenne** et **pinball loss** (quantiles 10/50/90) publiées et comparées à la référence L00 : la couverture
   seule ne suffit pas (un intervalle très large couvre tout).
6. **Stabilité** : écart relatif de weekly_WAPE entre deux graines ≤ 5 % (définition exacte au §4.1).
7. **Ressources** : entraînement de l'entreprise longue en ≤ 2 × le temps L00 et pic RSS ≤ 1 Gio.
8. **Scénario d'information** : métriques publiées dans le scénario sans plan, sauf plan saisi.
9. **Aucune régression** de la suite complète (CI Linux + Windows) ni des protections M02.

### 4.1 Règles de calcul (L01)

- **Comparabilité.** L00 et M04 sont comparés sur les **mêmes observations admissibles** (intersection des
  masques d'évaluation), la même cible (brute ou nette), les mêmes horizons et le même scénario d'information.
  Deux scores calculés sur des populations différentes ne sont jamais comparés directement.
- **Effectifs.** Chaque résultat publie ses effectifs : lignes admissibles, exclues par motif
  (`run.json` → `target`), séries évaluées et exclues de la MASE (`MASE_coverage`), par profil.
- **Métrique indéfinie.** Une métrique indisponible (`null` + motif) n'est ni une réussite ni un 0 : un
  critère qui en dépend est « non vérifiable » et compte comme non satisfait.
- **Stabilité entre graines.** Pour chaque entreprise, le modèle est entraîné avec les graines d'apprentissage
  42 et 7 sur les mêmes données ; écart = |m₄₂ − m₇| / min(m₄₂, m₇), m = weekly_WAPE test sur la population
  commune ; critère sur le maximum des écarts entre entreprises (pas leur moyenne). Les graines de données
  (`FINAL_SEEDS`) ne sont pas des graines d'apprentissage.

Toute modification de ces critères : décision datée dans `DECISIONS_ARCHITECTURE.md`, avant L11.

## 5. Contrôles automatiques

- `tests/module04/test_m04_l00_defects.py` : défauts connus en xfail strict ; un XPASS fait échouer la suite
  et impose de mettre à jour le registre.
- `test_final_seeds_sealed` : aucune graine finale dans le script de banc.
- `test_registry_matches_document` : registre Python = registre documentaire.
- `tests/module04/test_m04_l01_target.py` : politique de cible (statuts, masques, net, exclusions,
  conservation des quantités et dates, sources M03 inchangées, reproductibilité, traçabilité du run, JSON
  strict, MASE comptée).
