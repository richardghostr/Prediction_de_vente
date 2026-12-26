# Module 04 — Catalogue des modèles

État au lot L05 (25/12/2026). Pour chaque modèle : définition, information lue, cas difficiles, repli et
statut. Les chiffres viennent de `benchmark/probe_l05_models.json`. Ce sont des données de développement
synthétiques, mesurées sur le bloc de **sélection** de la validation, en scénario « sans plan », sur la
population commune. Le test-dev n'est pas lu et le jeu final n'est pas ouvert. Sélection (L07) : voir la section
« Sélection après L07 ».

## Règles communes

- **Lecture.** Chaque modèle ne lit que l'historique daté au plus tard de l'origine, c'est-à-dire la veille du
  premier jour prévu, même si l'appelant lui transmet davantage. C'est testé.
- **Jours inconnus.** Un jour vide, fermé ou en rupture masquée n'est jamais une vente nulle. Un zéro observé
  reste un zéro justifié.
- **Traçabilité.** Chaque ligne prévue déclare sa méthode dans `last_fallback`, avec trois colonnes
  `fallback_method`, `fallback_source` et `fallback_motif` (D-M04-40). Les méthodes possibles sont :
  - `modele` ;
  - `historique_serie` ;
  - `meme_produit_autres_magasins` ;
  - `abstention` ;
  - `repli_membre` (ensemble seulement).
- **Repli explicable** (`src/forecasting/fallback.py`), appliqué dans cet ordre :
  1. la moyenne des jours observés de la série sur 56 jours, s'il y en a au moins 7 ;
  2. sinon, la médiane de ces niveaux pour le même produit dans les autres magasins ;
  3. sinon, l'abstention.

  Les ventes d'un magasin ne sont jamais réparties entre produits nouveaux, et aucun niveau supérieur n'est
  utilisé (D-M04-41).
- **Prévisions.** Elles sont finies et positives ou nulles. Une prévision absente n'est jamais remplacée par 0.
  - Le backtest compte les abstentions et refuse toute absence non déclarée.
  - En production, une série en abstention est retirée de la réponse et signalée (D-M04-42).

## Modèles enregistrés (`src/models/registry.py`)

| Modèle | Définition | Horizons | Cas difficiles et repli | Statut |
|---|---|---|---|---|
| `naive` | Dernière valeur **observée** répétée. | 1-90 | Aucun jour observé : repli, puis abstention. | Référence. |
| `seasonal_naive` | Même jour de semaine de la semaine k = ⌈h/7⌉, la plus récente antérieure ou égale à l'origine. Si ce jour est inconnu, la semaine observée précédente est prise, jusqu'à 4 semaines. | 1-90 | Aucun même jour observé : repli. | Référence, corrigée en L05 (ML-25). |
| `weekday_mean` | Moyenne des N = 4 semaines k₀ … k₀ + 3 (k₀ = ⌈h/7⌉), sur les jours observés. | 1-90 | Aucun jour observé : repli. | Référence, corrigée en L05 (ML-25). |
| `ets` | Holt-Winters par série, sur 365 jours avant l'origine : tendance additive amortie, saison hebdomadaire additive. | 1-90 | Il faut au moins 56 jours observés et au plus 50 % de jours interpolés. Sinon, ou en cas d'exception, de non-convergence ou de prévision non finie, ETS se replie sur la naïve saisonnière de la série, avec un motif (D-M04-44). Les processus parallèles sont bornés par la RAM (ML-27). | Candidat par défaut. |
| `lightgbm` | Modèle global « à l'origine », direct multi-horizon, contrat de caractéristiques v2 (L04). | 1-90 (précision au-delà de 7 jours non mesurée, ML-04) | Une série sans aucun jour observé avant l'origine passe par le repli explicable : le `fillna(0)` final est supprimé. La réserve passe par `eval_X`/`eval_y` (ML-07). Paramètres re-qualifiés en L06 sur la validation de développement : `min_child_samples` 300, cible relative, apprentissage des promotions `realise` (D-M04-48 à 51) ; graine et réglages publiés dans `describe()["training"]`. | Candidat par défaut. |
| `ensemble` | Moyenne simple des membres (par défaut `weekday_mean`, `ets`, `lightgbm`). | comme les membres | S'abstient si un membre s'abstient. `repli_membre` si un membre a utilisé un repli. | Candidat par défaut. |
| `xgboost` | Modèle historique par série (`src/models/gbm.py`). | 1-7 | Ne déclare pas de repli : `non_declare` dans le backtest. | Hors candidats par défaut, conservé pour compatibilité. |

## Modèles évalués et rejetés en L05

Croston, SBA et TSB sont implémentés dans `src/models/intermittent.py`.
- Les formules et références figurent dans l'en-tête du module.
- Ils sont vérifiés sur des exemples calculables à la main dans `tests/module04/test_m04_l05_intermittent.py` :
  série constante, intermittente, entièrement nulle, long intervalle, jours inconnus, taux changeant.
- Ils mettent à jour leurs états sur les seuls jours observés, avec α = β = 0,1 fixes.

Règle d'intégration fixée **avant** la mesure (D-M04-45). Un modèle intermittent doit, sur le profil
`intermittent` de l'entreprise longue, réduire le weekly_WAPE d'au moins 5 % par rapport au meilleur de :
- `naive`, `seasonal_naive` et `weekday_mean` ;
- ETS.

Il ne doit pas non plus dégrader `faible_volume` de plus de 5 %.

Résultats sur le bloc de sélection (weekly_WAPE, population commune) :

| Profil | Meilleure référence | ETS | Croston | SBA | TSB |
|---|---|---|---|---|---|
| intermittent, long, h 1-7 | 0,770 (`seasonal_naive`) | **0,704** | 0,756 | 0,749 | 0,729 |
| faible_volume, long, h 1-7 | 0,449 (`weekday_mean`) | **0,434** | 0,451 | 0,449 | 0,500 |
| intermittent, long, h 1-28 | 0,628 (`weekday_mean`) | **0,345** | 0,481 | 0,481 | 0,562 |
| intermittent, court, h 1-7 (indicatif) | 0,773 (`weekday_mean`) | 0,636 | 0,637 | 0,637 | 0,837 |

**Décision : Croston, SBA et TSB sont rejetés** (décision du propriétaire confirmée en L06, D-M04-47 : hors du
catalogue actif, **sans conclure à leur infériorité universelle** ; la mesure ne porte que sur les données de
développement synthétiques).
- Aucun ne bat ETS sur le profil intermittent, ni à l'horizon 7 ni à l'horizon 28.
- SBA est biaisé vers le bas sur les profils réguliers, comme attendu de sa correction (1 − α/2). Par exemple,
  son biais vaut −13 % sur `saison_tendance` à l'horizon 28 de l'entreprise longue.
- Ces modèles ne sont **pas enregistrés** dans `MODEL_CLASSES`. Le module reste dans le dépôt, testé, pour
  rendre la mesure reproductible et pour L07.
- Ils pourront être réévalués si L07 introduit une sélection par profil sur d'autres données de développement.

## LightGBM après L06 (bloc de sélection, développement, sans plan, moyenne des graines 42 et 7)

| Entreprise | ETS | Paramètres hérités | `min_child_samples` 300 | Écart entre graines (hérités → 300) |
|---|---|---|---|---|
| longue (40 séries, 2 513 lignes) | 0,1047 | 0,1061 | **0,1011** | 5,1 % → 0,2 % |
| courte (16 séries, 336 lignes, indicatif) | **0,1032** | 0,1517 | 0,1389 | 0,9 % → 3,4 % |

Sur l'historique court, LightGBM reste moins bon qu'ETS et biaisé vers le bas (−10 %) : la sélection L07 tranche.
Détail : `RAPPORT_L06.md`.

## Sélection après L07

Moteur `src/forecasting/selection.py` (D-M04-54) : validité des scores, admissibilité par la couverture,
population commune des admissibles, weekly_WAPE (MAE si indéfini pour tous), tolérance de 1 % puis le plus
simple. **Aucun modèle de référence privilégié** (D-M04-55). Un seul modèle par run, le même pour toutes les
séries : la sélection par profil ou par série n'a pas démontré de gain (D-M04-57).

Simulation imbriquée (origines évaluées avec une décision apprise avant elles), weekly_WAPE réalisé :

| Entreprise | Choix global | toujours `ets` | toujours `ensemble` | par profil | par série |
|---|---|---|---|---|---|
| longue (40 séries) | 0,1017 (`lightgbm`) | 0,1039 | 0,1029 | 0,1013 | 0,1099 |
| large (80 séries) | 0,0968 (`lightgbm`) | 0,0975 | 0,0961 | 0,0965 | 0,1026 |
| courte (indicatif) | 0,1181 (`ets`) | 0,1181 | 0,1352 | 0,1208 | 0,1208 |

ETS reste le meilleur modèle fixe sur l'intermittence (0,640 contre 0,727 pour le choix global, entreprise
longue). Détail : `RAPPORT_L07.md`.

## Coûts mesurés (bloc de sélection, entreprise longue, 40 séries, h 1-7)

| Modèle | Durée (apprentissage + backtest, s) | Pic RSS du processus (Mio) |
|---|---|---|
| naive, seasonal_naive, weekday_mean | 0,8-0,9 | 92-93 |
| croston, sba, tsb | 0,9 | 84 |
| ets (séquentiel : moins de 50 séries) | 33 | 168 |
| lightgbm | 4,8 | 256 |

Processus ETS parallèles, mesurés sur 120 séries pour une origine :
- chaque processus enfant culmine à 151 Mio ;
- avec 4,15 Gio libres, 12 processus (le nombre de cœurs) totalisent 1 805 Mio et prennent 3,8 s, contre 7,7 s
  avec 2 processus ;
- avec 2 Gio libres, la borne `ets_workers` en autoriserait 6.

## Horizons après L08

- **Stratégie par nature du modèle** (D-M04-61) :
  - `naive`, `seasonal_naive`, `weekday_mean`, `ets` et les intermittents prévoient tout l'horizon en un appel,
    depuis la vraie origine ;
  - `lightgbm` (appris à H = 7) avance par blocs de 7 jours, les prévisions réinjectées servant de décalages
    seulement ;
  - l'ensemble prévoit chaque membre selon sa stratégie.
- **Modèle direct par horizon** (`lightgbm` appris à H = 14, 28, 90) : évalué et **rejeté** (D-M04-67), moins bon
  que la récursion sur « long » et « large » (−2 à −22 % sur J8+).
- **Précision par tranche** (`RAPPORT_L08.md` §4, `benchmark/experiment_l08_horizons.json`) : sur « long », la
  WAPE hebdomadaire de `lightgbm` va de 0,118 (J1-7) à 0,111 (J29-90). Chaque run publie sa propre
  qualification (`run.json` → `horizons`).
