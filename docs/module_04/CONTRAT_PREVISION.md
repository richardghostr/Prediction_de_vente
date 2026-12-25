# Module 04 — Contrat de prévision (après L08)

Ce document décrit ce que publie une prévision : `src.inference.predict.forecast`, l'API `/predict` et le service
de l'interface. Toute évolution de ce contrat est une décision datée (`DECISIONS_ARCHITECTURE.md`).

## 1. Origine et horizons

- **Origine commune** : le dernier jour du jeu.
  - Une série arrêtée plus tôt reçoit des jours **inconnus** jusqu'à l'origine, jamais des ventes nulles.
  - Un avertissement donne leur nombre ; `model_info.series_ending_early` le publie.
  - Ce point corrige ML-29 (D-M04-62).
- **Horizon** : de 1 à 90 jours. Chaque série est prévue pour h = 1 … horizon (`per_series.h`).
- **Stratégie** (`model_info.strategy`, D-M04-61) :
  - **directe depuis l'origine** : références, ETS, intermittents, et tout modèle à l'intérieur de son horizon
    d'entraînement H ;
  - **récursive par blocs de H jours** : modèles à décalages au-delà de H. Les prévisions réinjectées servent de
    décalages et ne sont jamais comptées comme ventes observées (ML-28).
- **Préfixes.** La prévision à h jours est exactement le début de la prévision plus longue (tests
  `test_each_strategy_covers_each_horizon_and_short_is_prefix`). Le service découpe donc la prévision à 28 jours
  pour 7 et 14 jours.

## 2. Qualification de l'horizon (D-M04-66)

- **`run.json` → `horizons`.** Une entrée par horizon (7, 14, 28, 90), avec le statut **« évalué »** ou
  **« non évalué »** et son motif. Elle contient :
  - les tranches J1-7, J8-14, J15-28 et J29-90 : MAE, WAPE, biais quotidiens, WAPE des semaines complètes,
    origines et lignes ;
  - la WAPE des semaines complètes, avec le nombre de semaines partielles écartées ;
  - l'erreur cumulée à h ;
  - les mois civils complets, avec le nombre de mois partiels ;
  - la couverture : abstentions et replis.
- **Seuils.** Moins de 3 origines de validation à fenêtre complète, ou moins de 200 lignes dans une tranche :
  **« non évalué »**. La qualification n'est jamais déduite de l'horizon d'entraînement.
- **`model_info.horizon_qualification`.** Le statut mesuré qui couvre l'horizon demandé : celui du plus petit
  horizon qualifié qui lui est supérieur ou égal.
  - L'avertissement d'horizon cite la précision mesurée au-delà de J+H, ou dit « non évalué ».
  - Run d'avant L08 : « non évalué » au-delà de H.

## 3. Lignes par série (`per_series`)

Colonnes :

- `date`, colonnes de série, `h` ;
- quantité prévue `<cible>_pred` ;
- `price`, `on_promo` : scénario connu à l'origine, voir `availability` ;
- `revenue_pred` = quantité × prix, **inconnu (null)** si le prix est inconnu ;
- `fallback_method` : `modele`, `historique_serie`, `meme_produit_autres_magasins`, `repli_membre`.

Une série en **abstention** est retirée des lignes. Elle est listée dans `model_info.abstained_series` et comptée
dans `model_info.fallback`. Ce n'est jamais un 0.

## 4. Totaux et agrégats (D-M04-63, D-M04-65)

- **`total`** : une ligne par jour, qui est la somme des séries.
  - `<cible>_pred` : somme des quantités prévues.
  - `revenue_pred` : **null** si une contribution n'a pas de prix ou si une série est en abstention.
  - `revenue_known`, `revenue_rows_without_price` : somme connue et nombre de contributions sans prix.
  - `missing_contributions` : séries en abstention ce jour-là.
  - `partial` : vrai si l'une des deux conditions précédentes est remplie.
  - API : `null`, jamais NaN.
- **`model_info.hierarchy`** (`hierarchy.summary`) :
  - méthode bottom-up ;
  - contrôles exacts : Σ produits = Σ magasins = entreprise chaque jour, jours = semaines = mois ;
  - pour chaque niveau (produit, magasin, entreprise) et chaque période (jour, semaine, mois) : nombre
    d'agrégats, partiels, périodes incomplètes, agrégats avec abstention, chiffre d'affaires inconnu ;
  - `series_excluded` et `partial_by_abstention` ;
  - `quantiles_agreges: false` : les quantiles ne sont jamais additionnés (L09).
- **Semaines** : 7 jours consécutifs depuis l'origine. **Mois** : mois civils. Une période que la prévision ne
  couvre pas entièrement est **partielle**.
- **Unités et devises** : si des colonnes `unit` et `currency` sont transmises, elles font partie de la clé
  d'agrégation. Le chemin de prévision actuel ne les reçoit pas : l'import (M03) bloque les unités mélangées au
  sein d'une série et signale les unités multiples entre séries (`units.several`). Ce point est une limite
  publiée dans `RAPPORT_L08.md`.
- **Indicateurs du service** :
  - `kpi.revenue` vaut `null` dès qu'un prix manque ; `kpi.revenue_known` et `kpi.revenue_rows_without_price`
    sont publiés ;
  - le chiffre d'affaires d'une série vaut `null` si l'un de ses jours n'a pas de prix ;
  - l'interface affiche ces totaux comme « partiels ».

## 5. Métriques multi-horizons (`src/evaluation/horizons.py`, D-M04-64)

| Mesure | Définition |
|---|---|
| quotidienne | MAE, WAPE, biais par tranche J1-7, J8-14, J15-28, J29-90 |
| semaines complètes | Σ par série × origine × semaine h = 7k+1 … 7k+7 ; semaine non couverte par la fenêtre : exclue et comptée |
| cumulée à h | \|Σ prévu − Σ réel\| / Σ réel sur j1 … h, par série × origine dont la fenêtre atteint h |
| mois civils | mois entièrement dans ]o, o + h] ; mois partiels exclus et comptés |

- Population : lignes à vérité admissible ; abstentions comptées à part.
- Une comparaison entre modèles se fait sur la population commune.
- Indéfini : `null` avec un motif.
