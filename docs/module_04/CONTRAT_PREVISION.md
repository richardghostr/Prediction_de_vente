# Module 04 — Contrat de prévision (après L10)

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
  Une ligne `non_declare` (méthode qui ne déclare pas son origine, D-M04-76) n'est **pas** un repli : elle
  est exclue des décomptes de repli et comptée à part (`undeclared_rows`).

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

## 6. Intervalles de prévision (L09, D-M04-68 à D-M04-70, D-M04-72)

Source : `quantiles.json` du run (`version` 2). Les tables sont étalonnées sur le **bloc d'étalonnage** de la
validation, avec le modèle appris sur le train seul, puis appliquées au modèle ré-entraîné. `run.json` →
`uncertainty` en publie le résumé : méthode, niveaux étalonnés, effectifs, origines, motifs.

| Champ | Sens |
|---|---|
| `method` | `rapport réel/prévu par tranche de niveau prévu, corrigé (L09)` au jour et à la semaine ; agrégats : `résidus additifs par tranche de niveau prévu` |
| `day`, `week` | table série × jour et série × 7 jours (h 1-7, semaine complète) ; `levels` : {niveau : tranches ou `null`}, `motifs` : {niveau : motif d'abstention}, `n`, `origins`, `abstentions`, `zeros`, `horizon` |
| `aggregates` | `produit_jour`, `magasin_jour`, `entreprise_jour`, `entreprise_7j` → {unité : table} ou `null` |
| `status` | `évalué` ou motif d'abstention du bloc (aucune origine d'étalonnage) |
| `coverage_note` | couverture **empirique** (aucune garantie théorique après ré-entraînement) |

Lecture côté utilisateur :

- **Prévision ponctuelle** : `quantity_pred` (pred). **Médiane** (`mediane`, q50) : publiée à côté, jamais à sa
  place.
- **Intervalle de prévision** : 80 % = [q10, q90], 95 % = [q2,5, q97,5], 50 % = [q25, q75]. La couverture d'un
  intervalle est la part des réels qui y tombent.
- **Intervalle non étalonné** : `null`, affiché « non étalonnée », avec un motif (effectif insuffisant, une seule
  origine, ancien run, etc.). Aucun intervalle n'est inventé et aucun n'est tiré des erreurs du test.
- **Horizon non évalué** : au-delà de la fenêtre d'étalonnage (J > H), intervalles `null` ; la prévision est
  conservée et marquée « non évalué ».
- **Agrégat partiel** : il est déclaré comme en L08. La fourchette d'un total provient de l'étalonnage direct
  de ce total, jamais d'une somme de quantiles.
- **Ventes, pas demande** : une prévision porte sur les ventes enregistrées. Une rupture passée limite ce qui a
  été vendu.
- **Stock conseillé** (`stock_90`, existant) : quantile 90 % de la semaine, `null` si ce niveau n'est pas
  étalonné ou si la semaine est incomplète. Aucune recommandation nouvelle.

Export CSV (`forecasts.csv`) : `quantite_prevue`, `mediane`, `bas_80`, `haut_80`, `bas_95`, `haut_95`,
`fourchette` (« étalonnée (validation) » ou « non étalonnée »), `unite`, `devise` si connues, `evaluation`.

## 7. Unités et devises (L09, D-M04-71)

- Chemin : `labels.json` de la version de données (`units` : colonne d'unité, colonne de devise, une ligne par
  série), puis `units.json` du run, puis colonnes `unit` et `currency` des lignes prévues et des totaux.
- `model_info.units` : `status` (`unique`, `plusieurs` ou `inconnue`), `units`, `currencies`, `motif`.
- Avec plusieurs unités, un total est publié par jour **et** par unité ; le tableau de bord donne les ventes
  prévues par unité et ne trace aucun total commun ; la répartition par magasin est faite par magasin et par
  unité.
- Avec plusieurs devises, le chiffre d'affaires est publié par devise (`revenue_by_currency`), sans conversion.
- Avec une unité inconnue (ancien run, import antérieur à L09 ou fichier sans colonne d'unité), les totaux
  restent calculés et le motif est publié.
- **L10 (D-M04-75)** : aucune devise par défaut. Le tableau de bord publie `revenue_currency` (code de la devise
  unique) ou `null` avec `revenue_currency_motif`. Chaque ligne de `forecast_table` et le détail de série
  portent `currency` (`null` si inconnue ou mêlée dans la série). L'interface affiche « ¤ » et « devise non
  précisée » plutôt qu'un symbole supposé. L'écran Prévisions résume les quantités par unité et le chiffre
  d'affaires par devise, sans jamais les additionner entre eux.

## 8. Calendrier d'activité (consolidation métier, D-M04-98, D-M04-99)

- **Source** : `settings.yaml` de l'espace (clé `calendar`, schéma `horizon.settings/1.2`), lu dans
  `cfg.raw["calendar"]`. Document `{"version": 1, "entries": [...]}`. Chaque entrée porte :
  - `kind` : `weekly_closed` (avec `weekdays`, 0 = lundi), `closed` ou `open` (avec `start` et `end`) ;
  - un périmètre facultatif sur les colonnes de série (par exemple `store_id`) ;
  - `known_since` et `source`, obligatoires.
- **Statuts distingués** : jour ouvert, fermé confirmé, fermeture planifiée connue à l'origine, zéro observé,
  jour inconnu, rupture (censurée), ouverture exceptionnelle (l'emporte sur une fermeture).
- **Prévision** : un jour fermé connu à l'origine (`known_since` ≤ origine en backtest ; calendrier courant en
  production) est prévu à 0, méthode `fermeture`, motif publié. La règle s'applique après Z1, à tout modèle,
  repli, ensemble et agrégat, et les quantiles de ces jours valent 0. Elle n'est pas comptée comme un repli.
  `model_info.calendar` publie `sha256`, `closed_rows`, `trained_with` et `changed_since_training`.
  L'avertissement « Prévision nulle pour N jour(s)-série » accompagne la prévision.
- **Vérité** : un jour fermé compte pour un réel nul dans les semaines, cumuls, mois, agrégats et l'étalonnage
  hebdomadaire. Il est exclu de l'erreur quotidienne. Une vente observée un jour déclaré fermé est conservée et
  comptée (`closed_days.calendar.sales_on_closed_days`). Les métriques publient `closed_days` (lignes, prévisions
  positives, volume et part du volume prévu).
- **Propositions** : `calendar.proposals` signale un jour de semaine sans aucune valeur connue depuis au moins
  8 semaines. Il est proposé « à confirmer » et n'est jamais appliqué sans confirmation.
- **API** : `GET /api/spaces/{space}/calendar` (droit de lecture) et `PUT` (entraînement inactif, CSRF,
  422 `calendar_invalid`). Sans calendrier, rien ne change : aucune colonne `_closed` n'est posée.
