# Module 03 — Qualité des données avant publication (L04)

> Public : développeurs et relecteurs d'Horizon. Code : `src/ingestion/quality/` (rapport, politique,
> quarantaine, règles) et `src/workspace/ingest.py` (`normalize`, `ingest`). Politiques par défaut :
> [POLITIQUES_TRANSFORMATION.md](POLITIQUES_TRANSFORMATION.md). Quarantaine : [QUARANTAINE.md](QUARANTAINE.md).

## 1. Principe

Le moteur décrit, l'utilisateur décide, rien n'est publié avant. Chaque import suit sept étapes :

| Étape | Ce qui se passe | Où |
|---|---|---|
| Observation | lignes brutes lues par le lecteur unifié (L02) avec la correspondance validée (L03) | `normalize`, entrée |
| Diagnostic | chaque règle produit une `Anomaly` : règle, gravité, nature, exemples, conséquence | `quality/rules/*`, `normalize` §1-9 |
| Proposition | option par défaut **seulement** quand elle ne détruit ni n'invente rien ; sinon `default = None` | `Anomaly.options`, `Anomaly.default` |
| Décision | l'utilisateur choisit parmi les options proposées par le **serveur** ; une décision inconnue, hors options ou visant un BLOCKER est refusée | `policy.check_decisions`, `normalize.ask` |
| Transformation | appliquée et tracée (`Transformation` : avant, après, origine règle ou décision) | `normalize` |
| Vérification | invariants de comptage et de conservation, sinon `QualityError` | `Counts.check`, `normalize` §11 |
| Publication | données, `data_quality.json`, `quarantine.csv` et politique dans **la même transaction ING-05** | `ingest` |

Tant qu'une anomalie attend une décision, `normalize` lève `QualityDecisionRequired` (sous-classe de
`DataValidationError`) avec le rapport ; l'API répond 422 `quality_decisions_required` et rien n'est publié.

## 2. QualityReport (JSON strict, versionné)

`report.SCHEMA_VERSION = "1.0"`, `ENGINE_VERSION = "1.0.0"`, `RULE_VERSION` (règles). Document produit par
`QualityReport.to_document()` ; relu par `from_document()` (refus d'une version majeure différente).

- **Comptes** `counts` : `received`, `accepted`, `quarantined`, `excluded` (invariant
  `accepted + quarantined + excluded == received`, vérifié avant publication).
- **Anomalies** : `id` stable (`<règle>:<sha256(règle|fichier|feuille|colonne)[:10]>`), `rule_id`,
  `severity` (BLOCKER, ERROR, WARNING, INFO), `nature` (TECHNICAL, BUSINESS), `category`, `description`,
  `consequence`, `action`, `rows`, `file`, `sheet`, `column`, `examples` (5 au plus, 80 caractères au plus),
  `needs_confirmation`, `reversible`, `state`, `options`, `default`.
- **Décisions** retenues, **transformations** tracées, `pending` (anomalies sans décision ni défaut),
  `blockers`, `publishable`, `day_status` (compte par statut), `before_after` (lignes, quantités).
- **Aucun score global** : la qualité d'un fichier n'est pas un nombre.
- Sérialisation `allow_nan=False` : aucune valeur non finie.

Un BLOCKER n'a jamais d'option ; aucune décision ne le lève (`QualityError`).

## 3. Règles

Gravité : **B** BLOCKER, **E** ERROR, **W** WARNING, **I** INFO. Défaut « — » : décision obligatoire.

| Règle | Gr. | Catégorie | Défaut | Options | Effet |
|---|---|---|---|---|---|
| `duplicates.technical` | W | doublons | `exclude` | exclude, keep | même ligne exportée deux fois avec son n° de ligne : comptée une fois |
| `duplicates.identical_kept` | I | doublons | — | — | lignes identiques **sans** identifiant de ligne : ventes distinctes, conservées |
| `returns.cancelled_lines` | W | retours | `exclude` | exclude, keep | commandes annulées (colonne de statut) écartées |
| `lines.test_orders` | W | structure | `exclude` | exclude, keep | « TEST » dans une colonne de statut ou de référence (ING-27) |
| `lines.test_value_elsewhere` | W | structure | `keep` | exclude, keep | « TEST » ailleurs (nom de client…) : vraie valeur (ING-27) |
| `identifiers.implicit_store` | I | identifiants | — | — | pas de colonne magasin : `__single__` (D01, ING-25) |
| `identifiers.store_recovered` | I | identifiants | — | — | magasin retrouvé dans une autre colonne |
| `identifiers.reserved_value` | E | identifiants | quarantaine | — | `__single__` écrit dans le fichier |
| `identifiers.missing_product_id` / `_store_id` | E | identifiants | quarantaine | — | identifiant vide |
| `identifiers.na_marker_kept` | I | identifiants | — | — | « NA », « NULL »… gardés comme codes |
| `identifiers.similar_*` | W | identifiants | `keep_distinct` | keep_distinct, merge | codes qui ne diffèrent que par l'écriture : jamais réunis sans décision (ING-01) |
| `temporal.unreadable_dates` | B | structure | — | — | plus de 20 % de dates illisibles : refus |
| `temporal.unreadable_date` | E | temporel | quarantaine | — | date illisible |
| `missing.quantity_unreadable` | E | manquants | quarantaine | — | quantité vide ou illisible ; jour marqué `invalid` |
| `prices.non_positive` | W | prix | `unknown` | unknown | prix ≤ 0 laissé inconnu, vente gardée |
| `prices.extreme` | W | prix | `keep` | keep, unknown | prix 20 fois au-dessus ou en dessous de la médiane du produit |
| `units.mixed` | B | unités | — | — | plusieurs unités dans une même série : refus (jamais d'addition) |
| `units.several` | I | unités | — | — | unités différentes entre séries |
| `prices.mixed_currency` | W | prix | `unknown` | unknown | plusieurs devises dans une série : prix inconnus, aucune conversion |
| `prices.several_currencies` | I | prix | — | — | devises différentes entre séries, jamais converties |
| `temporal.isolated_dates` | W | temporel | `keep` | keep, exclude | paquet de dates loin du reste : gardé jusqu'à décision (ING-10) |
| `returns.net_only` | W | retours | — | net | une valeur par jour avec des négatifs : confirmer le net (ING-07) |
| `returns.negative_lines` | W | retours | `returns` | returns, corrections | lignes négatives parmi des ventes : retours à part (ING-07) |
| `outliers.round_quantity` | W | valeurs extrêmes | `keep` | keep, unknown | 100, 200… pour un article vendu par unités |
| `series.no_sales` | I | temporel | — | — | série sans aucune vente : écartée, tracée |
| `series.before_first_sale` | I | temporel | — | — | lignes avant la première vente : ignorées, tracées |
| (fréquence) | B | structure | — | — | données hebdomadaires ou mensuelles : refus |
| `temporal.closed_weekday` | I | temporel | `unknown` | unknown, closed | jour de semaine jamais vendu : fermeture proposée |
| `missing.absent_days` | I / W | manquants | — | — | jours absents : inconnus (défaut) ou zéros imputés (choix explicite) |
| `prices.unknown_before_first` | I | prix | — | — | jours sans prix avant le premier prix observé |
| `outliers.robust` | I | valeurs extrêmes | — | — | médiane + 10 MAD **et** Q3 + 3 IQR ; signalé, jamais retiré ni écrêté |
| `temporal.launch_stop` | I | temporel | — | — | lancements et arrêts de séries |
| `quarantine.rows` | E | structure | — | exclude | lignes en quarantaine : confirmer leur exclusion |

## 4. Statut de chaque jour (`day_status`)

`observed` (ventes > 0 lues), `explicit_zero` (zéro écrit dans le fichier), `unknown` (jour absent, politique
par défaut), `imputed` (jour absent compté zéro sur politique choisie), `closed` (fermeture confirmée),
`stockout` (stock ≤ 0 lu), `invalid` (quantité illisible ou net négatif : jamais tronqué à zéro).
Aucune ligne n'est créée avant la première vente d'une série ; la grille n'est pas un produit cartésien
magasins × produits × jours : chaque série va de sa première vente à la fin de l'historique.

## 5. Provenance des prix (`price_source`)

`observed` (lu ce jour-là), `carried_forward` (dernier prix connu, **passé uniquement**), `unknown`. Aucun
remplissage arrière : un prix futur ne remplit jamais le passé. Le prix d'un catalogue est un prix actuel :
il n'est plus recopié sur l'historique (ING-19). Aucune conversion de devise.

## 6. Invariants vérifiés avant publication

1. **Comptage** : `accepted + quarantined + excluded == received` ; chaque ligne exclue porte sa règle.
2. **Conservation** : somme des quantités des lignes acceptées des jours valides = somme publiée de ces jours
   (tolérance relative 1e-6), sinon `QualityError` et rien n'est publié.
3. **Décisions** : toute décision reçue a été utilisée ; une décision inconnue est refusée.

## 7. Où le voir

- API : `GET /api/spaces/{space}/data-quality` (lecture), `GET /api/spaces/{space}/quarantine.csv` (rôle export).
- Assistant d'import : « Question 3 · Ce que nous avons trouvé dans votre fichier » (décisions, autres constats).
- Espace : `data_quality.json`, `quarantine.csv`, `workspace.json` (`quality_policy`).
