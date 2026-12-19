# Contrat canonique `horizon.sales` — version 1.0.0

- **Statut :** défini et testé (lot M03-L01). **Pas encore raccordé** à l'import réel : le pipeline
  historique, le stockage et l'interface sont inchangés. Le raccordement commence en L02.
- **Ce document remplace la section 3 de** [ARCHITECTURE_CIBLE.md](ARCHITECTURE_CIBLE.md) pour les noms et
  règles. Les écarts sont listés au §11.

| Élément | Emplacement |
|---|---|
| Définition | `src/ingestion/contract.py` |
| Validation vectorisée | `src/ingestion/validation.py` |
| Document JSON et JSON Schema | `src/ingestion/document.py` |
| Empreintes et identifiants | `src/ingestion/ids.py` |
| Adaptateur de l'existant | `src/ingestion/legacy.py` |
| Instantané du schéma | `src/ingestion/schemas/horizon.sales-1.0.0.schema.json` |
| Tests | `tests/module03/test_m03_contract.py`, `tests/module03/test_m03_contract_legacy.py` |

## 1. Principes

1. **Trois niveaux d'information.** Une *ligne* = une observation (entité, produit, jour) et ses mesures. Les
   *métadonnées du jeu* portent ce qui vaut pour toutes les lignes (granularité, unité, devise, cible,
   politique d'imputation). Les *métadonnées d'import* portent l'origine (fichiers, empreintes,
   correspondance, règles). Rien n'est répété inutilement sur chaque ligne.
2. **Peu d'obligatoire.** Quatre colonnes obligatoires, plus au moins une mesure de quantité. Tout le reste
   est facultatif.
3. **Absence ≠ zéro.** Une valeur absente est `null` (ou `NaN` en mémoire) et la ligne porte un statut
   explicite (D03).
4. **Aucune conversion silencieuse.** Le contrat constate, il ne corrige pas. Un identifiant numérique, une
   mesure écrite en texte, une quantité négative ou un montant sans quantité sont signalés, jamais convertis.
5. **Définition ≠ mécanisme.** Les champs sont déclarés une fois (`ROW_FIELDS`). La validation les applique
   par colonnes entières (D16), sans objet Python par ligne.
6. **Indépendant du stockage et de l'interface** (D04, D15).

## 2. Dictionnaire des données — ligne

Origine :

- **E** : fournie par l'entreprise, après correspondance des colonnes ;
- **S** : écrite par Horizon (système) ;
- **D** : dérivable par une règle déclarée.

| Champ | Type | Oblig. | Nul | Origine | Contraintes | Signification |
|---|---|---|---|---|---|---|
| `date` | date `AAAA-MM-JJ` | oui | non | E | date réelle, sans heure ni fuseau | jour civil **local** de l'entité |
| `entity_id` | texte | oui | non | E | non vide, sans espace de bord ; préfixe `__` réservé | magasin, entrepôt, canal ; `__single__` si magasin implicite déclaré (D01) |
| `product_id` | texte | oui | non | E | non vide, sans espace de bord ; préfixe `__` réservé | produit, chaîne exacte (zéros, casse, espaces internes) ; `__all__` si agrégé déclaré (D10) |
| `observation_status` | énumération | oui | non | S | voir §5 | statut de l'observation (D03) |
| `quantity_sold` | décimal | non | oui | E | ≥ 0 | quantité vendue **brute** |
| `quantity_returned` | décimal | non | oui | E | ≥ 0 | quantité retournée (positive) |
| `quantity_net` | décimal | non | oui | E ou D | libre (peut être < 0) | quantité nette ; = vendue − retournée si les trois existent |
| `quantity_cancelled` | décimal | non | oui | E | ≥ 0 | quantité annulée (hors ventes) |
| `unit_price` | décimal | non | oui | E | > 0 | prix unitaire, devise du jeu |
| `price_source` | énumération | non | oui | S | `observed`, `carried_forward`, `catalog`, `derived`, `unknown` | provenance du prix (ING-19) |
| `revenue_gross` | décimal | non | oui | E | ≥ 0 | chiffre d'affaires brut ; **jamais une quantité** (ING-02) |
| `revenue_net` | décimal | non | oui | E | libre | chiffre d'affaires net |
| `stock_on_hand` | décimal | non | oui | E | négatif → avertissement | stock en fin de jour |
| `on_promo` | booléen | non | oui | E | vrai/faux uniquement | promotion ce jour |
| `unit_of_measure` | énumération | non | oui | E | `unit`, `kg`, `g`, `l`, `ml`, `m`, `pack` ; une seule par produit | surcharge de l'unité du jeu |
| `currency` | texte ISO 4217 | non | oui | E | = devise du jeu | contrôle de devise par ligne |
| `source_row_id` | texte | non | oui | E | — | n° de ticket ou de ligne de l'entreprise |
| `source_file_id` | texte | non | oui | S | renvoie à `ImportMetadata.sources[].file_id` | provenance |
| `source_line` | décimal entier | non | oui | S | ≥ 1, entier | n° de ligne dans le fichier source |
| `x_*` | libre | non | oui | E | non interprété | extension ; toute autre colonne inconnue est refusée |

- **Clé primaire :** `(entity_id, product_id, date)`.
- **Mesures de quantité :** `quantity_sold`, `quantity_returned`, `quantity_net`, `quantity_cancelled`.
- **Mesures monétaires :** `unit_price`, `revenue_gross`, `revenue_net`.

### Types en mémoire (pandas)

| Type du contrat | Représentation acceptée |
|---|---|
| texte | `object` de `str` ou `string` |
| date | `datetime64[ns]` naïf normalisé à minuit, ou texte `AAAA-MM-JJ` |
| décimal | dtype numérique (float64, Int64, Float64…) |
| booléen | `bool` ou `boolean` |
| énumération | texte |

## 3. Métadonnées du jeu de données (`DatasetMetadata`)

| Champ | Défaut | Règle |
|---|---|---|
| `organization_id`, `workspace_id` | — | obligatoires, non vides |
| `time_granularity` | `day` | seule valeur v1 ; pas de désagrégation |
| `entity_level` | `entity` | `single_implicit` ⇔ toutes les lignes `entity_id = "__single__"` (D01) |
| `product_level` | `item` | `aggregate` ⇔ toutes les lignes `product_id = "__all__"` (D10) |
| `target_measure` | `quantity_sold` | `quantity_sold`, `quantity_net` ou `null` (pas encore choisie) ; la colonne doit exister (D02) |
| `unit_of_measure` | `null` | `null` = unité non déclarée, **jamais supposée** |
| `currency` | `null` | ISO 4217 ; obligatoire dès qu'une mesure monétaire est renseignée ; une seule devise par version |
| `imputation_policy` | `null` | obligatoire si une ligne est `imputed` |
| `calendar_convention` | `local_calendar_day` | constante v1 |
| `dataset_version_id` | `null` | calculé par `ids.dataset_version_id`, jamais saisi |
| `import_ids` | `[]` | imports ayant produit la version |
| `quality_level` | `null` | `conforme`, `avec avertissements`, `bloquant` (cf. `ValidationReport.quality_level`) |
| `transformations` | `[]` | règles appliquées : `rule_id`, `rule_version`, `description`, `rows_affected` |
| `contract_name`, `contract_version` | `horizon.sales`, `1.0.0` | vérifiés à la lecture |

## 4. Métadonnées d'import (`ImportMetadata`)

- **Identification :** `import_id`, `organization_id`, `workspace_id`.
- **`received_at` :** date et heure ISO 8601 UTC.
- **`sources[]` :** `file_id`, `name`, `sha256` (64 hexa), `size_bytes`, `encoding`, `separator`, `sheet`.
- **`column_mapping` :** champ canonique → colonne source.
- **`rules_applied[]` :** règles appliquées pendant l'import.
- **Version :** `contract_name` et `contract_version`.

Ces métadonnées ne sont pas répétées par ligne : une ligne cite au plus `source_file_id` et `source_line`.

## 5. Statuts d'observation (D03)

| Statut | Signification | Quantités autorisées |
|---|---|---|
| `observed` | vente observée | au moins une quantité **non nulle** |
| `explicit_zero` | vente explicitement nulle | quantités renseignées **et toutes nulles** |
| `missing` | observation absente (inconnue) | toutes vides |
| `invalid` | valeur source rejetée | toutes vides |
| `closed` | entité fermée | vides ou nulles |
| `stockout` | rupture de stock | libres (ventes avant rupture possibles) ; la demande reste inconnue |
| `censored` | demande potentiellement censurée | libres |
| `imputed` | valeur imputée | libres, **politique d'imputation déclarée obligatoire** |

Le contrat ne choisit pas le traitement ultérieur. L'imputation, l'exclusion ou la censure sont décidées
au lot L04 et au module 04, et chaque choix est tracé dans `transformations`. **Aucune imputation
silencieuse.**

## 6. Règles de cohérence (validation)

Chaque règle produit une violation **agrégée** : `code`, `severity`, `field`, `count`, `message`, et
`examples` (au plus 5 positions de lignes, comptées à partir de 0).

| Code | Gravité | Champ | Règle |
|---|---|---|---|
| `contract_version` | erreur | `contract_version` | version lisible et compatible (§8) |
| `metadata_missing` | erreur | org. / espace | identifiants du jeu non vides |
| `granularity_unsupported` | erreur | `time_granularity` | `day` uniquement |
| `target_invalid` | erreur | `target_measure` | cible parmi `quantity_sold` et `quantity_net` |
| `target_missing` | erreur | cible | colonne cible absente |
| `unit_unknown` | erreur | `unit_of_measure` | unité du jeu hors liste |
| `currency_invalid` | erreur | `currency` | code ISO 4217 en majuscules |
| `empty_dataset` | erreur | — | au moins une ligne |
| `column_missing` | erreur | colonne | colonnes obligatoires |
| `column_unknown` | erreur | colonne | colonne hors contrat sans préfixe `x_` |
| `no_quantity_measure` | erreur | — | au moins une mesure de quantité (un montant seul est refusé) |
| `identifier_not_text` | erreur | id | identifiant de type numérique |
| `identifier_empty` | erreur | id | identifiant vide ou nul |
| `identifier_untrimmed` | erreur | id | espaces de bord |
| `reserved_identifier` | erreur | id | préfixe `__` sans niveau déclaré |
| `implicit_level_mismatch` | erreur | id | niveau implicite ou agrégé déclaré, mais identifiant réel présent |
| `date_invalid` | erreur | `date` | date absente, impossible ou au mauvais format |
| `date_has_time` | erreur | `date` | heure non nulle |
| `date_timezone` | erreur | `date` | date avec fuseau |
| `measure_not_numeric` | erreur | mesure | mesure non numérique (texte « 1,5 », booléen) |
| `non_finite` | erreur | mesure | ±∞ |
| `below_minimum` | erreur | mesure | valeur sous la borne (quantité négative : à qualifier, pas un retour automatique) |
| `not_positive` | erreur | `unit_price` | prix ≤ 0 |
| `not_integer` | erreur | `source_line` | non entier |
| `excess_precision` | avertissement | mesure | plus de 6 décimales |
| `enum_invalid` | erreur | énumération | valeur hors liste |
| `value_missing` | erreur | `observation_status` | statut vide |
| `flag_not_boolean` | erreur | `on_promo` | autre que vrai/faux (0/1, taux) |
| `status_value_conflict` | erreur | `observation_status` | statut incompatible avec les quantités (§5) |
| `imputation_policy_missing` | erreur | `observation_status` | ligne `imputed` sans politique |
| `net_inconsistent` | erreur | `quantity_net` | net ≠ vendu − retourné (tolérance 1e-9) |
| `amount_without_quantity` | erreur | `quantity_sold` | montant renseigné sans aucune quantité (hors `missing`, `invalid`, `closed`) |
| `target_unknown` | avertissement | cible | ligne `observed` ou `explicit_zero` dont la cible est vide |
| `revenue_price_mismatch` | avertissement | `revenue_gross` | écart de plus de 1 % avec prix × quantité |
| `negative_stock` | avertissement | `stock_on_hand` | stock négatif |
| `unit_mixed` | erreur | `unit_of_measure` | plusieurs unités pour un produit |
| `fractional_units` | avertissement | quantité | décimale pour une unité `unit` ou `pack` |
| `currency_missing` | erreur | `currency` | montants sans devise du jeu |
| `currency_mixed` | erreur | `currency` | devise de ligne ≠ devise du jeu |
| `duplicate_key` | erreur | — | clé primaire en double |

Un rapport sans erreur est publiable (`ok`). Les avertissements sont affichés et tracés.

## 7. Conventions temporelles

- `date` est le **jour civil local** de l'entité, sans heure ni fuseau. Une vente horodatée est rattachée au
  jour local **avant** d'entrer dans le contrat : responsabilité du lecteur, au lot L02.
- Aujourd'hui, `clean.parse_text_dates` retient le jour écrit et ignore le décalage horaire (caractérisé en
  L00 par `test_a_offset_timestamps_keep_the_written_calendar_day`).
- Pour les métadonnées, `received_at` est un horodatage UTC ISO 8601.

## 8. Versionnement

- Version SemVer `MAJEUR.MINEUR.CORRECTIF`, portée par l'en-tête du document et par chaque métadonnée.
- **Correctif** : précision documentaire, aucun changement de champ.
- **Mineur** : ajout de champ ou de statut facultatif. Un lecteur **refuse** une mineure supérieure à la
  sienne, car des champs seraient ignorés en silence.
- **Majeur** : changement de type, de sens ou de clé. Il impose une migration testée et rejouée sur les
  entreprises A-J.
- Le JSON Schema de chaque version est figé dans `src/ingestion/schemas/`. Le test
  `test_json_schema_snapshot_is_stable` échoue si la définition change sans nouvel instantané.

| Version lue par un lecteur 1.0.0 | Résultat |
|---|---|
| `1.0.0`, `1.0.7` | lue |
| `1.1.0` | refusée : plus récente |
| `2.0.0`, `0.9.0` | refusée : majeure différente |
| `v1` | refusée : illisible |
| autre nom de contrat | refusée |

## 9. Exemples

### 9.1 Document valide : entreprise mono-magasin confirmée, avec retours

Exemple généré et validé par le code (`quality_level = conforme`). Les clés sont triées par la
sérialisation stricte.

```json
{
  "contract": {"name": "horizon.sales", "version": "1.0.0"},
  "dataset": {
    "calendar_convention": "local_calendar_day", "contract_name": "horizon.sales", "contract_version": "1.0.0",
    "currency": "EUR", "dataset_version_id": "dsv-3c56bbde7733b51b1710ee75", "entity_level": "single_implicit",
    "import_ids": [], "imputation_policy": null, "organization_id": "org-demo", "product_level": "item",
    "quality_level": null, "target_measure": "quantity_sold", "time_granularity": "day", "transformations": [],
    "unit_of_measure": "unit", "workspace_id": "ws-epicerie"
  },
  "rows": [
    {"date": "2024-03-04", "entity_id": "__single__", "observation_status": "observed", "on_promo": false,
     "price_source": "observed", "product_id": "00123", "quantity_net": 11.0, "quantity_returned": 1.0,
     "quantity_sold": 12.0, "unit_price": 2.5},
    {"date": "2024-03-05", "entity_id": "__single__", "observation_status": "explicit_zero", "on_promo": false,
     "price_source": "observed", "product_id": "00123", "quantity_net": 0.0, "quantity_returned": 0.0,
     "quantity_sold": 0.0, "unit_price": 2.5},
    {"date": "2024-03-06", "entity_id": "__single__", "observation_status": "missing", "on_promo": null,
     "price_source": null, "product_id": "00123", "quantity_net": null, "quantity_returned": null,
     "quantity_sold": null, "unit_price": null}
  ]
}
```

### 9.2 Jeu minimal valide

Une ligne :

```json
{"date": "2024-01-01", "entity_id": "S1", "product_id": "P1", "observation_status": "observed", "quantity_sold": 3}
```

Métadonnées : `{"organization_id": "…", "workspace_id": "…"}` + en-tête de contrat.

### 9.3 Historique agrégé sans produit (D10, sur confirmation)

- `product_level = "aggregate"` ;
- chaque ligne porte `product_id = "__all__"`.

Sans la déclaration, `__all__` est refusé (`reserved_identifier`).

### 9.4 Exemples invalides et erreurs attendues

Lignes (métadonnées sans devise) :

```json
[{"date": "2024-02-30", "entity_id": "S1", "product_id": 123, "observation_status": "observed", "quantity_sold": -4},
 {"date": "2024-03-01", "entity_id": "S1", "product_id": "P1", "observation_status": "missing",
  "quantity_sold": 0, "revenue_gross": 10.0}]
```

Rapport produit (`quality_level = bloquant`) :

| Code | Champ | Lignes |
|---|---|---|
| `identifier_not_text` | `product_id` | 0 |
| `date_invalid` | `date` | 0 |
| `below_minimum` | `quantity_sold` | 0 |
| `status_value_conflict` | `observation_status` | 1 |
| `currency_missing` | `currency` | 1 |

Autres cas couverts par les tests :

| Cas | Code attendu |
|---|---|
| montant seul, sans aucune colonne de quantité | `no_quantity_measure` (+ `target_missing`) |
| `kg` et `unit` pour un même produit | `unit_mixed` |
| `EUR` et `USD` dans un même jeu | `currency_mixed` |
| `inf` | `non_finite` |
| `"1,5"` en texte | `measure_not_numeric` |
| `on_promo = 15` | `flag_not_boolean` |
| statut `imputed` sans politique | `imputation_policy_missing` |
| net ≠ vendu − retourné | `net_inconsistent` |
| `NaN`/`Infinity` dans le JSON | `ContractError` à la lecture |

## 10. Compatibilité avec l'existant (`src/ingestion/legacy.py`)

L'adaptateur convertit la sortie actuelle de `normalize` ou les découpages `data/original/*.csv` **en
lecture seule**. Il prend en entrée un `LegacyContext` dont chaque champ inconnu reste `None` :

- `quantity_semantics` : `gross` ou `net` ;
- `missing_days` : `zero` ou `unknown` ;
- `implicit_store` ;
- `currency`, `unit_of_measure`.

`infer_context_from_meta(workspace.json)` ne reprend que des faits enregistrés.

| Ancien | Canonique | Règle |
|---|---|---|
| `date` | `date` | normalisée au jour |
| `store_id` | `entity_id` | « MAGASIN » → `__single__` **seulement** si `implicit_store=True` ; si inconnu → refus |
| `product_id` | `product_id` | texte inchangé |
| `quantity` | `quantity_sold` (brut) ou `quantity_net` (net) | sémantique **à préciser**, sinon refus ; le brut n'est jamais reconstruit depuis le net |
| quantité > 0 | statut `observed` | — |
| quantité 0 | `imputed` (mode `zero`, politique `legacy.missing_days_zero`) ou `explicit_zero` (mode `unknown`) | perte signalée : l'ancien format ne distingue pas un zéro écrit d'un jour complété |
| quantité vide | `missing` | perte signalée : cause non conservée |
| `price` | `unit_price` + `price_source = unknown` | devise **à préciser**, sinon refus ; provenance perdue signalée |
| `on_promo` 0/1 | `on_promo` vrai/faux | autre valeur (taux, nombre) → refus |
| `stock` | `stock_on_hand` | — |
| autre colonne | — | refus |

**Vérifié par les tests :**

- la sortie actuelle de `normalize`, convertie, est **conforme** ;
- les quantités sont conservées ;
- `00123` est préservé ;
- les entreprises E, F et G passent ;
- l'entrée n'est jamais modifiée.

## 11. Écarts avec la proposition d'architecture (§3 d'ARCHITECTURE_CIBLE)

| Proposition | Contrat 1.0.0 | Raison |
|---|---|---|
| `day_status` (`observed`, `imputed_zero`, `unknown`, `closed`, `stockout`, `excluded`) | `observation_status` (8 statuts du §5) | D03 : vente nulle explicite, invalide, censurée ; `excluded` relève d'une décision de version, pas de l'observation |
| `quantity_sold` obligatoire | au moins une mesure de quantité, cible déclarée | D02 : un historique uniquement net est admis sans reconstruction du brut |
| `entity_implicit` par ligne | `entity_level` au niveau du jeu | pas de répétition par ligne |
| `provenance` par ligne | `source_file_id`, `source_line`, `source_row_id` facultatifs + `ImportMetadata` | idem |
| `revenue` | `revenue_gross`, `revenue_net` | D02 |
| `orders_open`, `category` | non inclus en 1.0.0 | ajout mineur (1.1) quand un lot les consommera |
| `on_promo` 0/1 ou taux | booléen | un taux de remise sera un champ distinct (ajout mineur) |

## 12. Limites connues

- Les règles inter-champs ne sont pas exprimables en JSON Schema : elles vivent dans `validation.py`. Aucun
  validateur JSON Schema externe n'est utilisé (D17).
- La date est le jour local sans fuseau. Le fuseau d'une entité n'est pas encore une métadonnée : ajout
  mineur prévu si un lecteur horodaté l'exige.
- `canonical_fingerprint` normalise les mesures en float64 : deux entiers au-delà de 2⁵³ pourraient se
  confondre. Les identifiants, eux, restent textuels et exacts. Une colonne entièrement vide n'a pas la
  même empreinte en dtype `float` et en dtype `object`.
- Les tables de dimensions (produits, prix, promotions, calendrier) ne sont pas encore contractualisées.
  Elles relèvent de L05.
- Performance mesurée sur un poste local (voir [RAPPORT_L01.md](RAPPORT_L01.md) §5) : linéaire jusqu'à
  1 M de lignes. La capacité nominale de bout en bout n'est **pas** déclarée acquise (D11).
