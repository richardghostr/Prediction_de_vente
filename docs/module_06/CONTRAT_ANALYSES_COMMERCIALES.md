# Contrat des analyses commerciales (M06-L06, révisé en M06-L07), version 1.1

Ce contrat est la source unique des définitions de la rubrique **Piloter → Analyses des ventes**.
- Moteur : `src/analytics/sales.py` (`CONTRACT_VERSION = "1.1"`). Les changements de la 1.1 sont au §15.
- Vues enregistrées : `src/analytics/saved_views.py`.
- Routes : `src/serve/analytics_api.py`.
- Interface : `src/web/assets/js/views/sales.js`, `src/web/assets/js/sales_analysis.js`.

Tout écart entre le code et ce document est un défaut.

## 1. Principes

1. **Lecture seule.** La source est la version de données publiée et pointée par `datasets/current.json`, son
   empreinte étant vérifiée. Les fichiers lus sont `datasets/<dsv>/sales_daily.csv.gz`, `metadata/labels.json`
   (unités, devises, libellés) et `metadata/workspace_meta.json` (`stats.target`). Aucun fichier de l'espace
   n'est écrit, aucun moteur M04 ni M05 n'est appelé.
2. **Ventes observées seulement.** Aucune prévision, aucune valeur imputée, aucun historique simulé n'est
   compté comme vente.
3. **Les exclusions M04 ne s'appliquent pas.** Les périodes peu fiables et les exclusions de `settings.yaml`
   servent à l'entraînement, pas au constat commercial : une vente observée reste une vente.
4. **Inconnu ≠ 0.** Une absence de donnée n'est jamais présentée comme une vente nulle. Un total qui contient
   des jours inconnus est déclaré **partiel**.
5. **Aucune somme entre unités ni entre devises**, aucune conversion. L'unité ou la devise analysée est
   affichée. Les autres sont nommées, jamais additionnées.
6. **Aucun epsilon.** Une variation relative n'existe que si la référence est strictement positive.
7. **Aucune causalité.** Contributions et décomposition prix-volume sont arithmétiques. La synthèse ne dit
   jamais « à cause de ».
8. **Indicateurs interdits** faute de données publiées : marge, bénéfice, panier moyen, fréquentation,
   nombre de clients, taux de conversion, coût de revient, CA encaissé. Ils ne sont ni calculés ni simulés.
9. **Aucun appel à un LLM** et aucune transmission à un service externe.

## 2. Statut d'un jour (colonne `day_status` de la version)

| Statut | Traitement |
|---|---|
| `observed` | vente observée : quantité connue |
| `explicit_zero` | vente observée nulle (0 déclaré) |
| `stockout` | vente observée en rupture ; la quantité est la vente réalisée, pas la demande |
| `closed` | fermé : sort des dénominateurs, quantité 0, n'est jamais un jour de vente |
| `unknown`, `imputed`, `invalid`, ou quantité absente | **inconnu** : ni 0 ni vente |

Les jours avant la première date ou après la dernière date publiée sont **hors historique**.

## 3. Quantités, retours, chiffre d'affaires

- **Quantité.** Somme des quantités des jours observés. Sa nature dépend de `stats.target` :
  - `quantity_sold` = ventes **brutes** ; les retours sont publiés à part ;
  - `quantity_net` = ventes **nettes**, retours déjà soustraits à l'import.
- **Retours.** Ils ne sont publiés qu'en mode brut avec une colonne de retours ; ils ne sont jamais
  soustraits par l'interface. En mode net : « indisponible », avec motif.
- **Chiffre d'affaires (CA) de ventes.** Quantité × prix du jour.
  - Prix `observed` → CA **observé**.
  - Prix `carried_forward` → CA **estimé** (compté et déclaré en jours estimés).
  - Prix inconnu → CA du jour **inconnu**, jamais 0 : le total devient partiel et la part des jours de vente à
    prix connu est publiée (`priced_share`).
  - Ce CA n'est pas un CA encaissé (remises, avoirs et TVA inconnus).
- **Sans aucun prix dans la version**, le CA est indisponible : l'indicateur l'affiche avec son motif, et la
  route renvoie 409 `ca_indisponible` si `measure=revenue`.

## 4. Périodes et comparaisons

Le point d'ancrage est la **dernière date de données publiée**, jamais l'horloge.

| `period` | Début → fin | Note |
|---|---|---|
| `last7`, `last28`, `last30` | ancre − (n − 1) → ancre | |
| `mtd` | 1er du mois de l'ancre → ancre | `mois_incomplet` si l'ancre n'est pas le dernier jour |
| `prev_month` | mois civil précédant l'ancre | |
| `qtd` | 1er jour du trimestre → ancre | `trimestre_en_cours` |
| `ytd` | 1er janvier → ancre | `annee_en_cours` |
| `custom` | `start` → `end` (AAAA-MM-JJ) | 1 100 jours au plus |

| `compare` | Référence | Note |
|---|---|---|
| `previous` | même durée, juste avant | |
| `yoy` | mêmes dates l'année précédente ; le 29 février devient le 28 | `29_fevrier_ramene_au_28` |
| `shift364` | décalage de 364 jours (même jour de semaine) | `decalage_364_jours` : **jamais présenté comme les mêmes dates** |
| `custom` | `cstart` → `cend` | `periodes_qui_se_chevauchent`, `durees_differentes` |
| `none` | aucune | |

Une période partiellement ou entièrement hors historique est signalée : statut `partiel` ou
`hors_historique`, avec une valeur `null`.

## 5. Indicateurs (`kpis`)

Chaque total porte `value`, `status`, `observed_days`, `unknown_days`, `out_of_history_days` et, pour le CA,
`estimated_days`, `unpriced_sale_days` et `priced_share`. Les statuts sont les suivants :

- `complet` : aucun jour inconnu, aucun prix inconnu, aucun jour hors historique ;
- `partiel` : valeur calculée sur les jours connus, avec des manques déclarés ;
- `inconnu` : aucun jour observé et au moins un jour inconnu ; la valeur est `null` ;
- `hors_historique` : la période entière est hors des données ; la valeur est `null`.

| Indicateur | Définition |
|---|---|
| `quantity` | somme des quantités observées, dans l'unité analysée |
| `revenue` | somme des CA observés et estimés, dans la devise analysée |
| `references_sold` | nombre de références magasin × produit avec au moins une vente > 0 dans la période (toutes unités, c'est un décompte) |
| `per_day` | quantité ÷ jours calendaires de la période, **seulement si la quantité est complète** ; sinon `non_calculable` |
| `returns` | somme des retours (mode brut seulement) |

**Variation** (`variation(cur, ref)`) :
- 100 → 120 : +20 et +20 % ;
- 0 → 50 : +50, pourcentage indisponible (`reference_nulle`) ;
- 0 → 0 : 0, pourcentage indisponible ;
- référence négative : écart publié, pourcentage indisponible (`reference_negative`) ;
- valeur inconnue : aucun écart (`non_calculable`).

## 6. Population, unités, filtres

- Les filtres s'appliquent à toute la population : magasins (`store`, répétable), produits (`product`,
  répétable, 200 au plus) et recherche `q` (code ou libellé, insensible à la casse, sans expression régulière).
  Un magasin inconnu est signalé (`unknown_stores`), jamais ignoré en silence.
- **Unité et devise par défaut** : la seule présente, sinon la plus représentée parmi les valeurs déclarées.
  « Non déclarée » (`__aucune__`) forme un groupe à part, jamais choisi d'office.
- Les catégories ne sont pas publiées par l'import : `data.categories = null`, avec un motif. L'analyse par
  catégorie est **indisponible** et n'est pas déduite des codes.

## 7. Classes de références, périmètre commun

Par référence magasin × produit :

- `comparable` : observée dans les deux périodes ;
- `nouvelle` : observée dans la période seulement ;
- `absente` : observée dans la référence seulement ;
- `inconnue` : aucune observation, au moins un jour inconnu ;
- `hors` : aucune ligne.

Sans comparaison, les classes sont `courante`, `inconnue` et `hors`.

Le **périmètre commun** est la somme des références comparables sur chaque période, avec sa variation.

## 8. Contributions et prix-volume

- **Contributions.** Pour chaque ligne de la dimension, Δᵢ = valeur de la période − valeur de la référence.
  - Classement : cinq plus fortes hausses, cinq plus fortes baisses, puis « autres ».
  - **Points** : Δᵢ ÷ total de la référence × 100. Leur somme égale la variation totale en %, et un point ne
    change jamais de signe selon le mélange des hausses et des baisses. Si la référence est ≤ 0, les points
    sont indisponibles, avec un motif.
  - **Réconciliation** : comparables + nouvelles + absentes = variation totale. L'égalité est contrôlée
    (`reconciled`) et affichée.
- **Prix-volume.** Le CA est décomposé par référence comparable dont **tous** les jours de vente des deux
  périodes ont un prix observé, avec Q0 > 0 et Q1 > 0. On note P = CA ÷ quantité de la période.
  - volume = (Q1 − Q0) × P0 ;
  - prix = (P1 − P0) × Q0 ;
  - interaction = (Q1 − Q0) × (P1 − P0).
  - Les autres références se répartissent en `non_decomposable`, `new` (CA nouveau) et `absent` (−CA perdu).
  - Les références à prix inconnu sont comptées à part et rendent la décomposition incomplète
    (`complete: false`).
  - La somme est réconciliée avec `total_known`. Aucune cause n'est établie.

## 9. Séries temporelles et tableau

- **Séries temporelles.** Granularité jour, semaine (lundi → dimanche) ou mois.
  - Un seau coupé par la période est marqué `cut`.
  - Une valeur inconnue ou hors historique est `null` : un **trou** dans la courbe, jamais 0.
  - Une valeur partielle est un point creux.
  - Aucun lissage.
  - Alignement par position, ou par date N-1 en `yoy` journalier : le 29 février n'a pas d'homologue.
- **Tableau** (dimension `store`, `product` ou `series`).
  - Chaque ligne publie : valeur, référence, variation, classe, `partial`, jours observés, inconnus, à vente
    nulle, en rupture et estimés.
  - Tris : `ventes`, `hausse`, `baisse`, `contribution`, `nouvelles`, `ventes_nulles`, `code`. Ils sont
    déterministes, avec la clé en dernier critère.
  - Une valeur **inconnue** est classée dans un bloc séparé en fin de liste, jamais parmi les petites valeurs.
  - Filtre `tq` ; 200 lignes par page au plus.
- **Égalités contrôlées par les tests** : somme du tableau = indicateur = somme de la courbe, sur les valeurs
  connues.

## 10. Routes

Toutes les routes sont sous `/api/spaces/{space}/`. Les protections M02 s'appliquent : session, isolation
par organisation, permissions objet, CSRF par le middleware sur les écritures, limites de corps.

| Méthode, chemin | Permission | Réponse |
|---|---|---|
| `GET analytics/sales` | READ | analyse JSON stricte (aucun `NaN`) |
| `GET analytics/sales/export.csv` | EXPORT | CSV `;`, UTF-8 avec BOM, `Cache-Control: no-store` |
| `GET analytics/views` | READ | vues de l'utilisateur pour cet espace |
| `POST analytics/views` | READ + CSRF | 201 ; 409 `trop_de_vues`, `nom_deja_pris` |
| `PUT analytics/views/{id}` | READ + CSRF | renommage ou paramètres |
| `DELETE analytics/views/{id}` | READ + CSRF | 204 ; 404 `vue_inconnue` |

- **Paramètres d'analyse** : `period`, `start`, `end`, `compare`, `cstart`, `cend`, `store`*, `product`*, `q`,
  `unit`, `currency`, `measure` (`quantity` | `revenue`), `grain`, `dimension`, `sort`, `page`, `size` (≤ 200),
  `tq`. Les valeurs hors liste ou mal formées sont refusées par la validation : 422.
- **Erreurs métier** : 422 `date_invalide`, `periode_inversee`, `periode_trop_longue`, `filtre_trop_long`,
  `unite_inconnue`, `devise_inconnue` ; 409 `aucune_version`, `version_illisible`, `aucune_vente`,
  `ca_indisponible`.
- **Espace de démonstration** : 409 `demonstration`, car ses données ne sont pas une version publiée.
- La réponse porte `dataset_version_id`. L'interface ne garde aucun cache d'analyse : chaque affichage
  interroge le serveur, dont le cache est indexé par le chemin, la version et l'empreinte du manifeste. Une
  nouvelle publication donne donc une nouvelle analyse, ce qui est testé
  (`test_m06_l06_analytics_api.py`). Un filtre qui désigne un magasin absent de la nouvelle version est
  signalé (`unknown_stores`).

## 11. Vues enregistrées

- **Personnelles**, non partagées, par utilisateur et par espace.
- **Stockage.** Un fichier JSON par utilisateur, nommé d'après une empreinte de son identifiant, dans
  `HORIZON_PREFS_DIR` ou à défaut `<dossier de la base sécurité>/.horizon-preferences`. Ce dossier en point
  n'est jamais lu comme un espace. L'écriture est atomique.
- **Bornes** : 50 vues par espace, nom de 1 à 80 caractères sans caractère de contrôle, paramètres ≤ 2 048
  octets.
- **Liste blanche des paramètres.** Dates validées comme dates réelles ; une période personnalisée exige
  début et fin. Un paramètre inconnu est refusé.
- Un fichier illisible n'est jamais écrasé : 409 `preferences_illisibles`.

## 12. Export CSV

- L'export contient le **tableau complet** (toutes les pages), avec les mêmes nombres que l'écran et le même
  tri.
- Colonnes : `cle`, `libelle`, `references`, `periode`, `valeur_periode`, `reference`, `valeur_reference`,
  `ecart`, `ecart_pct`, `statut`, `partiel`, `jours_observes`, `jours_inconnus`, `jours_vente_nulle`,
  `jours_rupture`.
- Format des nombres : point décimal, sans séparateur de milliers. Une cellule vide = inconnue, jamais zéro.
- Les cellules texte sont protégées contre les formules (`safe_cell`), les identifiants sont écrits tels quels
  (zéros initiaux conservés), et les règles de guillemets suivent la RFC 4180.
- Une dernière ligne rappelle la mesure, l'unité ou la devise, et la règle des inconnus.
- Nom du fichier : `analyse_ventes_<dimension>_<début>_<fin>.csv`.

## 13. Synthèse (interface)

- Trois phrases au plus, produites de façon déterministe par `analysisSummary` (`sales_analysis.js`) : total
  et variation, plus forte hausse, plus forte baisse.
- La mention « sans cause établie » est toujours présente dans la phrase des hausses et baisses (retirée par erreur
  en M06-L07, rétablie en M06-L10, UX-110) ; la carte des contributions précise « Écarts arithmétiques : aucune
  cause n'est établie ».
- Statut partiel ou inconnu : la synthèse le dit.

## 14. Limites connues

- Aucune catégorie publiée, donc aucune analyse par rayon.
- Le CA est un CA de ventes, ni encaissé ni hors taxes.
- La décomposition prix-volume exige des prix observés sur tous les jours de vente.
- Performances mesurées sur des jeux synthétiques seulement : voir `RAPPORT_L06.md`.

## 15. Version 1.1 (M06-L07-A) : une absence d'observation n'est jamais une baisse

Constat L06 : le produit FIN-01 (42 pièces sur la référence, jours inconnus sur la période) était classé
« absente », son écart −42 entrait dans les plus fortes baisses et dans la synthèse. Ce n'était pas une
baisse observée.

**Classes** (remplacent celles du §7 quand une référence est comparée) :

| Classe | Période | Référence | Rang dans les hausses / baisses |
|---|---|---|---|
| `comparable` | observée | observée | oui |
| `nouvelle` (nouvellement observée) | observée | aucune ligne | non, effet de périmètre |
| `reference_inconnue` | observée | lignes, aucune observée | non, donnée non comparable |
| `absente` (aucune ligne sur la période) | aucune ligne | observée | non, effet de périmètre |
| `actuelle_inconnue` | lignes, aucune observée | observée | non, donnée non comparable |
| `inconnue` | aucune observation, jours inconnus | idem | non |

« Observée » : au moins un jour de vente, de zéro déclaré ou de rupture. Un zéro observé est une vraie baisse
(42 → 0 est comparable, −42, −100 %). « Lignes, aucune observée » : jours inconnus, imputés, invalides ou fermés.

**Contributions.**
- `by_class` : `comparable`, `nouvelle`, `absente`, `non_comparable` (les deux classes « inconnue » d'un côté).
  Leur somme égale `total_delta`, la variation des **totaux connus** (`reconciled`). `by_class_points` donne
  chaque composante en points.
- `positive` / `negative` : groupes classés sur leurs **seules séries comparables** (`ranking_scope:
  "comparable"`). `non_comparable_series` compte les séries du groupe hors comparaison (produit vendu dans
  plusieurs magasins, dont une partie devient inconnue). `others` = reste du périmètre comparable.
- Identité : classements + `others` = `by_class.comparable` ; + autres composantes = `total_delta`.

**Tableau.** `variation` est calculée à périmètre comparable (`variation_scope: "comparable"`). Sans série
comparable, elle est non calculable (`pct_reason: "non_comparable"`, `reason` = classe). Nouveaux champs :
`comparable_series`, `class_counts`, `comparable_current`, `comparable_reference`. Statut d'un groupe :
`comparable`, `partiellement_comparable`, sinon la classe. `current` et `reference` restent les totaux connus.
Les tris « hausse », « baisse » et « contribution » suivent cette variation : un écart non comparable est placé
en fin de liste, jamais classé.

**Prix-volume.**
- Nouvelle composante `non_comparable` (prix connus).
- `available` : montants disponibles de chaque période (jours à prix connu) et leur écart.
- `residual_unattributable` : écart des références dont un prix est inconnu sur l'une des périodes.
- Identités : composantes = `total_known` (`reconciled`) ; `total_known` + résidu = `available.delta`
  (`reconciled_available`). Les prix reportés (« estimés ») ne sont pas décomposés.

**Export.** Mêmes colonnes, dans le même ordre, plus `references_comparables` et `portee_ecart` en fin de
ligne. `ecart` et `ecart_pct` suivent la variation à périmètre comparable.

**Synthèse.** Trois phrases courtes au plus. Les hausses et baisses sont citées « à périmètre comparable ». Les
effets de périmètre apparaissent dans une phrase « Hors comparaison » distincte.

**Lecture de la version (UX-59).** `read_table` lit la table publiée en un passage typé, avec les mêmes
colonnes, types et identifiants que `delta.read_sales_csv`. Les nombres sont relus exactement (`round_trip`,
identique à `float()`), alors que le lecteur M03 peut différer d'un ulp sur 17 chiffres significatifs. Ce
dernier point est documenté dans le registre UX (UX-60) ; le lecteur M03 n'est pas modifié.

