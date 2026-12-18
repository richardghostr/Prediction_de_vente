# Module 03 — Quarantaine des lignes (L04)

> Public : développeurs et relecteurs d'Horizon. Code : `src/ingestion/quality/quarantine.py`,
> `src/workspace/ingest.py` (`normalize` §10, `ingest`), `src/serve/web.py` (`quarantine_csv`).

## 1. Ce qui va en quarantaine

Une ligne **localisée** qu'on ne peut pas importer telle quelle, sans que le fichier entier soit faux :

| Motif (règle) | Exemple |
|---|---|
| `temporal.unreadable_date` | « 32/13/2024 », « =1+1 » dans la colonne de dates |
| `missing.quantity_unreadable` | quantité vide, « abc », `inf` |
| `identifiers.missing_product_id` / `identifiers.missing_store_id` | code vide |
| `identifiers.reserved_value` | `__single__` écrit dans le fichier (réservé au magasin implicite, D01) |

Une erreur **structurelle** n'a pas de quarantaine : le fichier entier est refusé (BLOCKER), par exemple plus
de 20 % de dates illisibles, des unités mêlées dans une série ou des données non quotidiennes.

## 2. Pas d'import partiel implicite

Dès qu'une ligne est en quarantaine, l'anomalie `quarantine.rows` (ERROR, option unique `exclude`, **sans
défaut**) attend une décision : `normalize` lève `QualityDecisionRequired`, l'API répond 422
`quality_decisions_required` avec le rapport, et rien n'est publié. L'utilisateur corrige son fichier ou
confirme l'exclusion de ces lignes ; la confirmation est enregistrée dans la politique (`quality_policy`).

Le jour d'une ligne en quarantaine qu'on peut situer (date, magasin et produit lisibles, quantité illisible)
est marqué `invalid` : sa quantité totale est inconnue, jamais calculée sans cette ligne. Une ligne qu'on ne
peut pas situer ne crée aucun jour ; si sa série n'a pas d'autre ligne ce jour-là, le jour reste `unknown`.

## 3. Contenu et export

- Chaque ligne garde ses **valeurs d'origine** (texte), son **numéro de ligne de données** (1 = première ligne
  après l'en-tête) et ses **motifs**.
- `quarantine.csv` (UTF-8 avec BOM, séparateur « ; ») est publié avec les données, dans la même transaction
  ING-05 ; le résumé (`rows`, `share`, `by_rule`, `stored`, `truncated`) figure dans `data_quality.json`.
- **Protection contre les formules** : une cellule qui commence par `=`, `+`, `-`, `@`, une tabulation ou un
  retour chariot est préfixée d'une apostrophe, sauf un nombre signé (« -4 » reste un nombre). Vérifié pour
  les en-têtes et toutes les cellules (`test_ai_quarantine_needs_a_decision_and_export_is_formula_safe`,
  `test_quarantine_needs_a_decision_and_nothing_is_published_before`).

## 4. Quotas, rétention, autorisations

| Sujet | Règle |
|---|---|
| Quota | au plus `MAX_ROWS = 50 000` lignes conservées ; le compte exact reste dans le rapport (`truncated`) |
| Rétention | la quarantaine suit l'import publié : elle est remplacée par celle de l'import suivant, avec les données ; l'ancienne n'est gardée que le temps de la transaction (`.import-backup`), puis effacée avec elle. Aucune suppression automatique en dehors d'un import |
| Lecture | `GET /api/spaces/{space}/data-quality` : rôle autorisé à lire l'espace |
| Export | `GET /api/spaces/{space}/quarantine.csv` : rôle autorisé à **exporter** (`_require_workspace_export`) ; l'espace de démonstration (lecture seule) répond 403 |
| Données | lignes de l'utilisateur, jamais envoyées à un service externe |

## 5. Limites

- Une seule quarantaine par espace (celle du dernier import) ; l'historique des quarantaines relève des
  versions de jeux de données (L06).
- Le motif est la règle (`rule_id`) ; le texte détaillé est dans le rapport, pas dans chaque ligne.
