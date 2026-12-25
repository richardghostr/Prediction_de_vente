# Module 04 — Contrat d'explicabilité (M04-L10)

Ce contrat décrit la fiche explicative d'un modèle : `GET /api/spaces/{space}/explain[?run=<id>]`, construite par
`src/serve/explain.py` et affichée dans la page Fiabilité / Modèles. Il complète `CONTRAT_PREVISION.md`, qui décrit
les prévisions elles-mêmes.

## 1. Règles

1. **Aucune justification inventée.** Chaque valeur est lue dans un artefact écrit par le moteur au moment de
   l'entraînement ou du test. La liste des fichiers lus est publiée (`sources`). La fiche ne recalcule rien, ne
   ré-entraîne rien et n'écrit rien. Un test le vérifie en comparant les empreintes des fichiers avant et après.
2. **Pièce absente = pièce dite absente.** Un run antérieur à un lot de M04 n'a pas tous les artefacts. L'élément
   vaut alors `null`, et `methodology.missing` donne le motif : « run antérieur à M04-Lxx … ; résultat non
   recalculé ». Aucune valeur par défaut, aucun recalcul silencieux.
3. **Ventes, pas demande.** La cible est décrite par la politique enregistrée du run (`run.json` → `target`). La
   fiche rappelle qu'un jour de rupture de stock, les ventes sous-estiment la demande.
4. **Pas de causalité.** L'importance d'une variable est publiée comme une association apprise, avec une note
   explicite (`features.causality_note`). L'effet mesuré des promotions compare le même modèle avec et sans les
   promotions réellement observées. C'est une borne optimiste, pas une estimation causale.
5. **Deux lectures, mêmes données.**
   - `business` contient des phrases courtes, sans jargon : aucun « WAPE », « MASE », « quantile » ni
     « pinball » (testé).
   - Le reste du document est la lecture experte.
6. **JSON strict.** Une valeur indéfinie vaut `null`, jamais `NaN` ni `Infinity`.
7. **Isolation.** La route suit le même contrôle d'accès que les autres pages d'un espace (lecture de l'espace).
   Elle figure dans le test d'isolation entre organisations (404 pour un espace d'une autre organisation).

## 2. Contenu

| Élément | Source | Ce qu'il dit |
|---|---|---|
| `run` | `run.json`, liste des runs | identifiant, étape, **en service ou non**, entraînement plus récent non mis en service |
| `methodology` | clés de `run.json`, `metrics_test.json` | pièces M04 présentes ou absentes (L01, L02, L04, L07, L08, L09) ; rapport de test « oracle » antérieur à L02 |
| `target` | `run.json` → `target` | colonne, signification (« ventes observées brutes (pas la demande) »), effectifs, exclusions |
| `units` | `run.json` → `units` | unité unique, plusieurs unités (totaux par unité), unité inconnue (motif) |
| `alignment` | `run.json` → `dataset_version_id`, pointeur `datasets/current.json`, dates | `aligne`, `desaligne` (autre version, ou ventes plus récentes), `non_versionne`, `inconnu` (pointeur illisible) |
| `selection` | `selection.json`, `validation_metrics.json`, `metrics_test.json` | méthode retenue, raison enregistrée, méthodes comparées (validation, test, couverture, abstentions, replis) |
| `data` | `data_quality.json`, `series_profiles.json`, `demand.json` | version des données, périodes, séries exclues, suspectes, inactives, profils |
| `performance` | `metrics_test.json` | erreur au test (population commune), gain par rapport à « même jour de la semaine précédente » **jour par jour** (`gain_vs_seasonal_naive_day`, même chiffre que la lecture simple de la page, ML-44) et **par semaine** (`gain_vs_seasonal_naive`, nommé à part), scénario d'information |
| `horizons` | `run.json` → `horizons` (L08) | statut mesuré de 7, 14, 28 et 90 jours, avec motif ; sinon « non qualifié » |
| `intervals` | `run.json` → `uncertainty`, couverture au test | statut par niveau, motifs d'abstention, couverture empirique ; critère 95 % = intervalle central P2,5-P97,5 |
| `promotions` | modèle du run, `availability`, `without_plan` | promotions utilisées ou ignorées (avertissement L07 conservé), effet mesuré |
| `fallbacks` | couverture de validation, prévision en service | abstentions (jamais remplacées par zéro), replis, méthode non déclarée (ML-39 : ce n'est pas un repli) |
| `features` | `validation_metrics.json` → modèle | paramètres, importance des variables avec note de non-causalité |
| `protocol` | `run.json` → `protocol` | blocs de sélection et d'étalonnage, origines purgées, scénario, provenance des réglages |

## 3. Distinctions affichées dans l'interface

| Distinction | Où |
|---|---|
| Modèle entraîné / modèle en service | fiche (`run.is_active`, `newer_not_active`), badge de la carte « Comprendre ces prévisions » |
| Modèle aligné / non aligné sur les données | badge d'alignement ; alerte du tableau de bord « Vos données ont changé… » (ML-40) ou « De nouvelles ventes… » |
| Prévision ponctuelle / médiane | en-têtes des tableaux (infobulle) ; fiche série experte (« médiane …, distincte de la prévision ponctuelle ») |
| Horizon évalué / non évalué | bandeaux du tableau de bord, des prévisions et des séries ; tableau des horizons de la fiche |
| Intervalle étalonné / indisponible | « non étalonnée » dans les tableaux ; carte « Fourchettes indisponibles » ; aucune fourchette inventée |
| Total complet / partiel | alerte « Totaux partiels » ; chiffre d'affaires « partiel » ; totaux par unité et par devise (ML-41) |
| Ventes observées / demande réelle | fiche (`target.sales_not_demand`), stock conseillé formulé en ventes |
| Ancien rapport / nouvelle méthode | badge « Ancienne méthode » / « Méthode partielle » ; carte « Ancienne méthode de vérification » |
| Devise | montant dans la devise des données ; inconnue → « ¤ » et « devise non précisée » (ML-38), jamais l'euro supposé |

## 4. Tests

- `tests/module04/test_m04_l10_explain.py` vérifie :
  - le JSON strict et des valeurs identiques aux artefacts (sélection, test, intervalles, horizons) ;
  - l'absence de jargon dans la lecture métier ;
  - les erreurs 404 et 422 ;
  - l'ancien run expliqué sans recalcul, et le rapport « oracle » antérieur à L02 ;
  - les cinq états d'alignement ;
  - la distinction entre modèle entraîné et modèle en service ;
  - les promotions ignorées et la non-causalité ;
  - les abstentions et la méthode non déclarée ;
  - l'intervalle indisponible et les unités.
- `tests/integration/test_api_ui.py` vérifie l'isolation entre organisations, route `explain` incluse.
- `tests/module04/test_m04_l10_defects.py` couvre ML-38 à ML-40 (non-régressions).
