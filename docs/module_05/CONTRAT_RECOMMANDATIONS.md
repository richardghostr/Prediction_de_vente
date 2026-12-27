# Contrat des recommandations versionnées — M05-L09-B

Schéma `horizon.inventory.recommendations` (`src/inventory/recommend.py`). Un **jeu** est calculé à la demande
(`POST …/inventory/recommendations/compute`), jamais à l'affichage d'une page.

## 1. Immutabilité

- Un jeu est écrit une seule fois dans `inventory/recommendations/<set_id>.json` (écriture atomique) ; le pointeur
  `inventory/recommendations/current.json` désigne le jeu courant.
- `set_id = rec-AAAAMMJJ-<12 premiers caractères de l'empreinte>`. L'empreinte (`fingerprint`, SHA-256) porte sur :
  organisation, espace, date de décision, version des ventes, run M04, procédure, version d'inventaire, révision
  des réglages, version du moteur. Mêmes entrées → même jeu, jamais réécrit.
- Aucune modification silencieuse d'un résultat passé : une nouvelle information produit un **nouveau** jeu ;
  l'ancien reste consultable (`GET …/recommendations?set_id=`).

## 2. Péremption

Un jeu est **périmé** dès qu'une de ses entrées change : nouvelle version des ventes, nouveau modèle actif,
nouvelles données de stock (empreinte du manifeste), réglages modifiés. Il reste lisible, mais
`POST …/recommendations/verify` répond **409 `recommandation_perimee`** (liste des changements). Une empreinte de
recommandation différente de celle publiée répond 409 `empreinte_differente`.

## 3. En-tête du jeu

`schema`, `engine_version`, `organization_id`, `workspace`, `decision_date`, `computed_at`, `computed_by`,
`dataset_version_id`, `run_id`, `run_dataset_version_id`, `active_model`, `procedure`, `procedure_refusal`,
`inventory_version`, `settings_revision`, `settings`, `policy`, `service_level` (0,90), `series`,
`reconstitution`, `selection`, `qualification_scientifique`, `avertissement`, `fingerprint`, `set_id`,
`duration_s`.

## 4. Champs d'une recommandation

| Champ | Sens |
|---|---|
| `series_key`, `store_id`, `product_id` | série (identifiants tels qu'importés, zéros initiaux compris) |
| `supplier_id`, `supplier_candidates` | fournisseur déclaré, ou unique connu ; plusieurs sans déclaration → `null` + motif |
| `unit` | unité de la prévision (jamais supposée ; `null` si inconnue) |
| `level`, `level_text` | A (proposition calculée sous réserve de qualification), B (simulation sous hypothèses), C (décision humaine) |
| `situation`, `situation_text` | proposition calculée, aucune commande nécessaire, hors jour de commande, quantité conditionnelle, action à examiner, contraintes incompatibles, calcul impossible |
| `quantities` | `theoretical_need`, `admissible` (quantités commandables), `step`, `proposal`, `excess`, `deficit`, `rule`, `orderable`, `question` ; `null` si non calculées (jamais 0) |
| `executable`, `executable_quantity` | exécutable seulement pour une A |
| `expected_arrival` | dates d'arrivée attendues |
| `risk_before_receipt` | `measured`, `until`, `projected_shortfall`, `first_date` |
| `protection` | durées de protection, délai retenu, stock cible, périmètre |
| `projection`, `projection_days` | position et trajectoire **projetées** (jamais des observations) |
| `constraints`, `feasibility`, `policy` | contraintes fournisseur appliquées, faisabilité, politique |
| `reasons`, `primary_reason` | motifs (code, niveau, texte, information manquante, action) |
| `warnings`, `explanation` | avertissements et explication de la quantité |
| `contract_m04` | contrôle du contrat M04→M05 (niveau plafonné : un B/C du contrat n'est jamais rendu A) |
| `chain` | détails experts de la chaîne (qualification, Z1, reprise, régime, durées, cible, censure) |
| `digest` | empreinte de la proposition |

## 5. Règles

- L'interface n'envoie jamais un niveau, une qualification, un quantile ni une quantité : tout est recalculé.
- Le niveau de service est fixé à 0,90 (seul niveau qualifié) ; aucun réglage ne le modifie.
- Une A n'est pas une recommandation commerciale validée : validation scientifique indépendante non réalisée
  (`avertissement`).
- Aucune commande n'est transmise ; l'export porte « pas un bon de commande » et ne remplit la quantité que pour
  une A « proposition calculée » (confinement STK-09).
