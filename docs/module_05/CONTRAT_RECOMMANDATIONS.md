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
nouvelles données de stock (empreinte du manifeste), réglages modifiés, et depuis C00 (TRV-01) **configuration de
prévision modifiée** : calendrier d'activité, exclusions, périodes non fiables, règle Z1, réglages du modèle, colonnes et
cible. Cette empreinte (`configuration`) entre aussi dans `fingerprint` et `set_id`. Un jeu sans elle (antérieur à C00)
est annoncé périmé. Champs et valeurs par défaut : `docs/consolidation_c00/DECISIONS_C00.md`. Il reste lisible, mais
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
- Une A n'est pas une recommandation commerciale validée : validation scientifique indépendante non
  concluante (L11 non concluante, L11-TRANSFERT : transfert non démontré ; `avertissement`, D-M05-116).
- Aucune commande n'est transmise ; l'export porte « pas un bon de commande » et ne remplit la quantité que pour
  une A « proposition calculée » (confinement STK-09).

## 6. Révision L10 (28/12/2026) — schéma `horizon.inventory.recommendations/2`

- **Quantités et délai à plat** (D-M05-89) : chaque champ de `quantities` est un nombre fini ou `null` ; le motif
  d'un `null` est dans `quantities.unknown.<champ>` (texte lisible). Plus aucun objet formaté comme un nombre (cause
  du « NaN » observé). Les jeux `/1` restent lisibles et sont signalés « format de recommandation antérieur ».
- **Fraîcheur** (`staleness(...).freshness`, D-M05-89) : `status` = `actuelle` (cohérent et date de décision
  d'aujourd'hui ou d'hier), `historique` (cohérent mais ancien : consultation, jamais décision actuelle) ou
  `perimee` ; dates publiées séparément : dernières ventes, dernier relevé, décision, calcul, aujourd'hui.
  `verify` : 409 `recommandation_perimee` ou `consultation_historique`.
- **Information connue après le début du jour de décision** (D-M05-97) : une décision au jour `t` ne lit que
  `known_at ≤ t` (inchangé). L'en-tête publie `known_after_decision` (`rows` par table, `total`, `note`) : lignes
  importées après le début de `t`, non lues par ce calcul ; affiché dans le bandeau.
- **Promotions** (D-M05-90, contrat d'inventaire 1.2) : bloc `promotions` par recommandation : `declared`
  (période, portée, date de connaissance, statut, chevauchement d'une fermeture), `forecast_scenario` = `sans_plan`,
  `model`, `model_reads_promotions`, `plan_used` = `false`, `taken_into_account` (`false` si une promotion active
  touche la protection, sinon `null`), `simulated_effect` = `null`, `effect_note`, `limit`,
  `announced_after_decision` et `after_decision_note` (promotion connue après le début du jour : publiée, non lue).
  Une A touchée par une promotion active devient B `promotion_non_prise_en_compte` (`downgraded_from` = A). Plan
  modifié = jeu périmé (« plan promotionnel modifié »).
- **Profil** : `chain.profile_classes` (classes du profil M04 à l'origine), recopié dans les décisions du journal.
- **Étapes et durées** : `etapes_s` (lecture des ventes, historiques, lecture de l'inventaire, reconstitution M04,
  émission M04, données d'étalonnage, déclarations, étalonnage, chaîne de décision, publication, en-tête),
  `duration_s` ; tâche de fond : `compute_job.py` (progression = étapes terminées, annulation avant toute écriture,
  code `calcul_annule`).
- `stock_90` n'est plus jamais présenté comme stock conseillé (D-M05-91) ; voir `CONTRAT_API_INVENTAIRE.md` §7.
