# Module 03 — Versionnement des données et lignée (M03-L06)

Ce document décrit ce qui est **implémenté** en L06 : où sont rangées les données d'un espace, comment
une version est identifiée, et comment un entraînement reste rattaché à la version sur laquelle il a
appris. Les publications atomiques sont détaillées dans [PUBLICATION_ATOMIQUE.md](PUBLICATION_ATOMIQUE.md),
la rétention et la sauvegarde dans [RETENTION_ET_RESTAURATION.md](RETENTION_ET_RESTAURATION.md).

Code : `src/workspace/versions.py` (stockage, manifestes, pointeur, lignée, rétention),
`src/workspace/dataset_ops.py` (initialisation historique, retour arrière, état du modèle),
`src/workspace/settings.py` (réglages de l'utilisateur), `src/workspace/ingest.py` (`_stage_version`).

## 1. Arborescence d'un espace

```
<espace>/
  raw/<aa>/<sha256>                 octets exacts reçus, adressés par leur contenu, en lecture seule
  imports/<import_id>/manifest.json un dépôt : sources brutes, sources logiques, lecture, mapping, décisions
  datasets/<dsv-…>/                 une version de données, immuable (lecture seule)
      manifest.json                 identité, fichiers et empreintes, résumé, audit
      sales_daily.csv.gz            table normalisée complète (gzip, mtime=0)
      splits/{train,validation,test}.csv.gz
      metadata/                     rapports, pipeline.yaml généré, instantané des métadonnées d'import
  datasets/current.json             pointeur unique vers la version active
  datasets/audit.jsonl              journal des activations (import, retour arrière, initialisation)
  settings.yaml                     réglages de l'utilisateur (exclusions, périodes peu fiables)
  pipeline.yaml, workspace.json     configuration et métadonnées effectives (vues)
  data/original, data/sources       vues de compatibilité : découpages de la version active
  quality.json, data_quality.json, quarantine.csv, assembly.json, assembly_set_aside.csv, labels.json
  upload/<nom nettoyé>              vue de compatibilité du dernier fichier déposé (pas une source de vérité)
```

**Source de vérité unique : `datasets/current.json` et la version qu'il désigne.** Les fichiers
historiques (`data/original`, `data/sources`, `checksums.json`, rapports, `workspace.json`) sont des
*vues* reconstruites à chaque publication depuis la version ; `versions.lineage()` vérifie qu'elles
concordent (`view_consistent`). `upload/` est conservé pour l'existant mais n'est plus la preuve de ce qui a
été reçu : c'est le rôle de `raw/`.

## 2. Sources brutes, logiques, assemblées

| Nature | Où | Identité |
|---|---|---|
| Fichier déposé seul (CSV, TXT…) | `raw/` (kind `upload`) | SHA-256 des octets reçus |
| Archive ZIP ou classeur | `raw/` (kind `archive`, `workbook`) | SHA-256 de l'archive entière |
| Fichiers extraits, feuilles (sources logiques) | `imports/<id>/manifest.json` → `logical_sources` | nom, rôle, lignes |
| Table assemblée par Horizon | `imports/<id>/manifest.json` → `assembled_input` | SHA-256, avec la mention « table assemblée par Horizon : ce n'est pas un fichier de l'entreprise » |
| Table fournie par programme (DataFrame) | `raw/` (kind `dataframe`) | SHA-256 de sa sérialisation CSV |

La déduplication est **par espace** : deux espaces (et a fortiori deux organisations) ne partagent jamais
un blob. Le nom affiché n'identifie rien : « a b.csv » et « a_b.csv » (même nom nettoyé) restent deux
sources distinctes ; deux fichiers identiques sous des noms différents partagent un blob, chaque dépôt
gardant son nom dans son manifeste d'import (constat 2, scénarios BG et BH).

## 3. Identité d'une version

`dataset_version_id = "dsv-" + 24 premiers caractères hexadécimaux du SHA-256` d'un JSON canonique
(`IDENTITY_ALGORITHM = sha256/json-canonical-v1`) contenant **uniquement** ce qui détermine les données :

- version du contrat canonique, version de transformation (`m03-l06.1`) ;
- ensemble trié des SHA-256 des sources brutes, nature de l'import ;
- empreintes du MappingSpec, du plan d'assemblage, de la politique qualité ;
- choix d'import (jours absents, jours fériés, conventions de nombres et de dates) ;
- empreinte canonique exacte de la table normalisée (lignes, colonnes) et découpage chronologique.

Les données d'audit (date, auteur, organisation, identifiant d'import) sont **hors identité** : réimporter
les mêmes octets avec les mêmes choix redonne la même version (`version_reused: true`, scénario BJ) ; la
version existante est alors vérifiée en profondeur avant réutilisation.

### Empreinte canonique exacte (BY)

`canonical_fingerprint` passe en **canonical-v2** (`src/ingestion/ids.py`) : les entiers sont écrits avec
tous leurs chiffres, un flottant entier comme l'entier, les autres flottants par `repr`, les `Decimal`
normalisés ; valeur manquante, NaN, infini et texte vide ont des marqueurs distincts (le NUL des textes est
doublé). En v1 (conversion en float64), `2**53` et `2**53 + 1` avaient la même empreinte ; en v2 elles
diffèrent, tandis que `1` et `1.0` restent égaux. L'ancienne fonction reste disponible
(`canonical_fingerprint_v1`) pour relire l'existant.

## 4. Pointeur et audit

`datasets/current.json` : `{schema, dataset_version_id, manifest_sha256, event_id, activated_at, actor,
reason, previous}`. Il est publié dans la même transaction que la version et les vues. Un pointeur
illisible ou invalide n'est jamais « deviné » : la lignée passe à `corrupted` et l'entraînement est refusé.
`datasets/audit.jsonl` reçoit un événement par activation, après la publication ; une ligne tronquée par un
arrêt brutal est ignorée et `recover_audit` complète un événement manquant.

## 5. Espaces existants (antérieurs à L06)

Rien n'est migré d'office. Au **premier import** d'un espace non versionné qui a déjà des données,
`initialize_historical` crée d'abord une version de nature `historical` à partir des CSV normalisés
existants (empreintes vérifiées, sinon refus `historical_unverifiable`), avec une note de lignée
explicite ; les fichiers de `upload/` y sont listés comme « présents, non prouvés » (hors identité). Cette
initialisation est idempotente (scénario BM). Les anciens modèles **ne reçoivent jamais** de version :
ils apparaissent comme « historiques » et l'état du modèle en service est `unknown`.

Aucune migration n'a été exécutée sur les espaces réels pendant L06.

## 6. Réglages de l'utilisateur (`settings.yaml`)

Les exclusions de séries et les périodes peu fiables sont écrites d'abord dans `settings.yaml`
(`horizon.settings/1.0`), puis reportées dans `pipeline.yaml`. Un retour arrière ou un import les
réapplique à la configuration de la version (scénario BL). Les paramètres de modèles et de sélection de
`pipeline.yaml` restent ceux de l'espace (leur gestion relève du module 04 ; `upgrade_config` n'est pas
modifié). ING-06 (réimport incrémental) n'est pas traité ici : il reste en L07.

## 7. Lignée de l'entraînement

| Étape | Ce qui est enregistré ou vérifié |
|---|---|
| Demande (route `train`) | `settings.reconcile`, puis version active **vérifiée** (`require_consistent`) : vues concordantes, sinon refus 409 |
| File persistante | colonne `dataset_version_id` (schéma 6, NULL pour les tâches anciennes, jamais remplie après coup) ; empreinte d'entrée **v2** = config + `checksums.json` + version + `settings.yaml` |
| Claim | version épinglée ≠ version active → tâche `failed` « version de données modifiée » ; empreinte vérifiée pour **toutes** les tâches qui en portent une, y compris `@workspace/` (constat 3) ; empreinte v1 des tâches anciennes encore acceptée |
| Worker (`run_job`, sous le verrou de l'espace) | `HORIZON_EXPECTED_DATASET_VERSION` comparée à la version active, vues vérifiées ; échec explicite sinon (les deux modes, file ou non) |
| `run.json` | `dataset_version_id`, `data_lineage` (statut, empreinte du manifeste, événement du pointeur, nature, empreinte de `settings.yaml`), `config_sha256` ; la version doit être la même à la fin de l'entraînement |
| Test, production, reprise | `require_run_version` : refus si la version active n'est pas celle du run ; un run sans clé (antérieur à L06) reste « historique » et n'est protégé que par ses `data_checksums` |
| Statut de tâche (`jobs/<id>.json`) | `dataset_version_id` épinglée |

L'état du modèle en service (`model_status`) vaut `no_model`, `aligned`, `different` ou `unknown`. Un
retour arrière **ne change jamais** le modèle de production : il le signale (`different`) et l'interface
invite à relancer la préparation.

## 8. API et interface

| Route | Droit | Rôle |
|---|---|---|
| `GET /api/spaces/{id}/versions` | lecture | versions, version active, modèles liés, intégrité (`verify=1` : vérification complète), 20 derniers événements |
| `GET /api/spaces/{id}/versions/{vid}` | lecture | détail, intégrité vérifiée, différences avec la version active |
| `GET /api/spaces/{id}/versions/retention` | lecture | inventaire de rétention (simulation) |
| `POST /api/spaces/{id}/versions/{vid}/activate` | écriture + espace inactif | retour arrière ; exige `confirm: true` et `expected_current` |

Contrôles : organisation et espace sur chaque route (404 pour un espace d'une autre organisation, BV),
403 pour un lecteur, aucun chemin interne dans les réponses. La page « Vos données » affiche une carte
« Versions de vos données » (liste, version active, intégrité, modèles liés, retour arrière confirmé),
sans refonte du module 06.
