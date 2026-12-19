# Module 03 — Rapport du lot L06 : stockage versionné, lignée, restauration, publication atomique

> Public : responsables du projet Horizon et relecteurs de la PR #19. Branche
> `feature/module-03-data-engineering`, PR #19 (brouillon, **non fusionnée**). Date : 18/12/2026.
> Références : [VERSIONNEMENT_ET_LIGNEE.md](VERSIONNEMENT_ET_LIGNEE.md),
> [PUBLICATION_ATOMIQUE.md](PUBLICATION_ATOMIQUE.md), [RETENTION_ET_RESTAURATION.md](RETENTION_ET_RESTAURATION.md),
> décisions D47 à D54 ([DECISIONS_ARCHITECTURE.md](DECISIONS_ARCHITECTURE.md)),
> [MATRICE_TRACABILITE.md](MATRICE_TRACABILITE.md) §2 quinquies.

## 1. SHA

- Initial : `8ccb5a6` (fin de L05). `main` inchangé : `0606f28`.
- Final : celui du commit de documentation qui porte ce rapport (voir la PR #19 ; la CI y est vérifiée).

## 2. Commits

| Commit | Objet |
|---|---|
| `e2af8c3` | empreinte canonique exacte v2 (entiers au-delà de 2^53, BY) |
| `bc9c789` | stockage versionné : blobs bruts, manifestes, pointeur unique, réglages, retour arrière, verrou de publication |
| `147569b` | lignée de l'entraînement liée à la version de données (ING-15, constat 3) |
| `856fefb` | import transactionnel (constat 4), API des versions, lectures cohérentes (constat 1), carte « Versions » |
| `170ddbf` | sauvegarde et restauration cohérentes |
| `dc090c0` | tests : constats 1 à 4, scénarios BG à BY, pannes 1 à 12, concurrence, sauvegarde |
| `dbcbe1d` | recettes HTTP et Edge des versions, benchmark du versionnement |
| (ce commit) | documentation, tableau des versions aligné sur le style de l'application, mesures de déduplication |

## 3. Constats de la revue indépendante (1 à 4)

Les quatre constats ont été **reproduits** par un test avant correction ; le même test vérifie la correction.

| # | Reproduction | Correction | Test |
|---|---|---|---|
| 1 | une lecture non protégée pendant la bascule voit les nouvelles sources avec l'ancien pointeur | génération par espace ; `stable_read` et `StableReadMiddleware` : nouvel essai ou 503 `publication_in_progress`, jamais d'état mixte | `test_finding_1_…`, `test_BP_…` (2) |
| 2 | deux fichiers différents « a b.csv » et « a_b.csv » ont le même nom nettoyé, le second écrasait le premier | blobs adressés par SHA-256 (`raw/<aa>/<sha>`), noms gardés par dépôt dans le manifeste d'import | `test_finding_2_…`, BG, BH, BI |
| 3 | une tâche en file ne connaissait pas la version ; l'empreinte n'était pas vérifiée pour les tâches `@workspace/` | colonne `dataset_version_id` (schéma 6), version épinglée à la demande, vérifiée au claim et dans le worker sous verrou ; empreinte vérifiée pour toutes les tâches | `test_finding_3_…`, `test_finding_3b_…` |
| 4 | les originaux d'un dépôt multiple étaient déplacés et `workspace.json` réécrit après la publication, hors transaction | originaux publiés comme blobs bruts dans la transaction ; métadonnées de sources dans l'instantané de la version | `test_finding_4_…`, recette HTTP « aucun déplacement hors transaction » |

## 4. Défauts

| Défaut | État |
|---|---|
| ING-05 (garanties résiduelles) | **traité** : lecture mixte (constat 1), artefacts hors transaction (constat 4), seconde transaction concurrente (verrou de publication par espace), pannes 1 à 12 |
| ING-14 (bruts immuables) | **RÉSOLU** : octets exacts conservés en lecture seule, identifiés par SHA-256, dédupliqués par espace |
| ING-15 (lignée) | **RÉSOLU** : `run.json` cite `dataset_version_id`, l'empreinte du manifeste, l'événement du pointeur, les réglages et la configuration ; refus si la version change |
| ING-06 (réimport) | **PARTIEL, inchangé** : prérequis posés (versions identifiées, réglages séparés dans `settings.yaml`, historique des imports) ; `reimport_risk` conservé ; incrémental et idempotence métier en L07 |
| xfail | **2, inchangés** (`custom_model_settings`, `company_h`, tous deux ING-06) ; aucun retiré |

## 5. Architecture implémentée

```
<espace>/raw/<aa>/<sha256>              octets reçus, lecture seule, dédupliqués par espace
<espace>/imports/<import_id>/manifest.json   sources brutes, logiques, lecture, mapping, décisions
<espace>/datasets/<dsv-…>/              version immuable : manifest.json, sales_daily.csv.gz, splits/, metadata/
<espace>/datasets/current.json          pointeur unique ; datasets/audit.jsonl : journal des activations
<espace>/settings.yaml                  réglages de l'utilisateur (exclusions, périodes peu fiables)
<espace>/data/…, pipeline.yaml, workspace.json, rapports   vues reconstruites depuis la version active
```

Modules : `src/workspace/versions.py`, `dataset_ops.py`, `settings.py`, `publish.py` (verrou de
publication), `backup.py`, `src/serve/stable_reads.py`. Stockage en CSV gzip (déterministe, `mtime=0`) :
aucune dépendance nouvelle (D47). Détail : [VERSIONNEMENT_ET_LIGNEE.md](VERSIONNEMENT_ET_LIGNEE.md) §1.

## 6. Exemple complet de manifeste

Import synthétique (2 séries × 180 jours, `ventes.csv`, par programme : pas d'organisation ni de MappingSpec, d'où les `null`) ; produit par une racine temporaire effacée ensuite. Manifeste de version `datasets/<dsv>/manifest.json` :

```json
{
 "audit": {
  "actor": "",
  "created_at": "2026-12-18T07:46:51.326610+00:00",
  "import_id": "imp-20261218T074651Z-72100516eba2",
  "note": "informations d'audit : hors identité de la version",
  "organization_id": null
 },
 "dataset_version_id": "dsv-5e4a0600c873565a02fb35f4",
 "files": {
  "metadata/assembly.json": {
   "sha256": "1fd8b5e3b2ff99c01210f5d5c0f1f1f3e347dd9bc543d01c5e6f4090fa3a6498",
   "size": 74
  },
  "metadata/assembly_set_aside.csv": {
   "sha256": "c0d0ee98a10842953bca2b6808a30f7bbf3915d4e2c58b9c9d79f78ee3d63495",
   "size": 61
  },
  "metadata/data_quality.json": {
   "sha256": "0ba3648a07e35ad02a785c57adc42561fd50aea428f4c1d00f47f6b9a707cdb0",
   "size": 2085
  },
  "metadata/labels.json": {
   "sha256": "27635241cc1b163334272f869c3002cebfe7a9078459bcbf77ec94993fc5effb",
   "size": 30
  },
  "metadata/pipeline.yaml": {
   "sha256": "4cc669bb58140e7333656260a59c9d19f815badf52f14ec33796428f37000930",
   "size": 1334
  },
  "metadata/quality.json": {
   "sha256": "ed44bb32f5aed760790acca32bc8ceaea05afb49aaa185580eda0096ba32f9d2",
   "size": 1137
  },
  "metadata/quarantine.csv": {
   "sha256": "8aae34de2b3592ee81ee872aeba21015a092f7e585e8c5c4bba648e58a3ddf15",
   "size": 42
  },
  "metadata/workspace_meta.json": {
   "sha256": "68bbe2f502bd4424e9d4f0d844758f73e54b3dadad41c7b36740f101ad232bf7",
   "size": 1282
  },
  "sales_daily.csv.gz": {
   "content_sha256": "6dd7fe71379eb83cc97b65c5eef084779a521eab35692a0b0edf599c13fc4a44",
   "content_size": 11430,
   "sha256": "59c46598aa11bdf735230ae671b1969887c15fbf03de5424a44843cd1c74ecd8",
   "size": 1381
  },
  "splits/test.csv.gz": {
   "content_sha256": "2bd116f5f6d79fca70229e5ff6d7a8b82591527bca165b5c6fa8c2aeac26e589",
   "content_size": 1822,
   "sha256": "40d00bcc76570eb50e1698d404904d0309fe3ef407e2aea7498be42739256f41",
   "size": 313
  },
  "splits/train.csv.gz": {
   "content_sha256": "9a42ec8b563422b36d1e17f0bcd69b8e78667522b7e4c8f2f5cc41a5d58a4f88",
   "content_size": 7878,
   "sha256": "3abe3be9d496e24a6c790f14587b4545226087c04ea907b44290e8823b3ec65b",
   "size": 984
  },
  "splits/validation.csv.gz": {
   "content_sha256": "29da913cd6ca2d51973a73c48fb7757cbaeb4c2ca87ab6a83ece82285948e894",
   "content_size": 1822,
   "sha256": "701ccdea1a9afb302109b3799c1c32b4e2b4ef88f45592d63d8470ec3237295a",
   "size": 319
  }
 },
 "identity": {
  "algorithm": "sha256/json-canonical-v1",
  "inputs": {
   "assembly_plan_fingerprint": null,
   "contract_version": "1.0.0",
   "data": {
    "columns": [
     "date",
     "store_id",
     "product_id",
     "quantity",
     "day_status"
    ],
    "fingerprint": "cb8fb47463c19cffdca4187e361f0e288aae714a0ce396648f077d6457857eab",
    "rows": 359
   },
   "data_fingerprint_format": "canonical-v2",
   "granularity": "day",
   "import_choices": {
    "date_orders": {},
    "holidays": "none",
    "missing_days": "zero",
    "number_conventions": {}
   },
   "mapping_fingerprint": null,
   "quality_policy_fingerprint": "245f55ac021c564085a524a5b495969d6fabd7f2364bb3edcb3018d900bbd084",
   "raw_sources": [
    "2d80aa51a7ef7e6092bd1e48d76b3f343cea9546f7dd9e3bb55aa88174ec3208"
   ],
   "schema": "horizon.dataset-version/1.0",
   "splits": {
    "test": [
     "2024-06-01",
     "2024-06-28"
    ],
    "train": [
     "2024-01-01",
     "2024-05-03"
    ],
    "validation": [
     "2024-05-04",
     "2024-05-31"
    ]
   },
   "transform_version": "m03-l06.1",
   "upload_kind": "file"
  },
  "sha256": "5e4a0600c873565a02fb35f48cefaf396293eb5012578aa192a8258738999a52"
 },
 "schema": "horizon.dataset-version/1.0",
 "splits": {
  "test": {
   "content_sha256": "2bd116f5f6d79fca70229e5ff6d7a8b82591527bca165b5c6fa8c2aeac26e589",
   "file": "splits/test.csv.gz",
   "period": [
    "2024-06-01",
    "2024-06-28"
   ],
   "rows": 56
  },
  "train": {
   "content_sha256": "9a42ec8b563422b36d1e17f0bcd69b8e78667522b7e4c8f2f5cc41a5d58a4f88",
   "file": "splits/train.csv.gz",
   "period": [
    "2024-01-01",
    "2024-05-03"
   ],
   "rows": 247
  },
  "validation": {
   "content_sha256": "29da913cd6ca2d51973a73c48fb7757cbaeb4c2ca87ab6a83ece82285948e894",
   "file": "splits/validation.csv.gz",
   "period": [
    "2024-05-04",
    "2024-05-31"
   ],
   "rows": 56
  }
 },
 "storage_layout": "horizon.workspace-storage/1.0",
 "summary": {
  "assembled_input_sha256": null,
  "kind": "import",
  "period": [
   "2024-01-01",
   "2024-06-28"
  ],
  "quality": {
   "accepted": 359,
   "excluded": 1,
   "quarantined": 0,
   "received": 360,
   "shares": {
    "accepted": 0.9972,
    "excluded": 0.0028,
    "quarantined": 0.0
   }
  },
  "rows": 359,
  "series": 2,
  "sources": [
   {
    "format": "csv",
    "kind": "upload",
    "name": "ventes.csv",
    "sha256": "2d80aa51a7ef7e6092bd1e48d76b3f343cea9546f7dd9e3bb55aa88174ec3208",
    "size": 7226
   }
  ]
 }
}
```

Pointeur `datasets/current.json` publié dans la même transaction :

```json
{
 "activated_at": "2026-12-18T07:46:51.359353+00:00",
 "actor": "",
 "dataset_version_id": "dsv-5e4a0600c873565a02fb35f4",
 "event_id": "c7d3f45041994ef88d7b7160f7617c5d",
 "manifest_sha256": "82f775bd5a97ae2537418bd21b0835be8d031e8ade5ff861b7d4574d4a76ac82",
 "previous": null,
 "reason": "import",
 "schema": "horizon.dataset-pointer/1.0"
}
```

`files` donne pour chaque fichier compressé l'empreinte du fichier **et** celle de son contenu décompressé ; l'identité (`identity.sha256`) ne contient aucune donnée d'audit. La ligne exclue est la décision qualité par défaut de L04 (jour partiel), comptée dans `summary.quality`.

## 7. Empreintes et précision numérique

- Blobs bruts : SHA-256 des octets reçus.
- Identité de version : SHA-256 d'un JSON canonique (`sha256/json-canonical-v1`) limité à ce qui détermine
  les données ; l'audit (date, auteur, import) est hors identité, d'où la réutilisation d'une version
  identique (BJ).
- Table normalisée : `canonical-v2`. Les entiers sont écrits avec tous leurs chiffres : `2**53` et
  `2**53 + 1` ont des empreintes différentes (elles étaient égales en v1, conversion en float64), `1` et
  `1.0` restent égaux, NaN, infini, manquant et texte vide sont distincts (BY). La v1 reste lisible.
- File d'entraînement : empreinte d'entrée v2 (config, `checksums.json`, version, `settings.yaml`) ;
  l'empreinte v1 des tâches anciennes est encore acceptée.

## 8. Garanties de publication

Tout est préparé dans `.import-staging/<id>/` puis publié en une transaction journalisée : blobs nouveaux,
manifeste d'import, version, pointeur, vues, `workspace.json` en dernier. Avant la bascule :
`verify_checksums`, espace disque (`storage_full`, 507) et quota d'organisation (`storage_quota`, 413).
Verrou de publication **par espace** (`msvcrt.locking` / `fcntl.flock`), aucun verrou global ajouté.
Garantie testée : **arrêt du processus** à n'importe quelle étape → ancien état complet ou nouvel état
complet. Non revendiqué : durabilité après **coupure de courant** (pas de `fsync` des répertoires).

## 9. Lectures concurrentes

- `test_BP_concurrent_reader_never_returns_a_mixed_state` : un lecteur en boucle pendant des publications
  successives ne voit jamais de mélange (chaque lecture = une seule version, vérifiée par empreinte).
- `test_BP_http_reads_are_retried_or_refused_during_publication` : par HTTP, réponse cohérente ou 503
  `publication_in_progress` avec `Retry-After`.
- Constat 1 : la lecture brute *sans* protection voit bien l'état mixte (reproduction), `stable_read` le refuse.

Les 11 situations de concurrence demandées :

| Situation | Résultat | Test |
|---|---|---|
| deux publications simultanées | sérialisées, 3 versions, audit complet | `test_two_simultaneous_publications_are_serialized` |
| deux imports simultanés (HTTP) | le second reçoit 409 (verrou d'opération) ; par programme : sérialisés | `test_two_simultaneous_publications_…`, `_require_training_idle` |
| préparation pendant un entraînement | autorisée (dépôt isolé) | `l06_api::test_BR_…`, `integration/test_web_api` (file persistante) |
| publication pendant un entraînement | 409 | `test_BQ_BR_…`, `l06_api::test_BR_…` |
| tâche en attente pendant un changement de version | `failed` « version de données modifiée » | `test_finding_3_…` |
| worker interrompu | bornes de plantage déjà couvertes ; version revérifiée sous le verrou | `unit/test_training_queue::test_worker_crash_boundaries_…`, `test_worker_rejects_a_changed_version_under_its_lock` |
| reprise d'une tâche | refusée si la version a changé | `test_resume_of_a_run_bound_to_another_version_is_refused` |
| modification concurrente des paramètres | sérialisée par le verrou d'opération (409 pendant un entraînement) ; une tâche en file voit son empreinte invalidée | `test_finding_3b_…` |
| retour arrière pendant une opération | sérialisé avec l'import ; 409 par la route | `test_rollback_concurrent_with_import_is_serialized`, `test_BQ_BR_…` |
| nettoyage concurrent | inventaire seulement, rien supprimé | `test_retention_inventory_during_publication_never_deletes` |
| sauvegarde pendant une publication | copie cohérente | `test_backup_during_publication_is_consistent` |

## 10. Injections de panne

Étapes 1 à 8 (`test_fault_injection_before_publication_…`, paramétré) : état antérieur intact. Étape 9
(vues) : transaction défaite. Étape 10 (nettoyage) : reprise vers l'avant. Étape 11 (métadonnées de tâche) :
aucune donnée modifiée. Étape 12 : processus tué par `os._exit` au 2e, 5e, 9e, 14e, 18e renommage puis
redémarrage → une version entière. BN (retour arrière tué avant validation, 3 points) et BO (après
validation). Tableau complet : [PUBLICATION_ATOMIQUE.md](PUBLICATION_ATOMIQUE.md) §4. Tous réussis.

## 11. Liaison des entraînements aux versions

Demande (version vérifiée et épinglée dans la file) → claim (refus si changée) → worker sous verrou
(`HORIZON_EXPECTED_DATASET_VERSION`) → `run.json` (version, lignée, réglages, configuration ; revérifiée
à l'écriture) → test, production et reprise (`require_run_version`). `metrics_test.json` porte la version.
Vérifié de bout en bout par la recette HTTP : un vrai entraînement lié à v1 ; après l'import de v2, le
modèle est signalé `different` et reste lié à v1 ; après retour à v1, `aligned`, `model_production.pkl`
inchangé. Un run antérieur à L06 reste « historique » : aucune version ne lui est attribuée après coup.

## 12. Anciens espaces

Aucune migration d'office et **aucune sur les espaces réels**. Au premier import d'un espace non versionné,
une version `historical` est créée depuis les CSV existants (empreintes vérifiées, sinon
`historical_unverifiable`) ; idempotent (BM, 2 tests). Les anciens modèles restent « historiques »,
état `unknown`.

## 13. Rétention

Simulation seulement : limite `HORIZON_DATASET_RETENTION` (défaut 5), motifs de protection (`active`,
`referenced_by_model`, `used_by_operation`, `protected`, `recent`), `dry_run: true`, `deleted: []`
(BK, BS, test concurrent). Aucune version supprimée en L06.

## 14. Espace disque

Benchmark `tests/performance/benchmark_versioning.py` (un processus par palier, racine temporaire effacée, contrôle de la mémoire libre avant chaque palier ; journal 116) ; résultat `tests/performance/results/versioning.json`. Deux imports distincts, retour à la première version, puis réimport des mêmes octets sous un autre nom.

| Lignes | Dépôt (Mio) | Brut (s) | Empreinte v2 (s) | gzip (s) | Publication (s) | Retour arrière (s) | Réimport identique (s) | Pic mémoire (Mio) |
|---|---|---|---|---|---|---|---|---|
| 1 000 | 0,02 | 0,008 | 0,01 | 0,00 | 0,30 | 0,09 | 0,24 | 79 |
| 9 855 | 0,23 | 0,007 | 0,04 | 0,00 | 0,66 | 0,10 | 0,38 | 93 |
| 100 010 | 2,38 | 0,005 | 0,40 | 0,06 | 3,63 | 0,13 | 3,58 | 204 |
| 500 050 | 11,92 | 0,021 | 2,20 | 0,23 | 11,95 | 0,15 | 10,75 | 698 |

| Lignes | Brut, 2 dépôts (Mio) | Une version gzip (ratio) | 2 versions (Mio) | Vues en clair (Mio) | Économie du réimport identique (Mio) | Espace temporaire max. (Mio) |
|---|---|---|---|---|---|---|
| 1 000 | 0,05 | 0,02 (0,135) | 0,04 | 0,07 | 0,04 | 0,14 |
| 9 855 | 0,47 | 0,09 (0,132) | 0,17 | 0,68 | 0,32 | 1,26 |
| 100 010 | 4,77 | 0,77 (0,131) | 1,54 | 6,91 | 3,15 | 12,57 |
| 500 050 | 23,85 | 3,78 (0,131) | 7,57 | 34,57 | 15,71 | 62,78 |

Lecture :

- une version occupe environ **13 %** de la table en clair (gzip) ; deux versions coûtent deux fois cela, le brut est gardé une fois par contenu ;
- réimport identique : version et blob **réutilisés** dans les 4 paliers (`reimport_reused_version`), aucun octet de données ajouté ; l'économie mesurée est égale au dépôt plus la version ;
- le retour arrière ne recalcule pas l'empreinte canonique de la table : il vérifie l'identité du manifeste et le SHA-256 de chaque fichier (compressé et décompressé), puis reconstruit les vues ;
- l'espace temporaire maximal est ce que la publication prépare avant la bascule (contrôlé par `ensure_space`) : environ 5 fois le dépôt ;
- les **vues de compatibilité** en clair (`data/original`, `data/sources`) pèsent environ 9 fois la version gzip : c'est le principal poste disque, gardé pour l'ancien pipeline (§20) ;
- pic de mémoire à 500 000 lignes : environ 700 Mio pour tout le processus (lecture, qualité, publication).
  Le palier du million relève de L08.

## 15. Sauvegarde et restauration

`backup.create_backup` / `verify_backup` / `restore_backup` (BW, 3 tests) : bases SQLite par l'API de
sauvegarde en ligne et `integrity_check` ; espaces copiés sous leurs deux verrous ; manifeste SHA-256 ;
restauration seulement dans un répertoire neuf, distinct de la sauvegarde et des espaces ; restauration
sur un autre chemin vérifiée (versions, vues, réglages, file avec version épinglée, modèles) ; liens
symboliques et jonctions refusés (`link_refused`, testé avec une vraie jonction Windows). Aucune
sauvegarde personnelle existante n'a été touchée.

## 16. Scénarios synthétiques BG à BY

| Scénario | Vérifié |
|---|---|
| BG | fichiers identiques sous deux noms : un blob, une version |
| BH | même nom, contenus différents : deux blobs conservés |
| BI | ZIP : originaux conservés octet pour octet (API) |
| BJ | plusieurs versions ; réimport identique : version réutilisée |
| BK, BS | version citée par un modèle : protégée de la rétention |
| BL | retour arrière : réglages conservés |
| BM | espace historique : initialisation idempotente, sans lignée inventée (2 tests) |
| BN, BO | arrêt brutal avant / après activation |
| BP | lecteur concurrent : jamais d'état mixte (2 tests) |
| BQ, BR | publication refusée pendant une opération ; préparation isolée possible |
| BT | disque plein ou quota : refus avant publication (2 tests) |
| BU | version corrompue, blob manquant, pointeur illisible, liens : détectés, jamais activés (3 tests) |
| BV | versions d'une autre organisation invisibles |
| BW | sauvegarde et restauration sur un autre chemin |
| BX | retour arrière périmé (version active changée) refusé |
| BY | grands entiers au-delà de 2^53 : empreintes distinctes |

Les scénarios A à BF des lots précédents passent sans modification d'assertion métier. Deux tests
existants ont été adaptés à la nouvelle preuve de conservation (blob brut au lieu de `upload/sources`) et
un au refus de publier pendant un entraînement (§17).

## 17. Tests avant / après

| | Réussis | Échecs | Ignorés | xfail |
|---|---|---|---|---|
| Référence `8ccb5a6` (fin de L05, journal 106) | 1 127 | 0 | 9 | 2 |
| Fin de L06, code final (journal 117) | 1 184 | 0 | 9 | 2 |

+57 tests : `tests/module03/test_m03_l06_versioning.py` (51 cas, paramétrages compris) et
`tests/module03/test_m03_l06_api.py` (6). Les attendus sont établis indépendamment du code testé (octets
envoyés, SHA-256 recalculés avec `hashlib`, découpages relus). Tests existants adaptés sans retirer
d'assertion métier : `unit/test_training_queue` (schéma 6), `integration/test_web_api` (preuve par blob brut ;
dépôt accepté et import refusé pendant un entraînement), `test_import_http_security` (blob identique à la
charge envoyée), `test_m03_traceability` (nouvelles entrées de la matrice). Lint de la CI : 0. xfail : 2,
inchangés (ING-06).

## 18. Recettes

- **HTTP** (serveur isolé, port 8017, comptes neufs, journal 111) : **84/84**, dont 23 contrôles L06 :
  assemblage → une version, originaux conservés octet pour octet, aucun déplacement hors transaction,
  aucune donnée interne exposée, entraînement réel lié à v1, v2 → modèle `different`, confirmation exigée
  (422), version active périmée refusée (409 `stale_current`), préparation possible et publication refusée
  pendant une opération, retour arrière confirmé, modèle de production inchangé et de nouveau `aligned`,
  audit, tableau de bord lisible, rétention en simulation, lecteur 403, autre organisation sans accès.
- **Navigateur** (Edge headless piloté par CDP, profil et comptes neufs) : **44/44**, dont 8 contrôles L06
  (carte des versions, version active, intégrité, aucun chemin interne, confirmation avant le retour
  arrière, retour arrière depuis l'interface, page relue, lecteur sans bouton et refusé par le serveur),
  sans exception JavaScript ni erreur console (journal 113). Relancée sur des comptes neufs après
  l'alignement du tableau des versions sur le style des autres tableaux : **44/44** (journal 119, capture
  `16-version-restauree`).

## 19. CI

Vérifiée sur le SHA exact du dernier commit (voir la PR #19).

## 20. Risques restant ouverts

- Coupure de courant : non testée ; les renommages de répertoires ne sont pas suivis d'un `fsync` du parent.
- Le middleware de lecture cohérente couvre l'API HTTP ; un programme Python doit passer par `stable_read`.
- `upload/<nom nettoyé>` reste une vue historique écrasée ; la preuve est `raw/`.
- Quota d'organisation estimé prudemment (tout le préparé, y compris les vues qui remplacent l'existant).
- Les vues de compatibilité dupliquent la version active en clair (environ 9 fois la taille gzip, §14).
- Pas de purge réelle : les versions s'accumulent jusqu'à ce qu'une purge sûre soit autorisée.
- Le test de lien utilise une jonction Windows ; le cas symlink POSIX est couvert par la même règle mais
  exécuté seulement sur la CI Linux.
- ING-06 reste partiel (2 xfail).

## 21. Recommandations pour M03-L07

- Construire le réimport incrémental sur les versions : nouvelle version = version précédente + dépôt,
  avec un manifeste qui cite la version parente ; idempotence par empreinte des blobs et des lignes.
- Remplacer `reimport_risk` seulement quand la correspondance des réglages sera démontrée par les versions
  (décisions liées à `dataset_version_id`, invalidées si la version change).
- Traiter MODEL-CONFIG (réglage de sélection) et le second dépôt (H) : les 2 xfail ING-06.
- Purge réelle sous verrou, avec les contrôles de la simulation refaits juste avant d'agir.
- Envisager de ne plus matérialiser les vues en clair (lecture directe de la version) pour diviser
  l'espace disque.
