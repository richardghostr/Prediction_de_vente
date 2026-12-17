# Maintenance ING-05 (P0) — import atomique d'un espace

- **Branche.** `fix/ing-05-atomic-import`, issue de `refactor/horizon-security` @ `3006a97`.
- **Indépendance.** Ce correctif ne dépend pas du contrat M03-L01 (`src/ingestion/`). Il anticipe le cœur
  du lot L06 (publication atomique et reprise) sans en couvrir tout le périmètre.
- **Logs.** Dans `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\` :
  - `10-ing05-before-fix.log` : reproduction ;
  - `11-ing05-after-fix.log` : tests du correctif ;
  - `12-ing05-full-suite.log` : suite complète.

## 1. Défaut

`ingest` écrivait en place, l'un après l'autre :

1. le fichier déposé ;
2. `pipeline.yaml` ;
3. les découpages `data/original` ;
4. les sources et empreintes `data/sources` ;
5. `quality.json` ;
6. `workspace.json`.

Une panne en cours de route laissait l'espace mixte. Par exemple :

- les nouvelles données étaient lues par l'entraînement, mais l'interface affichait encore les anciennes
  métadonnées ;
- les exclusions et réglages de l'utilisateur étaient perdus, parce que `pipeline.yaml` avait déjà été
  régénéré.

La réévaluation du module 03 l'a reclassé **P0**.

**Reproduction avant correction** (`10-ing05-before-fix.log`). Sur `3006a97`, une panne injectée à chacune
des étapes suivantes laisse l'espace modifié, soit **8 scénarios sur 8 en échec** :

- configuration ;
- écriture des données ;
- sources ;
- validation ;
- rapport qualité ;
- métadonnées ;
- contrôle avant publication ;
- préparation.

## 2. Architecture retenue

Il s'agit d'une **préparation isolée, suivie d'une bascule journalisée avec reprise**
(`src/workspace/publish.py`).

1. **Préparation.**
   - Le nouvel état complet est construit dans `<espace>/.import-staging/<id>/`.
   - Ce dossier est un mini-espace : il contient une copie de `workspace.json`, et les chemins relatifs de
     la configuration se résolvent sous lui. Le **code de production existant** (`load_config`,
     `import_sources`, `validate_frame`, `quality_report`, `update_meta`) s'y exécute sans modification.
   - Un garde-fou vérifie que rien n'est écrit hors de la préparation.
2. **Validation complète** avant de toucher à l'espace : configuration relue et empreintes vérifiées.
3. **Journal** `.import-journal.json`, écrit atomiquement (fichier temporaire, `fsync`, `os.replace`).
   Pour chaque composant, il indique s'il existait déjà.
4. **Bascule.** Chaque composant (`data/original`, `data/sources`, `upload/<fichier>`, `pipeline.yaml`,
   `quality.json`, `workspace.json`) est d'abord déplacé dans `.import-backup/<id>/`, puis le nouveau prend
   sa place. Ce sont des renommages sur le même volume.
5. **Point de validation unique.** Le journal passe à `committed`. Viennent ensuite le nettoyage, puis la
   suppression du journal.
6. **Reprise (`recover`).**
   - Journal non validé : **retour arrière** composant par composant, avec restauration de la sauvegarde
     et retrait du nouveau.
   - Journal validé : **achèvement** du nettoyage.
   - Préparations orphelines : suppression.

**Pourquoi c'est une transaction.** Des remplacements atomiques indépendants ne suffisent pas. Le journal
écrit avant la bascule, plus `recover`, garantissent l'une des deux issues : tout l'ancien état, ou tout
le nouveau. Les tests le démontrent à **chaque renommage**, aussi bien pour une exception que pour un
`os._exit` du processus.

**Concurrence et verrouillage.** Le verrou existant `workspace_operation_lock` est réutilisé : `msvcrt`
sous Windows, `flock` sous Linux et Docker.

- Les routes d'import le tiennent déjà via `_require_training_idle`, et refusent un import pendant un
  entraînement (409).
- Le worker d'entraînement lance `recover` **sous ce verrou** avant de lire.
- Les lecteurs (`get_workspace`) lancent `recover_if_idle`, qui ne répare que s'ils obtiennent le verrou
  sans attendre : ils ne défont jamais une publication en cours.

**Atomicité des autres écritures d'état.** `update_meta`, `set_exclusions`, `set_unreliable` et
`upgrade_config` écrivent désormais leur fichier d'un bloc (temporaire puis `os.replace`) : plus aucun
fichier tronqué n'est possible.

**Alternatives écartées.**

- *Versions immuables de données et manifeste actif* : il aurait fallu modifier tous les lecteurs
  (interface, service, entraînement, file). C'est le cœur du lot L06 avec le contrat M03 ; c'est hors de
  portée d'un correctif indépendant.
- *Remplacements atomiques fichier par fichier sans journal* : ils ne garantissent pas l'ensemble.

## 3. Tests (`tests/unit/test_import_atomicity.py`, 26 tests, données synthétiques)

| Exigence | Test(s) |
|---|---|
| Import normal | `test_normal_import_publishes_a_coherent_state_without_residue`, `test_first_import_into_an_empty_workspace` |
| Échec pendant la préparation | `…preparation_step…[preparation:build_config]` |
| Échec pendant l'écriture des données | `[data:import_sources]`, `[data:validate_frame]`, `test_failure_while_writing_data_files…` |
| Échec pendant l'écriture de la configuration | `[configuration:load_config]` |
| Échec pendant la création du rapport qualité | `[quality:quality_report]` |
| Échec des métadonnées | `test_failure_while_writing_metadata…` |
| Échec avant publication | `[before-publish:verify_checksums]` |
| Échec pendant la publication | `test_failure_at_every_rename_of_the_publication_rolls_back` (une panne à **chacun** des 14 renommages) |
| Arrêt brutal du processus | `test_hard_kill_during_preparation_then_restart`, `test_hard_kill_during_publication…` (7 points d'arrêt, `os._exit`) |
| Redémarrage après interruption | mêmes tests : réparation au premier accès, puis nouvel import réussi ; `test_hard_kill_after_commit_rolls_forward_on_restart` |
| Reprise par le worker d'entraînement | `test_training_worker_recovers_under_its_lock_before_reading` |
| Deux imports concurrents | `test_two_concurrent_imports_one_is_refused_and_state_is_not_mixed` |
| Import pendant un entraînement | `test_import_is_refused_while_training_is_active` (job actif, puis verrou tenu : 409) |
| Lecteur pendant une opération | `test_reader_never_recovers_while_an_operation_holds_the_workspace` |
| Conservation des exclusions, des réglages et des données précédentes | chaque test d'échec compare l'espace **octet pour octet** à l'état antérieur, avec une exclusion et un réglage personnalisé (`seed`) |
| Isolation entre espaces et organisations | `test_failure_and_recovery_in_one_workspace_never_touch_another` |
| Confinement | `test_publication_components_are_confined_to_the_workspace` : a révélé que `/etc/passwd` n'était pas refusé sous Windows (pas de lecteur, donc pas « absolu ») ; corrigé |

**Résultats.**

- Tests du correctif : 26/26 réussis (`11-ing05-after-fix.log`).
- Suite complète : **386 réussis, 5 ignorés, 4 échecs**. Ces 4 échecs sont exactement WIN-SUITE-01,
  corrigés indépendamment par la PR #20 ; aucune autre différence avec la référence (360 + 26).

## 4. Limites et risques ouverts

- **Lecteurs sans verrou.** Pendant la bascule, qui ne dure que quelques renommages, l'affichage peut lire
  un mélange d'ancien et de nouveau. L'entraînement n'est jamais concerné. Après une panne, le premier
  accès répare l'espace.
- **Étapes après `ingest` dans la route web.** Ce sont `update_meta(sources=…)`, le déplacement des
  originaux multi-fichiers, l'enregistrement du plan et la mémoire des colonnes. Elles restent hors de la
  transaction : une panne à ce stade laisse des données cohérentes, mais l'information des « sources »
  multi-fichiers peut être incomplète. Elles relèvent du lot L06.
- **Sur un import réussi**, la configuration est toujours régénérée et les exclusions repartent de zéro.
  C'est le comportement annoncé dans l'interface, et le défaut **ING-06** (P1, lot L07) : il n'est pas
  traité ici. Le présent correctif garantit la conservation **en cas d'échec, d'interruption ou d'arrêt**.
- **Fichier ouvert sous Windows.** Si un lecteur garde un fichier ouvert plus de 10 s, la bascule échoue :
  l'espace est remis à l'état antérieur et l'erreur est remontée. Si le retour arrière échoue lui aussi,
  le journal reste en place et la réparation est reprise au prochain accès.
- **Disque plein pendant la préparation.** L'import échoue sans toucher à l'espace. L'espace disque
  nécessaire double pendant l'import (préparation + sauvegarde).
