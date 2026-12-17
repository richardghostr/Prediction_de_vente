# Maintenance WIN-SUITE-01 — les 4 échecs historiques de la suite sous Windows

- **Branche.** `fix/win-suite-01`, issue de `refactor/horizon-security` @ `3006a97`.
- **Environnement.** Windows 11, NTFS, Python 3.14.1, venv isolé.
- **Logs.** Dans `%LOCALAPPDATA%\Horizon-QA\maintenance\logs\` :
  - `01-win-suite-before.log` : reproduction ;
  - `02-foreign-path-without-fix.log` : nouveau test, en échec sans le correctif produit ;
  - `03-win-suite-full-after.log` : suite complète après correctif.

## Résultats

| | Avant (`3006a97`) | Après |
|---|---|---|
| Suite complète Windows | 360 réussis, **4 échoués**, 5 ignorés | **368 réussis, 0 échoué**, 5 ignorés |
| Tests ajoutés | — | 4 |

- Les 5 tests ignorés sont les mêmes qu'avant ; ils ne valent que pour Linux et sont antérieurs à cette maintenance.
- Aucun `skip`, `xfail` ou assertion affaiblie n'a été ajouté.

## Causes et correctifs

| Test | Cause exacte | Responsabilité | Correctif |
|---|---|---|---|
| `test_config_paths::test_ambiguous_and_external_paths_are_not_rewritten` | Un chemin absolu **de l'autre OS** (`/mnt/...` sous Windows, `D:\...` sous Linux), sans marqueur `workspaces/<slug>`, était classé « externe ». La migration réécrivait alors `pipeline.yaml`, `load_config` le rejetait (`PathResolutionError`) et le fichier était restauré : une exception au lieu d'un rapport. Sous Linux, le test passait parce que `/mnt/...` y est natif ; le défaut existait aussi sous Linux pour les chemins `D:\...`. | **Produit** (`migrate_paths._path_kind`) et test non portable | Un chemin étranger et irrésoluble est désormais classé `ambiguous` : aucune écriture, aucune sauvegarde, champ signalé. Le test « externe » utilise un chemin absolu natif de l'hôte. Nouveau test paramétré `test_foreign_absolute_path_is_ambiguous_and_never_written`, qui couvre les deux syntaxes sur les deux OS. |
| `test_config_paths::test_legacy_sqlite_queue_paths_rebase_after_workspace_move` | `with sqlite3.connect(...)` valide la transaction mais **ne ferme pas** la connexion. Sous Windows, un fichier ouvert ne peut pas être déplacé (`WinError 32`). Le produit, lui, ferme ses connexions (`queue.py`, `_transaction` et `_reader`). | Test | `contextlib.closing(...)` autour des deux connexions du test. |
| `test_job_concurrency::test_submission_applies_backpressure_before_spawning` | Sous Windows, un créneau de worker est un mutex nommé, **réentrant pour le thread qui le possède**. Le test tenait le créneau dans le thread qui appelait ensuite `start_job` : la sonde d'admission le réacquérait. En production, les créneaux sont tenus par d'autres processus, les workers. | Test | Le créneau est tenu par un autre thread (`_slot_held_elsewhere`). Deux tests ajoutés : exclusivité entre threads avec libération, et exclusivité **entre processus**, ce qui démontre la saturation réelle. |
| `test_job_concurrency::test_job_history_prunes_only_old_terminal_records` | `os.utime(ns=1, 2, 3)` : NTFS stocke les dates par pas de 100 ns, ce qui a été mesuré à `[0, 0, 0]`. L'ordre retombait sur le nom des fichiers, et `old` > `new`. | Test | Dates espacées d'une seconde, avec une précondition qui vérifie qu'elles sont distinctes et croissantes. |

## Points examinés sans défaut trouvé

- **Python 3.11 et 3.14.** Aucun des 4 échecs ne dépend de la version : la CI Linux en 3.11 les passait, et
  ils échouaient sous Windows en 3.14.
- **Horodatages.** Seul le test était concerné. Le produit trie l'historique des jobs par `st_mtime_ns` ;
  des jobs réels sont espacés de bien plus de 100 ns.
- **Verrous réentrants.** Seuls les créneaux Windows sont des mutex, et leur réentrance par thread ne joue
  pas en production : la sonde d'admission du processus API libère toujours le créneau avant de lancer
  le worker.
