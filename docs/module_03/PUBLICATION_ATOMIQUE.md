# Module 03 — Publication atomique et lectures cohérentes (M03-L06)

L06 étend la transaction ING-05 (`src/workspace/publish.py`, PR #22) au stockage versionné et traite les
garanties résiduelles relevées par la revue L05 (constats 1 et 4).

## 1. Ce qui est publié ensemble

Un import prépare **tout** dans `.import-staging/<id>/` puis le publie en une transaction journalisée :

1. sources brutes nouvelles (`raw/…`, une entrée par blob absent de l'espace) ;
2. manifeste d'import (`imports/<id>/`) ;
3. version de données (`datasets/<dsv>/`, sauf réutilisation d'une version identique déjà vérifiée) ;
4. pointeur `datasets/current.json` ;
5. vues : `data/original`, `data/sources`, `upload/<nom>`, `pipeline.yaml`, rapports, `labels.json`,
   `settings.yaml`, puis `workspace.json` en dernier.

Avant la bascule : `verify_checksums` sur la préparation, contrôle d'espace disque libre
(`ensure_space`, marge de 64 Mio, erreur `storage_full`) et, par la route web, **quota de l'organisation**
(estimation prudente : tout ce qui a été préparé ; HTTP 413 `storage_quota`). Après la bascule :
événement d'audit.

**Constat 4 corrigé.** Les originaux d'un dépôt multiple étaient déplacés vers `upload/sources/` et
`workspace.json` modifié *après* la publication, hors transaction. Ils sont désormais des sources brutes
publiées dans la transaction, et les métadonnées de sources font partie de l'instantané de la version :
un retour arrière les restaure avec le reste.

Un retour arrière (`dataset_ops.activate`) suit le même chemin : vues reconstruites depuis la version
vérifiée, rapports absents de la version (version historique) **retirés** dans la même transaction
(`publish(remove=…)`), jamais mélangés.

## 2. Verrous

| Verrou | Portée | Tenu par |
|---|---|---|
| verrou d'opération (`workspace_operation_lock`, existant) | un espace | routes d'écriture, démarrage et exécution d'un entraînement |
| **verrou de publication** (`publication_lock`, nouveau) | un espace | toute `ImportTransaction` de son entrée à sa sortie ; remise en état ; sauvegarde |

Le verrou de publication est nécessaire parce que `ImportTransaction.__enter__` remet l'espace en état :
sans lui, une seconde transaction lancée hors route (programme, CLI, tests) pouvait défaire une
publication en cours. Il est distinct du verrou d'opération (pas de réentrance pour les routes qui le
tiennent déjà) et n'est **pas global**. Mécanisme : `msvcrt.locking` sous Windows, `fcntl.flock` sous
Linux, libéré par le système à la mort du processus. Fichiers : `<racine>/.operation-locks/<espace>.publish.lock`.

Préparer un import pendant un entraînement est **autorisé** (`upload`, `assemble` : dépôt isolé dans
`upload/_pending`, rien n'est publié) ; publier (`import`) ou revenir à une version pendant un
entraînement reste **refusé** (409).

## 3. Lectures cohérentes (constat 1)

Constat reproduit (`test_finding_1_…`) : pendant la bascule, une lecture sans protection pouvait voir les
nouvelles sources avec l'ancien pointeur. Plutôt qu'un verrou de lecture global :

- **génération** d'un espace = (journal présent ?, SHA-256 de `current.json`, SHA-256 de `workspace.json`) ;
- `versions.stable_read(ws, fn)` exécute une lecture composée et ne rend son résultat que si la génération
  n'a pas changé et qu'aucun journal n'était présent ; sinon nouvel essai, puis `PublicationInProgress` ;
- **middleware HTTP** `StableReadMiddleware` (`src/serve/stable_reads.py`) pour toutes les lectures
  `GET /api/spaces/{id}/…` : réponse mise en tampon, envoyée seulement si la génération est inchangée ;
  sinon cache du service invalidé et nouvel essai ; après 4 essais, **503 `publication_in_progress`** avec
  `Retry-After: 1`. Un journal laissé par un arrêt brutal est réparé au passage si l'espace est libre ;
- **cache du service** : l'estampille inclut la génération (mtime de `current.json` et `workspace.json`,
  présence du journal) ; la préparation en arrière-plan (`warm`) saute un espace en cours de publication.

La réponse envoyée provient donc toujours d'un seul état publié, ou est explicitement refusée.

## 4. Pannes et arrêts brutaux

| Étape | Injection (test) | Résultat attendu et vérifié |
|---|---|---|
| 1 écriture du brut | `stage_blob` lève | état antérieur intact, aucune version visible |
| 2 calcul d'empreinte | `compute_identity` lève | idem |
| 3 manifeste | `canonical_json` lève | idem |
| 4 données normalisées | `gzip_bytes` lève | idem |
| 5 rapports | écriture des rapports lève | idem |
| 6 validation des empreintes | `verify_checksums` lève | idem |
| 7 finalisation de la version | après `write_version` | idem |
| 8 pointeur | `write_pointer` lève | idem |
| 9 vues de compatibilité | renommage de `data/sources` échoue | retour arrière de la transaction |
| 10 nettoyage après publication | `_cleanup` lève | journal validé ; reprise vers l'avant au premier accès |
| 11 métadonnées de tâche | écriture du statut de tâche lève | aucune donnée modifiée |
| 12 récupération après redémarrage | processus tué (`os._exit`) au n-ième renommage | état antérieur complet au premier accès |
| BN / BO | retour arrière tué avant / après validation | version précédente / nouvelle version, complète |

Distinction honnête : ces tests simulent l'**arrêt du processus**. Une **coupure de courant** dépend en
plus du système de fichiers : le journal est écrit avec `fsync` et remplacé atomiquement, l'audit est
`fsync` ; les renommages de répertoires ne sont pas suivis d'un `fsync` du répertoire parent. Aucune
garantie de durabilité après coupure de courant n'est revendiquée au-delà de ce qui est testé.

## 5. Limites

- Le middleware couvre l'API HTTP. Un programme Python qui lit plusieurs fichiers d'un espace doit passer
  par `stable_read` ou tenir le verrou d'opération.
- `upload/<nom nettoyé>` reste une vue historique écrasée à chaque import ; la preuve est `raw/`.
- Le quota d'organisation est vérifié avec une estimation prudente (tout le préparé, y compris les vues
  qui remplacent des fichiers existants).
