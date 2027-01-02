# Module 03 — Rétention, retour arrière, sauvegarde et restauration (M03-L06)

## 1. Rétention (inventaire seulement)

**Aucune version métier n'est supprimée en L06.** `versions.retention_report` (route
`GET /api/spaces/{id}/versions/retention`) est une simulation :

- limite configurable `HORIZON_DATASET_RETENTION` (défaut **5** versions récentes, bornée à 1-1000) ;
- motifs de protection par version : `active`, `referenced_by_model` (un `run.json` la cite),
  `used_by_operation`, `protected` (`datasets/protected.json`), `recent` ;
- tailles : octets des versions, octets bruts uniques (blobs dédupliqués comptés une fois), nombre de
  blobs non cités par une version, octets que libérerait une purge des seules versions candidates ;
- `dry_run: true`, `deleted: []`. Une purge future devra refaire ces contrôles sous le verrou, juste avant
  d'agir.

L'ordre « récent » repose sur l'horodatage de création à la microseconde (corrigé pendant L06 : à la
seconde près, deux versions créées dans la même seconde étaient départagées arbitrairement).

## 2. Retour arrière

`dataset_ops.activate(ws, vid, actor, expected_current)` et
`POST /api/spaces/{id}/versions/{vid}/activate` (`confirm: true` obligatoire) :

1. refus si l'espace n'est pas versionné (`unversioned`), si la version active a changé depuis la
   consultation (`stale_current`), si la version est déjà active (`already_active`) ;
2. vérification **complète** de la version (identité recalculée, empreinte de chaque fichier, fichiers
   inattendus, blobs bruts présents et intacts) — sinon `version_corrupted` (BU) ;
3. reconstruction des vues depuis la version, réglages de l'utilisateur réappliqués (BL), espace disque
   vérifié, publication en une transaction, pointeur avec `previous`, événement d'audit `rollback` ;
4. renvoie `model_status` : le modèle en service n'est **jamais** modifié.

Contrôles : organisation et espace (BV : 404), rôle (lecteur : 403), espace inactif (entraînement ou autre
opération : 409).

## 3. Sauvegarde et restauration (`src/workspace/backup.py`)

```python
from src.workspace import backup
backup.create_backup(racine_des_espaces, dossier_neuf)   # résumé : espaces, fichiers, bases, octets
backup.verify_backup(dossier)                           # [] si intacte
backup.restore_backup(dossier, autre_dossier_neuf)      # vérifie puis restaure, puis revérifie
```

Contenu : pour chaque espace, `raw/`, `imports/`, `datasets/` (pointeur et audit compris),
`settings.yaml`, configuration, rapports (MappingSpec et décisions inclus dans les manifestes), `runs/`
(modèles), `jobs/` ; à la racine, les bases `.horizon-security.sqlite`,
`.horizon-mapping-memory.sqlite`, `.training-queue.sqlite`.

**Depuis C00 (TRV-04, format `horizon.backup/1.1`)** : les vues d'analyse enregistrées sont copiées ; ce qui reste à la
racine sans être copié est nommé dans `not_copied`. Les verrous utilisés sont ceux du serveur, même depuis un autre
programme. La sauvegarde est refusée si un dossier est illisible, ou si un espace est créé, supprimé ou change
d'organisation pendant la copie. Une sauvegarde 1.0 reste restaurable et annonce l'absence des vues (`not_included`).
Inventaire indispensable / reconstructible / exclu : `docs/consolidation_c00/DECISIONS_C00.md` (D-C00-04). Une
sauvegarde partielle (`slugs`) contient quand même les bases et les vues de **toutes** les organisations.

Garanties testées (`tests/module03/test_m03_l06_versioning.py`, `tests/module03/test_c00_trv04_backup.py`) :

- bases copiées par l'API de sauvegarde en ligne de SQLite (jamais par copie brute en WAL), même avec un
  lecteur ouvert ; `PRAGMA integrity_check` sur la copie et après restauration ;
- chaque espace copié sous son verrou d'opération et son verrou de publication ; une publication
  interrompue est d'abord achevée ou défaite ; sauvegarde concurrente de publications : copie cohérente ;
- manifeste `backup-manifest.json` (SHA-256 de chaque fichier) ; restauration refusée si un fichier
  manque, est altéré ou inattendu ; restauration **uniquement** dans un répertoire neuf ou vide, distinct
  de la sauvegarde ; jamais dans le répertoire des espaces source ;
- restauration sur **un autre chemin** (BW) : versions vérifiées, vues concordantes, réglages, file
  d'entraînement (avec la version épinglée) et modèles retrouvés ;
- liens symboliques et jonctions refusés.

Non couvert : durabilité de la copie après coupure de courant (fsync par fichier seulement), chiffrement
et transfert hors machine (hors périmètre). Les sauvegardes personnelles existantes n'ont pas été touchées.

## 4. Espace disque

`ensure_space` refuse une publication (import ou retour arrière) qui laisserait moins de 64 Mio libres
après écriture de tout le préparé (`storage_full`, HTTP 507). Le quota d'organisation est vérifié avant
la publication d'un import (HTTP 413 `storage_quota`, BT).
