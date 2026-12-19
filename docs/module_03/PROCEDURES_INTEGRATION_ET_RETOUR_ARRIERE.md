# Module 03 — Intégration, mise à jour, sauvegarde et retour arrière (M03-L10-M)

Procédures pour une installation **locale** (Windows, sans Docker) qui passe de `main` (modules 01 et 02) à la
branche du module 03. Aucune de ces étapes n'a été exécutée sur l'installation réelle de l'utilisateur : elles
ont été vérifiées sur des données synthétiques (tests cités) et par la recette sur un serveur isolé (port 8017).

## 1. Ce qui change à l'intégration

| Élément | Changement | Migration à lancer |
|---|---|---|
| Dépendances (`requirements*.txt`, `requirements.lock`) | aucun | aucune (`horizon-setup.bat` ne réinstalle rien) |
| Scripts `horizon-*.bat` | aucun | — |
| Base d'identité (`.horizon-security.sqlite`) | aucun changement de schéma | aucune |
| Nouvelles bases SQLite | `.horizon-mapping-memory.sqlite` (mémoire des correspondances), créée au premier usage | aucune |
| Espaces existants | lus tels quels ; `datasets/`, `imports/`, `raw/` créés seulement au **prochain import** | aucune |
| `pipeline.yaml` d'un espace | révision 3 appliquée au prochain entraînement, réglages utilisateur conservés (`config_migrations.py`, ING-06) ; configuration illisible : opération bloquée, jamais remplacée | automatique, idempotente |
| Autorisation d'entraînement | exigée pour toute nouvelle préparation, y compris dans les espaces antérieurs (D75) | aucune ; demandée à l'utilisateur au prochain entraînement |
| Espace sans version de données | version « historique » créée **uniquement** lors d'une autorisation explicite, tracée dans l'audit | aucune |
| Anciennes routes `upload` / `assemble` / `import` | conservées, dépréciées (en-tête `Deprecation`, D76) | — |

Aucune migration réelle n'est nécessaire et aucune n'a été lancée.

## 2. Avant l'intégration : sauvegarde

1. Arrêter Horizon (`horizon-stop.bat`) ; vérifier que le port 8000 est libre.
2. Sauvegarde cohérente des espaces et des bases (outil du module 03, testé en L06) :

   ```bat
   %LOCALAPPDATA%\Horizon\venv\Scripts\python -X utf8 -c "from pathlib import Path; from src.workspace import backup; print(backup.create_backup(Path('workspaces'), Path(r'%USERPROFILE%\HorizonBackups\avant-m03')))"
   %LOCALAPPDATA%\Horizon\venv\Scripts\python -X utf8 -c "from pathlib import Path; from src.workspace import backup; print(backup.verify_backup(Path(r'%USERPROFILE%\HorizonBackups\avant-m03')))"
   ```

   `verify_backup` doit renvoyer `[]`. Le dossier de destination doit être neuf.
   Ce module n'existe pas sur `main` : il faut l'exécuter depuis le code du module 03 (étape 3, avant de
   redémarrer), ou utiliser la copie à froid de [MIGRATION_AND_RECOVERY.md](../security/MIGRATION_AND_RECOVERY.md)
   (`Copy-Item` de `workspaces`, `models`, `reports`), serveur arrêté.
3. Conserver aussi `models/` et `reports/` (copie à froid) : ils ne font pas partie de la sauvegarde d'espaces.
4. Ne rien supprimer de l'ancienne installation.

## 3. Intégration (après accord explicite de l'utilisateur)

1. Fusion de la PR #19 dans `main` sur GitHub (décision de l'utilisateur ; **non faite**).
2. Dans le checkout principal : `git pull` sur `main`.
3. `horizon-setup.bat` (ne réinstalle rien : dépendances inchangées).
4. `horizon-start.bat`, puis vérifier :
   - `GET /api/health` → 200 ;
   - un espace existant : prévisions, rapports, page Modèles consultables sans changement ;
   - **Préparer les prévisions** → l'application demande l'autorisation de la version actuelle ;
   - un import guidé de test sur un espace synthétique.

Compatibilité vérifiée sur données synthétiques :

- `tests/integration/test_pipeline.py::test_legacy_workspace_models_and_forecasts_survive_migration_and_move` :
  anciens modèles et prévisions lisibles après migration et déplacement ;
- `tests/module03/test_m03_l06_versioning.py::test_BM_historical_workspace_is_initialized_idempotently_without_inventing_lineage` ;
- `tests/module03/test_m03_l10_consent.py::test_pre_versioning_space_gets_a_traced_historical_version_only_on_explicit_consent` :
  espace sans version (état M01/M02), ancien modèle conservé octet pour octet, refus sans autorisation,
  version historique créée seulement après autorisation explicite, aucune version attribuée après coup à l'ancien
  modèle ;
- `::test_space_fed_only_by_the_old_routes_needs_consent_before_its_next_training`,
  `::test_deleted_registry_never_reactivates_a_permissive_policy` ;
- recette HTTP L10, scénario ML en 14 étapes (ancien modèle toujours consultable après une nouvelle version) ;
- `tests/unit/test_config_paths.py` (chemins Windows/Linux historiques, files déplacées).

## 4. Retour arrière

Points d'attention (non rejoués sur une installation réelle) :

- `main` ignore les dossiers ajoutés par M03, mais ses entraînements réappliquent l'ancien comportement
  d'`upgrade_config` : `models` et `selection` reviennent aux valeurs par défaut (défaut ING-06 de `main`) ; les
  réglages rangés par M03 dans `settings.yaml` (`model_settings`) ne sont pas relus ;
- une table publiée par M03 contient des colonnes supplémentaires (`quantity_returned`, `price_source`,
  `day_status`) ; leur lecture par le pipeline de `main` **n'a pas été testée** ; pour un état antérieur certain,
  restaurer la sauvegarde (étape 4).

1. Arrêter Horizon.
2. Revenir au code de `main` antérieur (`git checkout 0606f28` ou revert du commit de fusion — jamais de
   réécriture d'historique).
3. Les dossiers ajoutés par M03 (`datasets/`, `imports/`, `raw/`, `training_consent.json`,
   `.horizon-mapping-memory.sqlite`) sont ignorés par `main` ; **ne pas les supprimer** (ils resserviront à une
   nouvelle intégration).
4. Si un état antérieur exact est exigé : restaurer la sauvegarde **dans un dossier neuf**
   (`backup.restore_backup(sauvegarde, dossier_neuf)`, vérification avant et après écriture), puis faire pointer
   `WORKSPACES_DIR` vers ce dossier. La restauration n'écrit jamais par-dessus des données existantes.

Limites : le retour arrière vers `main` n'a pas été rejoué sur une installation réelle ; seule la restauration sur
un autre chemin est testée (`test_m03_l06_versioning.py`, BW) ; la durabilité après coupure de courant dépend du
support (fsync par fichier).

## 5. Ce qui n'est pas autorisé par cette procédure

- Aucun déploiement public : SEC-06 et SEC-07 restent ouverts (voir
  [SECURITY_TEST_REPORT.md](../security/SECURITY_TEST_REPORT.md)).
- Aucune purge de versions, de modèles ou de rapports.
- Aucun changement Vercel (`vercel.json` garde `git.deploymentEnabled: false`).
