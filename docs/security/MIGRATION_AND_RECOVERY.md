# Migration, sauvegarde et restauration — procédures contrôlées

## Attribution des workspaces historiques

La migration ne déplace ni ne supprime les workspaces, modèles, historiques ou fichiers de queue. Aucun binding n’est créé par défaut; les workspaces orphelins restent privés/inaccessibles jusqu’à attribution validée.

### Inventaire (lecture seule)

Depuis une copie de l’environnement ou l’hôte propriétaire, préparer un JSON dont les clés sont des slugs réels et les valeurs des IDs d’organisations actives. Ne pas deviner un tenant depuis le nom du dossier.

```powershell
python -m src.security.migrate
python -m src.security.migrate --mapping-file .\workspace-assignments.json
```

Le rapport indique `assigned`, `ready`, `unassigned_blocked`, conflits, espaces inconnus et organisations invalides. Un mapping incomplet ne rend pas les entrées restantes publiques; vérifier la liste entière avant d’appliquer.

### Sauvegarde identité et application

Sur l’hôte mono-hôte, arrêter proprement l’API et le worker avant la copie froide afin de figer sessions, queue et fichiers. Sauvegarder ensemble le dossier de base SQLite (`HORIZON_SECURITY_DB` si défini, sinon `WORKSPACES_DIR`), `WORKSPACES_DIR` avec le fichier de queue et tous les dossiers workspace, ainsi que les volumes modèles/rapports si séparés. Conserver la structure des dossiers, les ACL/permissions et les variables de configuration hors de l’archive publique.

Exemple PowerShell pour une copie locale, à adapter et vérifier avant toute utilisation; `Copy-Item` ne remplace pas une stratégie versionnée/rétentionnée de sauvegarde :

```powershell
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backup = Join-Path $env:USERPROFILE "HorizonBackups\$stamp"
New-Item -ItemType Directory -Force -Path $backup | Out-Null
Copy-Item -Recurse -Force .\workspaces (Join-Path $backup 'workspaces')
Copy-Item -Recurse -Force .\models (Join-Path $backup 'models')
Copy-Item -Recurse -Force .\reports (Join-Path $backup 'reports')
```

Si la base identité est hors de `workspaces`, la copier explicitement à l’emplacement préservé. Protéger l’archive avec les ACL du compte opérateur et un volume chiffré fourni par l’OS; aucun chiffrement applicatif n’est implémenté.

### Application du mapping

Uniquement après relecture du rapport, sauvegarde et essai sur une copie isolée :

```powershell
python -m src.security.migrate --mapping-file .\workspace-assignments.json --apply --confirm 'ASSIGN WORKSPACES'
```

L’outil crée un snapshot SQLite avant application. Il n’associe que les entrées `ready`; ne lance pas cette commande sur les données réelles sans autorisation explicite du propriétaire. Contrôler ensuite chaque workspace avec un compte du tenant prévu et un compte d’un autre tenant.

### Rollback identité

Rollback restaure uniquement la base d’identité, pas les répertoires, runs, modèles ou queue. Il crée d’abord un snapshot de sécurité :

```powershell
python -m src.security.migrate --rollback-from .\path\to\approved-security-snapshot.sqlite --confirm-rollback 'RESTORE SECURITY DATABASE'
```

Une restauration plus ancienne peut réintroduire des comptes/memberships/sessions précédemment révoqués. Arrêter l’app, restaurer l’ensemble cohérent, invalider/révoquer les sessions selon politique, puis vérifier les bindings avant remise en service.

## Sauvegarde et restauration complètes : état

Le helper SQLite `Connection.backup()` utilisé par la migration est testé sur une DB synthétique; snapshots POSIX sont limités à 0600 et leur répertoire à 0700. `tests/integration/test_security_recovery.py::test_cold_backup_restore_keeps_synthetic_horizon_state_portable` copie puis restaure sur chemins distincts un environnement **synthétique** : DB identité avec organisations, membership retiré, binding et audit, workspace/config/données/run, queue d’entraînement, contexte durable du job, modèle/registre et rapport. Après restauration, le test vérifie les relations, la référence queue portable, l’autorisation du job actif, l’absence de la membership retirée et l’invalidité de l’ancien token. Aucun fichier ou modèle utilisateur n’est lu ni réentraîné.

Cette recette représente une copie froide locale après fermeture des connexions; elle ne prouve pas une cohérence atomique pendant des écritures concurrentes entre plusieurs SQLite et le filesystem, ni la récupération après panne matérielle. L’exemple PowerShell reste une procédure d’exploitation, pas un orchestrateur de sauvegarde/rollback exécuté ici. Rétention, stockage hors hôte, chiffrement, tests Windows de copie en production et RPO/RTO restent à décider par l’exploitant; un ancien snapshot pris avant révocation pourrait réintroduire des memberships, d’où l’obligation de restauration approuvée et de revalidation des accès.
