# Rapport de validation sécurité — module 02

> **État courant consolidé — 19 décembre 2026.** Ce document est conservé comme historique ; ses constats décrivent l'état à sa date. L'état courant de chaque réserve (module 02 compris : image Docker non root `USER 1000:1000`, MODEL-CONFIG résolu par ING-06, PR #16 et #19 fusionnées) est tenu dans [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../../docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

**État initial :** suite complète validée sur sandbox Linux, 15 décembre 2026. Données synthétiques et DB/fichiers temporaires uniquement. Ces résultats sont conservés comme historique; l'addendum daté en fin de document décrit la consolidation courante. Ils ne constituent ni une certification ni un test de production.

## Exigences vérifiées

| Contrôle / référence de travail | Test / preuve | Résultat observé |
|---|---|---|
| AuthN : bootstrap sans compte par défaut, hash du mot de passe, session opaque, rotation/révocation | `tests/unit/test_security_authorization.py::test_bootstrap_password_hashing_and_session_rotation` | Passé dans la suite complète |
| AuthN : erreurs génériques et limitation des tentatives | `tests/unit/test_security_authorization.py::test_login_failures_are_generic_and_rate_limited` | Passé; buckets par email et adresse distante |
| AuthN : expiration absolue/inactivité, renouvellement après login, sessions opaques, invalidation au changement de mot de passe et à la désactivation | `test_session_absolute_and_idle_expiration_use_controlled_clock`, `test_session_ids_are_server_generated_and_not_stored_in_cleartext`, `test_anonymous_login_is_public_but_workspace_api_is_protected`, `test_expired_invitation_and_disabled_account_are_rejected` | Passé; horloge contrôlée et cookie de session préfixé remplacé au login |
| AuthN : invitations expirées/à usage unique et interdiction d’élévation de rôle | `test_expired_invitation_and_disabled_account_are_rejected`, `test_tenant_rbac_invitation_and_training_revocation`, `test_platform_admin_role_cannot_be_granted_through_membership` | Passé |
| AuthZ : matrice rôle/action, membres multi-organisations, objets connus d’un tenant voisin, routes globales historiques | `test_same_tenant_permission_matrix_is_least_privilege`, `test_multi_organization_membership_and_disabled_organization`, `test_known_cross_tenant_workspace_ids_are_hidden_on_all_resource_routes`, `test_historical_global_routes_reject_non_platform_members` | Passé; platform admin sans accès implicite aux données commerciales |
| Invitations : token à usage unique et conservation du rôle | Test multi-tenant dans `tests/unit/test_security_authorization.py` | Passé |
| Training : révocation avant publication, sérialisation de membership et capacité après refus | `test_publication_lease_serializes_concurrent_membership_revocation`, `test_running_training_cannot_publish_after_membership_revocation`, `test_multi_organization_membership_and_disabled_organization` | Passé; aucun modèle publié, job failed, slot réacquis |
| ML E2E : deux entreprises, deux workers, pipeline réel et registre | `tests/integration/test_training_queue_e2e.py::test_api_to_registry_runs_real_ml_for_two_concurrent_companies` | Passé dans la suite complète |
| Audit : allowlist des détails et contexte de requête | `test_audit_details_allowlist_and_request_scope` | Passé |
| Taille du corps : Content-Length et flux chunked sans longueur | `tests/unit/test_security_middleware.py` | Passé avec seuils synthétiques |
| ZIP/XLSX : chemin, liens/types spéciaux, cardinalités et budget décompressé agrégés | `tests/unit/test_assemble.py` | Passé; ZIP multiples, classeur Excel et traversée de chemin couverts |
| CSRF/Origin, en-têtes et routes protégées | `tests/integration/test_api_ui.py::test_csrf_origin_and_security_headers` | Passé |
| CSP navigateur : script inline non autorisé, en-têtes de framing, layout mobile | Sonde via `agent-browser` sur le preview local; réponse HTTP réelle | Le script inline a déclenché `script-src-elem` sans exécution; `frame-ancestors 'self'` et `X-Frame-Options: SAMEORIGIN` servis; connexion iframe refusée mais la sandbox empêche d’attribuer le refus à la CSP seule; login 375×667 sans overflow |
| Migration historique : dry-run, attribution explicite, ressources inconnues/non assignées/conflits, idempotence, rollback | `tests/unit/test_security_migration.py::test_legacy_mapping_is_dry_run_by_default_apply_is_idempotent_and_rollbackable`, `test_legacy_mapping_dry_run_blocks_unassigned_unknown_and_conflicts` | Passé sur copies synthétiques; aucune migration réelle |
| Sauvegarde/restauration Horizon complète sur copie | `tests/integration/test_security_recovery.py::test_cold_backup_restore_keeps_synthetic_horizon_state_portable` | Passé; DBs, memberships, binding, workspace/data/run, queue/job, modèle/registre, rapport/audit restaurés; membership retirée et session restent révoquées |
| Régression API/UI, import, worker historique et pipelines | `pytest -q` | Suite complète passée, progression jusqu’à 100 % |

## Vérifications exécutées (15 décembre 2026)

- Validation fraîche sur Linux/Python 3.13.17 : `pytest -q` a réussi avec **323 tests collectés, 322 réussis, 1 ignoré, 0 échec et 18 avertissements**. Les avertissements concernent Starlette/HTTPX, LightGBM et des conversions pandas existantes. La baseline précédente de 291 tests est conservée comme historique, pas comme résultat courant.
- Lint CI bloquant (`flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics`) : réussi, 0 erreur. `compileall` Python : réussi. `git diff --check` et parsing YAML/JSON de Docker Compose, CI et Vercel : réussis après les derniers changements.
- QA `agent-browser` du preview local : un espace synthétique authentifié s’est rendu, la déconnexion a réaffiché le login, et des identifiants invalides ont été rejetés. Une sonde inline a déclenché `script-src-elem` sans exécuter le script. Le formulaire mobile (375×667) n’a pas débordé horizontalement. La réponse a servi `frame-ancestors 'self'` et `X-Frame-Options: SAMEORIGIN`; l’iframe cross-origin a été refusée, mais le navigateur sandbox n’a pas permis d’attribuer ce refus à la CSP plutôt qu’à sa restriction réseau locale.
- Rapport vidéo QA et chronologie : `horizon-security-flow-edited.mp4` et `.qa.json` (artefacts de cette session, non versionnés).
- PR #16 sur `94b0ec1` : exécutions GitHub Actions push [49662789248](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49662789248) et PR [49662800177](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49662800177) terminées avec succès; lint et tests Linux/Python 3.11, ainsi que `windows-training`, ont tous réussi dans les deux exécutions. GitGuardian reste un contrôle séparé en échec.
- Politique Vercel vérifiée par l’API du projet : `gitProviderOptions.createDeployments = disabled` et `disableRepositoryDispatchEvents = true`. Après le push, `vercel ls` n’affichait que des déploiements déjà présents (âgés d’au moins 9 h); aucun nouveau déploiement n’a été créé ni lancé manuellement.
- GitGuardian Security Checks reste en échec. L’accès à la liste d’alertes via l’API GitHub a renvoyé 403 « Resource not accessible by integration »; le contexte du commit `6fcf41d` montre un test d’authentification négatif avec valeurs de test, mais l’alerte exacte n’a pas pu être vérifiée ni classée. Ne pas contourner le contrôle; le propriétaire doit ouvrir le résultat GitGuardian de la PR et confirmer/catégoriser l’alerte si elle correspond bien au fixture.
- Docker Compose et `docker-compose` sont absents (`docker compose` inconnu; `docker-compose` introuvable); aucun build ni runtime Docker n’est revendiqué. Python 3.11 est absent du sandbox; le test complet local a utilisé Python 3.13.17.

## Vérifications restant hors de ce sandbox

- Refaire la CI Linux et Windows après les changements locaux; les résultats pré-push ne les couvrent pas.
- Parcours navigateur valides complets pour graphiques/ECharts, formulaires et navigation multi-étapes; le flux enregistré couvre l’accès, le logout et le login invalide, pas chaque écran authentifié.
- Validation Docker (build, API/worker, limites cgroup, persistance, sauvegarde/restauration) sur un hôte équipé.
- Revue de l’alerte GitGuardian dans le tableau de bord, car l’intégration API n’autorise pas la lecture/classification.
- Validation avec reverse proxy réel, données et charge représentatives, et revue/pentest indépendant avant exposition publique.

## Commandes PowerShell pour validation Windows locale

Depuis la racine du dépôt, dans PowerShell 7 sur Windows (Python 3.11) :

```powershell
if (-not (Test-Path .\.venv\Scripts\python.exe)) { py -3.11 -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
$env:HORIZON_PERSISTENT_QUEUE = "1"
& .\tests\validate-training-windows.ps1
if ($LASTEXITCODE -ne 0) { throw "La validation Windows des workers a échoué." }
.\.venv\Scripts\python.exe -m pytest -q tests/unit/test_import_limits.py tests/unit/test_security_authorization.py tests/unit/test_security_migration.py tests/integration/test_security_recovery.py
if ($LASTEXITCODE -ne 0) { throw "Les tests de sécurité ciblés ont échoué." }
```

Le workflow `windows-training` ajoute aussi les tests de concurrence, dispatcher et E2E ML synthétique indiqués dans `tests/validate-training-windows.ps1`.

## Limites de preuve

Les tests et la restauration complète utilisent SQLite temporaire et des données synthétiques; aucune migration réelle, suppression de données utilisateur ou réentraînement de modèle utilisateur n’a été exécuté. Les fichiers tabulaires restent lus en mémoire : les plafonds et l’isolation mémoire par processus réduisent le risque, mais ne constituent pas du streaming de bout en bout ni un budget RSS du conteneur. Aucun scan offensif, pentest, test de proxy réel ou essai en production n’a été effectué. Les résultats ne démontrent ni l’isolation physique du filesystem ni l’absence de vulnérabilité. **SEC-06 et SEC-07 restent P1 non clôturés; ce rapport n’autorise pas l’exposition publique.**

## Procédure PowerShell propriétaire — validation isolée et sans migration réelle

Cette procédure est un guide à exécuter par le propriétaire sur Windows; elle n'a pas été exécutée dans ce sandbox. Utiliser PowerShell 7, Python 3.11, Docker Desktop avec Compose v2.24.4 ou plus récent, et un compte Windows non administrateur si possible. Les volumes ci-dessous sont tous créés sous un nouveau dossier temporaire et aucun `.env` du dépôt n'est chargé. Ne pas réutiliser ces commandes contre les volumes de production. Aucune étape n'inclut `--apply`, une migration réelle, ni une suppression de données.

### 1. Mettre à jour la branche et contrôler les prérequis

Depuis la racine d'un clone dédié. Arrêter si le clone contient des changements non commités; ne pas les écraser et ne pas fusionner dans `main`.

```powershell
git status --short
if (git status --porcelain) { throw "Le clone n'est pas propre; sauvegardez vos changements avant la mise à jour." }
git fetch origin
if ($LASTEXITCODE -ne 0) { throw "git fetch a échoué." }
git switch refactor/horizon-security
if ($LASTEXITCODE -ne 0) { throw "Impossible de sélectionner la branche de validation." }
git pull --ff-only origin refactor/horizon-security
if ($LASTEXITCODE -ne 0) { throw "La mise à jour fast-forward a échoué." }
git status --short --branch
py -3.11 --version
docker compose version
docker info
```

Vérifier visuellement que la branche est `refactor/horizon-security`, que les commandes Docker répondent et que les ports de validation choisis ne sont pas occupés. Ouvrir une nouvelle fenêtre PowerShell dédiée permet de limiter les variables d'environnement temporaires à cette session.

### 2. Tests natifs et imports réels sous Job Object

```powershell
$python = ".\.venv\Scripts\python.exe"
if (-not (Test-Path $python)) { py -3.11 -m venv .venv }
if ($LASTEXITCODE -ne 0) { throw "La création de l'environnement Python a échoué." }
& $python -m pip install -r requirements.txt -r requirements-dev.txt
if ($LASTEXITCODE -ne 0) { throw "L'installation des dépendances a échoué." }
$env:HORIZON_PERSISTENT_QUEUE = "1"
& $python -m pytest -q -rs tests/unit/test_import_limits.py tests/integration/test_windows_import_worker.py
if ($LASTEXITCODE -ne 0) { throw "Les tests du worker d'import Windows ont échoué." }
& .\tests\validate-training-windows.ps1
if ($LASTEXITCODE -ne 0) { throw "La recette Windows isolée des workers d'entraînement a échoué." }
& $python -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "La suite complète a échoué." }
```

Le test `test_real_csv_xlsx_and_zip_imports_run_under_windows_job_limits` génère des fichiers fictifs et démarre le vrai sous-processus pour CSV, XLSX et ZIP; il ne mocke pas le lanceur. Les tests de dépassement mémoire, timeout, fermeture des handles, échec d'affectation et crash du parent font partie des sélections Windows. Le workflow CI répète les tests Windows natifs sur Python 3.11 et 3.14.

### 3. Démarrer API et worker avec des volumes synthétiques

Créer un identifiant et un root neufs; ne pas pointer ce chemin vers `workspaces`, `models` ou `reports` réels.

```powershell
$qaId = [guid]::NewGuid().ToString("N")
$qaRoot = Join-Path $env:TEMP "horizon-sec07-$qaId"
$null = New-Item -ItemType Directory -Force -Path `
  (Join-Path $qaRoot "workspaces"), (Join-Path $qaRoot "models"), (Join-Path $qaRoot "reports")
$port = 18080
$rootForCompose = $qaRoot.Replace('\', '/')
$envFile = Join-Path $qaRoot "compose.env"
$override = Join-Path $qaRoot "compose.override.yml"
@"
HORIZON_IMAGE_TAG=sec07-$qaId
HORIZON_BUILD_ID=sec07-$qaId
HORIZON_TEST_ROOT=$rootForCompose
HORIZON_TEST_PORT=$port
"@ | Set-Content -LiteralPath $envFile -Encoding utf8
```

L'override remplace les ports et bind-mounts par des chemins uniques. Le tag `!override` nécessite Compose v2.24.4+; il empêche l'ajout accidentel du port 8000 ou des volumes du dépôt.

```powershell
@'
services:
  app:
    ports: !override
      - "127.0.0.1:${HORIZON_TEST_PORT}:8000"
    volumes: !override
      - type: bind
        source: "${HORIZON_TEST_ROOT}/models"
        target: /app/models
      - type: bind
        source: "${HORIZON_TEST_ROOT}/reports"
        target: /app/reports
      - type: bind
        source: "${HORIZON_TEST_ROOT}/workspaces"
        target: /app/workspaces
  training-worker:
    volumes: !override
      - type: bind
        source: "${HORIZON_TEST_ROOT}/models"
        target: /app/models
      - type: bind
        source: "${HORIZON_TEST_ROOT}/reports"
        target: /app/reports
      - type: bind
        source: "${HORIZON_TEST_ROOT}/workspaces"
        target: /app/workspaces
'@ | Set-Content -LiteralPath $override -Encoding utf8
$projectName = "horizon-sec07-$qaId"
$compose = @(
  "compose", "--project-name", $projectName, "--env-file", $envFile,
  "-f", (Resolve-Path .\docker-compose.yml).Path, "-f", $override
)
& docker @compose config --quiet
if ($LASTEXITCODE -ne 0) { throw "La configuration Compose synthétique est invalide." }
& docker @compose build app
if ($LASTEXITCODE -ne 0) { throw "Le build Docker a échoué." }
& docker @compose up -d --force-recreate app training-worker
if ($LASTEXITCODE -ne 0) { throw "Le démarrage de l'API/worker synthétique a échoué." }
& docker @compose ps
```

Attendre l'état `healthy`, puis contrôler readiness avant d'ouvrir l'UI :

```powershell
$ready = Invoke-RestMethod -Uri "http://127.0.0.1:$port/health/ready"
if ($ready.status -ne "ready" -or -not $ready.dispatcher.ready -or -not $ready.dispatcher.artifact_consistent) {
  throw "L'API et le worker ne sont pas prêts ou leur build/protocole diffère."
}
```

Le Compose normal impose 3 Gio au conteneur API (API + enfant d'import) et 4 Gio au conteneur training-worker. Ces plafonds de conteneur sont indépendants; ils ne représentent pas une limite mémoire globale de l'hôte. Vérifier le résultat de `docker compose config` et les conteneurs avant de poursuivre.

### 4. Bootstrap synthétique et parcours multi-organisation

Créer le premier administrateur uniquement dans la base isolée du conteneur, avec un e-mail `example.invalid` et un mot de passe de test conservé dans un gestionnaire local temporaire. La commande est interactive; aucun mot de passe n'est passé en argument ou écrit dans le dépôt.

```powershell
& docker @compose exec -it app python -m src.security.cli bootstrap-platform-admin
if ($LASTEXITCODE -ne 0) { throw "Le bootstrap synthétique a échoué." }
```

Ouvrir `http://127.0.0.1:$port` dans un profil navigateur privé. Avec l'administrateur synthétique, créer deux organisations distinctes. Inviter deux comptes fictifs séparés, un par organisation; accepter les invitations dans deux profils séparés, créer un espace et importer des données synthétiques dans chaque. Vérifier les rôles, la liste des espaces, les téléchargements et l'absence d'accès croisé : depuis le compte A, ouvrir directement un identifiant d'espace de B et confirmer le 404/masquage; refaire dans l'autre sens. Un platform-admin ne reçoit pas d'accès implicite aux données métier.

Depuis chaque espace, tester les formulaires d'import/mapping, les invites et rôles, la préparation et l'annulation d'un entraînement, puis prévisions, filtres et export. Utiliser exclusivement des fixtures produites pour la recette, jamais les données de l'entreprise.

### 5. Vérifier les en-têtes CSP et le navigateur

```powershell
$page = Invoke-WebRequest -Uri "http://127.0.0.1:$port/" -Method Get
$csp = [string]$page.Headers["Content-Security-Policy"]
if ([string]::IsNullOrWhiteSpace($csp)) { throw "L'en-tête CSP enforce n'est pas présent." }
foreach ($directive in @("script-src 'self'", "object-src 'none'", "base-uri 'none'", "form-action 'self'")) {
  if (-not $csp.Contains($directive)) { throw "Directive CSP absente: $directive" }
}
```

Dans les outils développeur du navigateur, vérifier les parcours authentifiés ci-dessus et la console CSP. Ne pas remplacer `Content-Security-Policy` par `Report-Only`, ne pas ajouter `unsafe-eval` ni une source tierce pour faire disparaître une erreur; investiguer la ressource concernée.

### 6. Snapshot, migration en dry-run, restauration et rollback synthétiques

Arrêter d'abord uniquement le projet Docker unique créé ci-dessus. La sauvegarde suivante ne porte que sur les bind-mounts synthétiques; conserver l'original et restaurer vers un autre chemin, jamais en écrasant une instance active.

```powershell
& docker @compose down
if ($LASTEXITCODE -ne 0) { throw "L'arrêt du projet de recette a échoué." }
$backupRoot = Join-Path $qaRoot "backup"
$restoreRoot = Join-Path $qaRoot "restore"
$null = New-Item -ItemType Directory -Force -Path $backupRoot, $restoreRoot
foreach ($name in @("workspaces", "models", "reports")) {
  Copy-Item -Recurse -LiteralPath (Join-Path $qaRoot $name) -Destination $backupRoot
  Copy-Item -Recurse -LiteralPath (Join-Path $backupRoot $name) -Destination $restoreRoot
}
$backupHashes = @(Get-ChildItem -LiteralPath $backupRoot -Recurse -File | Sort-Object FullName | Get-FileHash -Algorithm SHA256 | ForEach-Object Hash)
$restoreHashes = @(Get-ChildItem -LiteralPath $restoreRoot -Recurse -File | Sort-Object FullName | Get-FileHash -Algorithm SHA256 | ForEach-Object Hash)
if (($backupHashes -join "`n") -cne ($restoreHashes -join "`n")) { throw "Le hash de la copie restaurée diffère du backup synthétique." }
```

Sur la copie synthétique uniquement, les deux commandes suivantes sont en lecture seule par défaut; ne leur ajouter ni `--apply` ni `--confirm` :

```powershell
$env:WORKSPACES_DIR = Join-Path $qaRoot "workspaces"
$env:HORIZON_SECURITY_DB = Join-Path $env:WORKSPACES_DIR ".horizon-security.sqlite"
& $python -m src.security.migrate
if ($LASTEXITCODE -ne 0) { throw "Le dry-run de bindings a signalé une erreur ou un conflit." }
& $python -m src.workspace.migrate_paths --dry-run
if ($LASTEXITCODE -ne 0) { throw "Le dry-run des chemins a échoué." }
& $python -m pytest -q tests/unit/test_security_migration.py tests/integration/test_security_recovery.py
if ($LASTEXITCODE -ne 0) { throw "Les tests synthétiques de migration/rollback/restauration ont échoué." }
```

Pour vérifier le démarrage Docker depuis la copie restaurée, utilisez un port et un nom de projet distincts; le premier backup reste intact :

```powershell
$restorePort = 18081
$restoreRootForCompose = $restoreRoot.Replace('\', '/')
$restoreEnvFile = Join-Path $qaRoot "restore.env"
@"
HORIZON_IMAGE_TAG=sec07-$qaId
HORIZON_BUILD_ID=sec07-$qaId
HORIZON_TEST_ROOT=$restoreRootForCompose
HORIZON_TEST_PORT=$restorePort
"@ | Set-Content -LiteralPath $restoreEnvFile -Encoding utf8
$restoreProject = "$projectName-restore"
$composeRestore = @(
  "compose", "--project-name", $restoreProject, "--env-file", $restoreEnvFile,
  "-f", (Resolve-Path .\docker-compose.yml).Path, "-f", $override
)
& docker @composeRestore config --quiet
if ($LASTEXITCODE -ne 0) { throw "La configuration Compose restaurée est invalide." }
& docker @composeRestore up -d --force-recreate app training-worker
if ($LASTEXITCODE -ne 0) { throw "Le démarrage depuis la copie restaurée a échoué." }
& docker @composeRestore ps
$restoredReady = Invoke-RestMethod -Uri "http://127.0.0.1:$restorePort/health/ready"
if ($restoredReady.status -ne "ready" -or -not $restoredReady.dispatcher.ready) {
  throw "La copie restaurée n'est pas prête."
}
```

Dans un profil privé, se reconnecter avec le compte administrateur synthétique et vérifier les deux organisations, memberships, espaces et données. Arrêter ensuite le second projet uniquement : `& docker @composeRestore down`. `test_cold_backup_restore_keeps_synthetic_horizon_state_portable` valide aussi la copie complète sur des chemins distincts.

Le rollback réel n'est pas exécuté dans cette procédure : le scénario historique reste en dry-run. Le test de rollback manipule uniquement sa DB temporaire. Toute restauration de données réelles requiert une sauvegarde approuvée, un arrêt contrôlé des services, vérification d'intégrité et autorisation explicite du propriétaire; ne lancez aucune commande `--rollback-from`, `--apply` ou `migrate_paths --apply` contre ces chemins. Conservez `$qaRoot` jusqu'à revue des journaux et des hashes; supprimez uniquement ce dossier précis après validation, sans `Remove-Item` générique ni `docker compose down --volumes`.

## Consolidation locale observée — 16 décembre 2026

- Python local : 3.13.17. Le test ciblé `tests/unit/test_import_limits.py` + `tests/integration/test_windows_import_worker.py` a donné **13 réussis, 4 ignorés** (les quatre cas natifs Windows sont ignorés sur Linux). Le test de régression `test_upload_has_no_practical_file_count_limit` passe après alignement de son assertion sur la limite synthétique de 1 Mio. La suite complète collecte **322 tests** et s'est terminée avec **0 échec**; 5 tests sont ignorés sur ce runner Linux (dont les 4 scénarios Windows), les 317 autres passent.
- Flake8 bloquant : 0 erreur. `compileall`, `bash -n tests/validate-training-docker.sh`, `git diff --check` et le parsing YAML de Compose/CI réussissent.
- QA navigateur authentifiée sur données synthétiques : dashboard et graphiques, navigation entre deux workspaces/organisations, imports CSV/XLSX/ZIP et étape de mapping, formulaires membres/invitations, entraînement synthétique et annulation, prévisions/filtres/export, déconnexion et viewport mobile 390×844. La session console n'a signalé aucune erreur ni violation CSP pendant les parcours exercés; CSP reste enforce. La vidéo mobile avec chronologie des contrôles est livrée dans ce chat et n'est pas versionnée.
- Docker CLI présent, mais `docker compose` est inconnu et `/var/run/docker.sock` absent. Le build, l'exécution API/worker, les limites cgroup et une restauration réelle Docker ne sont donc **pas exécutés ni validés** dans ce workspace. Le test de restauration complète sur copie synthétique reste une preuve distincte; aucune migration réelle n'a été lancée.
- Commit d'implémentation `216fe4353dd30a8a5c3f1ac6c51a7f03feed4730` : les exécutions GitHub Actions [push `49679486764`](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49679486764) et [PR `49679491694`](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49679491694) ont réussi leurs jobs `test` Linux, `windows-training` et `windows-import-worker-versions` sur Python 3.11 et 3.14. Les logs montrent Windows Server 2025, Python 3.11.9/3.14.11 et le garde-fou `os.name == "nt"` réussi. Dans les jobs versions, les 4 tests de `test_windows_import_worker.py` ont été exécutés (aucun skip dans ce fichier) et réussis; les 3 skips concernent des vérifications spécifiques POSIX de `test_import_limits.py`.
- GitGuardian Security Checks reste en échec sur la PR #16. Le contrôle est conservé et n'a été ni désactivé ni contourné; l'alerte exacte n'est pas accessible avec les permissions de ce workspace. Le propriétaire doit examiner l'alerte dans son tableau de bord GitGuardian; aucune classification de faux positif n'est revendiquée.
- Après le push, `vercel ls` ne montre aucun déploiement nouveau : les entrées récentes de `prediction-de-vente` ont au moins 10 h. La politique de désactivation des déploiements automatiques avait été vérifiée sur le projet lié; aucune configuration Vercel n'a été modifiée pendant cette tâche. `vercel project inspect` confirme que le projet lié reste `prediction-de-vente` (`prj_bpBkNEsHrkIgi7ryUo9pOO0oWAr1`).
- La PR #16 reste ouverte, branche `refactor/horizon-security` vers `main`; aucun merge ni fermeture n'a été effectué. Aucun déploiement n'a été lancé.

## Rapport final de consolidation — 16 décembre 2026

Cette synthèse complète l'historique ci-dessus. L'addendum final prévaut sur les décomptes et statuts antérieurs lorsqu'ils diffèrent.

### A. Résumé exécutif

- État initial vérifié : branche `refactor/horizon-security`, HEAD `76982314b5a19b5475f495ee255b35872a9a6b50`, arbre propre, PR #16 ouverte vers `main`. Les checks du HEAD d'entrée passaient sur Linux et Windows, à l'exception de GitGuardian.
- Corrections réalisées : limitation de connexion atomique par compte et par pair réseau; seuils différenciés, `Retry-After` calculé et affiché; reprise du lien d'invitation après connexion; messages détaillés pour les limites de cellules, de corps et de dépôt; garde de build Docker sur l'identifiant du commit et assertion de son label OCI dans le script QA.
- L'audit a confirmé que les imports multipart prennent déjà le slot global avant parsing, et que les contrôles objet/rôle, la reprise de file, le backup synthétique et la CSP enforcing disposent de tests existants. Ils n'ont pas été réécrits.
- Vérifications locales : suite complète au moment de l'exécution, **333 collectés, 328 réussis, 5 ignorés, 0 échec**; après cette exécution, le test additionnel d'identité d'invitation a été exécuté dans la suite ciblée, qui totalise **29 réussis**. L'inventaire courant est de 334 tests. Lint bloquant, `compileall`, `bash -n`, `node --check` et `git diff --check` réussis. `pip-audit -r requirements.lock` : aucun avis connu; `pip check` : aucun conflit.
- Résiduel : SEC-06 n'est pas du streaming de bout en bout et le RSS/cgroup Docker reste non mesuré; SEC-07 reste à valider sur reverse proxy/domaine cible; l'image Docker s'exécute encore en root; GitGuardian est toujours en échec et non classifié. Ces limites interdisent de conclure à une autorisation d'exposition publique.
- Aucune migration de données réelles, suppression de données, rotation de secrets, merge, fermeture de PR ou déploiement n'a été effectué.

### B. Registre des anomalies consolidé

| ID / gravité / état | Cause racine ou hypothèse | Fichiers et correction | Vérification / résultat |
|---|---|---|---|
| AUTH-01 / P2 / corrigé | Même seuil compte/IP, effacement du bucket IP après une connexion réussie et contrôle séparé du hash permettant un dépassement concurrent. | `src/security/auth.py`, `src/security/api.py`, `src/web/assets/js/boot.js`; réservations SQLite avant Argon2, 10 échecs/compte et 100/pair sur 15 min, compteur IP conservé, `Retry-After` réel et délai lisible dans le formulaire. | Tests de seuil, NAT partagé, concurrence déterministe et réponse HTTP 429; navigateur avec réponse 429 synthétique affiche le délai attendu. Le pair reste l'adresse directe; proxy de confiance non configuré.
| INV-01 / P2 / corrigé | Le bouton « J'ai déjà un compte » supprimait le fragment contenant le jeton et imposait de rouvrir le lien. | `src/web/assets/js/boot.js`; conservation du fragment pendant login et reprise de l'étape d'acceptation, sans demander de nouveau mot de passe. | Test serveur négatif/positif sur identité destinataire et QA navigateur. La réponse de login du parcours vidéo est simulée; aucun faux login réel n'est revendiqué.
| IMP-UX-01 / P2 / corrigé | Les rejets de volume ne donnaient pas toujours une limite, la quantité observée, une action ou l'état des données précédentes. | `src/workspace/assemble.py`, `src/serve/web.py`, `src/security/middleware.py`; messages localisés avec limite et quantité réellement observée quand disponible. | Assertions de limites réduites; tests de corps chunked/déclaré et taille multipart; dépassement rejeté avant modification des données existantes.
| DOCKER-ID-01 / P2 / garde ajoutée, runtime à confirmer | `HORIZON_BUILD_ID` était vide par défaut dans Compose, laissant le label de révision vide et l'identité réduite à l'empreinte de contenu. | `Dockerfile`, `docs/run.md`, `tests/validate-training-docker.sh`; échec explicite au build sans commit ID, assertion label OCI = `HORIZON_BUILD_ID`. | `bash -n` réussi; build non exécuté car Compose/daemon indisponibles. Le script QA vérifie l'identité sur des conteneurs temporaires.
| SEC-06 / P1 / mitigé, ouvert | Les tables finissent en DataFrames complets; la limite de processus n'est pas une limite RSS du conteneur et le parent API n'est pas isolé. | `src/workspace/assemble.py`, `src/workspace/import_limits.py`; slot et sous-processus limités conservés. | Benchmark synthétique Linux réussi ci-dessous; Windows CI antérieur exécuté sur 3.11/3.14. Pas de mesure cgroup/Docker, ni de streaming end-to-end.
| SEC-07 / P1 / ouvert | La CSP est enforce localement; la politique et l'application derrière le proxy/domaine réel ne sont pas prouvées. | `src/security/middleware.py`; aucune directive assouplie. | Tests d'en-tête et QA précédente; nouvelle UI QA sans erreur console. Revue CSP complète et proxy réel restent à faire.
| DOCKER-ROOT-01 / P2 / ouvert | Pas de directive `USER`; l'image utilise l'utilisateur root par défaut. | `Dockerfile`, `docs/run.md`, `SECURITY_AUDIT.md`; le risque et la vérification d'UID sont documentés, aucun `chown` ou UID arbitraire appliqué aux volumes existants. | Docker non disponible. Décision non-root différée jusqu'à vérification des propriétaires/permissions sur les seuls volumes QA.
| GG-01 / gravité non classifiée / bloquant pour clôture | GitGuardian échoue; l'alerte exacte n'est pas consultable avec les permissions du workspace. | `docs/CI_CD.md`, `docs/README_MODULE_02_SECURITE.md`; aucune désactivation, suppression ou classification spéculative. | Intervention du propriétaire dans le tableau de bord requise; voir checklist.

### C. Résultats des TEST 01 à TEST 11

| Test | Couverture et preuve | Résultat | Limites / suite requise |
|---|---|---|---|
| TEST 01 — Persistance | Résultat de redémarrage Docker rapporté manuellement par le propriétaire; `test_cold_backup_restore_keeps_synthetic_horizon_state_portable`. | Manuel : toutes les catégories citées conservées. Automatisé : copie SQLite/fichiers synthétiques restaurée et vérifiée. | Pas de restauration runtime Docker dans ce sandbox; aucune donnée réelle touchée.
| TEST 02 — Authentification | Sessions opaque/rotation, expiration absolue et idle, révocation, CSRF, rate limit unitaire et HTTP, réponse anti-énumération. | Automatisé réussi; tests de compteur atomique, pair partagé et `Retry-After` réussis. Fonctionnement de base rapporté manuellement. | Reverse proxy et rotation/révocation sur l'instance cible non exercés ici.
| TEST 03 — RBAC | Matrice `org_admin`/`analyst`/`viewer`, contrôles positifs et négatifs sur routes API, rôle platform admin sans accès métier implicite. | Tests de permission et d'API réussis; les refus ne reposent pas sur l'UI. | La configuration du déploiement réel n'est pas examinée.
| TEST 04 — Isolation multi-tenant | Identifiants croisés testés sur lecture, mutation, import, entraînement, prévisions, exports et téléchargements. | Alpha→Beta et Beta→Alpha masqués en 404; accès légitime testé. | Filesystem mono-hôte; aucun test multi-host/réseau.
| TEST 05 — CSP | En-tête enforce `script-src 'self'`, script inline bloqué, ECharts local, non-régression UI rapportée et testée précédemment. | Pas de `unsafe-inline`/`unsafe-eval` réintroduit; CSP et headers actuels préservés. | Domaine, proxy, journaux CSP et revue de toutes les ressources restent à valider.
| TEST 06 — Imports | CSV/XLSX/ZIP, dimensions réelles, valeurs, archives, nettoyage, quotas et sous-processus borné; régression des messages d'erreur. | Tests unitaires/integration réussis; import Windows antérieur vert sur Python 3.11/3.14. Le manuel 12/12 est un résultat rapporté par le propriétaire. | Parsing tabulaire toujours matérialisé; tests sur volumes/fichiers réels non effectués.
| TEST 07 — Limites de ressources | Limites configurées : upload 256 Mio, archive décompressée 512 Mio, temporaire 768 Mio, import enfant 2 Gio/300 s, 10 000 fichiers multipart/entrées, 5 000 000 cellules, quota organisation 20 Gio, conteneur API 3 Gio, worker 4 Gio. | Tests synthétiques proche/au-dessus des seuils; benchmark 100 000 × 7 conforme; 1 import accepté/1 refusé en concurrence. | L'identité `qa-alpha` vs `qa-sales-alpha` du résultat manuel à 5M cellules reste non confirmée; quotas disque/cgroup non mesurés ici.
| TEST 08 — Entraînements simultanés | Claims concurrents, révocation à la publication, worker crash/reprise et E2E de deux organisations/arbres d'artefacts. | Suite complète et tests queue/E2E réussis; CI Windows antérieure exécutée. | Runtime Docker et révocation sur l'hôte cible restent à valider.
| TEST 09 — SQLite sous charge | Transactions `BEGIN IMMEDIATE`, WAL, busy timeout 15 s, contention de claims, publication et récupération orpheline testées sur bases temporaires. | Tests locaux de concurrence et de reprise réussis; aucune corruption reproduite. | Les anciens `disk I/O error`/`unable to open` ne sont pas attribués à une cause racine; bind mounts Windows/Docker et stress disque non testés. Les contrôles historiques `quick_check`/`integrity_check` sont rapportés par le propriétaire.
| TEST 10 — Sauvegarde/restauration | Base identité, données/workspaces, file, artefacts, rapports et audit sur copie synthétique; sessions révoquées non réactivées. | Test automatisé de restauration synthétique réussi dans la suite complète. | Pas de restauration Docker avec modèles réels; aucune migration ni rollback de données réelles.
| TEST 11 — GitGuardian | Check GitGuardian Security Checks de la PR #16. | Toujours en échec; aucun secret réel ni faux positif confirmé dans ce workspace. | Le propriétaire doit ouvrir l'alerte exacte et agir/faire classer selon la preuve.

### D. Rapport de performances

Mesure reproductible `tests/performance/benchmark_imports.py --rows 100000`, Linux `6.18.67`, glibc `2.34`, Python `3.13.17`, 4 CPU logiques, CSV/ZIP/XLSX synthétiques de 7 colonnes. Comparaison de la version de référence `6e7acdf` et du parseur borné courant; RSS maximal du seul processus parseur, hors API/cgroup.

| Format | Référence : temps / RSS pic / temporaire | Borné : temps / RSS pic / temporaire |
|---|---:|---:|
| CSV | 0,955 s / 143 343 616 o / 0 o | 1,095 s / 141 746 176 o / 0 o |
| ZIP contenant CSV | 0,936 s / 143 163 392 o / 0 o | 1,107 s / 141 881 344 o / 3 266 556 o |
| XLSX | 8,851 s / 174 424 064 o / 0 o | 8,483 s / 190 455 808 o / 0 o |

Le critère du benchmark est passé (temps <300 s, RSS/processus <2 Gio, temporaire <768 Mio, archive <512 Mio, dépôt <256 Mio, cellules <5M); une demande concurrente a été refusée pendant que l'autre utilisait le slot. Les résultats ne montrent pas de baisse mémoire uniforme : la variante XLSX bornée utilise ici environ 15,3 Mio de RSS supplémentaires à 100k lignes, pour un temps légèrement inférieur; aucune amélioration générale n'est revendiquée. Une observation préalable à 500k lignes (561 836 032 o RSS XLSX, 56,220 s) est conservée dans l'audit, mais n'est pas comparée directement à ce test 100k.

Échantillon API au repos après redémarrage du service preview : RSS `44 716 kB`, VmSize `1 405 468 kB`, VmHWM `44 716 kB`, après 283 s; aucune donnée d'espace n'était chargée. Ce point unique n'est pas comparable à l'ancien plateau rapporté de 1,73 Gio et ne prouve ni fuite ni absence de fuite. Le pic RSS du conteneur API, du parent et du cgroup reste non mesuré.

### E. Git, CI et dépendances

- Commit de consolidation poussé : `aed3c9f40d545da0067f8cd53eeffb13d45cd431` sur `refactor/horizon-security`; PR #16 vers `main` toujours ouverte. Aucun merge, force-push ou déploiement.
- CI du push ([run 49712447501](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49712447501)) et CI de la PR ([run 49712455519](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49712455519)) : **succès** sur le même SHA. Lint/tests Linux, `windows-training`, imports Windows CPython 3.11 et 3.14 réussis.
- GitGuardian Security Checks reste en échec. L'API GitHub refuse l'accès au détail de l'alerte; aucune cause ou sévérité n'est inventée, aucun check n'a été désactivé.
- Les runs signalent l'avertissement non bloquant de dépréciation Node 20 pour `actions/checkout@v4` et `actions/setup-python@v5`, forcées sur Node 24; mise à jour future des versions d'actions à planifier.
- Python : `pip-audit -r requirements.lock` — aucun avis connu; `pip check` — aucun conflit. Aucun manifeste npm/pnpm/yarn n'est présent dans le dépôt.
- Docker CLI présent, mais `docker compose` inconnu et `/var/run/docker.sock` absent. Aucun build/image/container, UID runtime, `mem_limit`, restore Docker ou validation bind mount n'est revendiqué.
- GitGuardian : échec toujours non classifié; le check n'a pas été désactivé. La politique de non-déploiement est respectée : aucun deploy Vercel n'a été lancé.

### F. Checklist de reprise pour le propriétaire

1. **Classer GitGuardian** — PR #16 → Checks → `GitGuardian Security Checks` → ouvrir le résultat dans GitGuardian. Si un vrai secret est confirmé, révoquer/rotater immédiatement et vérifier l'exposition; si faux positif, le classer avec la preuve. Résultat attendu : alerte examinée et check résolu sans désactivation ni réécriture d'historique.
2. **Valider Docker isolé** — PowerShell 7, Docker Desktop avec Compose v2.24.4+, depuis la racine du dépôt :
   ```powershell
   $ErrorActionPreference = 'Stop'
   $env:HORIZON_ACCEPTANCE_PORT = '18080'
   bash ./tests/validate-training-docker.sh
   if ($LASTEXITCODE -ne 0) { throw 'La validation Docker QA isolée a échoué.' }
   ```
   Le script crée un projet Compose à nom unique et des volumes temporaires sous `$TMP_ROOT`, puis ne nettoie que ce projet. Résultat attendu : API/worker healthy, build ID/label OCI identiques, readiness après restart et ligne UID de chaque conteneur. Le runtime actuel est root; ne pas changer UID/GID avant d'avoir vérifié l'accès en écriture sur ces volumes synthétiques.
3. **Clore la revue proxy/CSP** — sur le domaine QA réel, vérifier `Content-Security-Policy` enforce, scripts inline bloqués, login/import/export authentifiés et absence de violation utile dans la console. Ne pas assouplir `script-src` pour corriger un écran; noter le proxy et son mode d'en-têtes. Critère : UI légitime rendue sans violation ni erreur, aucun script inline exécuté.

### G. Décision finale

**Module 02 fonctionnel, mais clôture conditionnée à quelques vérifications.** Les principales protections et régressions sont démontrées par la suite et les tests ciblés. La clôture reste conditionnée à l'examen GitGuardian, au test Docker sur volumes QA (notamment l'identité root et les permissions), à la mesure mémoire/cgroup et à la validation CSP derrière le proxy cible. SEC-06 et SEC-07 restent P1 ouverts; ce résultat n'autorise pas l'exposition publique. Aucun pourcentage de tests n'est interprété comme un niveau absolu de sécurité.

## Addendum de correction ciblée — 16 décembre 2026

Cette correction est une suite à la campagne précédente, sans changement d'authentification, de quotas ou d'algorithmes. Les modifications détaillées, l'analyse des causes et les commandes propriétaires sont consignées dans `docs/RAPPORT_VALIDATION_MODULE_02.md`.

- Sur l'environnement Linux/Python 3.13.17 : suite complète **334 réussis, 5 ignorés, 18 avertissements, code 0**; le rapport filtré compte 339 cas (`334 VALIDÉ`, `5 NON EXÉCUTÉ`). Tests ciblés report/worker : 19 réussis. Ces résultats ne remplacent pas Python 3.11 CI ni Windows natif.
- Le `stderr` du worker Windows est désormais capturé séparément avec une limite dure de 16 Kio, les contenus bruts ne sont jamais consignés; la cause du code 101 reste **non démontrée** jusqu'à la sortie du workflow Windows mis à jour. L'affectation atomique au Job Object, les limites de mémoire et les restrictions de processus restent intactes.
- Les tests sans Docker du script PowerShell sont branchés à deux versions PowerShell sous Windows CI. Le script et le probe léger Windows ne sont pas encore exécutés dans ce workspace.
- Le ZIP de 32 768 001 octets est sous le plafond de 32 MiB; une reproduction locale confirme son refus par le ratio `MAX_RATIO=200` (ratio 1 028,60:1), pas par le quota de taille décompressée.
- Docker Desktop/daemon et PowerShell ne sont pas disponibles ici. Aucun test runtime Docker, conteneur non-root, restauration sous Docker ou validation CSP/proxy n'est revendiqué. SEC-06/SEC-07 restent ouverts. GitGuardian est toujours activé et son alerte reste non classifiée.

## Clôture conditionnelle locale — 17 décembre 2026

Cette entrée est la synthèse courante pour la poursuite du développement local. Elle distingue les éléments prouvés sur des révisions antérieures de la dernière campagne locale rapportée sur le commit applicatif `66e5663406e1c2ec47846801e0b6b23931fb7128`. Elle ne vaut ni certification de sécurité ni autorisation d'exposition publique.

### Campagnes et portée des preuves

| Campagne | Révision testée | Environnement et preuve | Résultat et limite |
|---|---|---|---|
| Suite de sécurité complète, campagne antérieure | Le rapport archivé ne rattache pas sans ambiguïté cette exécution locale à un SHA; ne pas l'attribuer à `66e5663`. | Linux, Python 3.13.17; rapport filtré et tests ciblés, détails consignés dans les addenda précédents. | 334 réussis, 5 ignorés, 18 avertissements; les tests ignorés incluent les scénarios propres à Windows. Preuve historique seulement. |
| CI GitHub antérieure | `aed3c9f40d545da0067f8cd53eeffb13d45cd431` (runs push `49712447501` et PR `49712455519`). | Jobs Linux, Windows natif, Python 3.11/3.14 pour imports ciblés. | Jobs applicatifs consignés comme réussis; GitGuardian échouait séparément. Ne valide pas le commit `66e5663`. |
| Validation locale ciblée la plus récente | `66e5663406e1c2ec47846801e0b6b23931fb7128`. | Rapport propriétaire `CLOTURE_MODULE_02_66E5663.md`; le résumé reçu ne précise pas l'OS ni la version Python et le fichier n'est pas présent dans le dépôt. | 34 tests ciblés réussis, 0 échec, 0 ignoré. Le rapport atteste la correction WAPE, l'entraînement périodique, la publication du modèle de production, la génération du rapport et du JSON strict, puis une prévision valide après entraînement. Cette preuve n'est pas une suite hôte complète ni une preuve Docker. |
| Docker différentiel sur la révision la plus récente | `66e5663406e1c2ec47846801e0b6b23931fb7128` visé; campagne non exécutée. | Non exécutée en raison des ressources limitées de la machine, selon le rapport propriétaire. | Aucun résultat Docker ne peut être inféré des tests locaux ou des anciennes campagnes. Ne pas relancer de campagne Docker lourde dans cette clôture documentaire. |

Le résumé propriétaire confirme que le gain relatif indéfini est expliqué, mais qu'il n'est pas encore affiché explicitement comme `n/a`; cette présentation est reportée au module 04. Les rapports précédents, les CI de SHA antérieurs et les tests synthétiques restent des preuves utiles de leur propre portée, pas une validation implicite du dernier SHA.

### Registre des risques et critères de résolution

Les priorités ci-dessous sont des priorités de suivi, pas une déclaration de vulnérabilité confirmée. P1 signifie « à résoudre ou à accepter explicitement avant toute exposition publique »; P2 signifie « à traiter dans le module indiqué ou avant d'annoncer le comportement correspondant comme complet ».

| ID / priorité / état | Risque résiduel et preuve actuelle | Critère de résolution vérifiable | Traitement |
|---|---|---|---|
| SEC-06 / P1 / ouvert | La charge nominale, le pic mémoire global (API, worker et conteneurs), les délais/timeout et le traitement en streaming de bout en bout ne sont pas qualifiés par la dernière campagne. Des plafonds et tests synthétiques existent, mais ils ne démontrent ni le RSS/cgroup en charge ni du streaming complet. | Sur données synthétiques et environnement isolé, consigner charge nominale, RSS des processus et cgroup, stockage temporaire, comportement au timeout/annulation, intégrité après rejet et limites du streaming; confirmer que l'API reste utilisable. Ne fermer qu'avec mesures et rapport attachés au SHA validé. | Porte de sortie du module 02 avant exposition publique; aucun essai de charge ajouté à cette tâche. |
| SEC-07 / P1 / ouvert | Les tests CSP et la QA antérieurs sont partiels; l'ensemble des directives/ressources et les en-têtes HTTPS du proxy/domaine cible ne sont pas confirmés. | Vérifier la CSP complète et tous les scripts/ressources légitimes, la politique effective après proxy et les réponses HTTPS sur l'environnement cible; documenter les en-têtes observés sans désactiver ni assouplir les protections. | Porte de sortie du module 02 avant exposition publique. |
| DOCKER-66E / P1 / non exécuté | La validation Docker différentielle du commit applicatif `66e5663` a été écartée pour manque de ressources. Les succès Docker ne sont pas établis par cette clôture. | Quand une machine équipée et des ressources seront disponibles, exécuter la recette différentielle isolée sur ce SHA; consigner build, API/worker, limites, rapport/JSON et prévision post-entraînement. Utiliser uniquement des données synthétiques. | Validation de module 02 différée; ne pas lancer ici de campagne Docker lourde. |
| TRAIN-2X / P1 / à confirmer sur le dernier SHA | Deux entraînements simultanés ne sont pas explicitement couverts par la preuve locale de 34 tests communiquée. Des tests de concurrence/E2E plus anciens sont documentés sur d'autres révisions. | Sur fixtures synthétiques isolées, lancer deux entraînements simultanés, vérifier les limites de capacité, l'isolation des organisations, la publication des artefacts, l'absence de collision et l'état des deux jobs; rattacher le résultat au SHA exécuté. | Critère de validation module 02 avant exposition; réutiliser les tests existants et ne pas engager une campagne lourde dans cette tâche. |
| HOST-311 / P2 / non exécuté sur `66e5663` | La suite hôte Python 3.11 complète n'est pas prouvée pour le SHA final applicatif. Les anciens résultats CI/Python 3.11 portent sur d'autres commits. | Exécuter la suite complète sur Python 3.11 sur le SHA concerné et conserver commande, environnement, décompte pass/fail/skip et rapport. | Validation de module 02 à reprendre sur machine hôte; les preuves CI antérieures restent historiques. |
| GG-04 / P1 provisoire / non qualifié | Quatre alertes GitGuardian sont signalées comme non qualifiées. Leur nature, provenance et sévérité ne sont pas établies dans les éléments disponibles. | Examiner individuellement les quatre alertes dans GitGuardian; documenter pour chacune le résultat. Si un secret est réel, le révoquer/rotater et évaluer l'exposition; si une alerte est un faux positif, classer avec preuve. Le contrôle doit rester activé. | Action du propriétaire, prérequis de clôture sécurité; aucune désactivation, suppression ou classification spéculative. |
| MODEL-CONFIG / P1 / invariant à protéger | Les overrides `models` et la sélection doivent être conservés lors de `upgrade_config()`. Au HEAD consulté, `src/workspace/ingest.py` réaffecte `raw["models"]` et `raw["selection"]` aux valeurs par défaut; le test existant vérifie l'idempotence, pas la préservation d'overrides. La conservation n'est donc pas démontrée et le comportement observé est à revoir. | Ajouter/mettre à jour un test avec overrides non par défaut; appeler `upgrade_config()` et vérifier que les modèles et la sélection voulus restent inchangés, ainsi que l'idempotence. Toute correction doit préserver les autres migrations de config. | Invariant à porter dans la prochaine mission touchant à la configuration; aucune modification applicative dans cette clôture. Attendre les instructions du module 03. |
| GAIN-NA / P2 / reporté | Le texte décrit correctement un gain relatif indéfini, mais le rapport n'affiche pas explicitement `n/a`. | Le rapport lisible affiche `n/a` lorsque le gain est mathématiquement indéfini; le JSON reste strictement conforme à son contrat et ne fabrique aucune valeur numérique. | Module 04, conformément au report; aucune modification ici. |
| PASSWORD-RESET / P2 / reporté | La réinitialisation autonome du mot de passe n'est pas implémentée; ne pas confondre la procédure d'administration existante avec un parcours autonome. | Une mission dédiée définit puis vérifie un jeton imprévisible, à usage unique et expirant, stocké sous forme non réutilisable, des réponses non énumérables, une limitation de débit, l'invalidation appropriée des sessions et une livraison sûre. | Report explicite; module cible à confirmer par les instructions du module 03. Aucun e-mail ni parcours de reset ajouté ici. |

### Décision et limites de cette clôture

**Décision : module 02 clôturé conditionnellement pour poursuivre le développement local uniquement.** Il n'est pas certifié pour une exposition publique. SEC-06, SEC-07, Docker sur le dernier SHA et GitGuardian restent des portes ouvertes; les validations de concurrence et de suite hôte Python 3.11 sont à confirmer sur la bonne révision. L'invariant de configuration `models`/`selection` nécessite une vérification dédiée.

Cette tâche ne change que la documentation : aucun code applicatif, aucune migration réelle, aucun lancement Docker lourd, aucune fusion, aucun déploiement et aucune modification de `main`. `vercel.json` conserve `git.deploymentEnabled: false`. Le module 03 n'est pas commencé; la suite attend ses instructions spécifiques.


## Contribution du module 03, lot L08, à SEC-06 — 18 décembre 2026

**SEC-06 reste P1, ouvert (partiellement traité).** L08 apporte des mesures et des corrections locales ; il ne
fournit ni mesure cgroup sous Docker ni charge HTTP soutenue, conditions de clôture fixées plus haut.

Sources : [PERFORMANCE_ET_MEMOIRE.md](../module_03/PERFORMANCE_ET_MEMOIRE.md),
[INGESTION_PROGRESSIVE.md](../module_03/INGESTION_PROGRESSIVE.md), [FILE_IMPORTS.md](../module_03/FILE_IMPORTS.md),
[RAPPORT_L08.md](../module_03/RAPPORT_L08.md). Données exclusivement synthétiques, machine Windows 11 de 16 Go,
aucune limite de sécurité relevée.

| Critère de résolution SEC-06 | Preuve L08 | État |
|---|---|---|
| Charge nominale | 1 k à 1 M lignes (CSV), 100 k-500 k (annuel, ZIP, incrémental, formes extrêmes), 10 k-100 k (XLSX) ; 1 M lignes en 43,9 s (médiane de 3) | **mesuré** (Windows) |
| RSS des processus | worker (enfant) 847 Mio à 1 M lignes (1 461 Mio avant) ; parent + enfants au même instant 1 142 Mio (1 776 avant) ; plafond 2 Gio inchangé | **mesuré** (Windows) |
| RSS cgroup / conteneur | — | **non mesuré** (aucun Docker en L08) |
| Stockage temporaire | 154 Mio au plus à 1 M lignes ; dépôts en attente réservés sur le quota de l'organisation et sur un budget d'hôte (1 Gio) | **mesuré** et borné |
| Timeout et annulation | worker 300 s inchangé ; attente bornée à 120 s (503, rien traité) ; annulation d'un ticket en attente (409), un traitement en cours n'est jamais interrompu à mi-publication | **testé** |
| Intégrité après rejet | anomalie tardive (500 k) et dépassement de limite (1,1 M) refusés sans rien publier ; octet nul et caractères invisibles refusés (ING-34) ; dépôt incrémental refusé : version active intacte | **testé et mesuré** |
| Limites du streaming | lecture par lots de 50 000 lignes et limites vérifiées pendant la lecture ; la table normalisée reste entière en mémoire dans le worker (bornée par 5 M cellules et 2 Gio) | **documenté** : pas de traitement de bout en bout hors mémoire |
| API utilisable pendant un import | file d'imports : attente asynchrone sans fil bloqué (test), deux organisations au même moment servies sans 409 par un vrai serveur (recette HTTP L08), un entraînement accepté pendant un import | **testé** |
| Concurrence de plusieurs processus API | prise de ticket atomique ; deux processus ne lancent jamais deux imports (test) ; verrous de tickets sûrs sous POSIX (constat de la CI Linux, corrigé) | **testé** |

**Incidents simulés (tests) :** redémarrage brutal pendant un import (ticket clos, jamais rejoué) ; droits
retirés pendant l'attente (refus au démarrage) ; version de données changée pendant l'attente (`plan_stale`) ;
deux processus réclamant le même ticket ; nettoyage concurrent des verrous et des répertoires temporaires ;
file pleine (429) ; quota dépassé par des dépôts en attente (413) ; manifeste de version altéré (le
court-circuit du réimport est refusé, comparaison complète).

**Reste à faire pour clore SEC-06 :** mesure cgroup (`memory.peak`) sous Docker sur données synthétiques ;
mesure sur Linux natif ; charge HTTP soutenue (plusieurs clients) ; décision sur un traitement hors mémoire si
`MAX_IMPORT_ROWS` devait être relevé.

## Contribution du module 03, lot L10, à SEC-06 et SEC-07 — 19 décembre 2026

Mesures sur données synthétiques, Windows 11 (16 Go, machine partagée), exécution native sans Docker, arbre figé
`231fb2b`, une seule tâche lourde à la fois (journaux 193-196, `tests/performance/results/final_l10_*.json`).
Détail : [RAPPORT_L10.md](../module_03/RAPPORT_L10.md) § Performance.

| Critère SEC-06 | Preuve L10 | État |
|---|---|---|
| Charge nominale | CSV, ZIP, incrémental (ajout, correction, réimport identique) à 10 k, 100 k, 500 k lignes ; XLSX à 10 k et 100 k ; ancien parcours et parcours guidé ; totaux exacts partout | **mesuré** (Windows) |
| RSS des processus | worker au plus 523 Mio (ZIP 500 k) ; API au plus 476 Mio ; parent + enfants au même instant au plus 777 Mio ; plafond 2 Gio inchangé | **mesuré** (Windows) |
| RSS cgroup / conteneur | — | **non mesuré** (aucun Docker, consigne L10) |
| Linux natif | suite complète sur la CI Linux (Python 3.11) ; aucun benchmark Linux | **partiel** |
| Charge HTTP soutenue (plusieurs clients) | deux organisations dans la file (tests et recette) ; pas de charge soutenue | **non mesuré** |
| 1 M lignes | mesuré en L08 ; non rejoué (consigne : jamais forcé) | inchangé |

**SEC-06 reste P1, ouvert.** Aucun plafond relevé en L10.

| Critère SEC-07 | Preuve L10 | État |
|---|---|---|
| CSP sur l'application locale | recettes Edge L08 (60), L09 (45) et accessibilité L10 (171 contrôles, 375/768/1366 px) : aucune violation CSP ni erreur JavaScript ; aucune directive assouplie | **vérifié localement** |
| CSRF, RBAC, isolation | nouvelles routes et routes dépréciées couvertes par les tests de parité et la recette multi-organisation | **vérifié localement** |
| Proxy HTTPS et domaine cibles | — | **non vérifié** |

**SEC-07 reste P1, ouvert.** Les quatre incidents GitGuardian historiques restent non classifiés ; aucune nouvelle
détection n'est attribuable au module 03 à la date de ce rapport (voir le rapport de clôture du module 03). Aucune
exposition publique n'est autorisée.
