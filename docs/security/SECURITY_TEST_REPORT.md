# Rapport de validation sécurité — module 02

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
- La PR #16 reste ouverte, branche `refactor/horizon-security` vers `main`; aucun merge ni fermeture n'a été effectué. Le push documentaire suivant ne change pas le code validé; son état de checks est vérifié séparément avant la livraison.
