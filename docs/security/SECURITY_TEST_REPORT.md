# Rapport de validation sécurité — module 02

**État :** suite complète validée sur sandbox Linux, 15 décembre 2026. Données synthétiques et DB/fichiers temporaires uniquement. Ces résultats ne constituent ni une certification ni un test de production.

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
