# Rapport de validation sécurité — module 02

**État :** suite complète validée sur sandbox Linux, 15 décembre 2026. Données synthétiques et DB/fichiers temporaires uniquement. Ces résultats ne constituent ni une certification ni un test de production.

## Exigences vérifiées

| Contrôle / référence de travail | Test / preuve | Résultat observé |
|---|---|---|
| AuthN : bootstrap sans compte par défaut, hash du mot de passe, session opaque, rotation/révocation | `tests/unit/test_security_authorization.py::test_bootstrap_password_hashing_and_session_rotation` | Passé dans la suite complète |
| AuthN : erreurs génériques et limitation des tentatives | `tests/unit/test_security_authorization.py::test_login_failures_are_generic_and_rate_limited` | Passé; buckets par email et adresse distante |
| AuthZ : rôles, isolation A/B, absence d’accès global implicite pour le platform admin, retrait d’adhésion | `tests/unit/test_security_authorization.py::test_tenant_rbac_invitation_and_training_revocation` | Passé |
| Invitations : token à usage unique et conservation du rôle | Test multi-tenant dans `tests/unit/test_security_authorization.py` | Passé |
| Training : revalidation/révocation du demandeur et deux tenants | `tests/unit/test_security_authorization.py` et `tests/integration/test_training_queue_e2e.py` | Passé dans la suite complète |
| Audit : allowlist des détails et contexte de requête | `test_audit_details_allowlist_and_request_scope` | Passé |
| Taille du corps : Content-Length et flux chunked sans longueur | `tests/unit/test_security_middleware.py` | Passé avec seuils synthétiques |
| ZIP/XLSX : chemin, liens/types spéciaux, cardinalités et budget décompressé agrégés | `tests/unit/test_assemble.py` | Passé; ZIP multiples, classeur Excel et traversée de chemin couverts |
| CSRF/Origin, en-têtes et routes protégées | `tests/integration/test_api_ui.py` | Passé |
| Sauvegarde SQLite et permissions du snapshot | `tests/unit/test_security_migration.py` | Passé |
| Régression API/UI, import, worker historique et pipelines | `pytest -q` | Suite complète passée, progression jusqu’à 100 % |

## Vérifications exécutées

- `pytest -q` : 291 tests collectés, 290 passés, 1 ignoré, 0 échec (exit code 0), 18 avertissements, 223,78 s. Les avertissements concernent Starlette/HTTPX, LightGBM et des conversions pandas existantes.
- Lint CI bloquant (`flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics`) : passé, 0 erreur.
- `compileall` Python, `git diff --check` et parsing YAML de Docker Compose/workflow CI : passés.
- QA navigateur `agent-browser` : écran de connexion seul en accès anonyme, rejet générique des identifiants invalides, rendu desktop (925×817) et mobile (375×667); aucune erreur console/navigateur.
- Docker Compose config/build/runtime : non exécutés; ce sandbox ne fournit pas la commande `docker compose` (`docker: unknown command: docker compose`).
- Recette Windows native : non exécutée dans ce sandbox Linux.

## Vérifications restant hors de ce sandbox

- Workflow Windows natif et validation Docker lorsque ces runtimes seront disponibles.
- Tests étendus d’expiration temporelle/fixation, de CSRF sur chaque parcours navigateur, de suppression/révocation concurrente et de restauration complète d’une sauvegarde sur copie.
- Validation avec reverse proxy réel, données et charge représentatives, et revue/pentest indépendant avant exposition publique.

## Limites de preuve

Les tests utilisent SQLite temporaire et des données synthétiques. Les fichiers tabulaires restent lus en mémoire : les plafonds de dépôt et de décompression réduisent l’entrée, mais ne garantissent pas un budget RAM ni un traitement streaming. Aucun scan offensif, pentest, test de proxy réel ou essai en production n’a été effectué. Les résultats ne démontrent pas l’isolation physique du filesystem ni l’absence de vulnérabilité.
