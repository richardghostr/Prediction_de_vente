# Bilan de transition module 02 → module 03

Vérification ciblée du socle avant le développement du module 03. **Portée : développement local uniquement.**
Ce bilan ne vaut ni certification de sécurité ni autorisation d'exposition publique.

## 1. Révision et environnement

| | |
|---|---|
| Branche / HEAD | `refactor/horizon-security` @ `3006a979aa54b950819ae0b1f3aaf74d056b75b3`, égal à `origin/refactor/horizon-security` après `git fetch` le 17/12/2026 |
| Code applicatif | identique à `66e5663` (`git diff --stat 66e5663 3006a97` : 2 documents seulement) |
| Filiation | `40d8094` ⊂ `66e5663` ⊂ `3006a97` ; `origin/main` est contenu dans HEAD ; HEAD a 66 commits d'avance sur `main` |
| PR #16 | ouverte, `MERGEABLE`, tête `3006a97` (lecture seule via `gh pr view`) |
| Worktree d'audit | `C:\Users\richa\AppData\Local\Horizon-QA\worktrees\module03-audit-3006a97`, branche locale `docs/module-03-audit` (non poussée) |
| Checkout principal | intact ; seul élément non suivi préexistant : `reports/20261215-235024/`, conservé sans y toucher |
| OS | Windows 11 Famille 10.0.26200 ; PowerShell 5.1.26100 (PowerShell 7 absent) |
| Python | 3.14.1, venv isolé `…\module03-audit-3006a97\venv314` installé depuis `requirements.lock` (pandas 2.3.3, numpy 2.4.6, lightgbm 4.7.0, fastapi 0.167.0, openpyxl 3.1.5, pytest 9.2.0) ; Python 3.11 **absent** de l'hôte |
| Docker | Desktop 28.4.0, Compose v2.39.2 ; 10 conteneurs d'**autres projets** actifs (non touchés) |
| Ressources au moment des tests | RAM libre 1,0 à 1,14 Go sur 15,2 Go ; disque C: 42,8 Go libres |
| Isolation des tests | `tests/conftest.py` place `WORKSPACES_DIR`, `HORIZON_SECURITY_DB` et `PIPELINE_CONFIG` dans un dossier temporaire ; exécution depuis le worktree (aucune donnée réelle présente) |

## 2. Tests exécutés

Logs : `C:\Users\richa\AppData\Local\Horizon-QA\module03-audit-3006a97\logs\`. Commandes lancées depuis le
worktree, avec `-o addopts="" -q -p no:cacheprovider -rs`.

| # | Commande | Résultat exact | Durée | Log |
|---|---|---|---|---|
| 1 | `pytest tests/unit/test_assemble.py` | 18 réussis, 1 avertissement (`FutureWarning` pandas, `assemble.py:868`) | 10 s | `10-tests_unit_test_assemble.py.log` |
| 2 | `pytest tests/unit/test_import_limits.py` | 14 réussis, 3 ignorés (tests Linux : `RLIMIT_AS`, signal parent, fermeture du Job Object) | 4 s | `11-…` |
| 3 | `pytest tests/unit/test_models_eval.py` | 33 réussis | 1 s | `12-…` |
| 4 | `pytest tests/integration/test_pipeline.py::test_periodic_cycle_pipeline_generates_report_and_forecast` | 1 réussi (correctif WAPE de `66e5663`) | 9 s | `13-…` |
| 5 | `pytest tests/integration/test_import_http_security.py` | 6 réussis | 13 s | `14-…` |
| 6 | `pytest tests/integration/test_security_recovery.py` | 1 réussi | 0,4 s | `15-…` |
| 7 | `powershell -File tests/validate-training-docker.ps1 -SelfTest` | 29 autotests réussis, code 0 (PowerShell 5.1, sans Docker) | < 10 s | `20-ps-selftest.log` |
| 8 | `python tests/diagnose_windows_import_worker.py` (venv) | `status: passed`, `worker_platform: windows`, `temporary_roots_cleaned: true`, code 0 | 0,5 s | `21-diagnose-windows-worker.log` |
| 9 | `pytest tests` (suite complète) | **360 réussis, 4 échoués, 5 ignorés**, 19 avertissements, code 1 | 227 s | `30-full-suite.log` |
| 10 | relance isolée des 4 échecs, deux fois | 4 échoués à chaque fois (déterministes) | < 1 s | `31-failures-rerun.log` |
| 11 | sondes d'ingestion (audit) | voir [AUDIT_INGESTION_EXISTANTE.md](AUDIT_INGESTION_EXISTANTE.md) §7 | < 10 s | `40-…json`, `41-…json` |

`tests/unit/test_assemble.py`, `test_import_limits.py`, `test_models_eval.py` et le test périodique existent
bien aux chemins indiqués dans la mission. Tous les fichiers listés par la mission existent.

**Preuve CI complémentaire** (lecture seule, `gh run list` / `gh run view`) : les workflows CI des commits
`66e5663` (runs 49942446649 push, 49942456068 PR) et `3006a97` (runs 49945320618 push, 49945331051 PR) sont
**réussis**. Le job `test` exécute `python tests/run_pytest_redacted.py -q` sur Ubuntu avec **Python 3.11.18**,
c'est-à-dire la suite complète. Le job `windows-import-worker-versions` couvre 3.11 et 3.14, `windows-training`
et `windows-qa-script` passent aussi. Le décompte exact n'est pas imprimé : `pytest.ini` ajoute déjà `-q`, ce
qui donne `-qq`. GitGuardian Security Checks reste **en échec**. Journal du job Linux conservé :
`logs/50-ci-linux-test-3006a97.log`.

## 3. Résultat ciblé

L'ensemble ciblé demandé (lignes 1-8) est **entièrement vert** sur ce commit, sous Windows / Python 3.14 :
- 73 tests réussis ;
- les 3 tests ignorés sont propres à Linux ;
- 29 autotests PowerShell réussis ;
- diagnostic du worker Windows réussi.

C'est une preuve directe pour `3006a97`, donc pour le code de `66e5663`, sur cette plateforme. Elle ne vaut
pas pour Python 3.11 ni pour Docker.

## 4. Les 4 échecs de la suite complète

Aucun ne touche l'ingestion ni la sécurité. Tous relèvent du module 01 (chemins portables, concurrence) et
apparaissent **parce que la suite complète tourne sous Windows natif**. La CI Windows n'exécute que des
sous-ensembles ciblés (`.github/workflows/ci.yml` l. 82-118) : c'est la première exécution documentée de la
suite complète sous Windows.

| Test | Erreur observée | Cause établie | Qualification |
|---|---|---|---|
| `test_job_concurrency::test_job_history_prunes_only_old_terminal_records` | `old.json` non purgé | Le test fixe des dates de modification à 1, 2 et 3 **ns**. NTFS a une résolution de 100 ns : mesuré `[0, 0, 0]`. L'ordre se fait alors par nom de fichier. | **Défaut du test** (portabilité), pas du produit |
| `test_config_paths::test_legacy_sqlite_queue_paths_rebase_after_workspace_move` | `PermissionError [WinError 32]` sur `.training-queue.sqlite` lors du `shutil.move` | Le test ouvre la base avec `with sqlite3.connect(...)`, qui valide sans **fermer** la connexion. Sous Windows, un fichier ouvert ne peut pas être déplacé. Le code produit ferme ses connexions (`queue.py` l. 232, 245, 253). | **Défaut du test** (portabilité) |
| `test_job_concurrency::test_submission_applies_backpressure_before_spawning` | `DID NOT RAISE WorkerCapacityFull` | Sous Windows, le slot est un mutex nommé (`jobs.py` l. 634-644). Un mutex Windows est **récursif** pour le thread qui le possède : le test réacquiert le slot dans le même thread. | **Hypothèse forte** : défaut de portabilité du test. À confirmer par un test multi-thread ou multi-processus ; la saturation réelle entre processus n'est pas mise en cause par cette preuve |
| `test_config_paths::test_ambiguous_and_external_paths_are_not_rewritten` | `PathResolutionError` au lieu d'un rapport `ambiguous` | Sous Windows, un chemin absolu POSIX historique lève une exception dans `migrate_workspace` au lieu d'être classé « ambigu ». | **Divergence produit** (outil de migration de chemins, M01). Échec fermé : la configuration n'est pas réécrite. P3, à traiter dans une maintenance M01 |

**Conséquence pour le module 03.** Ces échecs ne bloquent pas l'ingestion. Ils doivent être suivis
nominativement dans la suite de non-régression ([PLAN_VALIDATION.md](PLAN_VALIDATION.md) §4) pour ne pas en
masquer de nouveaux. Il est recommandé de les corriger dans un petit lot de maintenance du module 01, avant
ou en parallèle de L00.

## 5. Non exécuté, avec justification

| Validation | Raison | Ce qu'il faudrait |
|---|---|---|
| Recette Docker différentielle (`tests/validate-training-docker.ps1` sans `-SelfTest`) sur `66e5663` / `3006a97` | RAM libre ≈ 1,1 Go sur 15,2 Go et 10 conteneurs d'autres projets actifs. La recette démarre une API (`mem_limit` 3 Go), un worker (4 Go) et une suite pytest dans le conteneur : risque réel de saturation et d'impact sur d'autres projets. | lancer la recette quand au moins 8 Go sont libres, avec un projet Compose QA dédié, port libre (ex. `HORIZON_ACCEPTANCE_PORT=18080`), volumes temporaires ; **DOCKER-66E reste ouvert** |
| Suite complète sur Python 3.11 **hôte Windows** (HOST-311) | Python 3.11 non installé ; la mission interdit de modifier l'installation Python système | La suite complète en 3.11 est **prouvée sur Linux par la CI de `3006a97`** (§2). Reste l'hôte Windows 3.11 : installer 3.11 dans un emplacement utilisateur dédié (décision du propriétaire), ou s'appuyer sur la CI Windows en ajoutant un job de suite complète (après correction de WIN-SUITE-01) |
| Deux entraînements simultanés (TRAIN-2X) sur le dernier SHA | La suite complète contient des tests de concurrence de file (verts, sauf le cas Windows ci-dessus), mais aucun scénario réel de deux entraînements lourds n'a été lancé, faute de mémoire | exécuter `tests/integration/test_training_queue_e2e.py` et un scénario réel avec données synthétiques sur une machine disposant de ressources |
| Revue CSP / HTTPS / proxy (SEC-07) | Aucun environnement cible ; hors du périmètre local | inchangé |
| GitGuardian (GG-04) | Action du propriétaire dans le tableau de bord ; aucun accès | inchangé ; contrôle non désactivé |
| PowerShell 7 | non installé | `-SelfTest` sous `pwsh` quand disponible (la CI le couvre) |

## 6. Registre des risques après cette vérification

| ID | Avant | Après cette mission | Commentaire |
|---|---|---|---|
| SEC-06 | P1 ouvert | P1 ouvert | L'audit montre en plus que la lecture est intégralement matérialisée, CSV en deux passes (ING-16), et qu'un slot unique sert tout l'hôte (ING-17). Le lot L08 apporte les mesures |
| SEC-07 | P1 ouvert | P1 ouvert | non concerné |
| DOCKER-66E | P1 non exécuté | P1 non exécuté | ressources insuffisantes, justification au §5 |
| TRAIN-2X | P1 à confirmer | P1 à confirmer | idem |
| HOST-311 | P2 non exécuté | P2 **partiellement levé** | Suite complète 3.11.18 réussie en CI Linux sur `3006a97` (décompte non imprimé) ; hôte Windows 3.11 non exécuté |
| GG-04 | P1 provisoire | P1 provisoire | action du propriétaire |
| MODEL-CONFIG | P1 invariant | P1 invariant, **périmètre élargi** | Le réimport réécrit **tout** `pipeline.yaml`, exclusions et périodes non fiables comprises (ING-06, prouvé par la sonde P11). L'ingestion est donc concernée : traitement proposé en L06 / L07 (séparation `settings.yaml` / `pipeline.yaml`), sans toucher aux modèles |
| GAIN-NA | P2 reporté M04 | inchangé | le test périodique (correctif WAPE) passe |
| PASSWORD-RESET | P2 reporté | inchangé | — |
| DOCKER-ROOT-01 | P2 ouvert (rapport du 16/12) | **À requalifier** | `docker-compose.yml` impose `user: "1000:1000"`, `read_only`, `cap_drop: ALL`, `no-new-privileges`. Le `Dockerfile` n'a toujours pas de `USER` : un `docker run` direct reste root. Le registre est en retard sur le code |
| **WIN-SUITE-01** (nouveau) | — | P2 ouvert | 4 échecs de la suite complète sous Windows (§4) ; à corriger dans une maintenance M01 ; la CI Windows ne couvre pas la suite complète |

## 7. Conclusion

Le socle est **suffisamment stable pour démarrer le développement local du module 03**, sous conditions :

1. les 4 échecs Windows sont connus, analysés et suivis nominativement ;
2. la recette Docker différentielle, Python 3.11 et le double entraînement restent des **portes ouvertes** du
   module 02, à fermer dès que des ressources sont disponibles et avant toute exposition publique ;
3. les protections M01 et M02 servent de garde-fous de non-régression pour chaque lot.

Verdict proposé : **GO CONDITIONNEL MODULE 03**.
