# Horizon — Handoff du module entraînement et concurrence
Baseline historique au 15 décembre 2026, commit 85812ccd2b333c462aad53dd62a86bb78415e5f6 (27 commits de refonte). Aucun test n'avait été confirmé à cette date. L'état et les validations postérieurs sont consignés dans le rapport final ci-dessous.

## Travaux enregistrés
- jobs.py : verrou local par espace et verrou d'écriture interprocessus, UUID, remplacement atomique JSON, PID, heartbeat, gestion spawn/exit, lecture bornée logs, slots OS locaux HORIZON_MAX_WORKERS (2 par défaut).
- queue.py : SQLite, index unique espace actif, FIFO de réservation, transitions avec jeton, annulation queued, latest et counts.
- dispatcher.py : pool borné, claim, exécution et transitions, arrêt normal.
- queue_worker.py : adaptateur start_job et polling JSON, CLI indépendante.
- web.py : mode expérimental HORIZON_PERSISTENT_QUEUE=1, POST train, GET job, contrôle suppression non transactionnel. Mode historique par défaut.
- docker-compose.yml : variable HORIZON_MAX_WORKERS, autres changements de sécurité/déploiement hors périmètre à préserver.
- Tests écrits : test_job_concurrency.py (8 cas), test_training_queue.py (4), test_training_dispatcher.py (2). Aucun résultat d'exécution confirmé.
- Autres travaux sur branche : accès opérateur, upload, calibration, démarrage Docker sans modèle; ne pas les refondre dans ce chantier.

## Défauts et risques à vérifier/corriger (P0)
1. Double source de vérité SQLite/JSON : identifiants différents, GET job running générique, done peut lire ancien JSON; relier explicitement demande et exécution, conserver progression, logs, erreurs, run_id, timestamps.
2. Crash dispatcher entre claim, transition running, spawn, enregistrement PID et fin : réservation orpheline; concevoir protocole durable avec ownership, heartbeat/lease et fencing réel. Ne jamais réattribuer sur simple expiration si ancien worker peut encore publier. Détecter PID réutilisé et distinguer redémarrage hôte. Préférer échec explicite à reprise dangereuse.
3. start_job : exception après spawn peut marquer failed alors que processus vit; séparer étapes, supervision et nettoyage. Worker tardif ne doit pas écraser un job remplacé. Verrou durée de vie ou protocole équivalent.
4. Courses entre train, delete, import, modifications configuration/exclusions, reprise, publication; inventorier toutes routes et chemins CLI; même garde de mutation, snapshot immuable des données/config, interdiction ou versionnement. Vérifier demo et chemins de workspace.
5. Capacité : slots et SQLite peuvent diverger, mode historique/CLI peuvent contourner. Un seul contrat de capacité par hôte, pas de processus en attente illimités, limite file globale/par espace, backpressure, politique FIFO explicite; même configuration entre services.
6. Annulation queued atomique et scoped; running coopérative puis arrêt contrôlé de l'arbre de processus, délai, nettoyage, état terminal, pas de publication partielle. Ne pas tuer un PID non vérifié.
7. Publication : garder dernier modèle valide, atomicité du registre, aucun run incomplet sélectionné, rollback; vérifier pipeline et registry sans modifier algorithmes.
8. Sécurité : aucune exposition token, chemin absolu, secrets/logs sensibles; validation des IDs et chemins, accès par espace, préserver protections existantes. L'auth multi-tenant globale est hors périmètre; signaler dépendance.
9. SQLite : migrations versionnées, transactions courtes, lectures non bloquantes autant que possible, timeout/busy, indexes, rétention, sauvegarde; stockage local partagé, pas de promesse multi-hôte.
10. Docker : inspecter YAML (risque clés environment dupliquées), config API/dispatcher cohérente, volume commun, service worker, health/readiness, shutdown, restart, documentation PowerShell/Linux. Vérifier docker compose config. Ne pas activer mode expérimental par défaut avant validation.

## P1 — UX et ressources du module uniquement
Progression réelle, état attente/réservation/exécution/annulation/échec/terminé, position indicative si possible, polling borné, annulation et relance explicites, supervision des workers et file. Compatibilité UI actuelle.
Configurer threads OpenMP/BLAS/GBM avant imports lourds, budget CPU et RAM via limites système/conteneur si possible, timeout, espace disque, taille logs; mesurer plutôt que prétendre plafonner avec une variable. Pas de changement des modèles ou métriques hors nécessité de gestion des ressources.

## Validation obligatoire
- Récupérer branche, git status, diff main, inventaire des appels start_job/job_status/run_pipeline, routes de mutation, config, UI et CI.
- Installer dépendances dans environnement isolé; exécuter tests existants et nouveaux, enregistrer commandes, versions, résultats exacts et blockers.
- Tests multiprocessus : N demandes même espace, N espaces, capacité réelle, FIFO claim, absence de doublons, redémarrage, crash à chaque frontière, worker tué, PID réutilisé simulé, DB occupée, disque/permissions, annulation en course, suppression/réimport concurrents, publication précédente préservée.
- Tests API/UI : soumission 202, conflit 409, état stable avec identifiant unique, progression et logs, échec, annulation, redémarrage, compatibilité mode historique ou migration explicite. Tests Docker et Windows/Linux si disponibles.
- Test de charge reproductible avec métriques de latence, processus, RAM/CPU et débit; pas de seuil inventé, documenter machine et limites.
- Livrer commits cohérents, documentation exploitation et rollback, rapport de tests, matrice exigences/preuves, risques résiduels. Aucun merge main sans accord. Ne pas passer à UX globale, ingestion générale, modèles, stocks, assistant IA ou migration générale de base.

## Références commits
069588f (verrous locaux), 4d5f105 (verrous processus), 144ccbd (tests), 1bbfdd0 (états/PID), a709e81 (tests), 0891e92 (slots), c2324c7 (Docker), 8b902ed (sorties/logs), 7a45780 (tests), 590f863 (queue), 3e8ad6e (tests), 8c9f25c (dispatcher), 2617cdc (tests), a013207 (adaptateur), 9c65b59 (nettoyage), 48e1a46 (status), be4f553 (tests), 85812cc (API).

## Rapport final — consolidation du module (15 décembre 2026)

Ce rapport actualise la baseline ci-dessus. Le périmètre est limité à l'ordonnancement et au cycle de vie des entraînements; les fonctions métier de prévision, d'ingestion générale et d'authentification globale n'ont pas été refondues.

### État livré

- Le mode persistant reste opt-in (`HORIZON_PERSISTENT_QUEUE=1`) ; le mode historique reste le défaut et le retour arrière est documenté.
- SQLite (schéma versionné) est la source de vérité pour l'admission, les réservations et les états durables de la file. Le même identifiant de job traverse API, file, dispatcher et worker; le JSON de job existant conserve la télémétrie détaillée du pipeline et le lien vers le run produit.
- Les demandes sont bornées (100 en attente par défaut), FIFO, uniques par espace actif et réservées transactionnellement. Le dispatcher et les slots partagés limitent la capacité par hôte; les processus ne sont lancés que lorsqu'un slot est disponible.
- Les verrous OS sérialisent les mutations de workspace et coordonnent dispatcher/worker. La récupération est conservatrice : un job actif ambigu devient interrompu, sans réattribution sur la seule expiration d'un délai. Les états terminaux résistent aux écritures tardives.
- L'annulation en attente est atomique. En cours, elle est coopérative et le point de publication du modèle forme une barrière : une annulation tardive ne publie pas un run incomplet et le dernier modèle valide est préservé. Aucun arrêt forcé d'un PID non vérifié n'est tenté.
- Les routes API/UI exposent les états de file, les conflits, l'annulation et l'indisponibilité du dispatcher. Les mutations de données couvertes par l'application sont refusées pendant un entraînement actif. Les réponses publiques filtrent les champs internes et assainissent chemins, erreurs et journaux.
- Les ressources sont configurables : workers, longueur de file, threads numériques, délais coopératifs, rétention et taille des journaux. Docker ajoute des limites cgroup au worker; aucun quota disque logiciel n'est revendiqué.

### Problèmes corrigés et fichiers concernés

- File et cycle de vie : `src/workspace/queue.py`, `dispatcher.py`, `queue_worker.py`, `jobs.py` et le nouveau `resources.py` (migrations prudentes, leases/verrous, backpressure, état d'arrêt, rétention, erreurs publiques, limites des journaux et timeout coopératif).
- API, pipeline, intégrité du workspace et disponibilité sans modèle : `src/serve/api.py`, `web.py`, `service.py`, `src/pipeline.py`, `src/models/train.py`.
- Écrans concernés uniquement : `src/web/assets/js/api.js`, `app.js`, `ui.js`, `views/dashboard.js`, `views/data.js`, `views/models.js`.
- Déploiement et exploitation : `docker-compose.yml`, `README.md`, `docs/run.md`.
- Tests ajoutés/renforcés : `tests/unit/test_job_concurrency.py`, `test_training_queue.py`, le nouveau `test_service_empty_state.py`, `tests/integration/test_web_api.py`, `test_delete_space.py` et le nouveau benchmark `tests/performance/benchmark_training_queue.py`.

### Validation réellement exécutée

- Suite complète : `/tmp/horizon-training-tests-20261215-turn/bin/python -m pytest -q` — 241 tests collectés et réussis. Environnement Linux, Python 3.13.17. Des avertissements préexistants de Starlette/httpx, LightGBM, pandas et parsing de dates subsistent; aucun échec.
- Le benchmark `tests/performance/benchmark_training_queue.py` a été exécuté sur Linux 6.18.67, 4 vCPU, Python 3.13.17. Il utilise des callbacks déterministes avec 5 ms d'attente, sans pipeline ML ni sous-processus. Mesures d'une exécution :

| Jobs | Capacité | Débit jobs/s | Latence p50 | Latence p95 | RSS max du scheduler |
|---:|---:|---:|---:|---:|---:|
| 40 | 1 | 109,34 | 0,2056 s | 0,3488 s | 20 512 Kio |
| 80 | 2 | 240,65 | 0,2062 s | 0,3171 s | 21 324 Kio |
| 160 | 4 | 373,30 | 0,2923 s | 0,4154 s | 22 936 Kio |

Ces chiffres caractérisent uniquement le scheduler SQLite et ne prédisent pas le débit ML. Le benchmark a observé un scheduler et zéro processus enfant, conformément à son callback simulé.
- `docker-compose.yml` a été parsé et vérifié : aucune clé de service dupliquée, volume de workspace partagé entre API/worker, healthchecks présents. `docker compose config` et un démarrage Compose n'ont pas été exécutés : l'outil Docker Compose n'est pas disponible dans cet environnement.
- La preview Horizon sur Linux a été vérifiée avec le navigateur : une demande en attente sans worker est visible, son annulation revient à l'état prêt, et l'historique montre « Annulée » sans durée fictive. La vidéo QA associée accompagne le compte rendu.
- Les tests automatisés vérifient entre autres la persistance/réouverture de file, FIFO et capacité, claims concurrents, annulation et barrière de publication, états terminaux, erreurs masquées, mutation pendant job et préservation du modèle précédent.

### Critères d'acceptation

| Critère | État | Preuve / limite |
|---|---|---|
| Un job actif par espace, limite de file et capacité globale locale | Validé dans les tests; capacité 1/2/4 mesurée dans le benchmark | Garantie d'un hôte / système de fichiers local partagé uniquement |
| Soumission API asynchrone, statut, annulation queued/running et UI | Validé par tests d'intégration et smoke navigateur | La vidéo couvre le scénario queued; l'annulation running est couverte par test, pas par un entraînement ML réel |
| Persistance, réservation unique, transitions sûres et récupération prudente | Partiellement validé | Réouverture SQLite, claims concurrents et preuves de verrous testés; la matrice complète de crash à chaque frontière et PID réutilisé n'a pas été exécutée |
| Protection des mutations applicatives et du dernier modèle valide | Validé pour les chemins testés | Les modifications manuelles de fichiers ou outils externes peuvent contourner les gardes de l'application |
| Publication d'un entraînement ML réel de bout en bout | Non validé dans cette session | Tests avec runners contrôlés; aucun entraînement de production complet n'a été lancé |
| Docker/Compose | Validation statique partielle | YAML et healthchecks vérifiés; pas de `docker compose config` ni d'exécution de conteneur |
| Windows | Non validé | Aucun environnement Windows disponible |
| Multi-hôte / ordonnanceur distribué | Hors capacité de cette architecture | SQLite et verrous système local ne constituent pas un fencing distribué |

### Limites et risques résiduels

- SQLite et les verrous OS ciblent une seule machine et un volume local compatible avec les verrous; ne pas placer cette file sur un stockage réseau non qualifié ni démarrer plusieurs ordonnanceurs indépendants sans garanties de verrouillage testées.
- L'annulation et le timeout sont coopératifs aux frontières du pipeline. Une opération native longue ne peut pas être interrompue immédiatement; aucun kill préemptif d'arbre de processus n'est revendiqué.
- Il n'y a pas de snapshot immuable des données/configuration. Les gardes couvrent les mutations via les chemins applicatifs modifiés, mais pas les accès directs hors processus.
- L'isolation par workspace n'est pas une authentification ni une autorisation multi-tenant complète; la sécurité globale de la plateforme reste hors périmètre.
- Docker runtime, Windows, charge ML réaliste, crash injection exhaustive et reprise après publication restent à valider avant d'activer le mode persistant par défaut ou de revendiquer une exploitation multi-hôte.

Le mode persistant demeure donc une option mono-hôte testée sur Linux, avec une récupération volontairement prudente. Cette livraison ne prétend pas valider les environnements indisponibles ni tous les scénarios de panne de production.

## Addendum — recette finale de clôture (15 décembre 2026)

Cet addendum actualise et remplace les statuts de validation plus anciens ci-dessus. Le périmètre reste strictement limité au cycle de vie, à l'intégrité et à la concurrence des entraînements.

### Matrice finale des critères d'acceptation

| Critère | Implémenté | Preuve réellement exécutée | Limite / statut |
|---|---|---|---|
| API → SQLite → dispatcher → worker enfant → pipeline ML → registre → consultation | Oui | `tests/integration/test_training_queue_e2e.py` exécute la vraie API FastAPI via `TestClient`, le dispatcher, deux processus `src.workspace.jobs`, naïf, naïf saisonnier et LightGBM, l'évaluation test, `model_production.pkl`, `run.json` et `GET /job`. | Données synthétiques de test, pas un jeu client ni une requête réseau sur un déploiement. |
| Deux entreprises soumettent en même temps; capacité observée | Oui | Deux soumissions API franchissent une barrière concurrente. Le test mesure dans SQLite deux PID worker distincts actifs simultanément (`process_peak == 2`), puis vérifie les deux états terminaux et leurs résultats. | Capacité locale observée à 2 workers Linux; ne constitue pas un benchmark de débit ou RAM sur données volumineuses. |
| Barrière de publication et annulation | Oui | `publication_started` est un champ SQLite durable (schéma 3), indépendant de `step`; `record_progress` préserve l'étape/barrière; `cancel` fait un CAS sur l'indicateur; le statut API n'infère plus l'annulabilité depuis le texte. Test concurrent progression/annulation et migration v2 → v3 avec job déjà en publication. | Le changement de base est local, mono-hôte; migration vérifiée sur SQLite. |
| Crash aux frontières du cycle de vie | Oui — injections contrôlées | Matrice `test_worker_crash_boundaries_are_fenced_and_preserve_registry`: après réservation/avant lancement, après lancement/avant PID, pendant entraînement, pendant publication, après remplacement du modèle/avant état terminal. `test_dispatcher_process_crash_releases_lease_without_redelivery` tue réellement un dispatcher enfant après réservation et vérifie la récupération sans redélivraison. | Les frontières worker/pipeline sont simulées au niveau état/verrou; aucun SIGKILL d'un vrai entraînement LightGBM au milieu d'une écriture n'a été injecté. Pas de coupure machine/disque. |
| Conservation du dernier modèle valide | Oui | La matrice vérifie que le fichier précédent reste intact avant remplacement; après remplacement atomique simulé, le modèle publié reste présent malgré l'état `interrupted`. Le test d'annulation avant publication existant vérifie aussi qu'un modèle précédent n'est pas touché. | Le test de crash ne force pas une panne électrique pendant l'opération du système de fichiers; l'E2E séparé valide une vraie publication réussie. |
| Intégrité et reproductibilité configuration/données | Oui — empreinte/version | À l'admission, SQLite conserve SHA-256 de la configuration et de `checksums.json`; sous le verrou workspace, le worker recalcule cette empreinte avant le pipeline et échoue fermé si elle diffère. `load_sales` vérifie le SHA-256 de chaque split et `fit_production` compare à nouveau les checksums du run. | Pas de copie immuable complète des données. Écritures manuelles, outils externes ou accès direct au système de fichiers peuvent contourner les verrous applicatifs; mutation en cours de processus hors de l'application reste un risque résiduel. |
| Chemins applicatifs de mutation | Oui — chemins identifiés | Upload, assemblage, import, exclusions, périodes non fiables, planification, remplissage et suppression sont gardés pendant les jobs actifs. Les CLI d'import sources, entraînement/production et évaluation prennent également le verrou. Test API: upload, exclusion et suppression refusés pendant la file active. | Les appels Python directs aux fonctions internes et les opérations manuelles sur fichiers ne sont pas une frontière d'autorisation. |
| Ressources et nettoyage local | Partiellement | Tests de verrous multi-processus, capacité de slots, arrêt de dispatcher; après la suite, aucune ligne de processus `src.workspace.jobs` ne restait. Le worker Docker déclare limites CPU/RAM/PID et un healthcheck. | Les limites conteneur et healthchecks n'ont pas été observés en runtime ici; aucune mesure de mémoire/CPU d'un dataset volumineux. |
| Docker Compose | Script reproductible livré | YAML parse et invariants statiques (montages partagés, limites et healthchecks) passés; `bash -n tests/validate-training-docker.sh` passé. `bash tests/validate-training-docker.sh` s'arrête avec code 2 et `BLOCKED: Docker Compose v2 plugin is not installed.` `docker info` échoue aussi car `/var/run/docker.sock` est absent. | **Non validé**: `docker compose config`, construction, démarrage, healthchecks réels, partage de volumes en conteneur, restart/stop. Script: `tests/validate-training-docker.sh`. |
| Windows / transmission des handles | Test et script livrés | La branche Windows du test vérifie l'héritage de handle du slot (`close_fds=False`), la contention des verrous et la récupération après crash de dispatcher. Script: `tests/validate-training-windows.ps1`. | **Non exécuté**: ni `pwsh` ni Windows PowerShell dans ce Linux. Exécuter localement `powershell -ExecutionPolicy Bypass -File tests/validate-training-windows.ps1`. |
| Suite complète | Oui | `.venv/bin/python -m pytest -o addopts= -q` — **252 passed, 18 warnings, 235.20 s** (Python 3.13.17, Linux). | Warnings préexistants: Starlette/httpx, API LightGBM dépréciée, pandas dtype et parsing de dates; aucun test en échec. |

### Qualité, commandes et limites de livraison

- Vérifications passées: `git diff --check`; `.venv/bin/python -m compileall -q src tests`; `bash -n tests/validate-training-docker.sh`; parse YAML et assertions statiques Docker; flake8 ciblé sur les nouveaux tests et composants de file (hors E501) sans erreur.
- Le flake8 standard sur l'ensemble des fichiers concernés reste non nul: nombreuses lignes longues préexistantes (E501), imports/variables historiques dans `web.py` et indentations historiques de `jobs.py`. Ces éléments ne sont pas refactorés dans cette clôture ciblée.
- Résultat E2E signifie véritable entraînement des algorithmes configurés sur données synthétiques, avec sous-processus et artefacts réels; il ne signifie pas validation métier sur les données production.
- Blocages avant toute activation par défaut: exécuter les deux scripts sur des hôtes Docker/Windows réels; refaire une injection de panne par terminaison forcée d'un worker pendant/après publication; décider si le déploiement exige des snapshots complets et empêcher les écritures système de fichiers hors application.
- Limites acceptées de cette branche: file SQLite et verrous OS mono-hôte/local; annulation coopérative; aucun fencing distribué; pas d'authentification/autorisation multi-tenant générale. Le mode persistant demeure opt-in.

## Addendum — portabilité des workspaces Windows/Linux/Docker (15 décembre 2026)

### Décision d'architecture

- Les workspaces nouvellement créés écrivent `schema_version: 1`, `path_base: workspace` et des chemins relatifs (`data/original`, `data/sources`, `runs`, `reports`). Ils sont résolus depuis la racine marquée par `workspace.json`, jamais depuis le dossier `runs/<run_id>`.
- `src/workspace/paths.py` est le résolveur commun. Il reconnait les chemins absolus Windows et POSIX indépendamment de l'OS courant. Un absolu historique n'est remappé que si le segment `workspaces/<slug>` correspond au workspace ouvert; un simple suffixe identique ne suffit pas. Les chemins relatifs versionnés sont confinés à leur racine et les `..` sont refusés.
- Les configurations globales non versionnées gardent l'ancienne règle: chemins relatifs depuis la racine du projet. Les configurations personnalisées versionnées peuvent choisir `path_base: config`, `project` ou `workspace`. Un absolu externe est conservé tel quel; un chemin absolu d'un autre OS qui ne peut pas être prouvé comme appartenant au workspace échoue explicitement, il n'est jamais transformé en `/app/C:\...`.
- Les configurations historiques `runs/<run_id>/config.yaml` restent inchangées. Le résolveur remonte jusqu'au `workspace.json`; les artefacts, les empreintes des fichiers YAML, les checksums, les modèles et les prévisions ne sont pas réécrits.
- La queue SQLite passe au schéma 4 pour enregistrer les nouveaux chemins sous forme de références `@workspace/<slug>/...`, sans réécrire les anciennes lignes. Les anciennes valeurs absolues sont interprétées à la lecture; avant de réserver une ancienne tâche en attente, le worker exige une empreinte d'entrée présente et identique. Sans chemin sûr ou empreinte valide, la tâche est conservée mais marquée `interrupted`, jamais relancée avec des entrées différentes. Les ID de tâche restent inchangés. Les nouveaux états JSON des jobs de workspace stockent eux aussi une référence workspace; les champs de configuration des anciens états JSON sont archivistiques, audités mais non réécrits.
- Le migrateur ne modifie que `pipeline.yaml`. Il audite les configurations historiques, les chaînes de chemin dans JSON, les marqueurs de chemins dans les fichiers sérialisés, ainsi que les formes et états de la queue SQLite. Chaque application crée une copie exacte et un manifeste SHA-256 avant écriture atomique. Il refuse une migration pendant qu'un verrou de workspace, le dispatcher, ou une tâche `queued/claimed/running/cancelling` est actif. Aucun modèle, run, historique ou ligne SQLite n'est supprimé ni altéré.

### Audit et usage du migrateur

Depuis la racine du dépôt, la commande est en lecture seule par défaut. Elle produit un rapport par workspace, compte les configurations historiques lisibles, les champs JSON avec chemins absolus, les artefacts sérialisés et les références SQLite; elle distingue les chemins externes et les valeurs ambiguës.

```powershell
py -m src.workspace.migrate_paths --dry-run
py -m src.workspace.migrate_paths --dry-run --workspace richard
```

Un champ relatif non standard ou ambigu est laissé intact et signalé; ne forcez pas sa migration. Les chemins absolus externes restent externes. Après sauvegarde, arrêt des services et résolution de toute tâche active, l'application explicite est:

```powershell
py -m src.workspace.migrate_paths --apply
```

La sauvegarde de chaque `pipeline.yaml` et son manifeste sont placés dans `workspaces/.portability-backups/<slug>/<horodatage>/`. Pour annuler une migration, utilisez le chemin de `manifest.json` retourné par `--apply`:

```powershell
py -m src.workspace.migrate_paths --rollback .\workspaces\.portability-backups\richard\<horodatage>\manifest.json
```

Le rollback refuse de remplacer une configuration qui a été modifiée depuis la migration. Il restaure les octets originaux et ne touche ni aux configurations de runs ni aux modèles. La queue n'est pas modifiée par le migrateur; les références historiques y restent traçables.

### Recette PowerShell locale — Docker Desktop

Exécuter les commandes dans PowerShell, depuis la racine du clone. Remplacer les slugs si le rapport affiche des noms différents. Si `py` n'a pas PyYAML, installer ce prérequis une fois avec `py -m pip install PyYAML`.

**1. Vérifier que la file est vide, arrêter les services et sauvegarder les espaces, modèles et rapports**

Avant l'arrêt, laisser finir les jobs `claimed/running` et terminer ou annuler les jobs `queued` depuis l'interface. Puis exécuter:

```powershell
$ErrorActionPreference = 'Stop'
$env:WORKSPACES_DIR = Join-Path (Get-Location).Path 'workspaces'
$env:HORIZON_PERSISTENT_QUEUE = '1'
$env:HORIZON_MAX_WORKERS = '2'
docker compose --profile queue stop app training-worker
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$backup = Join-Path (Split-Path (Get-Location).Path -Parent) "Prediction_de_vente-backup-$stamp"
New-Item -ItemType Directory -Path $backup | Out-Null
foreach ($name in @('workspaces', 'models', 'reports')) {
  if (Test-Path ".\$name") {
    robocopy ".\$name" (Join-Path $backup $name) /E /COPY:DAT /R:2 /W:2 /XJ
    if ($LASTEXITCODE -ge 8) { throw "Échec de sauvegarde de $name (robocopy=$LASTEXITCODE)" }
  }
}
"Sauvegarde: $backup"
```

Ne déplacez pas le dossier `workspaces` pendant qu'un worker tourne. La copie inclut la base SQLite persistante et les fichiers cachés.

**2. Récupérer la correction sur la branche demandée**

```powershell
git switch refactor/horizon-security
git pull --ff-only origin refactor/horizon-security
```

**3. Vérifier les anciennes configurations sans rien modifier**

```powershell
py -m src.workspace.migrate_paths --dry-run
```

Vérifier que `boss`, `favorita-equateur`, `richard` et `teeka-sarl` apparaissent et que les chemins de données/runs sont classés comme workspace. Ne pas poursuivre si le rapport signale `ambiguous`, `refused`, des erreurs de configurations historiques ou une tâche active. Si le dry-run refuse à cause de la file, redémarrer temporairement API/worker, terminer les tâches réservées/en cours et annuler les tâches `queued` dans l'interface; arrêter ensuite les services et refaire le dry-run.

**4. Exécuter la migration seulement si le dry-run propose des changements**

```powershell
py -m src.workspace.migrate_paths --apply
```

Conserver le chemin du manifeste affiché. Les fichiers historiques `runs/*/config.yaml` ne sont volontairement pas réécrits.

**5. Reconstruire les images après récupération/migration**

```powershell
docker compose --profile queue build --pull app training-worker
```

**6. Redémarrer API et worker, puis contrôler leur état**

```powershell
$env:HORIZON_PERSISTENT_QUEUE = '1'
$env:HORIZON_MAX_WORKERS = '2'
docker compose --profile queue up -d app training-worker
docker compose ps
docker compose logs --tail 100 app training-worker
```

Les deux services doivent être `running`/`healthy`. Ne démarrez pas un second worker avant d'avoir vérifié le worker déclaré par Compose.

**7. Vérifier la lecture des anciens modèles et des prévisions**

```powershell
$spaces = @('boss', 'favorita-equateur', 'richard', 'teeka-sarl')
foreach ($space in $spaces) {
  $result = Invoke-RestMethod -Uri "http://localhost:8000/api/spaces/$space/forecasts?horizon=7"
  if (-not $result) { throw "Aucune prévision renvoyée pour $space" }
  "$space : prévisions historiques accessibles"
}
```

`Invoke-RestMethod` doit réussir pour chaque espace; une réponse HTTP 404/409 ou une erreur de fichier indique un blocage à examiner avant entraînement. Cette requête lit le modèle existant et ne lance pas d'entraînement.

**8. Tester deux entraînements concurrents**

```powershell
$spaces = @('boss', 'richard')
$submitted = foreach ($space in $spaces) {
  $response = Invoke-RestMethod -Method Post -Uri "http://localhost:8000/api/spaces/$space/train"
  [pscustomobject]@{ space = $space; id = $response.id }
}
if (@($submitted.id | Select-Object -Unique).Count -ne 2) { throw 'Les deux jobs doivent avoir des ID distincts.' }
$deadline = (Get-Date).AddHours(4)
$peakRunning = 0
$terminal = @('done', 'failed', 'cancelled', 'interrupted')
do {
  $statuses = foreach ($item in $submitted) {
    $status = Invoke-RestMethod -Uri "http://localhost:8000/api/spaces/$($item.space)/job"
    [pscustomobject]@{ space = $item.space; id = $status.id; state = $status.state; step = $status.step }
  }
  $running = @($statuses | Where-Object state -eq 'running').Count
  if ($running -gt $peakRunning) { $peakRunning = $running }
  $finished = @($statuses | Where-Object { $_.state -in $terminal }).Count -eq $submitted.Count
  if (-not $finished) { Start-Sleep -Seconds 2 }
} while (-not $finished -and (Get-Date) -lt $deadline)
$statuses | Format-Table -AutoSize
if (-not $finished) { throw 'Délai dépassé; consulter docker compose logs training-worker.' }
if (@($statuses | Where-Object state -ne 'done').Count -gt 0) { throw 'Au moins un entraînement a échoué ou a été interrompu.' }
if ($peakRunning -lt 2) { throw "Aucun chevauchement de deux jobs observé (pic=$peakRunning); vérifier HORIZON_MAX_WORKERS et les logs." }
"Deux entraînements terminés; pic de jobs running observé: $peakRunning"
```

Cette dernière vérification utilise les historiques réels; elle n'efface aucun ancien run. En cas de rollback applicatif, arrêter d'abord `app` et `training-worker`, puis passer le manifeste précis à `--rollback` et reconstruire/redémarrer les images de la même façon.

### Validation de cet addendum

- Suite complète finale, `.venv/bin/python -m pytest -o addopts= -q`: **263 passed, 18 warnings in 207.25s**. Les avertissements sont des dépréciations/futures warnings des dépendances et de Pandas, pas des échecs.
- Tests ciblés de résolution et de queue, `.venv/bin/python -m pytest -o addopts= -q tests/integration/test_web_api.py::test_persistent_training_status_cancel_and_mutation_guard tests/unit/test_config_paths.py tests/unit/test_training_queue.py`: **33 passed, 3 warnings in 25.62s**.
- `.venv/bin/python -m compileall -q src tests` et `git diff --check`: réussis.
- Le lint des fichiers modifiés hors `jobs.py` est propre avec `flake8 --extend-ignore E501`. Sur `jobs.py`, flake8 signale trois erreurs d'indentation E127/E128 dans des lignes préexistantes; elles sont également présentes dans `HEAD` et restent hors de ce correctif ciblé.
- Une première exécution complète avait donné 262 réussites et un échec dans le test utilisant une base de queue hors de la racine des workspaces. Le résolveur de chemins de queue a été corrigé pour ne remapper une ancienne référence que si le workspace cible existe sous cette racine; le test ciblé puis la suite complète finale passent.
- La validation réelle sous Windows/Docker Desktop, sur les workspaces et modèles de Richard, reste à exécuter localement avec la recette PowerShell ci-dessus. Le sandbox Linux n'a pas accès à ces données ni à la machine Docker Desktop; aucune migration réelle n'y a été appliquée.
