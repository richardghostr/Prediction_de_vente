# Horizon — Handoff du module entraînement et concurrence

> **État courant consolidé — 19 décembre 2026.** Ce document est conservé comme historique ; ses constats décrivent l'état à sa date. L'état courant de chaque réserve (module 02 compris : image Docker non root `USER 1000:1000`, MODEL-CONFIG résolu par ING-06, PR #16 et #19 fusionnées) est tenu dans [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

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

## Rapport intermédiaire — consolidation du module (15 décembre 2026)

Ce rapport actualise la baseline ci-dessus. Le périmètre est limité à l'ordonnancement et au cycle de vie des entraînements; les fonctions métier de prévision, d'ingestion générale et d'authentification globale n'ont pas été refondues.

### État livré

- Hors Compose, le mode historique reste le défaut pour préserver les scripts locaux. Le Compose standard active le mode persistant et son worker par défaut; le retour arrière reste documenté.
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

## Addendum — portabilité et validation intermédiaire (15 décembre 2026)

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
| Windows / capacité des slots | Validé sur runner Windows natif | Le workflow `windows-training` a exécuté la recette sur Windows Server 2025 / Python 3.11.9 : **11 passed, 2 warnings en 31.47 s**. Elle couvre les modes historique et persistant, l'acquisition par le worker, la contention, les crashes/abandons, l'annulation et l'E2E synthétique. | L'exécution n'utilise pas Docker Desktop; le runtime Compose reste à valider sur un hôte Docker. |
| Suite complète | Oui | `.venv/bin/python -m pytest -o addopts= -q` — **275 passed, 1 skipped, 18 warnings, 170.45 s** (Python 3.13.17, Linux). Le job Linux GitHub Actions a aussi terminé avec succès sur Python 3.11.18. | Le test ignoré localement est le test de démarrage propre à Windows; il a réussi dans le job Windows natif. Warnings préexistants des dépendances et de Pandas. |

### Qualité, commandes et limites de livraison

- Vérifications passées: `git diff --check`; `.venv/bin/python -m compileall -q src tests`; parse YAML des configurations pipeline, Compose et CI; flake8 bloquant CI (`E9,F63,F7,F82`) sans erreur. La syntaxe de `tests/validate-training-docker.sh` passe avec `bash -n`; l'exécution Docker runtime reste bloquée par l'absence du plugin Compose v2 dans cet environnement.
- Le flake8 standard sur l'ensemble des fichiers concernés reste non nul: nombreuses lignes longues préexistantes (E501), imports/variables historiques dans `web.py` et indentations historiques de `jobs.py`. Ces éléments ne sont pas refactorés dans cette clôture ciblée.
- Résultat E2E signifie véritable entraînement des algorithmes configurés sur données synthétiques, avec sous-processus et artefacts réels; il ne signifie pas validation métier sur les données production.
- Blocages avant toute activation par défaut: exécuter les deux scripts sur des hôtes Docker/Windows réels; refaire une injection de panne par terminaison forcée d'un worker pendant/après publication; décider si le déploiement exige des snapshots complets et empêcher les écritures système de fichiers hors application.
- Limites acceptées de cette branche: file SQLite et verrous OS mono-hôte/local; annulation coopérative; aucun fencing distribué; pas d'authentification/autorisation multi-tenant générale. À la date de ce rapport intermédiaire, le mode persistant était encore opt-in; le Compose standard est passé depuis au mode persistant par défaut.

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

### Recette PowerShell historique — remplacée par l'addendum final

Cette procédure antérieure est conservée pour la traçabilité. Elle ne vérifie pas l'identité d'image/protocole et son démarrage Compose a été remplacé. Utilisez exclusivement la procédure « Recette PowerShell actuelle » ajoutée en fin de document.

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

### Validation de l'addendum de portabilité (état historique, remplacé par les résultats finaux ci-dessous)

Les nombres de tests et limitations de cette section reflètent un run antérieur; ils sont conservés pour la traçabilité et ne décrivent pas le résultat final de la consolidation du 15 décembre.

- Suite complète finale, `.venv/bin/python -m pytest -o addopts= -q`: **263 passed, 18 warnings in 207.25s**. Les avertissements sont des dépréciations/futures warnings des dépendances et de Pandas, pas des échecs.
- Tests ciblés de résolution et de queue, `.venv/bin/python -m pytest -o addopts= -q tests/integration/test_web_api.py::test_persistent_training_status_cancel_and_mutation_guard tests/unit/test_config_paths.py tests/unit/test_training_queue.py`: **33 passed, 3 warnings in 25.62s**.
- `.venv/bin/python -m compileall -q src tests` et `git diff --check`: réussis.
- Le lint des fichiers modifiés hors `jobs.py` est propre avec `flake8 --extend-ignore E501`. Sur `jobs.py`, flake8 signale trois erreurs d'indentation E127/E128 dans des lignes préexistantes; elles sont également présentes dans `HEAD` et restent hors de ce correctif ciblé.
- Une première exécution complète avait donné 262 réussites et un échec dans le test utilisant une base de queue hors de la racine des workspaces. Le résolveur de chemins de queue a été corrigé pour ne remapper une ancienne référence que si le workspace cible existe sous cette racine; le test ciblé puis la suite complète finale passent.
- La validation Windows/Docker Desktop de la version courante n'est pas exécutée dans ce sandbox Linux. La recette ci-dessous teste les environnements requis sans modifier les vrais workspaces dans ses tests synthétiques.

## Addendum — consolidation finale du module 01 (15 décembre 2026)

### Résumé technique

L'audit a confirmé que `queue_worker.execute_training` ne traitait pas explicitement l'état JSON `cancelled`; il attendait jusqu'à l'expiration du heartbeat et la disparition du PID. À l'inverse, un état `done` pouvait être observé avant la sortie effective du processus. Les deux comportements risquaient de conserver ou de libérer prématurément un slot. `jobs.start_job_with_process` remet maintenant au dispatcher le handle `Popen`; l'adaptateur attend la fin de ce processus puis lit son état terminal. La capacité du pool/future reste donc réservée pendant le nettoyage final du worker, sans tuer un PID ni prétendre interrompre une opération native instantanément.

La configuration Compose avait deux environnements `app` divergents (valeur par défaut `HORIZON_PERSISTENT_QUEUE=0`) et `training-worker` imposait `1`; l'healthcheck API ne vérifiait que l'ouverture TCP. Les trois services applicatifs utilisent désormais le même tag/image/build, construit une seule fois via `docker compose build app`. `app` et `training-worker` partagent le mode persistant (`1`) et les paramètres de file; le `trainer` ponctuel, sur cette même image, garde explicitement le mode historique `0`. Python hors Docker conserve son défaut historique `0`.

Le build Docker possède une empreinte des sources, dépendances installées et paquets système, combinée au commit configuré dans `HORIZON_BUILD_ID`. Le dispatcher enregistre son protocole, cette identité et son mode dans le schéma SQLite 5 (migration additive). Le protocole de job est maintenant 3; la récupération reste autorisée pour les réservations fenced protocoles 2 et 3. Un worker ancien sans métadonnées, un protocole différent, une identité de build différente ou un mode incohérent rend l'API et le worker not-ready.

`/health/live` mesure la liveness. `/health/ready` vérifie les paramètres, la file, la présence du dispatcher et sa compatibilité; les deux probes ne renvoient ni chemins, ni données métier, ni secrets et restent accessibles au healthcheck Docker même si l'accès opérateur est activé. Cette modification n'implémente pas l'authentification multi-tenant du module 02.

Les paramètres persistants et numériques sont validés au démarrage : mode `0|1`, workers `1–64`, file `1–10 000`, threads `1–64`, rétention file `100–100 000`, rétention jobs `1–10 000`, timeout `0–31 536 000` secondes et logs `65 536–104 857 600` octets. `.env.example` fournit les valeurs sûres sans secret; `.env` et `.env.*` restent ignorés par Git.

### Recette manuelle communiquée par le propriétaire

Ces résultats concernent la recette locale Windows avec Docker Desktop, services `app` et `training-worker`, file SQLite persistante et capacité configurée à deux workers. Ils ont été rapportés par le propriétaire avant cette consolidation; l'agent ne les a pas réexécutés dans le sandbox Linux.

| Scénario manuel | Résultat rapporté |
|---|---|
| Consultation des anciens modèles | Validé |
| Entraînement classique | Validé |
| Deux entraînements simultanés | Validé |
| File d'attente | Validé |
| Protection contre les doublons | Validé |
| Annulation en attente | Validé |
| Annulation en cours | Validé |
| Protection des données | Validé |
| Persistance après redémarrage | Validé |
| Complément : nouvel entraînement après annulation | Validé |

Le propriétaire a également rapporté un entraînement réel passé de `running` à `cancelling`, puis `cancelled` sans publication, suivi d'une nouvelle tâche acceptée. Cette preuve confirme la reprise fonctionnelle, mais ne démontre pas à elle seule la libération immédiate d'un slot; le test déterministe ajouté couvre ce point avec un sous-processus contrôlé et une capacité de deux.

### Fichiers et tests de non-régression

- Cycle process/slot : `src/workspace/jobs.py`, `src/workspace/queue_worker.py`, `tests/unit/test_training_dispatcher.py`.
- Protocole, identité et migration SQLite : `src/workspace/runtime.py`, `src/workspace/queue.py`, `tests/unit/test_training_queue.py`.
- Configuration et probes : `src/workspace/resources.py`, `src/serve/api.py`, `src/serve/access.py`, `tests/integration/test_web_api.py`, `tests/unit/test_operator_access.py`.
- Image et démarrage cohérents : `Dockerfile`, `docker-compose.yml`, `.env.example`, `tests/validate-training-docker.sh`.
- Recette Windows et CI de la branche : `tests/validate-training-windows.ps1`, `.github/workflows/ci.yml`.
- Une migration de plusieurs workspaces peut échouer après certaines conversions. `migrate_paths --apply` conserve maintenant les résultats/manifeste déjà créés dans sa sortie `partial`, afin qu'un rollback soit traçable.

La régression de capacité utilise trois demandes, un pool de deux slots et de vrais sous-processus contrôlés : une tâche est enregistrée `cancelled` avant la sortie du processus, la troisième reste en file, puis démarre dès que le processus s'est effectivement terminé. L'E2E `test_training_queue_e2e.py` continue de traverser l'API, SQLite, dispatcher, sous-processus et pipeline ML synthétique.

### Recette PowerShell actuelle — Windows + Docker Desktop

Cette procédure remplace la recette historique plus haut. Exécuter depuis PowerShell à la racine du dépôt, avec Python et les dépendances du projet disponibles. Elle ne supprime ni volume ni base; la sauvegarde est créée hors du clone. Ne lancer aucune nouvelle soumission pendant la fenêtre de maintenance.

**1. Mettre à jour la branche et valider le Compose résolu**

```powershell
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path '.').Path
if (-not (Test-Path (Join-Path $Root 'docker-compose.yml'))) { throw 'Placez-vous à la racine du dépôt.' }
$Branch = (git branch --show-current).Trim()
if ($Branch -ne 'refactor/horizon-security') { throw "Branche inattendue: $Branch" }
if (git status --porcelain) { throw 'Committez ou mettez à l’abri les changements locaux avant la mise à jour.' }
$PreviousRevision = (git rev-parse HEAD).Trim()
git pull --ff-only origin refactor/horizon-security
if ($LASTEXITCODE -ne 0) { throw 'La mise à jour fast-forward a échoué.' }
$env:HORIZON_BUILD_ID = (git rev-parse --short HEAD).Trim()
$env:WORKSPACES_DIR = Join-Path $Root 'workspaces'
$env:HORIZON_PERSISTENT_QUEUE = '1'
$env:HORIZON_MAX_WORKERS = '2'
$env:HORIZON_MAX_QUEUE_LENGTH = '100'
$env:HORIZON_NUMERIC_THREADS = '1'
if (-not (Test-Path '.env')) { Copy-Item '.env.example' '.env' }
docker compose version
if ($LASTEXITCODE -ne 0) { throw 'Docker Compose v2 est requis.' }
docker info *> $null
if ($LASTEXITCODE -ne 0) { throw 'Le moteur Docker Desktop doit être démarré.' }
$ComposeJson = docker compose config --format json
if ($LASTEXITCODE -ne 0) { throw 'docker compose config a refusé la configuration.' }
$ComposeConfig = ($ComposeJson -join "`n") | ConvertFrom-Json
if ($ComposeConfig.services.app.image -ne $ComposeConfig.services.training-worker.image) { throw 'Les services n’utilisent pas la même image.' }
if ($ComposeConfig.services.app.environment.HORIZON_PERSISTENT_QUEUE -ne '1' -or $ComposeConfig.services.training-worker.environment.HORIZON_PERSISTENT_QUEUE -ne '1') { throw 'Le mode persistant diffère entre API et worker.' }
if ($ComposeConfig.services.trainer.environment.HORIZON_PERSISTENT_QUEUE -ne '0') { throw 'Le trainer ponctuel doit rester en mode historique.' }
```

**2. Vérifier la file, arrêter l'admission, drainer et sauvegarder**

Le premier contrôle refuse l'opération si une tâche est active. Après l'arrêt de l'API, le worker continue à drainer une éventuelle demande arrivée pendant la transition; il n'est arrêté qu'après retour à zéro.

```powershell
$Python = Join-Path $Root '.venv\Scripts\python.exe'
if (-not (Test-Path $Python)) { $Python = 'py' }
$env:HORIZON_QUEUE_DB = Join-Path $Root 'workspaces\.training-queue.sqlite'
$QueueReader = @'
import json, os, sqlite3
from pathlib import Path
path = Path(os.environ['HORIZON_QUEUE_DB'])
if not path.is_file():
    print('[]')
else:
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=15) as db:
        exists = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='training_queue'").fetchone()
        rows = db.execute("SELECT id,state FROM training_queue WHERE state IN ('queued','claimed','running','cancelling')").fetchall() if exists else []
    print(json.dumps([{'id': job_id, 'state': state} for job_id, state in rows]))
'@
function Get-ActiveTrainingJobs {
    $Raw = $QueueReader | & $Python -
    if ($LASTEXITCODE -ne 0) { throw 'Impossible de lire la file SQLite en lecture seule.' }
    $Parsed = ConvertFrom-Json -InputObject ($Raw -join "`n")
    if ($null -eq $Parsed) { return @() }
    return @($Parsed)
}
$Active = @(Get-ActiveTrainingJobs)
if ($Active.Count -gt 0) { $Active | Format-Table; throw 'Terminez ou annulez les tâches dans l’interface, puis relancez la procédure.' }
Remove-Item Env:HORIZON_QUEUE_DB -ErrorAction SilentlyContinue
docker compose stop app
if ($LASTEXITCODE -ne 0) { throw 'Impossible d’arrêter l’API proprement.' }
$DrainDeadline = (Get-Date).AddHours(4)
do {
    $env:HORIZON_QUEUE_DB = Join-Path $Root 'workspaces\.training-queue.sqlite'
    $Active = @(Get-ActiveTrainingJobs)
    Remove-Item Env:HORIZON_QUEUE_DB -ErrorAction SilentlyContinue
    if ($Active.Count -eq 0) { break }
    $Active | Format-Table
    Start-Sleep -Seconds 5
} while ((Get-Date) -lt $DrainDeadline)
if ($Active.Count -gt 0) { docker compose start app; throw 'La file ne s’est pas vidée; API réouverte, examiner les tâches avant de réessayer.' }
docker compose stop training-worker
if ($LASTEXITCODE -ne 0) { docker compose start app; throw 'Impossible d’arrêter le worker proprement.' }
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$Backup = Join-Path (Split-Path $Root -Parent) "Prediction_de_vente-backup-$Stamp"
New-Item -ItemType Directory -Path $Backup | Out-Null
Set-Content -Path (Join-Path $Backup 'previous-commit.txt') -Value $PreviousRevision
Copy-Item (Join-Path $Root 'docker-compose.yml') (Join-Path $Backup 'docker-compose.yml')
foreach ($Name in @('workspaces','models','reports')) {
    $Source = Join-Path $Root $Name
    if (Test-Path $Source) {
        robocopy $Source (Join-Path $Backup $Name) /E /COPY:DAT /R:2 /W:2 /XJ
        if ($LASTEXITCODE -ge 8) { throw "Sauvegarde incomplète de $Name (robocopy=$LASTEXITCODE)." }
    }
}
"Sauvegarde terminée: $Backup"
```

**3. Auditer puis, si nécessaire, appliquer la migration de chemins**

Le dry-run est en lecture seule. Toute entrée `ambiguous`, erreur de config historique ou tâche active bloque la suite. La migration ne réécrit que `pipeline.yaml`; le manifeste fournit le rollback exact.

```powershell
$DryRunText = & $Python -m src.workspace.migrate_paths --dry-run
$DryRunExit = $LASTEXITCODE
$DryRunText | Set-Content -Path (Join-Path $Backup 'path-migration-dry-run.json')
$DryRun = ConvertFrom-Json -InputObject ($DryRunText -join "`n")
if ($DryRunExit -ne 0 -or $DryRun.status -ne 'ok') { throw 'Dry-run refusé; aucune migration à appliquer.' }
$Blocked = @($DryRun.results | Where-Object {
    $_.status -eq 'ambiguous' -or $_.active_queue_jobs -or $_.historical_run_config_errors
})
if ($Blocked.Count -gt 0) { docker compose start app training-worker; $Blocked | Format-List; throw 'Résoudre les ambiguïtés avant de continuer.' }
$Ready = @($DryRun.results | Where-Object { $_.status -eq 'ready' })
if ($Ready.Count -gt 0) {
    $Confirm = Read-Host 'Le dry-run propose des changements. Tapez APPLY après examen pour migrer'
    if ($Confirm -ne 'APPLY') { docker compose start app training-worker; throw 'Migration annulée; services redémarrés sans changement de config.' }
    $ApplyText = & $Python -m src.workspace.migrate_paths --apply
    $ApplyExit = $LASTEXITCODE
    $ApplyText | Set-Content -Path (Join-Path $Backup 'path-migration-apply.json')
    $ApplyReport = ConvertFrom-Json -InputObject ($ApplyText -join "`n")
    $Manifests = @($ApplyReport.results | Where-Object { $_.backup_manifest } | ForEach-Object { $_.backup_manifest })
    if ($Manifests.Count -gt 0) { $Manifests | Set-Content -Path (Join-Path $Backup 'migration-manifests.txt') }
    if ($ApplyExit -ne 0 -or $ApplyReport.status -ne 'ok') { throw 'Migration partielle/refusée; les manifestes sont conservés dans la sauvegarde.' }
}
```

**4. Construire une seule image, recréer les services et vérifier la compatibilité**

```powershell
docker compose build app
if ($LASTEXITCODE -ne 0) { throw 'Construction de l’image commune échouée; les services restent arrêtés.' }
docker compose up -d --force-recreate app training-worker
if ($LASTEXITCODE -ne 0) { throw 'Recréation des services échouée.' }
$AppId = (docker compose ps -q app).Trim()
$WorkerId = (docker compose ps -q training-worker).Trim()
if (-not $AppId -or -not $WorkerId) { throw 'Un conteneur applicatif est absent.' }
$AppImage = (docker inspect --format '{{.Image}}' $AppId).Trim()
$WorkerImage = (docker inspect --format '{{.Image}}' $WorkerId).Trim()
if ($AppImage -ne $WorkerImage) { throw 'API et worker ne partagent pas le même artefact image.' }
$Deadline = (Get-Date).AddMinutes(5)
do {
    $AppHealth = (docker inspect --format '{{.State.Health.Status}}' $AppId).Trim()
    $WorkerHealth = (docker inspect --format '{{.State.Health.Status}}' $WorkerId).Trim()
    if ($AppHealth -eq 'healthy' -and $WorkerHealth -eq 'healthy') { break }
    Start-Sleep -Seconds 2
} while ((Get-Date) -lt $Deadline)
if ($AppHealth -ne 'healthy' -or $WorkerHealth -ne 'healthy') { docker compose ps; docker compose logs --tail 100 app training-worker; throw 'Healthcheck non healthy.' }
$Ready = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health/ready' -TimeoutSec 5
if ($Ready.status -ne 'ready' -or $Ready.training_mode -ne 'persistent' -or -not $Ready.dispatcher.ready) { throw 'L’API n’est pas prête pour les entraînements.' }
if ($Ready.build_id -ne $Ready.dispatcher.build_id -or $Ready.worker_protocol -ne $Ready.dispatcher.protocol) { throw 'Identité ou protocole API/worker incohérent.' }
docker compose ps
docker compose logs --tail 100 app training-worker
```

**5. Tester annulation, capacité, crash et pipeline synthétique**

Le script utilise un workspace temporaire et des données synthétiques; il ne lance pas d'entraînement sur les données métier et ne modifie pas `workspaces`, `models` ou `reports` du propriétaire.

```powershell
& (Join-Path $Root 'tests\validate-training-windows.ps1')
if (-not $?) { throw 'La recette Windows de verrous, annulation/capacité et E2E synthétique a échoué.' }
```

Le script couvre les verrous Windows, l'acquisition directe du mutex par le worker (sans transfert depuis le parent), le backpressure, les arrêts de processus, la libération après annulation, la récupération du dispatcher et un E2E API → SQLite → workers → registre sur données synthétiques. Le run GitHub final a passé les 10 tests avec un avertissement. Pour le runtime Docker, exécuter également `bash tests/validate-training-docker.sh` depuis un shell Bash avec Docker Compose v2 actif.

**Rollback**

- Pour annuler une migration `pipeline.yaml`, arrêter les deux services, lire un chemin du fichier `migration-manifests.txt`, puis lancer `& $Python -m src.workspace.migrate_paths --rollback '<chemin-manifest.json>'`. Le migrateur refuse le rollback si cette configuration a changé depuis la migration.
- Le schéma SQLite 5 n'altère ni les jobs, ni leurs IDs, ni les modèles; ses colonnes de diagnostic sont additives. Ne supprimez pas la base, ne restaurez pas une vieille copie par-dessus de nouveaux jobs et ne modifiez pas `PRAGMA user_version`.
- Pour revenir au code précédent enregistré dans `previous-commit.txt`, drainer et arrêter les deux services, puis reconstruire les deux services depuis cette révision (qui contient déjà la portabilité `@workspace`): `git switch --detach <revision>`; régler `HORIZON_BUILD_ID` sur ce commit; `docker compose --profile queue build app training-worker`; `docker compose --profile queue up -d --force-recreate app training-worker`. Cette opération revient à cette révision et laisse le checkout détaché; ne l'effectuer qu'après vérification qu'aucune tâche n'est active.

### Références techniques consultées

- [Docker Compose — services](https://docs.docker.com/compose/compose-file/05-services/) : un même `image` nomme l'artefact des services; healthchecks et profils sont des attributs de service. Compose ne garantit pas que des conteneurs déjà créés soient recréés après une construction, d'où `--force-recreate`.
- [Python `subprocess.Popen.wait`](https://docs.python.org/3/library/subprocess.html#subprocess.Popen.wait) : `poll()` observe la fin et `wait()` récupère le processus; le dispatcher conserve le handle parent pour ne pas réattribuer un slot sur un simple état JSON.
- [SQLite WAL](https://www.sqlite.org/wal.html) : les processus doivent être sur le même hôte; WAL et ses fichiers associés font partie du stockage persistant. Cette file reste mono-hôte et le backup est effectué services arrêtés.
- [FastAPI Lifespan](https://fastapi.tiangolo.com/advanced/events/) : validation des paramètres et ouverture/migration de la file avant le service des requêtes, sans charger un modèle dans le healthcheck.

### Validation finale réellement exécutée dans cette session

| Vérification | Résultat | Environnement / limite |
|---|---|---|
| Suite complète `HORIZON_WARMUP=0 .venv/bin/python -m pytest -o addopts= -q` | **270 passed, 0 failed, 0 skipped; 18 warnings; 166.50 s** | Linux, Python 3.13.17; inclut les tests unitaires, intégration API/queue et E2E ML synthétique. |
| `.venv/bin/python -m compileall -q src tests` | Réussi | Linux, sans modifier les données métier. |
| `git diff --check` | Réussi | Pas d'erreur de whitespace dans les modifications suivies. |
| `bash -n tests/validate-training-docker.sh` | Réussi | Vérification syntaxique seulement; ne remplace pas Docker Compose runtime. |
| `docker --version` | Docker CLI 29.10.1 disponible | Le daemon `/var/run/docker.sock` est absent. |
| `docker compose version` | Non disponible | Plugin Compose v2 absent; pas de config/build/healthcheck Docker réel. |
| PowerShell local | Non disponible | La recette a réussi dans GitHub Actions sur Windows Server 2025; le sandbox local est Linux. |

Les 18 avertissements Python sont issus des dépendances et de conversions/parsing existants : dépréciation Starlette/httpx, argument LightGBM `eval_set`, dtype pandas et inférence de format de dates. Ils n'ont pas fait échouer la suite. Un test Windows-only est ignoré sur Linux et exécuté par le workflow Windows natif.

### Verdict de clôture

**Module 01 consolidé avec réserves documentées.** Le cycle de vie est validé par la suite Linux complète et par le job Windows natif, dont l'E2E utilise de vrais sous-processus et un pipeline ML synthétique. Le runtime Docker/Compose et les healthchecks de conteneurs réels restent à vérifier sur un hôte Docker Desktop. La recette manuelle du propriétaire demeure un résultat rapporté, non une nouvelle exécution ici. Aucune migration de données réelle n'a été appliquée; le module 02 n'a pas commencé.

## Addendum — clôture du correctif de capacité Windows (15 décembre 2026)

### État communiqué par le propriétaire

La révision `42ade74` a été testée sur sa machine Windows avec Docker Desktop. Le propriétaire rapporte que les sauvegardes des workspaces, modèles et rapports, la construction de `horizon-runtime:local`, la recréation de `app` et `training-worker`, les deux états `healthy`, l'identité SHA-256 des images, `/health/live` (`status: ok`), `/health/ready` (`status: ready`), le mode persistant, `queue_schema=5`, `worker_protocol=3`, les quatre indicateurs `dispatcher` à `true`, `reason=null` et l'identité des builds API/worker ont tous réussi. Ces observations demeurent rapportées par le propriétaire; elles ne sont pas présentées comme une nouvelle exécution de Docker Desktop.

### Cause racine

Le verrou de région CRT (`msvcrt.locking`) ne transmet pas sa propriété au processus enfant par simple héritage du handle. Le premier remplacement par mutex nommé n'était pas suffisant : un mutex Win32 appartient au thread qui l'acquiert. Le parent détenait donc le mutex, démarrait l'enfant, puis devait appeler `ReleaseMutex`; si l'enfant n'était pas encore dans `WaitForSingleObject`, un autre parent pouvait acquérir le slot avant lui. L'enfant attendait ensuite le mutex, créant précisément une fenêtre de transfert et une compétition que l'ancien test à temporisation ne détectait pas de façon déterministe.

### Correctif et garanties

Le parent fait uniquement un contrôle d'admission temporaire (`_worker_slot`), puis le relâche avant `Popen`; il ne passe aucun handle de mutex ni ne prétend transférer une réservation. Chaque worker Windows ouvre le mutex nommé du slot et l'acquiert lui-même, sur son thread principal, avant d'entrer dans le pipeline. Cette acquisition worker est la frontière d'exclusion faisant autorité : un processus qui perd la compétition attend le slot et ne lance pas d'entraînement tant qu'il ne le détient pas.

- Les slots sont des mutex noyau `Local\HorizonWorkerSlot-<32 premiers caractères hex du SHA-256 de WORKSPACES_DIR/.worker-slots résolu et normalisé>-<index>`, ce qui isole les installations dont les racines de workspaces diffèrent.
- `WAIT_ABANDONED` est traité comme une acquisition réussie. Le mutex ne protège que la capacité, sans état applicatif à réparer; un crash du worker rend donc le slot récupérable par le prochain waiter.
- Les contextes `with` libèrent et ferment le mutex après succès, annulation coopérative ou exception. Un échec de `Popen` intervient après le contrôle temporaire et conserve l'état JSON `failed`, sans slot parent à nettoyer.
- Le mode historique et la file persistante passent par le même `run_job` et la même acquisition worker. Le chemin POSIX (`flock` et handle hérité) n'a pas été modifié; Linux/Docker conserve ainsi son protocole existant.

### Tests déterministes et résultats réels

Les tests ajoutés ou renforcés synchronisent les processus par événements/fichiers, sans `sleep` utilisé comme preuve de propriété : capacité atteinte simultanément à 2 avec cinq processus concurrents; acquisition du slot par un worker démarré alors qu'un autre le détient; contrôle d'admission relâché avant `Popen`; échec de démarrage; isolation de deux installations; crash du détenteur et du lanceur; récupération d'un mutex abandonné; annulation/fin effective du processus et E2E API → SQLite → dispatcher → worker → registre synthétique.

- Linux local, Python 3.13.17 : `.venv/bin/python -m pytest -o addopts= -q` — **275 passed, 1 skipped, 18 warnings, 170.45 s**. `compileall`, flake8 CI, parse YAML et `git diff --check` ont réussi.
- GitHub Actions sur le commit `516b8a890a561a5564568647ff510cf2627c376b` : le run push `49553793284` a réussi sur Linux (Python 3.11.18, lint bloquant et suite complète) et Windows (Windows Server 2025 / Python 3.11.9, **11 passed, 2 warnings**). Le run pull request `49553808189` a également réussi.
- Le premier run Windows a d'abord buté sur le lock Linux `requirements.lock` (`nvidia-nccl-cu12` sans distribution Windows); le second sur le lanceur `py` qui choisissait Python 3.15 sans `pytest`. Le job Windows utilise maintenant `requirements.txt` portable et le `python` sélectionné par `setup-python`. Le script ajoute aussi le test `test_job_completed_and_run_is_isolated` pour exercer explicitement le mode historique sur Windows; les deux modes sont maintenant vérifiés.

### CI/CD, commits et liens

La CI GitHub ne lance que des tests Linux et Windows. Le projet Vercel annonce `main` comme branche de production; les pushes de cette intervention sont restés sur `refactor/horizon-security` et n'ont pas ciblé la production. Vercel a créé une Preview automatique (`target: preview`) qui est en erreur; aucun déploiement Production n'a été lancé. L'état de Preview est distinct des tests GitHub réussis et reste hors du correctif du module 01.

- Workflow : [CI](https://github.com/richardghostr/Prediction_de_vente/actions/workflows/ci.yml)
- Résultat final du push sur le commit de code : [run 49553793284](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49553793284)
- Résultat final du pull request sur le commit de code : [run 49553808189](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49553808189)
- Correctif du mutex et tests : `05fc96beebfa3cc7bc05bc05b1dce06be33c7a3c`
- Dépendances compatibles Windows dans la CI : `fd2abd00a9e2bbcf8d79a6524055ba19ff3a3272`
- Sélection du Python `setup-python` dans PowerShell : `162c71d23d8775a3c6669a865da6aefa12f086c6`
- Couverture Windows explicite du mode historique : `516b8a890a561a5564568647ff510cf2627c376b`

### Commandes exactes de validation locale

Depuis la racine du dépôt, avec l'environnement virtuel activé :

```bash
.venv/bin/python -m pytest -o addopts= -q
.venv/bin/python -m compileall -q src tests
.venv/bin/flake8 src tests --count --select=E9,F63,F7,F82 --show-source --statistics
.venv/bin/python -c 'import yaml; from pathlib import Path; files=[Path("configs/pipeline.yaml"),Path("docker-compose.yml"),Path(".github/workflows/ci.yml")]; [yaml.safe_load(p.read_text(encoding="utf-8")) for p in files]; print("YAML parse OK:", ", ".join(map(str, files)))'
git diff --check
```

Sur Windows avec Python et les dépendances installés : `pwsh -File tests/validate-training-windows.ps1`. Le script est aussi exécuté par le workflow CI Windows. Dans le sandbox de cette livraison, le parse YAML est passé, mais `docker compose version` échoue car le plugin Docker Compose v2 n'est pas installé; la résolution de config, la construction et l'exécution Compose n'ont donc pas été validées ici.

### Limites résiduelles

La capacité est mono-hôte. Le namespace `Local\` exige que l'API et les workers partagent la même session Windows, la même racine `WORKSPACES_DIR` et la même valeur `HORIZON_MAX_WORKERS`. Le contrôle parent est volontairement non liant : deux soumissions concurrentes peuvent chacune le réussir et créer un processus worker qui attend le mutex; cela ne permet pas à plus de `HORIZON_MAX_WORKERS` pipelines d'entrer en exécution, mais ne constitue pas un plafond sur le nombre de processus en attente. L'annulation reste coopérative aux points de contrôle du pipeline. Le runtime Docker/Compose n'a pas été exécuté dans ce sandbox. Aucun entraînement n'a touché les données utilisateur et le module 02 n'a pas commencé.

### Documentation technique

- [Python `msvcrt.locking`](https://docs.python.org/3/library/msvcrt.html#msvcrt.locking) et [Python `subprocess.Popen`](https://docs.python.org/3/library/subprocess.html#popen-constructor) : verrouillage de région et héritage des handles.
- [Microsoft CRT `_locking`](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/locking?view=msvc-170), [`LockFileEx`](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-lockfileex) et [héritage des handles](https://learn.microsoft.com/en-us/windows/win32/procthread/inheritance) : les handles hérités ne transfèrent pas la propriété des verrous de région.
- [Objets mutex](https://learn.microsoft.com/en-us/windows/win32/sync/mutex-objects), [`WaitForSingleObject`](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-waitforsingleobject) et [`ReleaseMutex`](https://learn.microsoft.com/en-us/windows/win32/api/synchapi/nf-synchapi-releasemutex) : propriété par thread, résultat `WAIT_ABANDONED` et libération explicite.

## Addendum — isolation de la recette Windows et désactivation des déploiements Git

### Analyse de la configuration

- `src/workspace/resources.py` lit `HORIZON_PERSISTENT_QUEUE` depuis le processus; sa valeur par défaut applicative est `0`.
- `.env.example` propose `HORIZON_PERSISTENT_QUEUE=1` pour Docker Compose. `docker-compose.yml` interpole cette valeur dans les services; Compose peut donc transmettre le mode persistant aux conteneurs.
- La recette Windows lance directement `python -m pytest`, pas Docker Compose. Aucun appel `load_dotenv`, `dotenv_values` ou `find_dotenv` n'est présent dans le code/les tests consultés. `python-dotenv` apparaît dans `requirements.lock`, mais sa présence comme dépendance ne charge pas spontanément un fichier `.env`.
- `tests/conftest.py` construit les jeux synthétiques sous un répertoire temporaire et fixe `PIPELINE_CONFIG`, `WORKSPACES_DIR` et `HORIZON_WARMUP`; il ne fixe pas le mode persistant. Le premier script Windows ne neutralisait ni ne sauvegardait `HORIZON_PERSISTENT_QUEUE`. C'était le défaut reproductible du script : il laissait le mode de l'environnement appelant gouverner les tests historiques.
- L'origine exacte de l'activation constatée sur la machine du propriétaire n'est pas démontrée. La lecture PowerShell vide rapportée et l'absence de chargement dotenv dans la recette ne permettent pas d'attribuer la valeur à `.env`, au profil PowerShell ou à une autre source d'environnement.

### Correction de la recette

`tests/validate-training-windows.ps1` crée maintenant un environnement propre pour le seul processus pytest enfant : mode historique explicite (`HORIZON_PERSISTENT_QUEUE=0`), workspace unique sous le répertoire temporaire système, limites déterministes, et suppression des variables internes de worker/lease héritées. `HORIZON_QUEUE_DB` est retiré plutôt que pointé vers une base arbitraire : un chemin de base sans `HORIZON_QUEUE_TOKEN` constitue volontairement une lease incomplète et doit rester rejeté par l'application. Les tests persistants établissent leurs propres DB et jetons via leurs fixtures.

Le processus PowerShell appelant n'est pas modifié; cela conserve strictement ses variables absentes, vides ou définies, sans dépendre de la sémantique Windows de réaffectation des valeurs vides. Le bloc `finally` vérifie que les états appelants n'ont pas changé et supprime l'espace temporaire dédié. `tests/conftest.py` supprime également son jeu synthétique de session à la fin de pytest, y compris après un échec.

La CI Windows initialise volontairement `HORIZON_PERSISTENT_QUEUE=1`, lance cette recette, puis contrôle que cette valeur appelante est restée inchangée. `tests/unit/test_training_queue.py::test_training_settings_validate_modes_and_numeric_limits` vérifie les états absent, `0`, `1` et la valeur invalide; les tests existants continuent de couvrir les modes historique et persistant.

### Résultats de validation de cette intervention

- Linux local, Python 3.13.17, `HORIZON_WARMUP=0 .venv/bin/python -m pytest -o addopts= -q` : **275 réussis, 1 ignoré, 18 avertissements, 215,54 s**.
- Test ciblé du mode absent/`0`/`1`, lancé avec `HORIZON_PERSISTENT_QUEUE=1` dans l'environnement parent : **1 réussi**.
- `compileall`, lint bloquant flake8, parse YAML/JSON Vercel et `git diff --check` : réussis.
- CI pour `3e7b704` : Linux a réussi; Windows a exécuté 10 tests puis échoué sur `test_job_completed_and_run_is_isolated` (`Incomplete durable queue lease`). Le script avait alors introduit `HORIZON_QUEUE_DB` sans jeton; ce défaut de la première correction a été retiré dans `095d993`.
- CI finale de `095d993` : le workflow push [49562167754](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49562167754) et le workflow pull request [49562182705](https://github.com/richardghostr/Prediction_de_vente/actions/runs/49562182705) sont **terminés avec succès**. Dans le job Windows du workflow push, Python 3.11.9 / Windows Server 2025 : **11 réussis, 2 avertissements, 50,09 s**; le processus PowerShell a démarré avec le mode persistant à `1` et l'assertion de restauration a réussi. Les jobs Linux et le lint bloquant réussissent dans les deux workflows (runner Linux, Python 3.11.18). Le rapport local complet après ajout du test `.env` est **276 réussis, 1 ignoré, 18 avertissements en 265,57 s**. `test_project_dotenv_file_does_not_enable_persistent_queue` écrit un `.env` synthétique dans `tmp_path`, lance un nouveau processus Python sans `HORIZON_PERSISTENT_QUEUE` hérité, puis vérifie que le mode persistant reste désactivé.
- Le propriétaire avait précédemment rapporté **11 réussis, 68 avertissements, 40,81 s, code 0** sous Python 3.14 après avoir exporté `HORIZON_PERSISTENT_QUEUE=0`. Ce résultat concerne l'ancienne recette et n'est pas présenté comme une validation locale du présent correctif. La CI utilise Python 3.11; les avertissements joblib/NumPy liés à l'environnement Python 3.14 ne sont ni masqués ni traités par une mise à jour spéculative de dépendances.
- PowerShell et Docker Compose v2 ne sont pas installés dans le sandbox Linux. La validation native Windows dépend donc de la CI; aucun `docker compose config`, build ou test de runtime Docker n'a été exécuté ici. Les données et workspaces réels n'ont pas été utilisés.

### CI/CD Vercel

Le projet utilise la connexion Git Vercel pour la génération automatique des Previews, comme l'attestent les anciens statuts Vercel en échec sur la PR. `vercel.json` fixe maintenant `git.deploymentEnabled` à `false`, réglage officiel pour arrêter les déploiements Git de toutes les branches. La connexion Git elle-même est conservée; le déploiement manuel explicite reste possible. Les pushs de `3e7b704` puis `095d993` n'ont pas créé de nouveau déploiement selon `vercel list prediction-de-vente`; les éléments listés sont les anciennes Previews en erreur. Aucun domaine, variable, ancien déploiement ou autre projet n'a été modifié.

Voir aussi [`docs/CI_CD.md`](CI_CD.md) et la documentation officielle [Vercel — Git Configuration](https://vercel.com/docs/project-configuration/git-configuration).
