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
