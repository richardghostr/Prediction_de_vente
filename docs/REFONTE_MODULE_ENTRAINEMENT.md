# Horizon — Handoff du module entraînement et concurrence
15 décembre 2026. État au commit 85812ccd2b333c462aad53dd62a86bb78415e5f6 (27 commits de refonte). Aucun test exécuté dans les travaux rapportés. Ne pas considérer le module terminé.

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
