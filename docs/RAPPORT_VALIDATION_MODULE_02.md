# Rapport technique — validation du module 02

> **État courant consolidé — 19 décembre 2026.** Ce document est conservé comme historique ; ses constats décrivent l'état à sa date. L'état courant de chaque réserve (module 02 compris : image Docker non root `USER 1000:1000`, MODEL-CONFIG résolu par ING-06, PR #16 et #19 fusionnées) est tenu dans [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../docs/RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

Date de référence : 16 décembre 2026. Branche de travail : `refactor/horizon-security`, PR #16. La révision soumise à la campagne initiale était `c0766e262de875cd299bb50f2646d64aee00dbaf`.

## Décision actuelle

**État : PARTIEL — aucune autorisation de mise en exposition publique.** Les tests unitaires ciblés disponibles dans cet espace passent, mais Docker Compose, le moteur Docker et Windows PowerShell ne sont pas disponibles ici. Les recettes Windows/Docker doivent donc encore être exécutées depuis l’environnement local Windows avec Docker Desktop. Aucun déploiement, migration réelle, fusion de PR, suppression de données métier ou modification de `main` n’a été réalisé.

## Causes racines établies et limites de preuve

1. **Contrat public de readiness désynchronisé du script QA.** `GET /health/ready` est délibérément minimal : `{"status":"ready"}` en succès et `{"detail":{"status":"not_ready"}}` en indisponibilité. Le script Bash antérieur réclamait `training_mode`, `dispatcher.ready` et `dispatcher.artifact_consistent`, puis échouait par `KeyError`. Ces éléments sont internes et ne doivent pas être ajoutés à la réponse publique. La recette les vérifie désormais avec `docker exec` dans le conteneur, tandis que le test API verrouille explicitement le contrat public.
2. **Profils Compose et résolution Python.** L’ancien script codait `python3`, absent dans Git Bash, et ne garantissait pas l’activation du profil `training`, à l’origine de l’accès manquant à la configuration du service `trainer`. Les recettes recherchent Python via le lanceur Windows ou les interpréteurs présents et activent explicitement le profil.
3. **Erreur de worker présentée comme une cause certaine.** `run_import_worker` transformait tout code de sortie non nul en « dépassement du budget de ressources », même si un crash ou une autre terminaison était possible. Le message reste non spécifique tant que la cause n’est pas démontrée. Sur Windows, le Job Object consigne maintenant le code de sortie et ses pics de mémoire engagée; une limite atteinte n’est signalée que si la mesure l’observe. La mesure de commit n’est pas un RSS et ne représente pas la mémoire virtuelle.
4. **Course du verrou de processus Windows, reproduite en CI.** Après le premier correctif CI, une des deux exécutions `windows-training` a passé et l’autre a échoué dans `test_process_lock_serializes_updates` avec `PermissionError` sur `handle.flush()`. La cause était l’initialisation du premier octet du fichier de verrou avant l’acquisition du verrou `msvcrt`: plusieurs processus pouvaient ouvrir le fichier vide et écrire simultanément. L’écriture/flush du sentinelle est maintenant faite après l’acquisition du verrou d’octet, ce qui sérialise l’initialisation sans changer l’exclusion mutuelle.
5. **Échecs d’import Windows/Python 3.14 : cause exacte non démontrée.** Les anciennes traces montrent des imports valides qui retournent HTTP 422, mais sans compteur Job Object, mesure des enfants ou statut prouvant l’atteinte du quota de 2 Gio. Le message « budget dépassé » provenait du libellé générique du code. Cette preuve ne permet pas d’attribuer les échecs à Python 3.14; la limite mémoire et les contrôles restent inchangés.
6. **Test de supervision Windows/Python 3.14 lisant un PID partiel.** Un check run a trouvé `worker.pid` dès sa création et lu une chaîne vide avant la fin de `Path.write_text`. L’attente du test exige désormais un PID positif valide avec délai borné; cela corrige la synchronisation du test, sans changer le worker ni sa supervision.
7. **Dépendances non reproductibles entre les recettes.** Docker et Linux CI utilisaient `requirements.lock`, tandis que Windows utilisait les plages de `requirements.txt`. Le verrou exact reste la source des versions runtime; `uvloop` et `nvidia-nccl-cu12` portent maintenant des marqueurs de plateforme, et les jobs CI Windows installent le même verrou. Python 3.11 est la version officiellement supportée; le job Python 3.14 est expérimental et limité aux tests ciblés. Toute autre version 3.11+ détectée par la recette est exécutée en mode exploratoire et marque le rapport `PARTIEL`.
8. **Docker non-root et erreurs SQLite/I/O : pas de cause locale confirmée.** Le Dockerfile actuel ne fixe pas d’utilisateur non-root, mais aucune vérification fraîche des montages Windows, UID/GID, SQLite WAL/SHM ou permissions n’était disponible. Changer l’utilisateur ou modifier récursivement des permissions de montages métier sans test pourrait interrompre l’écriture des modèles, rapports ou bases; aucun changement hasardeux n’a été fait. La nouvelle recette rapporte les UID et effectue `PRAGMA integrity_check` en lecture seule après l’arrêt propre des conteneurs QA.
9. **GitGuardian.** La vérification du PR #16 échouait, mais les permissions disponibles exposaient seulement un lien vers le tableau de bord GitGuardian, sans l’alerte détaillée ni sa provenance. L’alerte n’est ni désactivée ni classée comme faux positif; une revue propriétaire reste requise.

## Modifications apportées

- `tests/validate-training-docker.sh` : profils `training`, Python auto-détecté, port localhost choisi, tag d’image et projet Compose uniques, SHA complet, montages synthétiques fail-closed, vérification de la configuration avant démarrage, readiness publique minimale, diagnostic interne privilégié, rapports JSON/Markdown et collecte des journaux/états/ressources filtrés avant l’arrêt. Aucun `down --volumes`, nettoyage d’images ou suppression de données n’est effectué.
- `tests/validate-training-docker.ps1` : recette native Windows PowerShell 5.1/PowerShell 7, sans WSL ni Git Bash obligatoire. Elle crée un venv QA isolé, installe le verrou et les dépendances de test sans modifier Python global, crée des données QA dédiées, bâtit une image/étiquette QA unique, contrôle Compose, démarre l’API et le worker, exécute le contrat HTTP et la suite synthétique, collecte les diagnostics avant l’arrêt et écrit `rapport.md`, `rapport.json` et `diagnostics-redacted.txt`. Les conteneurs de cette recette sont arrêtés mais conservés pour inspection; les images et volumes existants ne sont pas nettoyés.
- `src/workspace/jobs.py` : création du premier octet du fichier de verrou à l’intérieur de la section critique Windows, évitant la course d’initialisation observée; l’exclusion mutuelle et la gestion de capacité sont conservées.
- `src/workspace/import_limits.py` : distinction entre arrêt inattendu et dépassement de budget prouvé; instrumentation Windows des pics de mémoire engagée du Job Object.
- `tests/run_pytest_redacted.py` : lance pytest en capturant et filtrant les sorties avant affichage; couvre les champs de mot de passe, cookies, CSRF, Bearer, tokens GitHub/AWS, JWT et identifiants d’URL.
- `.github/workflows/ci.yml` et tests : exécution pytest via le filtre, dépendances runtime verrouillées sous Windows/Linux, parse PowerShell 5.1 dans CI, attente d’un PID positif complet dans le test de supervision Windows, et tests de non-régression sur le contrat readiness et la classification des erreurs worker.
- `docker-compose.yml` et `.env.example` : port API localhost configurable, valeur par défaut inchangée (`8000`).

Aucune limite mémoire, autorisation, protection CSRF, isolation multi-tenant, lease ou quota n’a été désactivé ou augmenté pour faire passer un test. Aucun refactoring d’assemblage ou de données n’a été entrepris sans mesure qui le justifie.

## Résultats observés dans l’espace de développement

- Tests ciblés après modifications : **17 réussis, 0 échec, 2 avertissements**, Python 3.13.17. Couverture exécutée : tests de limites d’import (incluant l’assertion du libellé worker), masquage des secrets, et readiness API.
- Suite complète après le correctif du verrou Windows : **332 réussis, 5 ignorés, 0 échec, 18 avertissements en 244,56 s**, Python 3.13.17. Le rapport par cas contient 337 résultats avec les 9 champs requis et uniquement des statuts autorisés. Les tests de non-divulgation couvrent les identifiants et traces d’échec synthétiques.
- Python 3.13 n’est pas la plateforme officielle et ces résultats ne remplacent pas la CI Python 3.11/Windows.
- Syntaxe Bash (`bash -n`) et analyse PEP 508 des entrées de `requirements.lock` : réussies.
- Recette Bash : produit un rapport `BLOQUÉ` car le plugin Docker Compose v2 manque dans l’espace de développement; aucun conteneur QA n’a été créé. Le moteur Docker CLI existe, mais le socket du daemon n’est pas présent.
- Recette PowerShell native : non exécutée ici; PowerShell n’est pas installé. La CI comporte maintenant un parseur Windows PowerShell 5.1 pour le script.
- Données initiales de CI du commit de base : jobs Linux, Windows training et tests ciblés Python 3.11/3.14 passaient; GitGuardian échouait. Ces résultats précèdent les modifications décrites ici.
- CI de `88d85af` : les jobs `test`, `windows-training`, `windows-import-worker-versions (3.11)` et `(3.14)` passent dans les événements `push` et `pull_request`. Le check GitGuardian échoue toujours; GitHub ne fournit ici que le lien du tableau de bord, pas l’alerte détaillée.

## Preuves à obtenir avant de conclure SEC-06/SEC-07

- Exécuter la recette complète PowerShell sur Windows 11 avec Docker Desktop actif; conserver le rapport Markdown/JSON et les diagnostics filtrés.
- Vérifier les scénarios CSV/XLSX/ZIP valides, quotas, mémoire, timeout, imports concurrents, annulation, préservation des anciennes données, nettoyage temporaire et API après rejet dans cette révision exacte.
- Confirmer les mesures cgroup Docker, les pics du Job Object Windows, le stockage temporaire et les UID/GID réels des deux conteneurs. Le script distingue cgroup/commit de RSS et d’espace virtuel.
- Vérifier l’intégrité SQLite avant/après opérations concurrentes et après arrêt; examiner les éventuels `disk I/O error` sans masquer une panne réelle.
- Exécuter/consigner authentification, invitations, RBAC, isolation multi-tenant, CSRF, entraînements simultanés, annulation, redémarrage, sauvegarde/restauration à froid et permissions Docker via la suite synthétique et la recette Windows. Les preuves historiques seules restent partielles.
- Obtenir le détail GitGuardian depuis le tableau de bord autorisé; ne pas désactiver le contrôle et ne pas classer l’alerte sans preuve.

## Exécution locale unique

Depuis la racine du dépôt dans Windows PowerShell 5.1 ou PowerShell 7 :

```powershell
& .\tests\validate-training-docker.ps1
```

Le script rend le code de sortie `0` uniquement si tous les contrôles exécutés sont validés; `2` signale un résultat partiel/bloqué et `1` un échec. Les rapports sont écrits sous le répertoire temporaire Windows `Horizon-Module02-QA`; les journaux bruts contenant des secrets ne sont pas conservés.

## Addendum — correction ciblée du 16 décembre 2026

### Faits établis et corrections

- La dernière validation propriétaire a échoué avant ses conteneurs et sa suite. Les causes confirmées dans `tests/validate-training-docker.ps1` étaient la lecture Go-template d'une clé OCI ponctuée et l'accès fragile à `Measure-Object.Sum` pour un répertoire sans fichiers; le `finally` pouvait lui-même échouer avant d'écrire les rapports. Le script utilise maintenant l'inspection JSON des labels avec comparaison au SHA complet, mesure le stockage de façon sûre pour les chemins absents/vides/inaccessibles, protège chaque étape de diagnostic/nettoyage et essaie séparément d'écrire les trois rapports. Les erreurs secondaires ne remplacent pas l'échec primaire; un chemin de rapport dans le dépôt est refusé et basculé vers `%TEMP%`.
- Les scénarios sans Docker sont testés par `-SelfTest`; le workflow `windows-qa-script` doit les exécuter sous Windows PowerShell 5.1 et PowerShell 7. Ils couvrent labels valides/absents/incorrects, répertoire vide/absent/inaccessible, échecs simulés de build/démarrage/diagnostic/nettoyage/écriture, préservation de l'erreur primaire, rapports et codes 0/1/2. **Aucune exécution PowerShell Windows n'est disponible dans ce workspace : la compatibilité et le résultat de ces tests restent à confirmer par le workflow.**
- La recette shell utilise elle aussi le lookup OCI `index` et conserve l'API publique `/health/ready` strictement minimale. Les détails dispatcher/build restent obtenus par `docker exec`, jamais ajoutés à la route publique.
- Le code `101` du worker Windows n'est pas expliqué par les preuves historiques : les pics commit consignés (1 306 624 / 2 304 608 octets) sont très inférieurs à la limite de 2 Gio. Le code ne redirige plus silencieusement `stderr` du child vers `NUL`: il le lit depuis un pipe plafonné à 16 Kio, tue le Job si la sortie déborde et ne journalise que le nombre d'octets et des marqueurs de diagnostic autorisés. Aucune limite Job Object, limite mémoire ou restriction de processus n'a été modifiée. Le script `tests/diagnose_windows_import_worker.py` exécute un probe réel sans Docker ni données tabulaires; la CI compare Python 3.11 et 3.14 natifs puis leurs venvs.
- L'écart ZIP est reproduit. `32 768 001` octets = 31,25 MiB, sous la limite QA de 32 MiB (`33 554 432` octets); le ratio extrait/compressé observé est `1 028,60:1`, supérieur au seuil `MAX_RATIO=200`, et le code refuse le fichier comme compression suspecte. Ce rejet n'est donc pas une preuve de dépassement du quota décompressé. La reproduction synthétique retourne bien ce motif.

### Vérifications locales effectivement exécutées

- Python 3.13.17, Linux, `tests/run_pytest_redacted.py -o addopts= -q` : **334 réussis, 5 ignorés, 18 avertissements, code 0 en 271,84 s**. Le rapport machine contient 339 cas, **334 `VALIDÉ` + 5 `NON EXÉCUTÉ`**, avec les 9 champs attendus. La reprise de la collecte des skips a été ajoutée après avoir détecté qu'un teardown réussi les marquait auparavant à tort `VALIDÉ`.
- Tests ciblés limites/worker sous Linux : **16 réussis, 4 ignorés** (les cas marqués Windows natif); tests ciblés rapport pytest + limites : **19 réussis**.
- `compileall`, lint Flake8 bloquant, `bash -n`, parsing YAML du workflow et `git diff --check` : réussis. Reproduction ZIP synthétique : motif ratio confirmé.
- Pull request #16 était toujours ouverte sur `refactor/horizon-security` vers `main`. Sur le commit de base `cd77a0311f58f6cb72a7c1d4031c6f32f2092663`, les checks Linux, `windows-training`, et Windows imports 3.11/3.14 étaient verts; GitGuardian échouait sans détail accessible. Ces checks sont antérieurs à cette correction.
- **PowerShell natif, Docker build/runtime, authentification navigateur sur un runtime Docker, UID non-root, métriques cgroup, restauration Docker et GitGuardian détaillé ne sont pas validés ici.** Le daemon Docker et PowerShell ne sont pas installés dans le workspace. SEC-06 et SEC-07 restent ouverts; l'image tourne encore en root tant que l'essai des montages Windows n'est pas réalisé.

### Commandes propriétaires

Recette Windows/Docker complète, depuis la racine dans Windows PowerShell 5.1 ou PowerShell 7 :

```powershell
& .\tests\validate-training-docker.ps1
```

Probe léger du lanceur Windows avec l'environnement déjà dépendancé (aucun Docker ni import volumineux) :

```powershell
& .\.venv\Scripts\python.exe tests\diagnose_windows_import_worker.py
```

Le diagnostic donne l'interpréteur, sa version et son statut venv, exécute le sous-processus protégé réel sur `probe`, confirme le nettoyage temporaire et renvoie un code non nul en cas d'échec. Ne pas l'interpréter comme un test d'import CSV/XLSX/ZIP ni comme une mesure RSS.
