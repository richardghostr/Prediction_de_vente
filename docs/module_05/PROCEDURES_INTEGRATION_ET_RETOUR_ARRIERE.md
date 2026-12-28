# M05 — Procédures d'intégration dans `main` et de retour arrière

Cette procédure s'applique à la PR #31 (`feature/module-05-inventory-optimization`). Elle reprend les procédures
M03 (`docs/module_03/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`) et M04 (`docs/module_04/RAPPORT_INTEGRATION_MAIN.md`).
L'intégration sert au **développement local** seulement : aucun déploiement et aucune exposition publique
(SEC-06 et SEC-07 restent ouverts).

## 1. Conditions de fusion (toutes obligatoires)

1. Aucun défaut critique non confiné (`MATRICE_CLOTURE_STK.md`, synthèse).
2. Aucune protection M01 à M04 affaiblie : authentification, CSRF, CSP, limites, quotas, worker borné, scellements.
3. Verdicts affichés tels quels dans le produit et la documentation (D-M05-116).
4. Aucune donnée personnelle, base SQLite, modèle, jeton ni chemin personnel dans le diff.
5. CI entièrement verte (6/6) sur le SHA final de la PR, GitGuardian compris, sans nouveau problème.
6. Sauvegarde à froid vérifiée (§2), avec le verdict `ok`.
7. Retour arrière documenté (§4) et testé sur données synthétiques (`tests/unit/test_cold_backup.py`).

Si une seule condition manque, **pas de fusion**.

## 2. Sauvegarde à froid vérifiée

1. Vérifier qu'aucun calcul, import ni entraînement n'est actif : `horizon-status.bat` (aucune tâche `claimed`,
   `running` ni `cancelling`), et aucun calcul de recommandations en cours.
2. Arrêter Horizon proprement : `horizon-stop.bat`. Il n'arrête que les processus dont la propriété est prouvée,
   et le worker s'arrête proprement. Contrôler ensuite qu'aucun fichier `-wal`, `-shm` ni `-journal` ne reste.
3. Lancer la copie dans un **dossier neuf** hors du dépôt :

   ```powershell
   $PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
   & $PY -X utf8 scripts\maintenance\cold_backup.py backup --source . `
       --dest "$env:USERPROFILE\HorizonBackups\avant-m05-<aaaammjj-hhmmss>" --git-sha <SHA de main>
   & $PY -X utf8 scripts\maintenance\cold_backup.py verify --backup "$env:USERPROFILE\HorizonBackups\avant-m05-…"
   ```

   - Racines copiées : `workspaces` (espaces, inventaires, journaux de décisions, bases SQLite), `models`,
     `reports`, `archive`, `data`, `configs`, `notebooks` et `.env`. Le `.env` est sensible : il est copié, mais
     jamais affiché.
   - Exclusions : `__pycache__` et `.ipynb_checkpoints`.
   - Contrôles : empreinte SHA-256 de chaque fichier avant et après la copie, et de la copie ; `PRAGMA
     integrity_check` en lecture seule sur chaque base copiée ; manifeste `backup-manifest.json` au schéma
     `horizon.cold-backup/1`.
   - La source n'est jamais modifiée. Une destination existante est refusée. Une base ouverte (`-wal`) est
     refusée.
4. Les sauvegardes antérieures (`avant-m03-…`, `avant-m04-…`, `horizon-backup-20261215-134604`) ne sont jamais
   touchées.

## 3. Intégration

1. `git fetch`, puis vérifier si `origin/main` a évolué. Si oui, l'intégrer par un commit de fusion sur la branche,
   sans force-push, et attendre la CI.
2. Marquer la PR #31 prête, puis la fusionner **par commit de fusion** (sans squash), avec
   `--match-head-commit <SHA vérifié>`. La branche est conservée.
3. Attendre la CI du commit de fusion sur `main`. Si elle échoue, ne pas mettre à jour l'installation.
4. Dans le checkout principal, faire `git merge --ff-only origin/main`. Jamais de `reset --hard` ni de `clean`.
   Les fichiers non suivis et ignorés sont préservés, dont `reports/20261215-235024/`.
5. Contrôle avec le runtime natif léger (`horizon-start.bat -Light`, puis `horizon-status.bat`) :
   - environnement à jour ;
   - API `live` et `ready` ;
   - worker prêt ;
   - routes Stocks refusées sans session ;
   - aucun entraînement, import ni calcul sur les données de l'utilisateur.

   Comparer ensuite l'installation à la sauvegarde :

   ```powershell
   & $PY -X utf8 scripts\maintenance\cold_backup.py compare --backup … --source .
   ```

   Différences attendues :
   - bases de sécurité et de file d'attente touchées au démarrage ;
   - fichiers de configuration suivis par Git et modifiés par la fusion.

   Toute autre différence est une anomalie.
6. Rétablir l'état de démarrage initial. Si l'instance du propriétaire tournait avant l'intervention, la
   relancer avec `horizon-start.bat`.

## 4. Retour arrière

Le retour arrière se fait **uniquement par restauration** de la sauvegarde `avant-m05-…` :

1. Arrêter Horizon (`horizon-stop.bat`).
2. Remettre le code : créer une branche de travail au SHA de `main` d'avant la fusion. Une fusion déjà publiée sur
   `main` s'annule par un `git revert -m 1 <commit de fusion>` dans une PR, jamais par un force-push.
3. Restaurer les données dans un dossier **vide** :

   ```powershell
   & $PY -X utf8 scripts\maintenance\cold_backup.py restore --backup … --target <vide>
   ```

   Puis déplacer les racines restaurées vers des emplacements libérés. Ne jamais écrire par-dessus des fichiers
   existants.
4. Vérifier avec `compare` : la restauration est identique au manifeste.

Le retour arrière est testé sur une installation synthétique par `tests/unit/test_cold_backup.py` :
- aller-retour sauvegarde, vérification, restauration et comparaison ;
- refus d'écraser une sauvegarde ;
- refus d'une base ouverte ;
- refus d'une cible non vide ;
- détection d'une sauvegarde altérée ;
- secret jamais affiché.

Aucune restauration n'est jouée sur l'installation réelle pendant ces tests.

## 5. Ce que la fusion apporte aux espaces existants

M05 ajoute la rubrique Stocks et ses tables `horizon.inventory`. Un espace existant sans données de stock reste
lisible : la rubrique demande les réglages et les imports, et ne suppose rien. L'intégration ne lance aucune
migration de données. `settings.yaml` n'est réécrit que lorsque l'utilisateur enregistre ses réglages.

## 6. Sauvegarde réalisée avant l'intégration de M05 (28/12/2026)

- **Dossier** : `%USERPROFILE%\HorizonBackups\avant-m05-20261228-161331`, sauvegarde du code au SHA `64ca303` de `main`.
- **État avant la copie** : Horizon arrêté par `horizon-stop.bat`, worker arrêté proprement, file d'attente
  `cancelled=2, done=15, failed=8`. Aucun fichier `-wal`, `-shm` ni `-journal`, et dossier d'import temporaire vide.
- **Contenu** : 1 306 fichiers, 3 083 172 018 octets ; empreinte du manifeste
  `d138b5903f8f14891b99a27b3f07679893d2e433f78924d59ece5080df04c4cb`.
- **Vérification** :
  - `PRAGMA integrity_check` : `ok` sur les 4 bases ;
  - `verify` : `ok` ;
  - `compare` à la source : identique, avec 1 306 fichiers comparés.
- **Sauvegardes antérieures** : `avant-m03-…` et `avant-m04-…` sont intactes. `avant-m04` est toujours vérifiée
  `ok` (1 272 fichiers).
- **Incident de l'outil, corrigé** :
  - Lors de la première vérification, le contrôle d'intégrité ouvrait les bases WAL **copiées** en `mode=ro`.
    SQLite créait alors à côté de la copie 6 fichiers annexes (`-wal` vides et `-shm` de 32 Ko), d'où le verdict
    `echec` (« en trop »).
  - La source n'a pas été touchée : `compare` la trouve identique.
  - Correctif : ouverture en `immutable=1`, avec le test `test_wal_database_check_creates_no_sidecar_file`.
  - Les 6 fichiers créés par l'outil ont été retirés de la copie, puis `verify` a été relancé : `ok`.
