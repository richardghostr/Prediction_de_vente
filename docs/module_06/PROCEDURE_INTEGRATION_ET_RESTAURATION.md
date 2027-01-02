# M06 — Procédure de la future intégration de la PR #32 dans `main`, et de restauration

Statut : **préparée, non exécutée**. La fusion de #32 dans `main` est une décision du propriétaire ; rien ici ne
l'autorise. Intégration pour le **développement local** seulement : aucun déploiement, aucune exposition publique
(SEC-06 et SEC-07 ouverts). Reprend les procédures M03, M04 et M05
(`docs/module_05/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`), qui restent la référence pour la sauvegarde à froid.
Répétée le 02/01/2027 sur une installation **synthétique** (§8).

## 1. Conditions de fusion (toutes obligatoires)

1. PR #35 intégrée dans `feature/module-06-ux-ui` et CI de #32 verte **sur le SHA exact** de sa tête (6/6 et
   GitGuardian), sans nouvel incident.
2. Aucun P0 ni P1 ouvert au registre (`MATRICE_CLOTURE_UX.md`) ; réserves acceptées écrites.
3. Aucune protection M02 abaissée (`AUDIT_SECURITE_ET_COMPATIBILITE.md`) ; verdicts M04 et M05 inchangés.
4. Diff de #32 sans base SQLite, modèle, jeton, chemin personnel ni donnée réelle.
5. Sauvegarde à froid vérifiée avec le verdict `ok` (§3).
6. Décision écrite du propriétaire, datée.

Une condition manque : **pas de fusion**.

## 2. Contrôles possibles AVANT l'arrêt (aucune indisponibilité)

| Contrôle | Commande |
|---|---|
| État du dépôt et de la branche distante | `git fetch origin` ; `git status -sb` ; `git log -1 origin/feature/module-06-ux-ui` ; `gh pr view 32` ; `gh pr checks 32` |
| SHA de tête attendu | noter `git rev-parse origin/feature/module-06-ux-ui` ; c'est la valeur de `--match-head-commit` |
| `main` a-t-il évolué ? | `git log --oneline e77fe93..origin/main` (vide attendu ; sinon fusion de `main` dans la branche et nouvelle CI) |
| Inventaire de l'installation | `horizon-clean.bat` (inventaire seul) ; taille de `workspaces\`, `models\`, `reports\` pour estimer la durée de copie (§7) |
| Espace disque pour la sauvegarde | au moins 1,2 × la taille copiée, sur le disque de destination |
| Rien en cours | `horizon-status.bat` : aucune tâche `claimed`, `running`, `cancelling` ; aucun calcul de recommandations ni import en cours |
| Invitations en attente | vue Administration → Invitations : noter celles à renouveler (§6) |

## 3. Arrêt contrôlé et sauvegarde à froid

1. Prévenir les personnes connectées (l'instance est locale : le propriétaire seul en pratique).
2. `horizon-stop.bat` (n'arrête que les processus Horizon dont la propriété est prouvée ; worker arrêté proprement).
3. Vérifier qu'aucun fichier `-wal`, `-shm` ni `-journal` ne reste à côté des bases SQLite. La sauvegarde **refuse**
   une base ouverte (observé pendant la répétition, §8 : une simple lecture de contrôle en mode écriture-journal en
   laisse ; lire les bases avec `mode=ro&immutable=1` seulement).
4. Sauvegarde dans un dossier **neuf** hors du dépôt, puis vérification :

   ```powershell
   $PY = "$env:LOCALAPPDATA\Horizon\venv\Scripts\python.exe"
   & $PY -X utf8 scripts\maintenance\cold_backup.py backup --source . `
       --dest "$env:USERPROFILE\HorizonBackups\avant-m06-<aaaammjj-hhmmss>" --git-sha <SHA de main>
   & $PY -X utf8 scripts\maintenance\cold_backup.py verify --backup "$env:USERPROFILE\HorizonBackups\avant-m06-…"
   ```

   Racines : `workspaces` (espaces, bases d'identité et de file, inventaires, journaux, référentiels, vues
   enregistrées), `models`, `reports`, `archive`, `data`, `configs`, `notebooks`, `.env` (copié, jamais affiché). Les
   sauvegardes antérieures (`avant-m03-…`, `avant-m04-…`, `avant-m05-…`, `horizon-backup-20261215-134604`) et
   `reports/20261215-235024/` ne sont jamais touchés.

## 4. Intégration

1. Marquer #32 prête, la fusionner **par commit de fusion** (jamais de squash) :
   `gh pr merge 32 --merge --match-head-commit <SHA noté>` ; branche conservée.
2. Attendre la CI du commit de fusion sur `main`. Échec : **ne pas** mettre à jour l'installation (§5).
3. Dans le checkout principal : `git merge --ff-only origin/main`. Jamais de `reset --hard` ni de `clean` ; les
   fichiers non suivis et ignorés sont préservés.
4. `horizon-setup.bat` : ne réinstalle que si les dépendances ont changé (M06 n'en ajoute aucune).

## 5. Migration d'identité v2 et démarrage

1. Premier démarrage : `horizon-start.bat -Light`. La base d'identité passe de v1 à v2 **au démarrage**, dans une
   transaction (`auth.initialize_database`, migration additive : une seule table, `invitation_revocations`, aucune
   table, colonne ni ligne existante modifiée, `MIGRATION_IDENTITE_V2.md`). Une interruption laisse la v1 intacte ; le démarrage suivant recommence. Toute commande qui ouvre la base d'identité avec le
   nouveau code (`python -m src.security.cli …`, tests lancés sur l'installation) la migre aussi : aucune avant la
   sauvegarde du §3.
2. `horizon-status.bat` : API `live` et `ready`, worker prêt, file vide.
3. Contrôles fonctionnels (navigateur, compte administrateur) :
   - connexion, liste des espaces identique à avant ;
   - pour un espace : Synthèse, Prévisions, Produits à suivre, Référentiel, Vos données s'ouvrent ; version des
     données active inchangée (Vos données → Historique) ;
   - Administration → Membres : comptes, rôles et invitations conservés ;
   - routes protégées refusées sans session (`/api/spaces` → 401).
4. Comparaison des données : `cold_backup.py compare --backup <sauvegarde> --source .` doit ne signaler **que** la
   base d'identité (migrée) et les fichiers d'exécution régénérés ; tout autre fichier différent arrête la procédure
   et déclenche le retour arrière.

## 6. Risque des anciennes invitations

Les liens d'invitation émis avant la v2 restent valides jusqu'à leur expiration ; la révocation (SEC-C) n'existe qu'à
partir de la v2. Après intégration : révoquer depuis Administration → Invitations celles qui ne doivent plus servir. Un
retour à la v1 (restauration) **perd** les révocations et toute modification de comptes faites après la sauvegarde :
à refaire à la main, d'après le journal d'activité exporté avant la restauration.

## 7. Retour arrière et restauration

1. `horizon-stop.bat`.
2. Code : `git revert -m 1 <commit de fusion>` sur une branche `fix/…`, PR, CI verte, fusion ; puis
   `git merge --ff-only origin/main` dans le checkout. Jamais de réécriture de l'historique.
3. Données et permissions : l'ancienne application **refuse de démarrer** sur une base v2 (`schema is newer than
   this application`, répété §8). Il faut donc restaurer la sauvegarde :
   `cold_backup.py restore --backup <sauvegarde> --target <dossier vide>`, puis
   `cold_backup.py compare --backup <sauvegarde> --source <dossier restauré>` (`identique: true` attendu), et
   remplacer l'installation par le dossier restauré, l'ancienne étant **renommée**, jamais supprimée.
4. Rapports et espaces : restaurés avec la sauvegarde ; `reports/20261215-235024/` et les sauvegardes antérieures ne
   sont pas concernés.

## 8. Répétition sur données synthétiques (02/01/2027)

`tests/e2e/repetition_integration_m06.py` sur une installation jetable (2 espaces QA, base d'identité v1
synthétique de 1 124 comptes, 9 organisations, 1 119 appartenances, 12 invitations ; 291 fichiers, 16,9 Mo) :

| Étape | Durée | Résultat |
|---|---|---|
| Sauvegarde à froid (3 hachages par fichier, intégrité SQLite) | 0,89 s | `ok` |
| Vérification | 0,30 s | `ok`, 0 fichier modifié ou absent |
| Migration v1 → v2 au démarrage | 0,20 s | `user_version` 1 → 2 ; comptes, organisations, appartenances, invitations **identiques** en nombre |
| Redémarrage (migration répétée) | 0,19 s | idempotent |
| Restauration dans un dossier vide | 0,94 s | `identique: true` (291 fichiers) ; base restaurée en v1 |
| Comparaison sauvegarde / installation migrée | 0,28 s | seule la base d'identité diffère (attendu) |
| Ancienne version face à la v2 | 0,20 s | **refus** de démarrer |

Premier essai : refusé par le garde-fou (fichiers `-wal`/`-shm` créés par ma lecture de contrôle) ; essai refait dans
un dossier neuf, le premier conservé. Limite : la répétition n'exerce ni `horizon-start.bat` ni une installation
réelle ; l'« ancienne version » est simulée en abaissant la version de schéma dans le processus (même mécanisme que
`test_older_application_refuses_v2_database`).

## 9. Indisponibilité estimée

Indisponibilité = arrêt (≈ 1 min) + sauvegarde et vérification + mise à jour du checkout (≈ 1 min) + migration
(< 1 s mesuré) + démarrage léger et contrôles du §5 (≈ 5 min). La sauvegarde dépend de la taille réelle, **non
mesurée** (les données du propriétaire ne sont pas lues) : au débit observé pendant la répétition (≈ 19 Mo/s, hachage
compris, disque de la machine QA), 1 Go demande ≈ 1 min et 10 Go ≈ 9 min. Estimation pour 1 à 10 Go : **10 à
20 minutes**, à confirmer par l'inventaire du §2. En cas de retour arrière, ajouter la restauration (même ordre de
grandeur que la sauvegarde) et la CI du revert.
