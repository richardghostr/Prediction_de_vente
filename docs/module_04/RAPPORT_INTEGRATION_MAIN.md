# Module 04 — Intégration dans `main` (développement local)

**Autorisation** : message du propriétaire du 26/12/2026, « Dernier arbitrage Z1 et clôture M04 » : « Je
t'autorise à intégrer le module 04 dans main pour le développement local après une sauvegarde à froid
vérifiée. » Aucun déploiement, aucune exposition publique (SEC-06, SEC-07), module 05 non commencé.

**Verdict** : clôture conditionnelle du module 04 pour le développement local, sans validation scientifique
intégrale (L11 7/9, NO GO) ni autorisation d'exposition publique (D-M04-107).

## 1. Ascendance des PR

- PR #28 (`feature/module-04-data-science`, tête `d239c39`) : brouillon, ouverte.
- PR #29 (`feature/module-04-consolidation-complementaire`) : créée depuis `d239c39`.
  - `git merge-base --is-ancestor d239c39 <tête de #29>` : vrai, donc #29 **contient intégralement** #28.
  - `main` (`3b1f1b7`) est aussi contenu dans #29.
- **Choix** : fusion de **#29 seule, par commit de fusion** (historique conservé, branches conservées). GitHub
  rattache alors la tête de #28 à `main`. #28 est clôturée avec un commentaire « intégrée par #29 », sans
  seconde fusion.

## 2. Ce qui change pour l'installation

- **Aucune migration** de la file d'entraînement, des bases de sécurité, d'import ou de mémoire de mapping.
- **Aucune dépendance nouvelle** (fichiers `requirements*` inchangés).
- `vercel.json` inchangé (`git.deploymentEnabled: false`).
- **Réglages d'espace.** `settings.yaml` passe au schéma `horizon.settings/1.2` (clé `calendar`) **seulement à la
  prochaine écriture** des réglages. Les schémas antérieurs restent lus, et un espace sans calendrier garde son
  comportement.
- **Moteur.** Les nouveaux entraînements utilisent le moteur M04 : sélection, étalonnage, Z1, journal des
  prévisions émises, calendrier. Les modèles déjà entraînés ne sont pas réécrits. Un run antérieur garde sa
  méthode : Z1 n'est jamais appliquée à un modèle qui ne la porte pas.

## 3. Sauvegarde à froid vérifiée (avant fusion)

Elle suit la procédure du module 03 (`docs/module_03/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md` §2).

- **État vérifié avant la copie** (`horizon-status.bat`) : API et worker arrêtés, aucune tâche en cours (file :
  cancelled 2, done 14, failed 8), aucun fichier `-wal`, `-shm` ou `-journal`, aucun import en cours.
- **Dossier** : `%USERPROFILE%\HorizonBackups\avant-m04-20261226-091605`.
- **Contenu** :
  - code source au SHA `3b1f1b7` ;
  - 1 272 fichiers, soit 3,06 Go, sur les racines `workspaces`, `models`, `reports`, `archive`, `data`,
    `configs`, `notebooks` et `.env` (fichier sensible, jamais affiché) ;
  - `reports/20261215-235024` y est compris ;
  - les sauvegardes antérieures sont intactes.
- **Vérifications** :
  - empreinte SHA-256 de chaque fichier source avant et après la copie, et de la copie ;
  - `PRAGMA integrity_check` en lecture seule sur les 4 bases : `ok` ;
  - empreinte du manifeste : `96e5ce129aeb4d7bf983c5b51b23be95b06d27240e03c7a64bddcc0592131581` ;
  - **verdict : `ok`**.

## 4. Fusion et mise à jour du checkout principal

1. Contrôles : CI verte sur le SHA exact de #29, PR fusionnable, aucun secret ni donnée réelle dans le diff (seuls
   des JSON de bancs agrégés et une fixture de modèle synthétique), `vercel.json` inchangé.
2. #29 est marquée prête pour revue, puis fusionnée **par commit de fusion**, branche conservée.
3. On attend la CI du commit de fusion sur `main`. Si elle échoue, l'installation n'est pas mise à jour.
4. Checkout principal : `git fetch`, puis `git merge --ff-only origin/main`. Jamais de `reset --hard` ni de
   `clean`. `reports/20261215-235024/` (non suivi) est préservé.
5. `horizon-status.bat` doit indiquer « Environnement à jour ».
6. Démarrage natif léger, puis contrôle :

   ```powershell
   .\horizon-start.bat -Light
   .\horizon-status.bat        # API live/ready 200, worker prêt
   .\horizon-stop.bat
   ```

Le SHA officiel de `main` et le résultat de sa CI sont consignés après la fusion. La fusion ne peut pas
modifier ce rapport : ils figurent dans la réponse de clôture et dans la PR de documentation qui suit.

## 5. Retour arrière

**Uniquement par restauration de la sauvegarde** `avant-m04-20261226-091605`, avec la procédure du module 03 §4 :

1. arrêter Horizon ;
2. remettre `main` du checkout au SHA `3b1f1b7` (nouvelle branche de travail, jamais `reset --hard` sur des
   données) ;
3. restaurer `files/` dans des emplacements libérés, jamais par-dessus des fichiers existants ;
4. vérifier les empreintes contre `backup-manifest.json`.

Un espace dont les réglages auraient été réécrits au schéma 1.2 doit être restauré depuis la sauvegarde.

## 6. Résultat de l'intégration (26/12/2026)

- **PR #29 fusionnée par commit de fusion** : `0c9d785` (tête `4ad68be`, CI 6/6 verte, run 51921188500).
  Branches conservées.
- **PR #28 marquée fusionnée par GitHub**, sa tête `d239c39` étant contenue dans #29. Un commentaire précise
  « intégrée par #29 ».
- **CI de `main` sur `0c9d785`** : run 51922433020, **succès** (test Linux 3.11, windows-training,
  windows-import-worker 3.11 et 3.14, windows-qa-script).
- **Checkout principal** : `git merge --ff-only origin/main` de `3b1f1b7` à `0c9d785`. `reports/20261215-235024/` est
  préservé.
- **Statut** : « Environnement à jour » ; aucune réinstallation nécessaire.
- **Démarrage natif léger** (`horizon-start.bat -Light`) : API live/ready **200/200**, worker prêt, file inchangée
  (cancelled 2, done 14, failed 8). Arrêt propre ensuite (`horizon-stop.bat`) : aucun processus Horizon actif, port 8000
  libre.
- **Comparaison au manifeste de la sauvegarde** : 1 272 fichiers comparés, aucun manquant, aucun ajouté.
  - Seuls diffèrent `.horizon-security.sqlite` et `.training-queue.sqlite`, attendus au démarrage.
  - `configs/pipeline.yaml` diffère aussi. C'est la configuration par défaut **suivie par Git**, révisée par M04
    (D-M04-49, 50 et 55 : commentaires, `reference: null`, `min_child_samples` 300). Ce changement vient de la fusion,
    pas d'une donnée de l'utilisateur. Les réglages personnalisés des espaces sont capturés par `config_migrations` (L07).
  - Le verrou `.training-queue.sqlite.dispatcher.lock` n'était pas lisible pendant que le worker tournait.
