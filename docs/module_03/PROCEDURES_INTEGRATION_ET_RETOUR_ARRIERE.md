# Module 03 — Intégration, mise à jour, sauvegarde et retour arrière

Procédures pour une installation **locale** (Windows, sans Docker) passée de `main` `0606f28` (modules 01 et 02)
au module 03 (`main` `96243ad`, 19 décembre 2026). L'intégration réelle est décrite dans
[RAPPORT_INTEGRATION_MAIN.md](RAPPORT_INTEGRATION_MAIN.md). Le retour arrière a été **rejoué sur des données
synthétiques** (§ 4) ; il n'a jamais été exécuté sur l'installation réelle.

## 1. Ce qui change à l'intégration

| Élément | Changement | Effet au premier démarrage |
|---|---|---|
| Dépendances (`requirements*.txt`, `requirements.lock`) | aucun | `horizon-setup.bat` ne réinstalle rien |
| Scripts `horizon-*.bat` | aucun | — |
| Base d'identité (`.horizon-security.sqlite`) | aucun changement de schéma (version 1) | aucun (comptes, organisations, liaisons conservés) |
| **File d'entraînement (`.training-queue.sqlite`)** | **schéma 5 → 6** : colonne `dataset_version_id` ajoutée | **migration technique automatique et additive** au premier démarrage ; tâches conservées ; **l'ancien code refuse ensuite cette base** (« schema is newer ») |
| Nouvelle base | `.horizon-mapping-memory.sqlite`, créée au premier usage de la mémoire des correspondances | — |
| Espaces existants | lus tels quels ; `datasets/`, `imports/`, `raw/` créés seulement au **prochain import** | aucun |
| `pipeline.yaml` d'un espace | révision 3 au prochain entraînement ; choix de l'utilisateur rangés dans `settings.yaml` (`model_settings`) | aucun avant un entraînement |
| Autorisation d'entraînement | exigée pour toute nouvelle préparation, y compris dans les espaces antérieurs (D75) | demandée au prochain entraînement |
| Espace sans version de données | version « historique » créée **uniquement** lors d'une autorisation explicite, tracée | aucun |
| Anciennes routes `upload` / `assemble` / `import` | conservées, dépréciées (D76) | — |

Aucune migration **métier** (données, modèles, rapports) n'est lancée.

## 2. Avant l'intégration : sauvegarde à froid vérifiée

1. Arrêter Horizon : `horizon-stop.bat` ; contrôler avec `horizon-status.bat` (API et worker arrêtés, aucune tâche
   `claimed`, `running` ou `cancelling`) ; aucun fichier `-wal`, `-shm` ou `-journal` ; dossier
   `workspaces/.horizon-import-temp` vide.
2. Copier dans un **dossier neuf** hors du dépôt (`%USERPROFILE%\HorizonBackups\avant-m03-<horodatage>`) :
   `workspaces` (avec les bases SQLite), `models`, `reports`, `archive`, `data`, `configs`, `notebooks`, `.env`
   (sensible : jamais affiché ni versionné). Exclure seulement `__pycache__` et `.ipynb_checkpoints`.
3. Pour chaque fichier : empreinte SHA-256 de la source avant et après copie, et de la copie (un fichier modifié
   pendant la copie arrête tout) ; `PRAGMA integrity_check` sur chaque base copiée (ouverte en lecture seule) ;
   manifeste `backup-manifest.json` (date, SHA du code, racines, nombre de fichiers, taille, empreintes, résultat).
4. **Pas de fusion** si la vérification n'est pas `ok`.

L'outil `src/workspace/backup.py` (module 03) n'est pas utilisé pour l'installation réelle avant intégration : il
n'existe pas sur l'ancien `main` et il prend des verrous dans les espaces ; la copie à froid ci-dessus ne lit que
la source.

## 3. Intégration

1. Vérifier : `main` inchangé et contenu dans la branche, PR mergeable, CI verte sur le SHA exact, diff sans
   secret ni donnée réelle, `vercel.json` avec `git.deploymentEnabled: false`.
2. PR prête pour revue, fusion **par commit de fusion** (historique conservé), branche conservée.
3. Attendre la CI du commit de fusion ; si elle échoue, ne pas mettre à jour l'installation.
4. Checkout principal : `git fetch` puis `git merge --ff-only origin/main` (jamais `reset --hard` ni `clean`).
5. `horizon-status.bat` doit indiquer « Environnement à jour » ; sinon `horizon-setup.bat`.
6. `horizon-start.bat -Light`, puis `horizon-status.bat` (API live/ready 200, worker prêt).
7. Après le démarrage, comparer l'installation au manifeste : seuls `.training-queue.sqlite` (migration 5 → 6) et
   `.horizon-security.sqlite` (initialisation au démarrage) peuvent différer.

## 4. Retour arrière : toujours par restauration de la sauvegarde

**Un simple `git checkout` de l'ancien code n'est pas un retour arrière complet.** Scénario rejoué sur données
synthétiques (journaux 206 et 207 de la campagne d'intégration) :

| Étape | Résultat |
|---|---|
| État M02 créé par l'ancien code (import, exclusion, période non fiable, ancien modèle) | lu par l'ancien code |
| Sauvegarde, passage à M03, réglage LightGBM modifié par l'utilisateur, nouvelle version publiée | `model_settings` capturé, version active créée |
| Ancien code sur les données M03 (copie isolée) | **lecture possible** (empreintes, exclusions, périodes, chargement des ventes ; colonne `day_status` ignorée) **mais** avant un entraînement l'ancien `upgrade_config` **remet le réglage à sa valeur par défaut** (3 007 → 3 000) et ignore `settings.yaml` ; le sens de `day_status` (jours imputés, inconnus) est perdu |
| Ancien code sur une file migrée par M03 (schéma 6) | **refus** : « Training queue database schema is newer than this application » |
| Restauration de la sauvegarde M02 dans un dossier neuf | **identique octet pour octet** à l'état M02 ; lue par l'ancien code ; file au schéma 5 acceptée |

Conclusion : **le retour arrière exige la restauration d'une sauvegarde compatible** (celle prise avant
l'intégration). La lecture directe des données M03 par l'ancien code n'est pas sûre.

Procédure :

1. `horizon-stop.bat` ; vérifier qu'aucune tâche n'est en cours.
2. **Archiver** l'état postérieur à l'intégration sans rien supprimer : renommer `workspaces`, `models`,
   `reports` en `…-apres-m03-<horodatage>` (ou les copier hors du dépôt). Ces données restent récupérables pour une
   nouvelle intégration.
3. Copier le contenu de `files/` de la sauvegarde vers les emplacements libérés (jamais par-dessus des fichiers
   existants), puis vérifier les empreintes contre `backup-manifest.json`.
4. Revenir à l'ancien code par un **revert** du commit de fusion sur une branche dédiée, ou un checkout détaché de
   `0606f28` (jamais de réécriture d'historique ni de force-push).
5. `horizon-start.bat`, `horizon-status.bat`, puis vérifier les espaces et modèles.

Les données publiées après l'intégration (nouvelles versions, autorisations, imports) ne sont **pas** reprises par
l'ancien code : elles restent dans l'archive de l'étape 2.

## 5. Ce qui n'est pas autorisé par ces procédures

- Aucun déploiement public : SEC-06 et SEC-07 restent ouverts
  ([SECURITY_TEST_REPORT.md](../security/SECURITY_TEST_REPORT.md)).
- Aucune purge de versions, de modèles ou de rapports ; aucune restauration par-dessus des données existantes.
- Aucun changement Vercel.
