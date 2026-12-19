# Module 03 — Rapport d'intégration dans `main` (19 décembre 2026)

> **État courant consolidé (19/12/2026)** : ce rapport reste l'historique de sa date. Statuts à jour de SEC-06, SEC-07, Docker non root et GitGuardian : [RAPPORT_CONSOLIDATION_MODULES_01_02_03.md](../RAPPORT_CONSOLIDATION_MODULES_01_02_03.md).

Intégration autorisée explicitement par l'utilisateur après validation du rapport L10. Exécution native Windows,
sans Docker, sans déploiement, sans nouveau venv ni réinstallation, sans entraînement ni import sur les données
réelles. Les noms des espaces, comptes et organisations réels ne sont pas reproduits ici.

## 1. SHA avant et après

| | SHA |
|---|---|
| `main` avant intégration | `0606f28` |
| Branche du module 03 (tête de la PR) | `a853c68` |
| Commit de fusion (`main` après intégration) | `96243ad` |
| Arbre installé = arbre fusionné = arbre de la branche M03 | `bcd5622` (identiques) |

## 2. État final de la PR #19

Passée de brouillon à « prête pour revue », puis **fusionnée** le 19/12/2026 à 07:40 UTC. Branche
`feature/module-03-data-engineering` **conservée**.

## 3. Méthode de fusion

Commit de fusion (`gh pr merge --merge`), conditionné à la tête attendue (`--match-head-commit a853c68…`) :
historique des 73 commits du module conservé, aucun squash, aucun force-push. Contrôles préalables : `main` inchangé
et contenu dans la branche ; PR `MERGEABLE` / `CLEAN` ; diff de 250 fichiers sans secret, base SQLite, modèle,
donnée réelle ni archive ; `vercel.json` : `git.deploymentEnabled: false`.

## 4. CI du commit fusionné

`96243ad` : **5/5 tâches vertes** (suite complète Linux Python 3.11 et lint ; worker Windows 3.11 et 3.14 ; cycle de
vie et nettoyage Windows ; scripts PowerShell 5.1 et 7). GitGuardian ne s'exécute que sur les PR : « pass » sur
`a853c68`. Les 4 incidents historiques restent non classifiés.

## 5. Sauvegarde réalisée

Horizon était arrêté (API et worker ; file : `cancelled=2, done=12, failed=8`, aucune tâche active) ; aucun journal
SQLite en attente ; aucun import en cours. Racine des espaces : `workspaces/` du dépôt (aucun chemin personnalisé).

Copie à froid dans un dossier neuf hors du dépôt (`%USERPROFILE%\HorizonBackups\avant-m03-20261219-083701`),
avant toute modification du checkout :

| Racine | Fichiers | Taille |
|---|---|---|
| `workspaces` (dont bases d'identité et de file) | 1 016 | 2,57 Gio |
| `models` | 43 | 36 Mio |
| `data` | 16 | 120 Mio |
| `archive` | 41 | 16 Mio |
| `reports` (dont le dossier non suivi `20261215-235024`) | 24 | 3,5 Mio |
| `notebooks`, `configs`, `.env` (sensible, non affiché) | 4 | 1 Mio |
| **Total** | **1 144** | **2,75 Gio** |

Manifeste `backup-manifest.json` (dans la sauvegarde, non versionné : il liste des noms de fichiers réels) : date,
SHA source `0606f28`, racines, empreinte SHA-256 de chaque fichier, empreinte globale `4c3ef757…`.

## 6. Résultat de vérification

- Empreinte de chaque fichier identique à la source avant copie, après copie et dans la copie : **ok**.
- `PRAGMA integrity_check` : **ok** pour les deux bases.
- Après intégration et démarrage, revérification complète : sauvegarde **intacte** (1 144 / 1 144).

## 7. Test de retour arrière synthétique

Rejoué dans un dossier isolé avec l'ancien code (`0606f28`, worktree temporaire) et le code M03 :

1. état M02 (import, exclusion, période non fiable, ancien modèle) ; 2. sauvegarde ; 3. passage à M03 ; 4. réglage
LightGBM modifié et nouvelle version publiée ; 5. ancien code sur une copie de l'état M03 ; 6. restauration dans un
dossier neuf ; 7. ancien code sur la restauration.

| Constat | Résultat |
|---|---|
| Ancien code sur données M03 | lecture possible (empreintes, exclusions, périodes, ventes) ; **réglage utilisateur remis par défaut** (3 007 → 3 000) avant entraînement ; `day_status` ignoré |
| Ancien code sur file migrée (schéma 6) | **refusée** |
| Restauration | **identique octet pour octet** à l'état M02, lue par l'ancien code, file au schéma 5 acceptée |

**Décision documentée : le retour arrière nécessite la restauration d'une sauvegarde compatible**, avec archivage
séparé des données postérieures à l'intégration
([PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md](PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md) § 4).

## 8. Compatibilité constatée (installation réelle, lecture seule)

- 8 espaces listés ; 7 avec configuration, données et modèles lisibles par le code fusionné ; le 8ᵉ est un espace
  vide jamais importé (sans configuration ni exécution), comme avant.
- 39 exécutions et 238 fichiers de modèles présents ; aucun modifié.
- Tous les espaces : `unversioned`, politique `required`, aucun registre : **la prochaine préparation des
  prévisions demandera l'autorisation** (version historique créée seulement à ce moment, sur accord explicite).
- Comparaison au manifeste après démarrage : **seuls deux fichiers diffèrent** :
  `.training-queue.sqlite` (migration technique 5 → 6 ; 22 tâches conservées) et `.horizon-security.sqlite`
  (initialisation au démarrage ; schéma 1 inchangé ; organisations, comptes, appartenances et liaisons en même
  nombre). Aucune donnée, configuration, exécution, modèle ou rapport modifié, ajouté ou supprimé.
- Tests ciblés après intégration (même arbre) : **122 réussis** (autorisation, anciennes routes, file,
  versionnement et sauvegarde, migration des chemins, migration d'identité, restauration, traçabilité).
- Recette HTTP synthétique après intégration (serveur isolé, port 8017, données synthétiques) : **144/144**, dont
  import guidé, refus sans autorisation, autorisation, entraînement réel léger, prévisions.

## 9. État du checkout principal

`main` à `96243ad` par **avance rapide** (`merge --ff-only`) ; aucune modification locale ; le dossier non suivi
`reports/20261215-235024/` et les fichiers ignorés (`workspaces/`, `models/`, `data/`, `archive/`, `.env`) sont
conservés. Environnement `%LOCALAPPDATA%\Horizon\venv` : « à jour », aucune réinstallation.

## 10. Recette native

`horizon-start.bat -Light` (mode léger : mémoire disponible 2,5 Gio au démarrage) :

| Contrôle | Résultat |
|---|---|
| Démarrage API et worker | prêts ; aucun message d'erreur dans les journaux de démarrage |
| Santé (live / ready) | 200 / 200 |
| Worker (dispatcher) | prêt |
| Page d'accueil / connexion | 200, en-têtes CSP, `X-Frame-Options`, `Referrer-Policy` présents |
| Assistant d'import et autorisation | modules servis identiques au code fusionné ; routes `/imports` et `training-consent` protégées (401 sans session) |
| Authentification | non contournée ; aucune connexion au compte de l'utilisateur |

Contrôles à faire par l'utilisateur dans son compte (aucune écriture nécessaire) : se connecter ; ouvrir un espace
existant (prévisions, page Modèles, rapports affichés comme avant) ; ouvrir **Données** (assistant en 5 étapes
visible) ; cliquer **Préparer les prévisions** puis **annuler** à la fenêtre d'autorisation (elle doit demander
l'autorisation de la version actuelle).

## 11. État des données réelles

Aucune donnée supprimée, réécrite ou importée ; aucun entraînement ; aucun modèle modifié ; aucune migration
métier. Seules modifications : migration technique de la file (5 → 6) et écriture d'initialisation de la base
d'identité, toutes deux au démarrage, et toutes deux couvertes par la sauvegarde.

## 12. Ressources utilisées

Disque : 2,75 Gio pour la sauvegarde (79 Gio libres avant). Mémoire disponible pendant l'opération : 2,5 à
4,2 Gio. Horizon en mode léger : API 130 Mio RSS, worker 35 Mio RSS. Aucun nouveau venv, aucun conteneur.
Dossiers synthétiques de recette et worktree temporaire de l'ancien code supprimés après usage (≈ 30 Mio).

## 13. Réserves restantes (acceptées par l'utilisateur, non retirées)

ING-16 et ING-24 partiels ; limites de volume inchangées ; SEC-06 et SEC-07 ouverts ; qualification Docker non
root ; 4 incidents GitGuardian historiques non classifiés ; pas de test avec un lecteur d'écran réel ; double
normalisation à optimiser (D77) ; réduction des copies de données sur disque. **Exposition publique interdite.**

## 14. Lancer et arrêter Horizon

```bat
horizon-start.bat -Light   :: démarrage (mode léger) ; sans -Light : préparation des espaces en arrière-plan
horizon-status.bat         :: état, mémoire, file
horizon-stop.bat           :: arrêt propre (attend la fin d'un entraînement en cours)
horizon-setup.bat          :: seulement si l'état indique que les dépendances ont changé
```

## 15. Verdict de clôture du module 03

**Module 03 clôturé pour le développement local et intégré dans `main`**, avec les réserves du § 13.

## 16. Conditions pour commencer le module 04

| Condition | État |
|---|---|
| Module 03 fusionné, CI verte sur le commit de fusion | remplie |
| Sauvegarde vérifiée de l'installation et procédure de retour arrière éprouvée | remplie |
| Installation réelle démarrée et lisible avec le code fusionné | remplie (contrôles du compte à faire par l'utilisateur, § 10) |
| Transmission ([TRANSMISSION_MODULE_04.md](TRANSMISSION_MODULE_04.md)) | prête |
| Autorisation explicite de l'utilisateur pour démarrer M04 | **non donnée** : M04 non commencé |
