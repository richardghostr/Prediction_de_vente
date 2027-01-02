# Guide de l'administrateur Horizon

Pour la personne qui installe Horizon sur un poste Windows, crée les comptes et gère les organisations, en
**développement local**. Horizon n'est pas prêt pour une exposition publique (SEC-06 et SEC-07 ouverts).
L'utilisation quotidienne est décrite dans `GUIDE_UTILISATEUR.md` ; ce guide ne la répète pas.

## 1. Démarrer, arrêter, vérifier

Détail : `docs/DEMARRAGE_LOCAL_WINDOWS.md`.

| Action | Commande |
|---|---|
| Installer ou mettre à jour l'environnement | `.\horizon-setup.bat` (réinstalle seulement si les dépendances changent) |
| Démarrer l'application et le worker | `.\horizon-start.bat` (`-Light` : sans préchauffage) |
| État, mémoire, file d'attente | `.\horizon-status.bat` |
| Arrêter | `.\horizon-stop.bat` (arrête seulement les processus Horizon dont la propriété est prouvée) |
| Premier administrateur de plateforme | `& $PY -m src.security.cli bootstrap-platform-admin` (console locale) |
| Réinitialiser un mot de passe | `& $PY -m src.security.cli reset-password` (console locale seulement ; aucune réinitialisation par courriel) |

`$PY` désigne `%LOCALAPPDATA%\Horizon\venv\Scripts\python.exe`. Ne lancez jamais Horizon en natif et sous Docker
sur le même dossier `workspaces\`.

## 2. Rôles

Source unique : `src/serve/permissions.py`. Matrice complète : `CONTRAT_INTERFACE_ADMINISTRATION.md` §3.

| Rôle | Peut | Ne peut pas |
|---|---|---|
| Lecteur | tout consulter dans les espaces de son organisation | exporter, importer, lancer un calcul, déclarer une décision |
| Analyste | en plus : exporter, importer, autoriser et lancer les entraînements, saisir l'inventaire, recalculer, simuler | gérer les membres |
| Administrateur d'organisation | en plus : membres, invitations et leur révocation, journal d'activité, créer ou supprimer un espace | agir sur une autre organisation |
| Administrateur de plateforme | créer une organisation, administrer toute organisation, rattacher un espace à une autre organisation | **lire les données d'un espace sans en être membre** (sauf l'espace de démonstration) |

Un rôle vaut pour tous les espaces de l'organisation. Un bouton masqué n'est pas une protection : le serveur refuse
toute action non autorisée (403). Le dernier administrateur d'une organisation ne peut pas être retiré ni rétrogradé
(409).

## 3. Invitations

- Une invitation est un lien à usage unique, lié à une adresse et à un rôle, valable 72 heures. Aucun courriel n'est envoyé :
  le lien est affiché une seule fois, à la création ; transmettez-le vous-même par un canal sûr.
- Administration › Membres › Invitations : les invitations en attente d'abord ; « Révoquer l'invitation » rend le lien
  inutilisable. L'historique (acceptées, expirées, révoquées) est repliable.
- Après l'intégration du schéma d'identité v2 : les liens émis **avant** restent valides jusqu'à leur expiration ;
  révoquez ceux qui ne doivent plus servir (`PROCEDURE_INTEGRATION_ET_RESTAURATION.md` §6).

## 4. Données et sauvegardes

- Les données d'un espace sont des versions immuables ; un import ne remplace jamais une version en silence
  (`docs/module_03/VERSIONNEMENT_ET_LIGNEE.md`). Le retour à une version antérieure se fait depuis Vos données ›
  Historique.
- Sauvegarde à froid (application arrêtée) : `scripts/maintenance/cold_backup.py backup`, puis `verify` ; restauration
  dans un dossier vide avec `restore`, contrôle avec `compare` (`docs/module_05/PROCEDURES_INTEGRATION_ET_RETOUR_ARRIERE.md`).
  Une sauvegarde est refusée si une base SQLite est encore ouverte (fichiers `-wal` ou `-shm` présents).
- Archivage des journaux (simulation par défaut) : `& $PY -m src.evaluation.journal_cli archive` (prévisions émises),
  `& $PY -m src.inventory.journal_cli archive` (décisions de stock).
- Nettoyage : `.\horizon-clean.bat` (inventaire seul par défaut, `docs/MAINTENANCE_PROJET.md`).

## 5. Mise à jour vers la version du module 06

Procédure, contrôles et retour arrière : `PROCEDURE_INTEGRATION_ET_RESTAURATION.md`. À retenir :

- sauvegarde à froid vérifiée **avant** ;
- la base d'identité passe en v2 au premier démarrage (une table ajoutée, rien de modifié) ;
- la commande `src.security.cli` ouvre aussi la base d'identité : lancée avec la nouvelle version, elle la migre de la
  même façon ; ne l'utilisez qu'après la sauvegarde ;
- une version antérieure d'Horizon refuse ensuite de démarrer : le retour arrière exige de restaurer la sauvegarde.

## 6. En cas de problème

| Symptôme | Vérification |
|---|---|
| Page de connexion en boucle | `horizon-status.bat` (API prête ?) ; cookies du navigateur ; date du poste |
| Un membre ne voit plus un espace | son appartenance et son rôle dans Administration › Membres ; le journal d'activité |
| « Calcul en cours » qui ne finit pas | `horizon-status.bat` (worker actif, tâche `running`) ; le journal du worker |
| Démarrage refusé « schema is newer than this application » | version d'Horizon plus ancienne que la base : réinstallez la version à jour ou restaurez la sauvegarde |

Aucun secret n'est affiché par l'interface, les journaux ou les exports. Ne copiez jamais un fichier `.env` ni une base
SQLite dans un ticket ou un message.
