# Démarrage local sous Windows, sans Docker

Ce guide lance Horizon (API, interface web et worker d'entraînement) directement sous Windows 10/11, sans
Docker ni WSL. Les quatre lanceurs `.bat` sont à la racine du dépôt. Ils appellent les scripts PowerShell 5.1
de `scripts/windows/`.

| Action | Commande | Code retour |
|---|---|---|
| Installer ou mettre à jour l'environnement | `horizon-setup.bat` | 0 = prêt |
| Démarrer | `horizon-start.bat` | 0 = prêt, 1 = API non prête (tout est arrêté), 2 = worker non prêt |
| État | `horizon-status.bat` | 0 |
| Arrêter | `horizon-stop.bat` | 0 = arrêté, 3 = entraînement encore en cours (relancer plus tard ou `-Force`) |
| Nettoyer les caches | `horizon-clean.bat` | voir [MAINTENANCE_PROJET.md](MAINTENANCE_PROJET.md) |

## 1. Installation (une fois, puis après chaque changement de dépendances)

Prérequis : Python 3.11 à 3.14 pour Windows (python.org), accessible via `py` ou `python`.

```bat
horizon-setup.bat
```

- Crée un seul environnement : `%LOCALAPPDATA%\Horizon\venv`. Il est hors du dépôt, ne contient aucune
  donnée et n'est jamais versionné.
- Installe les versions exactes de `requirements.lock`, plus `requirements-dev.txt` (tests et lint).
  `-RuntimeOnly` n'installe que l'exécution.
- Écrit une empreinte SHA-256 des fichiers de dépendances. Un nouveau `horizon-setup.bat` ne réinstalle
  rien si elles n'ont pas changé ; `-Force` réinstalle quand même.
- `horizon-start.bat` refuse de démarrer si l'empreinte ne correspond plus. Il faut alors relancer
  `horizon-setup.bat`.
- Le Python système n'est jamais modifié.

Première identité administrateur (une seule fois, invite interactive) :

```bat
%LOCALAPPDATA%\Horizon\venv\Scripts\python -m src.security.cli bootstrap-platform-admin
```

## 2. Démarrage

```bat
horizon-start.bat                   :: http://127.0.0.1:8000
horizon-start.bat -Port 8010        :: autre port
horizon-start.bat -Light            :: mode léger (voir § 5)
horizon-start.bat -NoWorker         :: API seule ; les entraînements attendent en file
```

Avant de lancer quoi que ce soit, le script vérifie :
- que l'environnement est à jour ;
- qu'Horizon ne tourne pas déjà ;
- que le port est libre ;
- qu'au moins 700 Mo de mémoire sont disponibles (`-MinFreeMB`, ou `-Force` pour passer outre).

Il attend ensuite `/health/ready` = 200 et un dispatcher prêt, au plus 120 s (`-ReadyTimeoutSec`). En cas
d'échec, il arrête tout ce qu'il vient de lancer : aucun processus orphelin ne reste.

Configuration appliquée :
- **Accès** : écoute sur `127.0.0.1` uniquement ; l'application n'est jamais exposée sur le réseau.
- **Mode local « loopback »**, déjà documenté dans `.env.example` : `HORIZON_ENV=development`,
  `HORIZON_COOKIE_SECURE=0` (pas de HTTPS en local) et `HORIZON_ALLOWED_HOSTS=127.0.0.1,localhost`.
  L'authentification, le CSRF, l'isolation entre organisations et les contrôles de santé restent actifs.
- **Ressources** : `HORIZON_MAX_WORKERS=1` (un entraînement à la fois), `HORIZON_NUMERIC_THREADS=1` et
  `HORIZON_PERSISTENT_QUEUE=1`, la même file SQLite que sous Docker.
- **Variables déjà définies** : une variable `HORIZON_*` présente dans l'environnement est respectée.
- **Données** : `workspaces/` du dépôt, comme sous Docker, ou `-WorkspacesDir <dossier>` (par exemple pour
  une recette sur données synthétiques).
- **Journaux** : `%LOCALAPPDATA%\Horizon\logs\api-*.log` et `worker-*.log`.

> **Limite connue.** Ne redirigez pas la sortie du lanceur vers un pipe (`horizon-start.bat | ...`).
> Sous PowerShell 5.1, les processus lancés héritent du pipe, et la commande appelante attendrait leur arrêt.
> Ce cas ne se présente pas en usage normal (double-clic ou terminal).

## 3. État

```bat
horizon-status.bat
```

La commande affiche :
- la version de Python et l'état de l'environnement ;
- la branche et le SHA Git ;
- pour l'API et le worker, la mémoire RSS et privée, ainsi que le CPU cumulé, calculés sur tout l'arbre
  de processus ;
- `live` et `ready` ;
- les compteurs de la file d'entraînement et l'état du dispatcher ;
- la mémoire disponible sur Windows.

## 4. Arrêt

```bat
horizon-stop.bat                    :: arrêt propre
horizon-stop.bat -TimeoutSec 600    :: attendre plus longtemps un entraînement en cours
horizon-stop.bat -Force             :: au-delà du délai, terminer le worker
```

Le script n'arrête que les processus dont il démontre la propriété : PID enregistré, même heure de
démarrage, interpréteur du venv Horizon et module attendu dans la ligne de commande. Les autres programmes
Python de la machine ne sont jamais touchés. Sous Windows, le `python.exe` d'un venv est un lanceur qui
démarre l'interpréteur réel en processus enfant : l'arrêt vise donc l'arbre entier.

**Worker.** L'arrêt passe par un fichier de demande (`HORIZON_STOP_FILE`). Le worker cesse de prendre de
nouvelles tâches, termine celles qu'il a acceptées, puis sort. Avec `-Force`, un entraînement interrompu
est repris de manière conservatrice par la file au démarrage suivant.

**API.** Uvicorn ne propose pas d'arrêt à distance sous Windows. Le processus est donc terminé. Les
écritures d'état sont atomiques ou journalisées (ING-05), et les imports tournent dans un sous-processus
rattaché à un Job Object Windows, qui s'arrête avec l'API.

## 5. Mode léger et mémoire

**Ce que désactive `-Light`, et rien d'autre.** Le mode léger positionne `HORIZON_WARMUP=0`, ce qui
empêche le démarrage du fil `horizon-warm` (`service.start_keeper`). Ce fil recalcule toutes les 20 s,
pour chaque espace qui a des données, le tableau de bord, les prévisions, le plan, la performance, le
suivi et les bandes, aux horizons 7, 14 et 28 jours. En mode léger, ces mêmes fonctions s'exécutent à la
première consultation de la page : les résultats sont identiques, seul le moment du calcul change.
Restent actifs dans les deux modes :
- la validation de la configuration de sécurité ;
- l'initialisation de la base de comptes ;
- la file persistante ;
- le nettoyage des imports interrompus ;
- l'authentification, le CSRF et l'isolation entre organisations ;
- les contrôles de santé ;
- le worker.

Vérification : les réponses du tableau de bord, des prévisions, de la performance, de la qualité et du
suivi, aux trois horizons, ont la même empreinte SHA-256 en mode normal et en mode léger.

Au démarrage normal, l'API prépare en arrière-plan tous les espaces existants. La première consultation
est alors plus rapide, mais cette préparation occupe de la mémoire. `-Light` (`HORIZON_WARMUP=0`)
supprime cette préparation : chaque espace est chargé à sa première consultation.

Mesures sur données synthétiques (un espace entraîné, Python 3.14, Windows 11) :

| Mode | Phase | API privée / RSS | Worker privée / RSS |
|---|---|---|---|
| Normal | prêt, puis stable à 30 s | 149 / 196 Mo | 18 / 37 Mo |
| Léger | prêt, puis stable à 30 s | **88 / 123 Mo** | 18 / 37 Mo |
| Normal ou léger | après consultation (tableau de bord, prévisions, performance) | 149 / 197 Mo | 18 / 37 Mo |
| — | pendant un entraînement (pic) | inchangée | 267 / 266 Mo, puis retour à 21 Mo |

Temps de démarrage jusqu'à « prêt » : 6 à 7 s. Première consultation : 1,7 s en mode normal, 3,1 s en
mode léger. Le mode léger convient pour garder Horizon ouvert sans l'utiliser, ou quand la mémoire est
limitée.

## 6. Dépannage

| Symptôme | Action |
|---|---|
| « Les dépendances ont changé » | `horizon-setup.bat` |
| « Le port 8000 est déjà utilisé » | `horizon-start.bat -Port 8010`, ou fermer le programme qui occupe le port |
| « Mémoire disponible insuffisante » | Fermer des applications ; dernier recours : `-Force` |
| Code 1 au démarrage | Lire le journal indiqué, `%LOCALAPPDATA%\Horizon\logs\api-*.err.log` |
| Code 3 à l'arrêt | Un entraînement se termine : relancer plus tard, ou `-TimeoutSec`, ou `-Force` |
| Exécution de scripts désactivée | Les `.bat` utilisent `-ExecutionPolicy Bypass` pour ce seul appel ; la politique de la machine n'est pas modifiée |

Docker reste disponible et inchangé (voir [run.md](run.md)). Les deux modes partagent `workspaces/` :
**ne les lancez jamais en même temps** sur le même dossier.
