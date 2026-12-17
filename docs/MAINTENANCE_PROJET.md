# Maintenance du projet

## Nettoyage des caches : `horizon-clean.bat`

Le script `scripts/maintenance/clean-horizon.ps1` est **prudent par défaut** : sans option, il dresse
l'inventaire et ne supprime rien.

```bat
horizon-clean.bat                                   :: inventaire (défaut), rien n'est supprimé
horizon-clean.bat -Mode DryRun -IncludePipCache     :: simulation journalisée
horizon-clean.bat -Mode Execute                     :: suppression (Horizon doit être arrêté)
horizon-clean.bat -Mode Execute -IncludePipCache    :: + cache de téléchargement pip
```

### Ce qui peut être supprimé (liste stricte)

| Élément | Emplacement | Pourquoi c'est sans risque |
|---|---|---|
| `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache` | dépôt, hors répertoires protégés | régénérés automatiquement |
| `pdv_tests_*` | `%TEMP%` | temporaires de la suite de tests ; seuls ceux de forme reconnue sont retenus |
| `pytest-of-<utilisateur>` | `%TEMP%` | temporaires de pytest |
| Cache pip (avec `-IncludePipCache`) | `pip cache dir` | téléchargements seulement (`pip cache purge`), aucun paquet n'est désinstallé |

### Ce qui n'est jamais supprimé

- **Environnement et code** : le venv (`%LOCALAPPDATA%\Horizon\venv`), `.git`, les branches, les stashes.
- **Données métier** : `workspaces/`, `data/`, `models/`, `reports/`, `archive/`.
- **Fichiers sensibles** : toute base SQLite et ses fichiers associés (`-wal`, `-shm`, `-journal`), les
  fichiers `.env`, la configuration utilisateur.
- **Hors périmètre** : les caches globaux npm, Conda ou d'autres outils, les données d'autres projets, les
  installations Python.

### Protections

- Seuls le dépôt et `%TEMP%` sont autorisés ; tout autre chemin est refusé.
- Un élément situé sous un répertoire protégé est refusé.
- Un élément qui est, ou qui contient, un lien symbolique ou une jonction est refusé : la suppression ne
  suit jamais un lien hors du périmètre.
- Un élément qui contient une base SQLite ou un `.env` est refusé.
- Un dossier `pdv_tests_*` dont le contenu n'est pas reconnu est conservé.
- Chaque élément est revérifié juste avant sa suppression.
- L'exécution est refusée tant qu'Horizon tourne.
- Toutes les décisions, refus compris, sont journalisées dans
  `%LOCALAPPDATA%\Horizon\logs\clean-<mode>-<horodatage>.log`.
- Aucune tâche planifiée n'est créée. Une exécution automatique demanderait l'accord explicite du
  propriétaire.

## Environnements Python

- **Un seul environnement de travail** : `%LOCALAPPDATA%\Horizon\venv`, créé par `horizon-setup.bat`.
- **Recettes isolées** (anciennes versions, QA) : créer un venv temporaire hors du dépôt, puis le supprimer
  une fois la recette terminée et ses rapports archivés. Les rapports QA, les JSON et les journaux se
  conservent ; le venv, non.
- **Ne jamais** installer ou désinstaller de paquets dans le Python global.

## Dépendances

| Fichier | Contenu | Usage |
|---|---|---|
| `requirements.txt` | bornes minimales d'exécution | développement souple |
| `requirements.lock` | versions exactes validées (54 épinglages) | Docker, CI, `horizon-setup.bat` |
| `requirements-dev.txt` | + pytest, flake8 | tests et lint |
| `requirements-notebooks.txt` | + nbformat, nbconvert, ipykernel | notebooks seulement |

Pour changer une dépendance :
1. modifier `requirements.txt` ;
2. régénérer et vérifier le lock (`pip install -r requirements.txt` dans un venv neuf, `pip check`, puis la
   suite complète) ;
3. lancer `horizon-setup.bat`, qui détecte le changement grâce à l'empreinte.

Pas de mise à jour massive : une dépendance à la fois, et la suite complète à chaque changement.

## Worktrees Git

- On garde le checkout principal et les worktrees des travaux en cours.
- Pour supprimer un worktree terminé :

  ```bash
  git worktree remove <chemin>
  git worktree prune
  ```

  Ne jamais effacer le répertoire à la main, ni utiliser `--force` pour passer outre des modifications.
- Avant de retirer un worktree, vérifier `git status` (propre) et que ses commits sont poussés.

## Dépôt Git

- `git gc` standard est autorisé, mais jamais `--prune=now`.
- Pas de réécriture d'historique, pas de `reset --hard`, pas de `clean -fdx`, pas de force push.
- `git count-objects -vH` donne la taille du dépôt.

## Routine suggérée (manuelle)

1. `horizon-stop.bat`
2. `horizon-clean.bat` (inventaire), puis `horizon-clean.bat -Mode Execute` si le résultat convient.
3. `git worktree list` : retirer les worktrees terminés comme indiqué ci-dessus.
4. `horizon-setup.bat` après toute mise à jour des dépendances.
