# Maintenance du projet

## Nettoyage des caches : `horizon-clean.bat`

Le script `scripts/maintenance/clean-horizon.ps1` est **prudent par défaut** : sans option, il dresse
l'inventaire et ne supprime rien.

```bat
horizon-clean.bat                                   :: inventaire (défaut), rien n'est supprimé
horizon-clean.bat -Mode DryRun -IncludePipCache     :: simulation journalisée
horizon-clean.bat -Mode Execute                     :: suppression (Horizon doit être arrêté)
horizon-clean.bat -Mode Execute -IncludePipCache    :: + cache pip partagé (option globale explicite)
```

### Principe : preuve d'appartenance, sinon conservation

Un élément n'est supprimable que si son appartenance à Horizon est **démontrée**. Son nom, ou la présence
de fichiers aux noms familiers (`pipeline.yaml`, `original/`…), ne suffit jamais. En cas de doute, ou si
un contrôle du système de fichiers échoue, l'élément est conservé et la raison est journalisée.

| Candidat | Preuve d'appartenance exigée |
|---|---|
| `__pycache__`, `.pytest_cache`, `.mypy_cache`, `.ruff_cache` **dans le dépôt** | chemin réel sous la racine du dépôt (aucun lien ni jonction sur le trajet), hors `.git`, `venv`, `node_modules` et hors `workspaces/`, `data/`, `models/`, `reports/`, `archive/` à la racine, et **aucun fichier suivi par Git** à l'intérieur |
| `%TEMP%\pdv_tests_*`, `%TEMP%\horizon-qa-*` | marqueur `.horizon-owner.json` à leur racine (voir ci-dessous) |
| Cache pip (option explicite `-IncludePipCache`) | aucune : il est partagé entre projets, d'où l'option explicite, jamais activée par défaut |

**Jamais candidat** : `%TEMP%\pytest-of-<utilisateur>`. Ce répertoire est partagé par tous les projets
Python de la machine, il n'est donc ni parcouru ni supprimé.

**Refus systématique, même avec une preuve d'appartenance** :
- élément qui est, ou qui contient, un lien symbolique ou une jonction ;
- élément qui contient une base SQLite (`.sqlite`, `.sqlite3`, `.db` et leurs `-wal`, `-shm`, `-journal`) ;
- élément qui contient un fichier `.env*` ;
- élément qui contient un fichier suivi par Git ;
- élément dont l'inspection complète échoue (droits, fichier verrouillé) ;
- élément pour lequel le contrôle Git est impossible.

Tous les contrôles sont **refaits juste avant chaque suppression**. L'exécution est refusée tant
qu'Horizon tourne.

### Marqueur de propriété des artefacts temporaires

Tout dossier temporaire créé hors du dépôt par Horizon (tests, recettes QA) doit contenir, à sa racine :

```json
{"owner": "horizon", "project": "prediction-de-vente", "kind": "pytest-session"}
```

`kind` vaut `pytest-session` (écrit par `tests/conftest.py`) ou `qa-run` (recettes QA futures, dossier
`%TEMP%\horizon-qa-*`). Un dossier sans marqueur valide, ou dont le marqueur désigne un autre propriétaire,
n'est jamais supprimé par l'outil. Les dossiers anciens, antérieurs au marqueur, se suppriment à la main
après vérification.

### Tests

`tests/unit/test_clean_horizon.py` vérifie tous ces cas dans un bac à sable synthétique (faux dépôt Git,
faux `%TEMP%`, faux `HORIZON_HOME`) : cache légitime, cache d'un projet étranger, répertoire pytest
partagé, `.env`, SQLite, fichier suivi, jonction, lien symbolique, inspection impossible, absence de
preuve, et les trois modes. La CI Windows exécute ces tests sous PowerShell 5.1 et 7.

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
