# Rapport : maintenance, nettoyage et runtime natif Windows (17/12/2026)

Branche : `maintenance/project-cleanup-native-runtime`, créée depuis `main` (`2c80365`). Aucune
fonctionnalité métier n'a été ajoutée ; le module 03 n'a pas été modifié. Les mesures ont été prises sur
le poste de développement (Windows 11, 15,25 Gio de RAM, Python 3.14.1).

## 1. Indicateurs avant / après

| Indicateur | Avant | Après | Gain |
|---|---|---|---|
| Espace libre sur C: (mesuré) | 40,8 Gio | 50,1 Gio | **+9,3 Gio** |
| Dépôt principal (dont `workspaces` 2,6 Go) | 2,8 Go | 2,8 Go | 0 (données préservées) |
| `.git` | 23 Mo (2 016 objets libres) | 12 Mo (1 pack) | −11 Mo |
| Venvs Horizon | 6 venvs, environ 4,5 Go | 1 venv, 0,68 Go | −5 venvs, environ −3,8 Go |
| Répertoires QA (`Horizon-QA`, `Temp\Horizon-Module02-QA`) | 3,0 Go + 1,6 Go | 27 Mo + 1 Mo | environ −4,6 Go |
| Temporaires de tests (`pdv_tests_*`, pytest) | 180 dossiers, 642 Mo | 0 | −642 Mo |
| Cache de téléchargement pip | 5,27 Go | 0 | −5,27 Go |
| Worktrees Git | 15 | 3 | −12 |
| Dépendances directes (exécution / dev / notebooks) | 17 / 5 / — | 17 / 2 / 3 (fichier séparé) | 3 outils sortis du dev |
| Épinglages `requirements.lock` | 59 | 54 | −5 |
| Paquets installés (venv d'exécution + dev) | non mesuré pour l'ancien venv | 63 | — |
| RAM de l'API au démarrage (privée / RSS, avec un espace) | 149 / 196 Mo (normal) | 88 / 123 Mo (`-Light`) | −61 Mo en mode léger |
| RAM du worker au repos (privée / RSS) | — | 18 / 37 Mo | — |

**Comment lire les gains.**
- L'espace **réellement libéré** est le seul chiffre mesuré sur le disque : +9,3 Gio. Il tient compte
  des 0,68 Go du nouveau venv ainsi que de l'activité des autres programmes du poste, et ne compte donc
  rien deux fois.
- Les tailles par catégorie, au § 2, sont mesurées avant suppression. Leur somme (≈ 10,5 Go) correspond
  à l'espace **théoriquement récupérable**.
- Docker n'a pas été lancé pendant cette mission (consigne). La colonne « Avant » de la RAM ne compare
  donc pas Docker au natif ; elle compare le mode natif normal au mode natif léger, dans les mêmes
  conditions.

## 2. Espace récupéré par catégorie

| Catégorie | Taille mesurée | Méthode |
|---|---|---|
| Cache de téléchargement pip | 5 269 Mo | `pip cache purge` (aucun paquet désinstallé) |
| 5 venvs de recette redondants | 3 824 Mo | suppression après validation du venv unique (suite complète identique) |
| 12 worktrees terminés (dont 1 `.venv` de 706 Mo) | ≈ 760 Mo | `git worktree remove`, puis `git worktree prune` |
| Temporaires de tests et caches Python | 651 Mo | 179 `pdv_tests_*`, `pytest-of-*`, `__pycache__`, `.pytest_cache` |
| Objets Git | 11 Mo | `git gc` standard |

**Correctif après revue.** Le nettoyage manuel du 17/12 a supprimé `%TEMP%\pytest-of-<utilisateur>` (22 Mo).
Ce répertoire est partagé par tous les projets Python de la machine : il pouvait contenir des temporaires
de pytest appartenant à d'autres projets. pytest les recrée à chaque session et ne conserve que les trois
dernières, mais leur appartenance à Horizon n'était pas démontrée. Depuis, `clean-horizon.ps1` exige une
preuve d'appartenance et ne considère plus jamais ce répertoire (voir
[MAINTENANCE_PROJET.md](MAINTENANCE_PROJET.md)).

Chaque venv a été vérifié avant suppression : aucun processus actif, structure standard uniquement
(`Include`, `Lib`, `Scripts`, `share`, `pyvenv.cfg`), aucun lien. Chaque worktree était propre, et ses
commits étaient accessibles depuis une branche distante.

## 3. Éléments conservés par précaution

- **Sauvegardes et preuves** :
  - `horizon-backup-20261215-134604` (2,5 Go, à côté du dépôt) : sauvegarde de restauration des
    workspaces, modèles et rapports ;
  - les rapports, JSON, journaux et sauvegardes des anciens dossiers QA (quelques Mo), conservés comme
    preuves de recette.
- **Contenu non suivi du dépôt** :
  - `reports/20261215-235024/`, non suivi ;
  - `archive/legacy_20261211/` (17 Mo, non suivi), dont l'utilité n'est pas établie.
- **Git** :
  - toutes les branches locales et distantes (aucune n'a été supprimée) ;
  - les worktrees `module03-dev` (travaux du module 03) et `maintenance` ;
  - les données de configuration de recette du dossier `horizon-qa-*` resté dans `%TEMP%`.
- **Code signalé par Vulture mais conservé** : voir § 5.

## 4. Dépendances

**Retirées**
- **Extra `uvicorn[standard]`** : retire `httptools`, `python-dotenv`, `uvloop`, `watchfiles` et
  `websockets`. Le projet n'utilise ni websocket, ni `--reload`, ni `--env-file`. Uvicorn se rabat sur
  `h11` et sur la boucle asyncio standard, comme c'était déjà le cas sous Windows, où `uvloop` ne
  s'installe pas.
- **`nbformat`, `nbconvert` et `ipykernel` sortis de `requirements-dev.txt`** : ni le code, ni les
  tests, ni la CI ne les importent. Ils restent disponibles via `requirements-notebooks.txt`, et les
  notebooks historiques sont conservés.

**Conservées**
- **Dépendances d'exécution** : toutes sont utilisées par le code.
  - Données et calcul : pandas, numpy.
  - Modèles : scikit-learn, lightgbm, xgboost, statsmodels, joblib.
  - Configuration et validation : pyyaml, pydantic.
  - Rapports : matplotlib.
  - Service web : fastapi, uvicorn, python-multipart.
  - Fonctionnalités métier : holidays (jours fériés), openpyxl (import Excel), pwdlib (mots de passe).
- **`httpx`** : client du `TestClient` FastAPI, épinglé pour la reproductibilité des tests.
- **Dépendances transitives** : `opentelemetry-api` (← fastapi), `formulaic`, `narwhals`, `wrapt`,
  `interface-meta` (← statsmodels, lightgbm, scikit-learn) et `cloudpickle` (← joblib) sont requises
  par leurs parents.

**Validation**
- Venv neuf construit depuis le lock réduit : `pip check` sans erreur.
- Suite complète : 394 réussis, 0 échec, 5 ignorés, soit exactement la référence.

## 5. Code mort et fichiers obsolètes

- **Méthode** : Vulture, installé dans un répertoire temporaire hors du venv, puis vérification manuelle
  de chaque candidat. La recherche a couvert `src`, `tests`, `scripts`, les notebooks, la documentation et
  la branche du module 03.
- **Supprimé** : `read_csv_bytes`, `read_excel_bytes` et `_read_zip_member` (`src/workspace/assemble.py`),
  remplacés par le chemin d'import borné ; `_to_promo` (`src/workspace/ingest.py`), sans appelant
  (30 lignes au total).
- **Conservé malgré le signalement** :
  - les gestionnaires de routes FastAPI et les sondes de santé, enregistrés par décorateur ;
  - les paramètres de `__exit__`, imposés par le protocole ;
  - `LightGBMForecaster`, auquel des modèles déjà sérialisés (pickle) peuvent faire référence ;
  - `revoke_user_sessions` et `_require_workspace_write`, qui relèvent de l'API de sécurité.
- **Fichiers obsolètes suivis** : aucun (pas de `.bak`, `.old`, `.orig` ni copie).

## 6. Runtime natif Windows

Voir [DEMARRAGE_LOCAL_WINDOWS.md](DEMARRAGE_LOCAL_WINDOWS.md).

**Principe**
- Un seul venv hors du dépôt.
- Écoute sur `127.0.0.1` uniquement, avec la configuration « loopback » documentée ; aucune protection
  n'est désactivée.
- Arrêt limité aux processus dont la propriété est démontrée, arbre lanceur et interpréteur compris.
- Arrêt propre du worker par fichier de demande : `HORIZON_STOP_FILE`, ajout facultatif et testé dans
  `queue_worker`.

**Recette sur données synthétiques** (compte, organisation et espace synthétiques dans un dossier
temporaire, jamais les espaces réels)
- **Cycle complet** : démarrage, état, entraînement par l'API, consultation, puis arrêt.
- **Démarrage** : prêt en 4,6 à 6,9 s, `/health/live` et `/health/ready` à 200.
- **Entraînement** : terminé en 29 s (naive, seasonal_naive, lightgbm).
- **Consultation** : tableau de bord, prévisions, performance, qualité et suivi à 200.
- **Arrêt** : propre en 2,5 s ; aucun processus résiduel.
- **Mesures RAM** : voir le tableau ci-dessous.

**Mesures RAM** (arbre de processus ; mémoire privée / RSS en Mo)

| Phase | Normal | Léger (`-Light`) |
|---|---|---|
| API prête | 149 / 196 | 88 / 123 |
| API stable à 30 s | 149 / 196 | 88 / 123 |
| API après consultation | 149 / 197 | 149 / 196 |
| Worker au repos | 18 / 37 | 18 / 37 |
| Worker pendant l'entraînement (pic) | 267 / 266 | — |
| Worker après l'entraînement | 21 / 44 | — |
| Après arrêt | 0 | 0 |

**Lecture des mesures**
- **Mode léger** : il économise 61 Mo tant qu'aucun espace n'a été consulté. Ensuite, les deux modes
  convergent.
- **Bibliothèques lourdes** : lightgbm, xgboost, statsmodels, matplotlib, scikit-learn et scipy ne sont
  pas importées au démarrage de l'API ; le code les charge déjà à la demande. Aucun chargement différé
  supplémentaire n'a donc été ajouté, faute de gain démontrable.
- **Worker** : l'entraînement s'exécute dans un sous-processus, si bien que la mémoire revient au niveau
  de repos après chaque tâche.
- **RAM disponible de l'hôte** : elle varie de plusieurs centaines de Mo d'une mesure à l'autre à cause
  des autres applications. Elle n'est donc pas utilisée pour attribuer un gain à Horizon.

## 7. Tests

| Exécution | Réussis | Échecs | Ignorés |
|---|---|---|---|
| Référence (`main` `2c80365`, ancien venv) | 394 | 0 | 5 |
| Dépendances réduites, venv neuf | 394 | 0 | 5 |
| Branche finale (2 nouveaux tests du fichier stop, code mort retiré) | 396 | 0 | 5 |

- **Nouveaux tests** : `tests/unit/test_queue_worker_stop_file.py` (2).
- **Correctif de la suite** : `tests/conftest.py` ne laisse plus un dossier `pdv_tests_*` par session.
  Les 179 dossiers accumulés représentaient 619 Mo ; on en compte 0 après une exécution.
- **Aucun test retiré, affaibli ni ignoré.**

## 8. Limites et décisions restant au propriétaire

1. **Sauvegarde `horizon-backup-20261215-134604` (2,5 Go)** : la conserver ou l'archiver hors du disque C:.
2. **`archive/legacy_20261211/` (17 Mo, non suivi)** : conserver ou supprimer.
3. **Docker Desktop** : il était actif pendant la mission (environ 1,5 Go de mémoire privée pour la VM
   WSL), sans avoir été lancé par cette mission. Il peut être arrêté quand le runtime natif suffit.
4. **`CLAUDE.md`** : il n'existe que sur la branche du module 03. Lors de la prochaine mise à jour, y
   ajouter les commandes natives (`horizon-*.bat`) et le chemin du venv unique.
5. **Exécution planifiée de `horizon-clean.bat`** : aucune tâche n'a été créée ; elle nécessiterait une
   autorisation explicite.
6. **Pipe sur le lanceur** : sous PowerShell 5.1, rediriger la sortie de `horizon-start.bat` vers un pipe
   bloque l'appelant. Cette limite est documentée ; la lever imposerait de lancer les processus sans
   redirection de journaux.
