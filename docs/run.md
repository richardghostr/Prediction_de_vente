# Exécution

Python 3.11 est la version de référence (Docker et CI). Le projet fonctionne aussi en 3.14 ; seul
un avertissement de dépréciation interne pandas/numpy, sans effet, apparaît alors.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\Activate.ps1
pip install -r requirements.txt                        # bornes minimales
# ou, pour les versions exactes validées : pip install -r requirements.lock
pip install -r requirements-dev.txt                    # tests, lint, notebooks
```

## Données

Placez les originaux dans `data/interim/` (`train.csv`, `validation.csv`, `test.csv`), avec les
colonnes `date, store_id, product_id, quantity, price, on_promo` (+ `value`, non utilisée), puis :

```bash
python -m src.data.load --import-sources   # copie dans data/raw/sales + empreintes SHA-256
python -m src.data.load --check            # périodes, lignes, séries, quarantaine
```

Si `data/raw/sales/checksums.json` (versionné) existe déjà, la copie locale doit lui correspondre,
sinon le chargement échoue. `--force` réimporte des sources réellement nouvelles ; dans ce cas, il
faut relancer tout le pipeline.

## Pipeline

```bash
python -m src.pipeline                     # tout : validation → test → production (~4 min)
python -m src.pipeline --if-missing        # ne fait rien si un modèle de production existe
```

Ou étape par étape :

```bash
python -m src.models.train                          # validation + sélection (nouveau run)
python -m src.models.train --models naive,ets       # sous-ensemble de candidats
python -m src.evaluation.report [--run RUN_ID]      # évaluation UNIQUE du test + rapport
python -m src.models.train --production [--run ID]  # modèle final (exige l'évaluation test)
```

Sorties : `models/runs/<run_id>/` et `reports/<run_id>/evaluation.md`.

## Prévision

```bash
python -m src.inference.predict historique.csv --horizon 7 [--future plan.csv] --out prevision.csv
```

`plan.csv` (facultatif) : `date, store_id, product_id, price, on_promo` pour les jours futurs.

```python
from src.inference.predict import forecast
res = forecast(history_df, horizon=7, future=plan_df)
res.per_series, res.total, res.warnings, res.model_info
```

## API

```bash
uvicorn src.serve.api:app --port 8000      # documentation interactive : http://localhost:8000/docs
```

| Route | Rôle |
|---|---|
| `GET /health` | état et run chargé |
| `GET /model-info` | modèle retenu, règle de sélection, métriques validation et test |
| `GET /metrics` | métriques de tous les candidats |
| `POST /predict` | `{"records": [...], "horizon": 7, "future": [...]}` → prévisions par série + total |

`value` est accepté comme alias de `quantity` (compatibilité). Une entrée invalide (valeur
négative, prix nul, doublon, colonne manquante) renvoie 422 ; l'absence de modèle renvoie 503.

## Application web

```bash
uvicorn src.serve.api:app --port 8000       # puis ouvrir http://localhost:8000
```

Le même serveur sert l'API ci-dessus, l'API de l'application (`/api/...`) et l'interface (`/`).
Détails : [application.md](application.md).

## Docker

Le démarrage standard lance ensemble l'API et le worker en file persistante SQLite. Ils partagent une
seule image nommée et le même jeu de variables; le worker fait partie des services par défaut. La
file demeure mono-hôte et ne fournit pas d'ordonnancement distribué.

```bash
if [ ! -f .env ]; then cp .env.example .env; fi  # conserver tout .env existant
export HORIZON_BUILD_ID="$(git rev-parse --short HEAD)"
docker compose build app             # construit une fois l'image commune
# Recréer les deux conteneurs ensemble après chaque mise à jour d'image
docker compose up -d --force-recreate app training-worker
docker compose ps
curl -fsS http://127.0.0.1:8000/health/ready
```

`/health/live` vérifie seulement que l'API répond. `/health/ready` vérifie la file SQLite, la présence
du dispatcher, son protocole, son identité de build et le mode persistant. Un dispatcher absent ou
incompatible produit un état not-ready au lieu d'un conteneur faussement healthy. L'API reste liée à
`127.0.0.1`; l'accès opérateur Basic Auth ne remplace pas l'isolation multi-tenant.

`app` et `training-worker` partagent `./workspaces` (`WORKSPACES_DIR=/app/workspaces`) ainsi que les
répertoires `models` et `reports`. Le worker est limité par défaut à 2 CPU, 4 Gio de RAM et 32 processus.
`HORIZON_PERSISTENT_QUEUE` vaut `1` par défaut dans Compose; les valeurs numériques sont validées au
démarrage. Voir [.env.example](../.env.example) et le guide de recette Windows du [rapport module 01](REFONTE_MODULE_ENTRAINEMENT.md).

Pour un ancien usage sans file, arrêter le worker puis lancer uniquement l'API avec
`HORIZON_PERSISTENT_QUEUE=0`. N'effacez pas le fichier SQLite pour changer de mode. Le profil Compose
`training` ne sert qu'au lancement explicite du trainer historique : n'activez pas globalement
`COMPOSE_PROFILES=training`.

```bash
HORIZON_PERSISTENT_QUEUE=0 docker compose up -d --force-recreate app
# Entraînement initial ponctuel, isolé du démarrage standard
docker compose --profile training run --rm trainer
```

## Entraînements hors Docker — Linux/macOS

Dans un terminal pour l'API, puis dans un second terminal pour le worker, définir les mêmes chemins et
limites dans les deux processus :

```bash
export WORKSPACES_DIR="$PWD/workspaces"
export HORIZON_PERSISTENT_QUEUE=1
export HORIZON_MAX_WORKERS=2
export HORIZON_MAX_QUEUE_LENGTH=100
export HORIZON_NUMERIC_THREADS=1
uvicorn src.serve.api:app --host 127.0.0.1 --port 8000
```

Dans le second terminal, réexporter les mêmes valeurs (`WORKSPACES_DIR` et limites), puis lancer :

```bash
python -m src.workspace.queue_worker
```

## Entraînements hors Docker — Windows PowerShell

Dans chacun des deux terminaux, utiliser le même dossier et les mêmes limites :

```powershell
$env:WORKSPACES_DIR = Join-Path (Get-Location) "workspaces"
$env:HORIZON_PERSISTENT_QUEUE = "1"
$env:HORIZON_MAX_WORKERS = "2"
$env:HORIZON_MAX_QUEUE_LENGTH = "100"
$env:HORIZON_NUMERIC_THREADS = "1"
```

Dans le premier terminal, lancer `uvicorn src.serve.api:app --host 127.0.0.1 --port 8000` ; dans le
second, lancer `python -m src.workspace.queue_worker`.

## Limites de ressources et retour arrière

- Les paramètres validés au démarrage sont `HORIZON_PERSISTENT_QUEUE` (`0` ou `1`), `HORIZON_MAX_WORKERS`
  (1–64), `HORIZON_MAX_QUEUE_LENGTH` (1–10 000), `HORIZON_NUMERIC_THREADS` (1–64),
  `HORIZON_QUEUE_HISTORY_LIMIT` (100–100 000), `HORIZON_JOB_HISTORY_LIMIT` (1–10 000),
  `HORIZON_JOB_TIMEOUT_SECONDS` (0–31 536 000) et `HORIZON_MAX_LOG_BYTES` (65 536–104 857 600).
  Les valeurs par défaut sont montrées dans [.env.example](../.env.example). Le timeout reste coopératif
  aux frontières d'étape; il ne préempte pas un appel natif long.
- `WORKSPACES_DIR` doit désigner le même volume local dans l'API et le worker. Compose le fixe à
  `/app/workspaces` et monte `./workspaces`. `COMPOSE_PROFILES` ne doit pas activer `training` globalement;
  seul le trainer ponctuel utilise ce profil.
- Docker impose en plus les limites cgroup CPU/RAM/PID au worker. Aucun quota disque n'est imposé.
- Pour repasser en mode historique local, arrêter proprement le worker et lancer uniquement l'API avec
  `HORIZON_PERSISTENT_QUEUE=0`; ne pas supprimer ni réinitialiser la base SQLite. Les jobs persistés
  restent dans leur historique et ne sont pas transférés au mode historique.
- Le schéma SQLite 5 ajoute uniquement les métadonnées de protocole/build du dispatcher. Ne modifiez pas
  `PRAGMA user_version` manuellement. Pour un rollback applicatif, arrêter et recréer ensemble API et
  worker depuis un même build connu; vérifier d'abord qu'aucune tâche n'est active. Le migrateur de
  chemins possède son propre rollback par manifeste (`--rollback`), distinct du rollback applicatif.

## Espaces entreprise

Tout se fait dans l'application (voir [entreprise.md](entreprise.md)). En Python :

```python
from src.workspace.store import create_workspace
from src.workspace.ingest import suggest_mapping, ingest, set_exclusions
from src.workspace.jobs import start_job, job_status
ws = create_workspace("Mon supermarché")
mapping = suggest_mapping(list(raw.columns))          # à vérifier
summary = ingest(ws, raw, mapping, missing_days="zero", holidays="FR")
set_exclusions(ws, summary["quality"]["corrupted"])   # décision de l'utilisateur
start_job(ws.config_path); job_status(ws.config_path)
```

## Tests et notebooks

```bash
python -m pytest -q
python tests/performance/benchmark_training_queue.py
flake8 src tests --max-line-length=120
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_results.ipynb
bash tests/validate-training-docker.sh  # requires Docker Compose v2 and a running daemon
```

Sur Windows avec Docker Desktop, exécuter `pwsh -File tests/validate-training-windows.ps1` pour les verrous, l'acquisition du mutex de capacité par le processus worker, la récupération après arrêt/crash, l'annulation et l'E2E synthétique. Le job `windows-training` de GitHub Actions exécute la même recette sur `windows-latest`.

Les tests n'utilisent jamais les données ni les runs réels : `tests/conftest.py` crée un
environnement temporaire via la variable `PIPELINE_CONFIG`. Le benchmark de charge mesure uniquement
l'ordonnanceur SQLite avec des tâches déterministes de 5 ms ; il ne simule pas un entraînement ML et
n'impose aucun seuil de performance.
