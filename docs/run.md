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

Le service `app` démarre seul et reste disponible sans modèle préentraîné. L'entraînement initial
est une action séparée ; le mode file persistante reste désactivé par défaut.

```bash
docker compose up --build app
# Facultatif : préparer le modèle de référence si les sources sont présentes
docker compose --profile training run --rm trainer
```

Pour activer la file SQLite locale, mettre `HORIZON_PERSISTENT_QUEUE=1` dans le fichier `.env` à la
racine, puis démarrer l'API et son worker ensemble :

```bash
docker compose --profile queue up --build app training-worker
```

`app` et `training-worker` partagent `./workspaces` (`WORKSPACES_DIR=/app/workspaces`) ; le worker
est limité par défaut à 2 CPU, 4 Gio de RAM et 32 processus. La file et son ordre FIFO sont locaux à
un hôte et à ce volume : ce n'est pas un ordonnanceur multi-machine. Les contrôles de santé vérifient
le port API et le heartbeat du dispatcher.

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

- `HORIZON_MAX_WORKERS` (2), `HORIZON_MAX_QUEUE_LENGTH` (100) et `HORIZON_NUMERIC_THREADS` (1)
  limitent les workers, la file et les threads natifs configurés avant l'import des bibliothèques ML.
- `HORIZON_MAX_LOG_BYTES` (2 Mio), `HORIZON_JOB_HISTORY_LIMIT` (100 tâches terminales par espace),
  `HORIZON_QUEUE_HISTORY_LIMIT` (5 000 lignes terminales) et `HORIZON_JOB_TIMEOUT_SECONDS` (0 =
  désactivé) sont configurables. Le timeout est coopératif aux frontières d'étape, pas un arrêt
  préemptif pendant un appel natif long.
- Docker impose en plus les limites cgroup CPU/RAM/PID au worker. Aucun quota disque n'est imposé.
- Pour revenir au mode historique, arrêter le worker proprement et définir
  `HORIZON_PERSISTENT_QUEUE=0`. Ne pas supprimer le fichier SQLite avant d'avoir vérifié que la file
  ne contient plus de demandes actives ; les tâches persistées ne sont pas migrées vers le mode historique.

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
```

Les tests n'utilisent jamais les données ni les runs réels : `tests/conftest.py` crée un
environnement temporaire via la variable `PIPELINE_CONFIG`. Le benchmark de charge mesure uniquement
l'ordonnanceur SQLite avec des tâches déterministes de 5 ms ; il ne simule pas un entraînement ML et
n'impose aucun seuil de performance.
