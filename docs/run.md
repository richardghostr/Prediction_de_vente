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

```bash
docker compose up --build        # trainer (si aucun modèle) → application :8000
docker compose run --rm trainer python -m src.pipeline   # réentraînement explicite
```

L'image installe `requirements.lock` et embarque `data/raw/sales`. Les runs et les rapports sont
montés depuis l'hôte (`./models`, `./reports`).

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
pytest                                   # 66 tests, données synthétiques, ~40 s
flake8 src tests --max-line-length=120
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb notebooks/02_results.ipynb
```

Les tests n'utilisent jamais les données ni les runs réels : `tests/conftest.py` crée un
environnement temporaire via la variable `PIPELINE_CONFIG`.
