# Prévision des ventes - Projet

Copyright (c) 2026 richa

Ce dépôt contient un pipeline local de bout en bout pour la prévision des ventes : ingestion, nettoyage, génération de features, entraînement et service d'inférence.

Le projet est organisé pour être léger, reproductible et exécutable en local (ou dans des conteneurs Docker). Les scripts sont écrits en Python et exposent des CLIs simples pour chaque étape.

**Principaux objectifs**

- Fournir un pipeline reproductible pour expérimenter des modèles de séries temporelles.
- Séparer clairement les étapes : `ingest` -> `clean` -> `features` -> `train` -> `serve`.
- Faciliter l'intégration dans des CI/CD et des conteneurs.

**Contenu principal**

- `src/data/ingest.py` : ingestion de CSV bruts (détection des colonnes `id`/`date`/`value`, les autres colonnes gardent leur nom), écrit `<stem>_ingest.csv` (option `--write-meta` pour la métadonnée JSON).
- `src/data/clean.py` : nettoyage série par série (dates, calendrier quotidien complet, remplissage, plafonnement des outliers, réparation des quantités corrompues), écrit `<stem>_clean.csv`.
- `src/data/features.py` : variables calendaires, lags, statistiques glissantes, EWMA et encodages, calculés par série et décalés selon l'horizon ; écrit `<stem>_features.csv`.
- `src/models/train.py` : entraînement LightGBM / XGBoost (stratégie directe multi-horizon, découpage temporel train/validation/test), artefacts versionnés dans `models/artifacts/`.
- `src/models/predict.py` : module d'inférence **unique**, utilisé par l'API et par les interfaces Streamlit.
- `src/serve/api.py` : API FastAPI.
- `notebooks/` : notebooks d'EDA et d'expérimentation (non utilisés en production).

Structure de dossier (extrait)

- `data/` : jeux de données organisés (`raw/`, `interim/`, `processed/`, `external/`)
- `src/` : sources Python organisés par responsabilité (`data/`, `models/`, `serve/`, `ui/`, `utils/`)
- `models/` : artefacts, métriques et modèles sérialisés
- `tests/` : tests unitaires et d'intégration
- `docs/` : documentation d'utilisation et design

Prérequis

- Python 3.10+ (installer via `pyenv`, `venv` ou conda)
- Installer les dépendances :

```bash
pip install -r requirements.txt
```

Utilisation rapide (local)

1) Ingestion (depuis `data/raw` ou un fichier CSV)

```bash
python src/data/ingest.py chemin/vers/dossier_source --output data/raw
# ou pour un fichier unique
python src/data/ingest.py chemin/vers/ventes.csv --output data/raw
```

Sortie : `data/raw/<stem>_ingest.csv` (et optionnellement `<stem>_ingest.csv.metadata.json` si `--write-meta`).

2) Nettoyage

```bash
python src/data/clean.py --in data/raw --out data/interim --pattern "*_ingest.csv"
# ou fichier unique
python src/data/clean.py --in data/raw/train_ingest.csv --out data/interim
```

Sortie : `data/interim/<stem>_clean.csv`.

3) Génération de features

```bash
python src/data/features.py --in data/interim --out data/processed --pattern "*_clean.csv"
```

Sortie : `data/processed/<stem>_features.csv`.

4) Entraînement et évaluation

L'entraînement part du CSV nettoyé par série (`date`, `store_id`, `product_id`, `value`, et si disponibles `price`, `on_promo`, `quantity`) ; il applique lui-même le nettoyage et les features.

```bash
python -m src.models.train                          # LightGBM + XGBoost sur data/interim/train.csv
python -m src.models.train --optuna-trials 30       # avec recherche d'hyperparamètres
python -m src.models.train --horizon 7              # modèle spécialisé court terme
python -m src.models.evaluate --all                 # résumé des métriques enregistrées
```

- Horizon par défaut : 14 jours. Chaque feature d'un jour t n'utilise que des valeurs jusqu'à t-14, donc le modèle prévoit J+1..J+14 d'un coup. Au-delà, les prévisions réutilisent des valeurs prédites.
- Les métriques affichées sont mesurées sur la période de test (les 28 derniers jours), jamais vue pendant l'entraînement, et comparées à une baseline naïve.
- Chaque entraînement écrit `<modele>_<horodatage>.pkl` et `<modele>_<horodatage>_config.json` (lags, encodeurs, features, correction de biais). Les anciens artefacts ne sont jamais supprimés ; l'inférence prend le plus récent (`Auto` = meilleure MAE de test).

5) Servir le modèle (API)

```bash
uvicorn src.serve.api:app --port 8000
# POST /predict?horizon=14&model=Auto        une série (un couple magasin/produit)
# POST /predict/batch?horizon=14             plusieurs séries
```

Les modèles entraînés sont utilisés par défaut (`ALLOW_NATIVE_MODELS=false` force le repli naïf).

Tests

```bash
pytest -q
```

Docker & déploiement

- `docker compose up --build` : le service `trainer` entraîne un modèle une seule fois s'il n'en existe pas (`--if-missing`), puis l'API (port 8000) et les interfaces (8501, 8502) démarrent. Voir `docs/run.md`.

Conventions & contrats de fichiers

- Les runners écrivent des fichiers avec les suffixes `_ingest`, `_clean`, `_features` pour garantir la compatibilité entre étapes.
- Les scripts CLI acceptent un chemin fichier ou dossier. Par défaut : `data/raw -> data/interim -> data/processed`.

Bonnes pratiques

- Versionner les données critiques ou stocker les checksums (gestion déjà présente dans `ingest.py`).
- Garder les transformations idempotentes et documentées dans `src/data/*`.

Contribution

1. Ouvrir une issue pour discuter du changement.
2. Créer une branche dédiée et un PR contenant des tests si possible.

Contacts / documentation

- Documentation d'exécution : [docs/run.md](docs/run.md)
- Conception : [docs/design.md](docs/design.md)
