
"""Configuration partagée du projet.

Contient chemins, constantes et utilitaire minimal pour créer les dossiers attendus.
Ce fichier doit rester léger et stable : les changements importants doivent faire l'objet
d'une petite PR coordonnée entre Personne A et Personne B.
"""
from pathlib import Path
from datetime import datetime
import os


ROOT = Path(__file__).resolve().parents[1]

# Data directories
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

# Default interim split files (expected to be created by the pipeline)
TRAIN_CSV = INTERIM_DIR / "train.csv"
VALIDATION_CSV = INTERIM_DIR / "validation.csv"
TEST_CSV = INTERIM_DIR / "test.csv"

# Models and artifacts
MODELS_DIR = ROOT / "models"
MODELS_ARTIFACTS_DIR = MODELS_DIR / "artifacts"
MODELS_METRICS_DIR = MODELS_DIR / "metrics"
ARCHIVE_DIR = ROOT / "archive"

# Reproducibility
RANDOM_SEED = 42

# Prediction logs written by the API (kept apart from training metrics)
PREDICTIONS_LOG_DIR = MODELS_DIR / "predictions"

# Feature config used by the standalone features CLI (one-step-ahead features)
PREDICT_LAGS = [1, 2, 3, 7, 14, 21, 28]
PREDICT_WINDOWS = [7, 14, 28]

# Training config (direct multi-horizon strategy).
# A model trained with horizon H only uses information that is at least H days
# old, so it can forecast J+1..J+H in one shot from the last observed day J.
# The exact lags/windows/horizon used are saved in each model's config JSON
# and re-read at inference time.
TRAIN_HORIZON = 14
TRAIN_LAGS = [14, 21, 28, 35, 42]
TRAIN_WINDOWS = [7, 14, 28]

# Group columns: each unique (store, product) combination is a separate time series.
# Lags and rolling features MUST be computed within each group to avoid data leakage.
GROUP_COLS = ["store_id", "product_id"]

# Columns that are label-encoded and used as model features
CATEGORICAL_FEATURES = ["store_id", "product_id"]

# Binary features kept as-is
BINARY_FEATURES = ["on_promo"]

# Columns to exclude from model features (identifiers / targets that would cause leakage)
# NOTE: store_id and product_id are ENCODED separately, their raw text is excluded here.
# `quantity` is excluded because value = quantity * price (direct target leakage).
FEATURE_EXCLUDE = {"value", "date", "id", "category", "revenue", "unit_price", "email", "quantity"}

# Date formatting
DATE_FORMAT = "%Y-%m-%d"

# Naming templates
def model_filename(date: str, tag: str) -> str:
	return f"model_{date}_{tag}.pkl"

def metadata_filename(date: str, tag: str) -> str:
	return f"model_{date}_{tag}.json"


def ensure_dirs():
	"""Create required directories if they do not exist."""
	for d in (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_ARTIFACTS_DIR, MODELS_METRICS_DIR, PREDICTIONS_LOG_DIR, ARCHIVE_DIR):
		os.makedirs(d, exist_ok=True)


if __name__ == "__main__":
	ensure_dirs()
	now = datetime.now().strftime(DATE_FORMAT)
	print(f"Project directories ensured. DATE={now}")


