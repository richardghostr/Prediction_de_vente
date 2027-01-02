"""Modèle en service : règle UNIQUE de résolution (C00, TRV-02), lue par Prévisions, Stocks, Données et la CLI.

Le modèle en service est l'entraînement le plus récent (ordre des noms, horodatés) dont la publication est terminée :
`model_production.pkl` écrit, PUIS `run.json` passé à `stage: production` (point de validation de `fit_production`).
Un entraînement lancé, validé, interrompu ou en échec n'est jamais en service, même si rien d'autre n'est publié.

Seule l'étape `validated` signifie « non publié » : un ancien `run.json` sans étape, ou avec une autre valeur,
accompagné de son modèle reste accepté. Un entraînement publié dont un fichier
est absent ou illisible lève `PublishedRunUnreadable` : jamais de repli silencieux sur un modèle plus ancien.
Module sans dépendance de calcul : utilisable par les lectures légères (versions, administration).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from src.workspace.publish import _retry

MODEL = "model_production.pkl"


class PublishedRunUnreadable(RuntimeError):
    """Le modèle publié le plus récent ne peut pas être lu."""

    def __init__(self, run_id: str):
        super().__init__(f"Le modèle de prévision en service ({run_id}) est illisible : aucun autre modèle n'est "
                         "utilisé à sa place. Relancez la préparation des prévisions ou restaurez une sauvegarde.")


@lru_cache(maxsize=32)
def _read(path: str, _mtime: int, _size: int) -> Dict[str, Any]:
    doc = json.loads(_retry(Path(path).read_text, "utf-8"))
    if not isinstance(doc, dict):
        raise ValueError("run.json")
    return doc


def _run_json(run_dir: Path) -> Dict[str, Any]:
    p = run_dir / "run.json"
    st = p.stat()
    return _read(str(p), st.st_mtime_ns, st.st_size)


def is_published(run_dir: Path, run: Dict[str, Any]) -> bool:
    return run.get("stage") != "validated" and (Path(run_dir) / MODEL).exists()


def published_run(runs_dir: Path) -> Optional[Tuple[Path, Dict[str, Any]]]:
    """(dossier, `run.json`) du modèle en service, None si aucun. Ne pas modifier le document renvoyé (cache)."""
    runs_dir = Path(runs_dir)
    for run_dir in sorted(runs_dir.iterdir(), reverse=True) if runs_dir.is_dir() else ():
        try:
            run = _run_json(run_dir)
        except (OSError, ValueError) as exc:
            if (run_dir / MODEL).exists():
                raise PublishedRunUnreadable(run_dir.name) from exc
            continue                                   # entraînement en cours ou arrêté : jamais publié
        if is_published(run_dir, run):
            return run_dir, run
        if run.get("stage") == "production":           # publié, mais son modèle a disparu
            raise PublishedRunUnreadable(run_dir.name)
    return None


def missing_text(runs_dir: Path) -> str:
    """Pourquoi aucun modèle n'est en service."""
    if any(Path(runs_dir).glob("*/run.json")):
        return ("Aucun modèle en service dans cet espace : un entraînement existe, mais il n'est pas allé jusqu'à la "
                "publication (en cours ou interrompu). Relancez la préparation des prévisions s'il n'est plus en cours.")
    return "Aucun modèle entraîné dans cet espace."
