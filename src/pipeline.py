"""Pipeline complet, dans l'ordre imposé par la méthodologie.

    1. import des sources (si absent) + vérification des empreintes
    2. validation (backtest) de tous les candidats, sélection, ré-entraînement train+validation
    3. évaluation unique sur le test + rapport
    4. modèle de production ré-entraîné sur toutes les données

    python -m src.pipeline            # tout
    python -m src.pipeline --if-missing   # ne fait rien si un modèle de production existe déjà
"""
from __future__ import annotations

import argparse
import os

import src.workspace.resources
from src.workspace.queue import PUBLICATION_STEP

from src.config import load_config
from src.data.load import import_sources
from src.evaluation.report import evaluate_test
from src.models.registry import get_run, list_runs
from src.models.train import fit_production, run_training
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_pipeline(cfg=None, progress=None, resume: str | None = None, *, _managed: bool = False) -> str:
    """`resume` : identifiant d'un run dont la validation est terminée (interruption pendant le
    test ou la mise en production) ; on reprend à l'évaluation sur le test, sans refaire la
    sélection — les candidats ré-entraînés sur train + validation sont déjà enregistrés."""
    cfg = cfg or load_config()
    if not _managed:
        if os.environ.get("HORIZON_PERSISTENT_QUEUE") == "1":
            raise RuntimeError("Persistent queue mode requires submission through the queue.")
        from src.workspace.jobs import _worker_slot, workspace_operation_lock
        with workspace_operation_lock(cfg.source_file, blocking=False):
            with _worker_slot(blocking=False):
                return run_pipeline(cfg, progress, resume, _managed=True)
    if not (cfg.data.sources_dir / "checksums.json").exists():
        import_sources(cfg)
    if resume:
        run_dir = get_run(cfg, resume)
        if not (run_dir / "selection.json").exists():
            raise RuntimeError(f"Le run {resume} n'a pas terminé sa validation : reprise impossible.")
        import json
        from src.workspace.versions import require_run_version
        require_run_version(cfg.source_file, json.loads((run_dir / "run.json").read_text(encoding="utf-8")))
    else:
        run_dir = run_training(cfg, progress=progress)
    evaluate_test(cfg, run_dir.name, progress=progress)
    if progress:
        progress("modèle de production (toutes les données)")
    fit_production(
        cfg, run_dir.name,
        before_publish=(lambda: progress(PUBLICATION_STEP)) if progress else None,
    )
    logger.info("pipeline terminé : run %s", run_dir.name)
    return run_dir.name


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--if-missing", action="store_true",
                   help="Ne rien faire si un modèle de production existe déjà")
    args = p.parse_args(argv)
    cfg = load_config()
    if args.if_missing and any((r / "model_production.pkl").exists() for r in list_runs(cfg)):
        logger.info("modèle de production présent : rien à faire")
        return 0
    run_pipeline(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
