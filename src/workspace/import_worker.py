"""Dispatch, dans le processus enfant borné, des opérations d'import (aperçu, assemblage, import), du plan des
promotions et du remplissage d'un fichier.

M03-L09 (ING-23) : les opérations d'ingestion appellent le service métier `src/ingestion/service.py`. Elles
n'importent ni FastAPI ni `src.serve` (preuve : `tests/module03/test_m03_l09_service.py`). Les refus sont des
`IngestionError` (code et détail de la réponse HTTP), transmis au parent sous la forme `ImportWorkerFailure`.

`fill` est la seule exception : le remplissage d'un fichier de l'entreprise avec les prévisions a besoin du
calcul des prévisions (`src/serve/service.py`, sans HTTP). Ce module n'est chargé que pour cette opération.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.workspace.import_limits import ImportWorkerFailure


def _probe(payload: dict[str, Any]) -> dict[str, Any]:
    import os
    import tempfile
    import time

    time.sleep(min(float(payload.get("sleep_seconds", 0)), 5))
    allocation = int(payload.get("allocate_bytes", 0))
    if allocation:
        block = bytearray(allocation)
        for offset in range(0, len(block), 4096):
            block[offset] = 1
    if os.name == "nt":
        return {"platform": "windows", "temp_root": tempfile.gettempdir()}
    import resource
    address = resource.getrlimit(resource.RLIMIT_AS)
    cpu = resource.getrlimit(resource.RLIMIT_CPU)
    return {"address_space_soft": address[0], "address_space_hard": address[1],
            "cpu_soft": cpu[0], "cpu_hard": cpu[1], "temp_root": tempfile.gettempdir()}


def _workspace(service, slug: str):
    """Espace d'une organisation (opérations qui n'en reçoivent que l'identifiant) ; mêmes refus qu'avant."""
    from src.workspace.store import get_workspace
    try:
        ws = get_workspace(slug)
    except FileNotFoundError as exc:
        raise service.IngestionError(404, f"Espace inconnu : {slug}") from exc
    if not ws.has_data:
        raise service.IngestionError(409, "Aucune donnée importée dans cet espace.")
    return ws


def _preview(service, payload: dict[str, Any]) -> dict[str, Any]:
    path = Path(payload["path"])
    reading = None
    try:
        if service.reader.enabled():
            # une seule passe : profil complet (aperçu = import), premières lignes, limites M02
            profile, preview = service._preview_csv(path, 200, path.name.split("__", 1)[-1])
            rows, reading = profile.rows, profile.summary()
            # mapping M03-L03 : profil serveur + premières lignes (relations) + mémoire figée
            suggested, proposal_view = service._propose_for_upload(path, profile, preview, payload)
        else:
            rows = service._count_csv_data_rows(path)
            preview = service._read_csv(path, 200)
            suggested, proposal_view = service._suggest(preview, payload.get("memory", {})), None
        visible = preview.head(8).copy()
        for column in visible.columns:
            visible[column] = visible[column].map(lambda value: value[:512] if isinstance(value, str) else value)
    except ValueError as exc:
        raise service.IngestionError(422, f"Lecture impossible : {exc}") from exc
    return {"rows": rows, "columns": list(preview.columns), "preview": visible.fillna("").to_dict("records"),
            "mapping": suggested[0], "confidence": suggested[1], "reading": reading,
            "mapping_proposal": proposal_view}


def _plan(service, payload: dict[str, Any]) -> dict[str, Any]:
    from src.workspace import plan as plans
    ws = _workspace(service, payload["workspace_slug"])
    files = [(item["name"], Path(item["path"])) for item in payload["files"]]
    try:
        cfg = ws.config()
        history = plans.history_frame(cfg)
        rows, descriptions, notes = plans.read(files, service._memory(ws), data_end=history["date"].max())
        resolved, findings, stats = plans.resolve(rows, history, history["date"].max(),
                                                  plans.plannable_columns(cfg, history))
    except ValueError as exc:
        raise service.IngestionError(422, str(exc)) from exc
    prepared = Path(payload["prepared_path"])
    resolved.assign(date=resolved["date"].dt.strftime("%Y-%m-%d")).to_csv(prepared, index=False)
    return {"descriptions": descriptions, "findings": findings, "stats": stats, "notes": notes,
            "name": payload["name"]}


def _fill(service, payload: dict[str, Any]) -> dict[str, Any]:
    from src.serve import service as forecasting          # calcul des prévisions (pas de transport HTTP)
    from src.models.published import missing_text
    from src.workspace import fill as fills
    try:
        context = forecasting.get_ctx(payload["workspace_slug"])
    except FileNotFoundError as exc:
        raise service.IngestionError(404, f"Espace inconnu : {payload['workspace_slug']}") from exc
    if context.cfg is None:
        raise service.IngestionError(409, "Aucune donnée importée dans cet espace.")
    if not forecasting.get_run(context):
        raise service.IngestionError(409, missing_text(context.cfg.runs_dir))
    if context.ws is None:
        raise service.IngestionError(403, "L'espace de démonstration est en lecture seule.")
    context_data = forecasting.fill_context(context)
    files = [(item["name"], Path(item["path"])) for item in payload["files"]]
    try:
        outputs, report = fills.fill_files(
            files, context_data["forecast"], context_data["data_end"], context_data["stores"],
            context_data["products"], horizon=payload["horizon"], integer=context_data["integer"],
            memory=service._memory(context.ws), output_dir=Path(payload["output_dir"]),
        )
    except ValueError as exc:
        raise service.IngestionError(422, str(exc)) from exc
    return {"outputs": outputs, "report": report}


def dispatch(operation: str, payload: dict[str, Any]) -> Any:
    if operation == "probe":
        return _probe(payload)

    from src.ingestion import service

    try:
        if operation in {"assemble", "reassemble"}:
            return service._run_assembly(
                Path(payload["pending_dir"]), payload["upload_id"], payload.get("overrides"),
                service._worker_memory(payload), workspace=payload.get("workspace_slug"),
                organization_id=payload.get("organization_id"),
            )
        if operation in {"import", "check"}:
            from src.workspace.store import Workspace

            workspace = Workspace(payload["workspace_slug"], Path(payload["workspace_path"]))
            body = service.ImportBody(**payload["body"])
            return service._import_workspace(workspace, payload["workspace_slug"], body,
                                             organization_id=payload.get("organization_id"),
                                             user_id=payload.get("user_id"),
                                             dry_run=operation == "check")
        if operation == "preview":
            return _preview(service, payload)
        if operation == "plan":
            return _plan(service, payload)
        if operation == "fill":
            return _fill(service, payload)
        raise ValueError("Unsupported import operation")
    except service.IngestionError as exc:
        raise ImportWorkerFailure(exc.status_code, exc.detail) from exc
