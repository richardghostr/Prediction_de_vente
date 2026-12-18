"""Child-process dispatch for bounded upload assembly and normalization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import HTTPException

from src.workspace.import_limits import ImportWorkerFailure


def dispatch(operation: str, payload: dict[str, Any]) -> Any:
    if operation == "probe":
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

    from src.serve import web

    try:
        if operation in {"assemble", "reassemble"}:
            return web._run_assembly(
                Path(payload["pending_dir"]),
                payload["upload_id"],
                payload.get("overrides"),
                web._worker_memory(payload),
                workspace=payload.get("workspace_slug"),
                organization_id=payload.get("organization_id"),
            )
        if operation == "import":
            from src.workspace.store import Workspace

            workspace = Workspace(payload["workspace_slug"], Path(payload["workspace_path"]))
            body = web.ImportBody(**payload["body"])
            return web._import_workspace(workspace, payload["workspace_slug"], body,
                                         organization_id=payload.get("organization_id"),
                                         user_id=payload.get("user_id"))
        if operation == "preview":
            reading = None
            try:
                path = Path(payload["path"])
                if web.reader.enabled():
                    # une seule passe : profil complet (aperçu = import), premières lignes, limites M02
                    profile, preview = web._preview_csv(path, 200, path.name.split("__", 1)[-1])
                    rows, reading = profile.rows, profile.summary()
                    # mapping M03-L03 : profil serveur + premières lignes (relations) + mémoire figée
                    suggested, proposal_view = web._propose_for_upload(path, profile, preview, payload)
                else:
                    rows = web._count_csv_data_rows(path)
                    preview = web._read_csv(path, 200)
                    suggested, proposal_view = web._suggest(preview, payload.get("memory", {})), None
                visible = preview.head(8).copy()
                for column in visible.columns:
                    visible[column] = visible[column].map(
                        lambda value: value[:512] if isinstance(value, str) else value,
                    )
            except ValueError as exc:
                raise HTTPException(422, f"Lecture impossible : {exc}") from exc
            return {"rows": rows, "columns": list(preview.columns),
                    "preview": visible.fillna("").to_dict("records"),
                    "mapping": suggested[0], "confidence": suggested[1], "reading": reading,
                    "mapping_proposal": proposal_view}
        if operation == "plan":
            context = web.ctx_or_404(payload["workspace_slug"])
            workspace = web.workspace_or_403(context)
            files = [(item["name"], Path(item["path"])) for item in payload["files"]]
            try:
                history = web.svc.history(context)
                rows, descriptions, notes = web.plans.read(files, web._memory(workspace),
                                                           data_end=history["date"].max())
                resolved, findings, stats = web.plans.resolve(
                    rows, history, history["date"].max(), web.svc.plannable(context),
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            prepared = Path(payload["prepared_path"])
            resolved.assign(date=resolved["date"].dt.strftime("%Y-%m-%d")).to_csv(prepared, index=False)
            return {"descriptions": descriptions, "findings": findings, "stats": stats,
                    "notes": notes, "name": payload["name"]}
        if operation == "fill":
            context = web.ctx_or_404(payload["workspace_slug"], need_run=True)
            workspace = web.workspace_or_403(context)
            context_data = web.svc.fill_context(context)
            files = [(item["name"], Path(item["path"])) for item in payload["files"]]
            try:
                outputs, report = web.fills.fill_files(
                    files, context_data["forecast"], context_data["data_end"],
                    context_data["stores"], context_data["products"],
                    horizon=payload["horizon"], integer=context_data["integer"],
                    memory=web._memory(workspace), output_dir=Path(payload["output_dir"]),
                )
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return {"outputs": outputs, "report": report}
        raise ValueError("Unsupported import operation")
    except HTTPException as exc:
        raise ImportWorkerFailure(exc.status_code, exc.detail) from exc
