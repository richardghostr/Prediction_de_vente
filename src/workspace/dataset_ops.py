"""Opérations sur les versions de données d'un espace (M03-L06) : initialisation d'un espace historique et
activation contrôlée d'une version antérieure (retour arrière).

Les deux opérations passent par la transaction journalisée d'ING-05 (`publish.ImportTransaction`) : la
version, le pointeur `datasets/current.json` et TOUTES les vues de compatibilité changent ensemble, ou rien
ne change. L'appelant tient le verrou d'opération de l'espace et a vérifié qu'aucun entraînement n'est actif
(les routes HTTP le font ; `activate` le revérifie).
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from src.workspace import settings as user_settings
from src.workspace import versions
from src.workspace.publish import ImportTransaction

HISTORICAL_NOTE = ("Version dérivée des données normalisées déjà présentes dans l'espace avant le versionnement "
                   "(M03-L06) : elle n'a pas été reconstruite depuis les fichiers d'origine, dont le lien avec ces "
                   "données n'est pas démontré.")


def _historical_sources(ws, tx) -> List[Dict[str, Any]]:
    """Fichiers encore présents dans `upload/` : conservés tels quels, sans prétendre qu'ils sont la source."""
    out: List[Dict[str, Any]] = []
    root = ws.path / "upload"
    if not root.is_dir():
        return out
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.name.startswith("."):
            continue
        blob = versions.stage_blob(ws.path, tx.root, path)
        out.append({**blob, "name": path.name, "kind": "historical_file",
                    "provenance": "présent dans l'espace avant L06 ; lien avec les données non démontré"})
    return out


def initialize_historical(ws, actor: str = "system") -> Optional[str]:
    """Version initiale d'un espace antérieur à L06, dérivée de ses CSV normalisés (idempotent).

    Rien n'est modifié dans les données, la configuration, les exclusions, les rapports ni les modèles : on
    AJOUTE une version qui décrit l'état actuel, puis le pointeur. Les entraînements passés ne sont associés à
    aucune version (leur lignée reste « historique »). Renvoie l'identifiant, ou None si l'espace n'a pas de
    données. Empreintes de l'état actuel invalides : refus, rien n'est créé."""
    from src.config import load_config
    from src.data.load import DataValidationError, verify_checksums
    from src.ingestion.contract import CONTRACT_VERSION
    from src.ingestion.ids import canonical_fingerprint, new_import_id
    current = versions.read_current(ws.path)
    if current is not None:
        return current["dataset_version_id"]
    if not ws.config_path.exists():
        return None
    cfg = load_config(ws.config_path)
    try:
        sums = verify_checksums(cfg)
    except DataValidationError as exc:
        raise versions.VersionError("historical_unverifiable", "Les données actuelles de l'espace ne correspondent "
                                    "pas à leurs empreintes : version initiale non créée.") from exc
    splits = {}
    frames = []
    for name in versions.SPLITS:
        data = cfg.data.source_path(name).read_bytes()
        frame = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
        frames.append(frame)
        splits[name] = {"bytes": data, "rows": int(len(frame)),
                        "period": [frame["date"].min(), frame["date"].max()] if len(frame) and "date" in frame else None}
    df = pd.concat(frames, ignore_index=True)
    meta = ws.meta
    import_id = new_import_id()
    with ImportTransaction(ws.path) as tx:
        sources = _historical_sources(ws, tx)
        components = [s["relative"] for s in sources if s["new"]]
        identity_inputs = {"contract_version": CONTRACT_VERSION, "kind": "historical", "raw_sources": [],
                           "data": {"fingerprint": canonical_fingerprint(df), "rows": int(len(df)),
                                    "columns": list(df.columns)},
                           "split_checksums": dict(sorted(sums.items())), "granularity": "day"}
        metadata = {name: (ws.path / name).read_bytes() for name in versions.REPORT_FILES if (ws.path / name).is_file()}
        metadata["pipeline.yaml"] = ws.config_path.read_bytes()
        metadata["workspace_meta.json"] = json.dumps(
            {k: meta.get(k) for k in versions.IMPORT_META_FIELDS if k in meta}, ensure_ascii=False, sort_keys=True,
            default=str).encode("utf-8")
        series = int(df[["store_id", "product_id"]].drop_duplicates().shape[0]) \
            if {"store_id", "product_id"} <= set(df.columns) else None
        summary = {"kind": "historical", "rows": int(len(df)), "series": series,
                   "period": [df["date"].min(), df["date"].max()] if len(df) and "date" in df else None,
                   "sources": [{"name": s["name"], "sha256": s["sha256"], "size": s["size"],
                                "format": Path(s["name"]).suffix.lstrip(".").lower(), "kind": s["kind"]}
                               for s in sources],
                   "lineage_note": HISTORICAL_NOTE}
        vid, _identity, _digest = versions.compute_identity(identity_inputs)
        if not (ws.path / versions.DATASETS_DIR / vid).is_dir():
            vid, _manifest = versions.write_version(
                tx.root, identity_inputs=identity_inputs, sales_csv=_concat_csv([s["bytes"] for s in splits.values()]),
                splits=splits, metadata=metadata, summary=summary,
                audit={"created_at": versions._now(), "import_id": import_id, "actor": actor})
            components.append(f"{versions.DATASETS_DIR}/{vid}")
        doc = {"schema": versions.IMPORT_SCHEMA, "import_id": import_id, "dataset_version_id": vid,
               "kind": "historical_initialization", "workspace": ws.slug, "actor": actor,
               "created_at": versions._now(), "raw_sources": [], "files_present_unproven": [
                   {k: s[k] for k in ("name", "sha256", "size", "provenance")} for s in sources],
               "note": HISTORICAL_NOTE}
        (tx.root / versions.IMPORTS_DIR / import_id).mkdir(parents=True)
        (tx.root / versions.IMPORTS_DIR / import_id / "manifest.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
        components.append(f"{versions.IMPORTS_DIR}/{import_id}")
        manifest_root = tx.root if f"{versions.DATASETS_DIR}/{vid}" in components else ws.path
        pointer = versions.pointer_document(
            vid, versions.sha256_file(manifest_root / versions.DATASETS_DIR / vid / "manifest.json"),
            actor=actor, reason="historical_initialization", previous=None)
        versions.write_pointer(tx.root, pointer)
        components.append(versions.CURRENT)
        tx.publish(components)
    versions.append_audit(ws.path, {**pointer, "type": "historical_initialization", "import_id": import_id})
    return vid


def _concat_csv(parts: List[bytes]) -> bytes:
    out = []
    for i, part in enumerate(parts):
        lines = part.split(b"\n", 1)
        out.append(part if i == 0 else (lines[1] if len(lines) > 1 else b""))
    return b"".join(out)


def activate(ws, vid: str, *, actor: str = "", expected_current: Optional[str] = None,
             reason: str = "rollback") -> Dict[str, Any]:
    """Rend `vid` active (retour arrière) : empreintes vérifiées, vues reconstruites depuis la version,
    réglages de l'utilisateur réappliqués, pointeur mis à jour, version précédente conservée, événement
    d'audit. Le modèle en service n'est PAS changé : l'écart entre sa version et la version active est
    signalé par `model_status`."""
    from src.config import load_config
    from src.data.load import verify_checksums
    from src.workspace import config_migrations
    if versions.read_current(ws.path) is None:
        raise versions.VersionError("unversioned", "Cet espace n'a pas encore de version de données.")
    with ImportTransaction(ws.path) as tx:
        # M03-L07 : version active, version visée et réglages relus SOUS le verrou de publication
        current = versions.read_current(ws.path)
        if current is None:
            raise versions.VersionError("unversioned", "Cet espace n'a pas encore de version de données.")
        if expected_current and current["dataset_version_id"] != expected_current:
            raise versions.VersionError("stale_current", "La version active a changé depuis votre consultation : "
                                        "rechargez la liste des versions.")
        if vid == current["dataset_version_id"]:
            raise versions.VersionError("already_active", "Cette version est déjà active.")
        problems = versions.verify_version(ws.path, vid, deep=True)
        if problems:
            raise versions.VersionError("version_corrupted", "Version altérée ou incomplète : retour arrière "
                                        "refusé.", problems)
        manifest = versions.load_manifest(ws.path, vid)
        files = manifest.get("files") or {}
        values = user_settings.read(ws.path)
        try:        # choix de modèles faits directement dans la configuration : capturés, jamais perdus
            captured = config_migrations.capture_overrides(config_migrations.read_strict(ws.config_path))
            values[user_settings.MODEL] = config_migrations.merge_overrides(values.get(user_settings.MODEL) or {},
                                                                            captured)
        except config_migrations.ConfigUnreadable:
            pass    # configuration illisible : le retour arrière la reconstruit depuis la version et settings.yaml
        stage_meta = tx.root / "workspace.json"
        meta = ws.meta
        snapshot = json.loads(versions.read_version_file(ws.path, vid, "metadata/workspace_meta.json", manifest))
        for key in versions.IMPORT_META_FIELDS:
            meta.pop(key, None)
        meta.update(snapshot)
        meta["dataset_version_id"] = vid
        stage_meta.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        # configuration : section « data » de la version + réglages de l'utilisateur ; paramètres de modèles et
        # de sélection actuels conservés (leur gestion relève du module 04)
        generated = yaml.safe_load(versions.read_version_file(ws.path, vid, "metadata/pipeline.yaml", manifest))
        try:
            current_cfg = config_migrations.read_strict(ws.config_path)
        except config_migrations.ConfigUnreadable:
            current_cfg = {}
        effective = {**(current_cfg or {}), "data": generated.get("data", {})}
        for key, value in generated.items():
            effective.setdefault(key, value)
        user_settings.apply(effective, values)
        (tx.root / "pipeline.yaml").write_text(yaml.safe_dump(effective, allow_unicode=True, sort_keys=False),
                                               encoding="utf-8")
        cfg = load_config(tx.root / "pipeline.yaml")
        for directory in (cfg.data.original_dir, cfg.data.sources_dir):
            directory.resolve().relative_to(tx.root.resolve())
            directory.mkdir(parents=True, exist_ok=True)
        sums = {}
        for name in versions.SPLITS:
            data = versions.read_version_file(ws.path, vid, f"splits/{name}.csv.gz", manifest)
            (cfg.data.original_dir / cfg.data.files[name]).write_bytes(data)
            cfg.data.source_path(name).write_bytes(data)
            sums[cfg.data.files[name]] = versions.sha256_bytes(data)
        (cfg.data.sources_dir / "checksums.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
        components = ["data/original", "data/sources", "pipeline.yaml", "workspace.json"]
        removed: List[str] = []
        for name in versions.REPORT_FILES:
            rel = f"metadata/{name}"
            if rel in files:
                (tx.root / name).write_bytes(versions.read_version_file(ws.path, vid, rel, manifest))
                components.append(name)
            elif (ws.path / name).exists():
                # rapport absent de cette version (version historique) : la vue est retirée, jamais mélangée
                removed.append(name)
        (tx.root / user_settings.SETTINGS).write_text(user_settings.document(values, actor), encoding="utf-8")
        components.append(user_settings.SETTINGS)
        verify_checksums(load_config(tx.root / "pipeline.yaml"))
        versions.ensure_space(ws.path, sum(p.stat().st_size for p in tx.root.rglob("*") if p.is_file()))
        pointer = versions.pointer_document(vid, versions.manifest_sha(ws.path, vid), actor=actor, reason=reason,
                                            previous=current["dataset_version_id"])
        versions.write_pointer(tx.root, pointer)
        components.append(versions.CURRENT)
        tx.publish(components, remove=removed)
    versions.append_audit(ws.path, {**pointer, "type": reason})
    return {"activated": vid, "previous": current["dataset_version_id"], "event_id": pointer["event_id"],
            "model_status": model_status(ws.path)}


def model_status(ws_path: Path) -> Dict[str, Any]:
    """Modèle en service et version de données sur laquelle il a été entraîné, comparée à la version active."""
    from src.models.published import PublishedRunUnreadable, published_run
    info = versions.lineage(ws_path)
    try:
        found = published_run(Path(ws_path) / "runs")
    except PublishedRunUnreadable:
        return {"state": "unreadable", "dataset_version_id": info.get("dataset_version_id")}
    if not found:
        return {"state": "no_model", "dataset_version_id": info.get("dataset_version_id")}
    run_dir, run = found
    trained_on = run.get("dataset_version_id")
    if not trained_on:
        state = "unknown"
    elif trained_on == info.get("dataset_version_id"):
        state = "aligned"
    else:
        state = "different"
    return {"state": state, "run_id": run_dir.name, "model_dataset_version_id": trained_on,
            "dataset_version_id": info.get("dataset_version_id")}
