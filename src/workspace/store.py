"""Espaces « entreprise » : chaque entreprise a ses données, sa configuration,
ses runs et ses rapports, isolés des autres.

    workspaces/<slug>/
        workspace.json        nom, date de création, correspondance des colonnes, options d'import
        upload/               fichier déposé, tel quel (jamais modifié)
        data/original/        historique normalisé découpé en train / validation / test
        data/sources/         copie de travail + empreintes SHA-256 (comme le projet de référence)
        quality.json          audit qualité (période d'entraînement)
        pipeline.yaml         configuration générée pour cet espace
        runs/  reports/  jobs/

Le dossier racine est `workspaces/` (modifiable par la variable WORKSPACES_DIR).
Cette organisation est celle qu'utilisera la version en ligne (un espace par client).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from src.config import ROOT, Config, load_config


def workspaces_dir() -> Path:
    return Path(os.environ.get("WORKSPACES_DIR") or ROOT / "workspaces")


def slugify(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-zA-Z0-9]+", "-", s).strip("-").lower()
    return s[:40] or "espace"


@dataclass
class Workspace:
    slug: str
    path: Path

    @property
    def meta_path(self) -> Path:
        return self.path / "workspace.json"

    @property
    def config_path(self) -> Path:
        return self.path / "pipeline.yaml"

    @property
    def meta(self) -> Dict[str, Any]:
        return json.loads(self.meta_path.read_text(encoding="utf-8"))

    def update_meta(self, **kw) -> None:
        m = self.meta
        m.update(kw)
        self.meta_path.write_text(json.dumps(m, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    @property
    def name(self) -> str:
        return self.meta["name"]

    @property
    def has_data(self) -> bool:
        return self.config_path.exists()

    def config(self) -> Config:
        return load_config(self.config_path)


def create_workspace(name: str) -> Workspace:
    root = workspaces_dir()
    root.mkdir(parents=True, exist_ok=True)
    base = slugify(name)
    slug, i = base, 2
    while (root / slug).exists():
        slug, i = f"{base}-{i}", i + 1
    ws = Workspace(slug, root / slug)
    for sub in ("upload", "data/original", "data/sources", "runs", "reports", "jobs"):
        (ws.path / sub).mkdir(parents=True, exist_ok=True)
    ws.meta_path.write_text(json.dumps({
        "name": name.strip() or slug, "slug": slug,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    return ws


def list_workspaces() -> List[Workspace]:
    root = workspaces_dir()
    if not root.exists():
        return []
    return [Workspace(p.name, p) for p in sorted(root.iterdir()) if (p / "workspace.json").exists()]


def get_workspace(slug: str) -> Workspace:
    ws = Workspace(slug, workspaces_dir() / slug)
    if not ws.meta_path.exists():
        raise FileNotFoundError(f"Espace inconnu : {slug}")
    return ws
