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
        .import-staging/ .import-backup/ .import-journal.json   import en cours (voir publish.py)

Le dossier racine est `workspaces/` (modifiable par la variable WORKSPACES_DIR).
Cette organisation est celle qu'utilisera la version en ligne (un espace par client).
"""
from __future__ import annotations

import datetime
import json
import os
import re
import shutil
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

from src.config import ROOT, Config, load_config
from src.workspace.publish import _retry


def workspaces_dir() -> Path:
    return Path(os.environ.get("WORKSPACES_DIR") or ROOT / "workspaces")


def atomic_write_text(path: Path, text: str) -> None:
    """Écrit un fichier d'état d'un bloc : un lecteur voit l'ancien ou le nouveau, jamais un fichier tronqué."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        _retry(os.replace, temporary, path)          # Windows : refusé tant qu'un lecteur tient le fichier
    finally:
        temporary.unlink(missing_ok=True)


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
        atomic_write_text(self.meta_path, json.dumps(m, indent=2, ensure_ascii=False, default=str))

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
    # « .suppression-… » : espace en cours d'effacement, plus jamais proposé
    return [Workspace(p.name, p) for p in sorted(root.iterdir())
            if not p.name.startswith(".") and (p / "workspace.json").exists()]


def get_workspace(slug: str) -> Workspace:
    if not slug or slug.startswith(".") or "/" in slug or "\\" in slug or slug != slug.strip():
        raise FileNotFoundError(f"Espace inconnu : {slug}")
    ws = Workspace(slug, workspaces_dir() / slug)
    if not ws.meta_path.exists() and not (ws.path / ".import-journal.json").exists():
        raise FileNotFoundError(f"Espace inconnu : {slug}")
    # ING-05 : un import interrompu (panne, arrêt brutal) est réparé au premier accès, sans attendre et
    # seulement si aucune opération ne tient l'espace.
    from src.workspace.publish import recover_if_idle
    recover_if_idle(ws.path)
    if not ws.meta_path.exists():
        raise FileNotFoundError(f"Espace inconnu : {slug}")
    return ws


def delete_workspace(slug: str) -> Dict[str, Any]:
    """Efface un espace et TOUTES ses données : fichiers déposés, ventes importées, modèles,
    prévisions, plans, fichiers complétés. Irréversible.

    Le dossier est d'abord renommé (« .suppression-<slug>-<horodatage> ») : l'espace disparaît en
    une opération, jamais à moitié. Puis il est effacé ; un fichier bloqué par un autre programme
    (Windows) est signalé, pas ignoré. Renvoie {"name", "files", "bytes", "left": [chemins restants]}."""
    ws = get_workspace(slug)
    root = workspaces_dir().resolve()
    path = ws.path.resolve()
    if path.parent != root:                      # jamais en dehors de workspaces/
        raise FileNotFoundError(f"Espace inconnu : {slug}")
    name = ws.name
    files = [p for p in path.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    trash = root / f".suppression-{slug}-{stamp}"
    path.rename(trash)

    def _retry(func, p, _exc):                   # fichier en lecture seule : on lève la protection
        try:
            os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass
    # Python 3.12+ : `onexc` ; 3.11 : `onerror` (même signature d'appel ici)
    shutil.rmtree(trash, **({"onexc": _retry} if sys.version_info >= (3, 12) else {"onerror": _retry}))
    left = [str(p) for p in trash.rglob("*")] if trash.exists() else []
    if trash.exists() and not left:
        trash.rmdir()
    return {"name": name, "files": len(files), "bytes": size, "left": left[:20]}


def purge_leftovers() -> int:
    """Termine les effacements interrompus (fichiers qui étaient bloqués). Nombre de dossiers vidés."""
    root = workspaces_dir()
    n = 0
    for p in root.glob(".suppression-*") if root.exists() else []:
        shutil.rmtree(p, ignore_errors=True)
        n += not p.exists()
    return n
