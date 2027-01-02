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
from typing import Any, Callable, Dict, List, Optional

from src.config import ROOT, Config, load_config
from src.workspace.publish import _retry, publication_lock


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


def create_workspace(name: str, reserved: Optional[Callable[[str], bool]] = None) -> Workspace:
    """`reserved` : identifiants à ne jamais redonner (espaces supprimés, rattachements existants)."""
    root = workspaces_dir()
    root.mkdir(parents=True, exist_ok=True)
    base = slugify(name)
    slug, i = base, 2
    while True:
        if not (reserved and reserved(slug)):
            try:
                (root / slug).mkdir()                # exclusif : deux créations simultanées ne partagent rien
                break
            except FileExistsError:
                pass
        suffix = f"-{i}"                             # 40 caractères au plus, suffixe compris (règle de l'identité)
        slug, i = base[:40 - len(suffix)].rstrip("-") + suffix, i + 1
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
    # « .retrait-… », « .suppression-… » : espace en cours d'effacement, plus jamais proposé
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


def _erase(folder: Path) -> None:
    """Efface un dossier, fichiers en lecture seule compris ; un fichier bloqué reste, sans erreur."""
    def _unlock(func, p, _exc):                   # fichier en lecture seule : on lève la protection
        try:
            os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass
    # Python 3.12+ : `onexc` ; 3.11 : `onerror` (même signature d'appel ici)
    shutil.rmtree(folder, **({"onexc": _unlock} if sys.version_info >= (3, 12) else {"onerror": _unlock}))


def discard_new_workspace(ws: Workspace) -> None:
    """Retire le dossier d'un espace dont l'association vient d'échouer (jamais un espace déjà utilisé). À appeler
    par `auth.if_unbound` : un administrateur a pu le rattacher entre-temps."""
    if ws.path.resolve().parent == workspaces_dir().resolve() and not ws.has_data:
        shutil.rmtree(ws.path, ignore_errors=True)


def _put_back(hidden: Path, home: Path) -> None:
    """Annule un retrait. Un dépôt déjà autorisé a pu recréer le dossier entre-temps : ces restes sont mis de côté
    (« .conflit-… »), jamais effacés ni mélangés à l'espace."""
    if home.exists() and not (home / "workspace.json").exists():
        home.rename(home.with_name(f".conflit-{home.name}~{os.urandom(4).hex()}"))
    _retry(hidden.rename, home)


def delete_workspace(slug: str, release: Optional[Callable[[], None]] = None) -> Dict[str, Any]:
    """Efface un espace et TOUTES ses données : fichiers déposés, ventes importées, modèles,
    prévisions, plans, fichiers complétés. Irréversible.

    Le dossier est d'abord renommé (« .retrait-<slug>~<horodatage> ») : l'espace disparaît en une
    opération, jamais à moitié. `release` retire ensuite le rattachement et écrit l'audit (une
    transaction) : c'est le point de décision ; s'il échoue, le dossier reprend son nom et rien n'est
    perdu. Puis le dossier est effacé ; un fichier bloqué par un autre programme (Windows) est
    signalé, pas ignoré. Arrêt brutal entre deux étapes : voir `purge_leftovers`. Renvoie {"name", "files", "bytes", "left": [chemins restants]}."""
    ws = get_workspace(slug)
    root = workspaces_dir().resolve()
    path = ws.path.resolve()
    if path.parent != root:                      # jamais en dehors de workspaces/
        raise FileNotFoundError(f"Espace inconnu : {slug}")
    name = ws.name
    files = [p for p in path.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in files)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    trash = root / f".retrait-{slug}~{stamp}"
    with publication_lock(path):                     # aucune publication ne commence ni ne finit pendant le retrait
        path.rename(trash)
        if release is not None:
            try:
                release()
            except BaseException:
                _put_back(trash, path)
                raise

    _erase(trash)
    left = [str(p) for p in trash.rglob("*")] if trash.exists() else []
    if trash.exists() and not left:
        trash.rmdir()
    return {"name": name, "files": len(files), "bytes": size, "left": left[:20]}


def purge_leftovers(deletion_recorded: Optional[Callable[[str], bool]] = None) -> int:
    """Termine les effacements interrompus (fichiers qui étaient bloqués). Nombre de dossiers vidés.

    Un dossier « .retrait-… » n'est effacé que si l'audit prouve la suppression ; sinon l'arrêt a eu lieu avant la
    décision et l'espace est restauré. Une suppression en cours dans un autre processus (verrou tenu) est ignorée."""
    root = workspaces_dir()
    n = 0
    for p in root.glob(".suppression-*") if root.exists() else []:
        _erase(p)
        n += not p.exists()
    if deletion_recorded is None or not root.exists():
        return n
    from src.workspace.jobs import WorkspaceOperationBusy, workspace_operation_lock
    for p in root.glob(".retrait-*~*"):
        slug = p.name[len(".retrait-"):].rpartition("~")[0]
        home = root / slug
        if not slug or p.is_symlink():
            continue
        try:
            with workspace_operation_lock(home / "pipeline.yaml", blocking=False):
                if deletion_recorded(slug):
                    _erase(p)
                    n += not p.exists()
                elif not (home / "workspace.json").exists():
                    _put_back(p, home)
        except (WorkspaceOperationBusy, OSError):
            continue                                 # occupé ou bloqué : au prochain démarrage
    for p in root.iterdir():                         # dépôt arrivé après la suppression, prouvée par l'audit
        if p.is_dir() and not p.name.startswith(".") and not p.is_symlink() \
                and not (p / "workspace.json").exists() and deletion_recorded(p.name):
            _erase(p)
            n += not p.exists()
    return n
