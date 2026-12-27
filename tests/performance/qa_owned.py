"""Dossiers QA temporaires possédés par Horizon (M05-L08-B §9).

`owned_dir` crée un dossier sous `%LOCALAPPDATA%\\Horizon-QA` avec le marqueur `.horizon-owner.json` ;
`remove_owned` ne supprime qu'un dossier qui porte ce marqueur exact, rend inscriptibles les fichiers en lecture seule
(blobs M03 `raw/`), supprime tout le contenu puis le marqueur EN DERNIER : une suppression interrompue laisse toujours
la preuve d'appartenance, donc un dossier qu'on peut reprendre. Jamais de suppression sur la foi du nom.
"""
import json
import os
import stat
import tempfile
from pathlib import Path

OWNER = {"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}
MARKER = ".horizon-owner.json"


def qa_base() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Horizon-QA"
    base.mkdir(parents=True, exist_ok=True)
    return base


def owned_dir(prefix: str) -> Path:
    work = Path(tempfile.mkdtemp(prefix=prefix, dir=qa_base()))
    (work / MARKER).write_text(json.dumps(OWNER), encoding="utf-8")
    return work


def is_owned(path: Path) -> bool:
    try:
        return json.loads((Path(path) / MARKER).read_text(encoding="utf-8")) == OWNER
    except (OSError, ValueError):
        return False


def remove_owned(path: Path) -> None:
    """Supprime un dossier QA possédé ; lève `PermissionError` sans rien toucher si le marqueur est absent."""
    path = Path(path)
    if not is_owned(path):
        raise PermissionError(f"{path} : aucun marqueur d'appartenance Horizon, dossier conservé")
    marker = path / MARKER
    # POSIX : retirer un fichier exige l'écriture sur son dossier parent ; les dossiers sont donc rendus
    # inscriptibles AVANT la suppression ascendante (liens symboliques jamais suivis).
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    for root, dirs, _files in os.walk(path, topdown=True):
        for d in dirs:
            q = Path(root) / d
            if not q.is_symlink():
                os.chmod(q, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    for root, dirs, files in os.walk(path, topdown=False):
        r = Path(root)
        for f in files:
            p = r / f
            if p == marker:
                continue
            os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
            p.unlink()
        for d in dirs:
            q = r / d
            if q.is_symlink():
                q.unlink()
            else:
                os.chmod(q, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
                q.rmdir()
    marker.unlink()                                        # preuve retirée en dernier
    path.rmdir()
