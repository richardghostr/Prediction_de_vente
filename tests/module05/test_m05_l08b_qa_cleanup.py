"""M05-L08-B §9 : nettoyage des dossiers QA avec fichiers en lecture seule, marqueur supprimé en dernier."""
import json
import os
import stat
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "performance"))
import qa_owned as Q  # noqa: E402


def _tree(root: Path, owned: bool = True) -> Path:
    blob = root / "workspaces" / "x" / "raw" / "ab"
    blob.mkdir(parents=True)
    f = blob / "abcdef"
    f.write_bytes(b"brut")
    os.chmod(f, stat.S_IREAD)                                   # blob M03 en lecture seule
    os.chmod(blob, stat.S_IREAD | stat.S_IEXEC)
    if owned:
        (root / Q.MARKER).write_text(json.dumps(Q.OWNER), encoding="utf-8")
    return f


def test_supprime_les_fichiers_en_lecture_seule(tmp_path):
    root = tmp_path / "qa"
    root.mkdir()
    _tree(root)
    Q.remove_owned(root)
    assert not root.exists()


def test_sans_marqueur_rien_n_est_supprime(tmp_path):
    root = tmp_path / "qa"
    root.mkdir()
    f = _tree(root, owned=False)
    with pytest.raises(PermissionError):
        Q.remove_owned(root)
    assert f.exists()
    (root / Q.MARKER).write_text(json.dumps({"owner": "autre"}), encoding="utf-8")
    with pytest.raises(PermissionError):
        Q.remove_owned(root)
    assert f.exists()
    os.chmod(f.parent, stat.S_IWRITE | stat.S_IREAD | stat.S_IEXEC)
    os.chmod(f, stat.S_IWRITE | stat.S_IREAD)


def test_interruption_laisse_le_marqueur(tmp_path, monkeypatch):
    """Une suppression interrompue (fichier impossible à retirer) garde la preuve d'appartenance."""
    root = tmp_path / "qa"
    root.mkdir()
    _tree(root)
    real = Path.unlink

    def boom(self, *a, **k):
        if self.name == "abcdef":
            raise OSError("verrouillé")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", boom)
    with pytest.raises(OSError):
        Q.remove_owned(root)
    monkeypatch.setattr(Path, "unlink", real)
    assert Q.is_owned(root)
    Q.remove_owned(root)                                         # reprise possible
    assert not root.exists()
