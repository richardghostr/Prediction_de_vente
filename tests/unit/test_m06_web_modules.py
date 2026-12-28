"""M06-L01 : modules purs de l'interface (formats, capacités, erreurs, fourchettes).

- les tests ``node:test`` de ``tests/web`` sont lancés ici pour que la CI les exécute avec la suite pytest
  (ignorés seulement si Node est absent du poste) ;
- la table des capacités du client (``capabilities.js``) doit rester le miroir exact de ``auth.ACTION_ROLES`` :
  masquer une action n'est pas une protection, mais proposer une action que le serveur refuse est un défaut (UX-02).
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.security import auth

ROOT = Path(__file__).resolve().parents[2]
JS = ROOT / "src" / "web" / "assets" / "js"
WEB_TESTS = sorted((ROOT / "tests" / "web").glob("*.test.mjs"))


def test_web_tests_present():
    names = {p.name for p in WEB_TESTS}
    assert {"format.test.mjs", "capabilities.test.mjs", "errors.test.mjs", "bands.test.mjs"} <= names


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js absent : tests de l'interface non exécutables")
def test_node_web_modules():
    r = subprocess.run(["node", "--test", *map(str, WEB_TESTS)], cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="strict", timeout=120)
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-4000:]
    m = re.search(r"^(?:#|ℹ) fail (\d+)", out, re.M)
    assert m and m.group(1) == "0", out[-2000:]


def _client_action_roles() -> dict:
    src = (JS / "capabilities.js").read_text(encoding="utf-8")
    block = re.search(r"export const ACTION_ROLES = \{(.*?)\};", src, re.S)
    assert block, "ACTION_ROLES introuvable dans capabilities.js"
    body = re.sub(r"(\w+):", r'"\1":', block.group(1)).strip().rstrip(",")
    return {k: set(v) for k, v in json.loads("{" + body + "}").items()}


def test_client_capabilities_mirror_server_roles():
    assert _client_action_roles() == {k: set(v) for k, v in auth.ACTION_ROLES.items()}


def test_client_role_labels_cover_server_roles():
    src = (JS / "capabilities.js").read_text(encoding="utf-8")
    labels = re.search(r"export const ROLE_LABEL = \{(.*?)\};", src, re.S).group(1)
    assert set(re.findall(r"(\w+):", labels)) == set(auth.ROLES)


def test_pure_modules_have_no_dom_access():
    for name in ("format.js", "capabilities.js", "errors.js", "bands.js"):
        src = (JS / name).read_text(encoding="utf-8")
        assert not re.search(r"\b(document|window|localStorage|innerHTML)\b", src), name


def test_empty_state_never_receives_raw_error_message():
    # ui.empty() insère `text` comme HTML : un message d'erreur (qui peut reprendre une saisie ou un
    # identifiant d'URL) doit toujours y passer échappé (M06-L01, analyse des innerHTML).
    offenders = []
    for path in sorted((JS / "views").glob("*.js")) + [JS / "app.js"]:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "empty(" in line and re.search(r"text:\s*(?!esc\()[\w.]*\.(message|detail)\b", line):
                offenders.append(f"{path.name}:{n}")
    assert not offenders, offenders
