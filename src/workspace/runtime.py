"""Runtime identity shared by the API and the training dispatcher."""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path


BUILD_ID_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}\Z")


def runtime_build_id() -> str:
    """Combine the release revision with the actual installed runtime fingerprint."""
    configured = os.environ.get("HORIZON_BUILD_ID", "").strip()
    if configured and configured not in ("unknown", "local"):
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}\Z", configured):
            raise RuntimeError("HORIZON_BUILD_ID contains unsupported characters")
        return f"{configured}-{_content_fingerprint()}"
    return f"source-{_content_fingerprint()}"


@lru_cache(maxsize=1)
def _content_fingerprint() -> str:
    root = Path(__file__).resolve().parents[2]
    fingerprint_file = root / ".horizon-build-id"
    if fingerprint_file.is_file():
        value = fingerprint_file.read_text(encoding="ascii").strip()
        if re.fullmatch(r"[a-f0-9]{64}", value):
            return value

    digest = hashlib.sha256()
    inputs = (root / "src", root / "configs", root / "requirements.lock")
    files = sorted(
        path
        for entry in inputs
        for path in ([entry] if entry.is_file() else entry.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()
