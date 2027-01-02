"""Lectures HTTP cohérentes pendant une publication (M03-L06, constat 1 de la revue L05).

Une publication (import, retour arrière) déplace plusieurs fichiers l'un après l'autre. Un lecteur sans
verrou pouvait donc voir un mélange : nouvelles données avec l'ancien rapport, etc. Plutôt qu'un verrou
global coûteux, chaque lecture GET d'un espace est encadrée par la *génération* de l'espace (journal de
publication présent ?, empreinte du pointeur de version, empreinte de workspace.json, modèle en service) : si elle change
pendant la lecture, la réponse (mise en tampon, jamais envoyée) est jetée, le cache du service invalidé et
la lecture refaite ; après plusieurs essais, réponse 503 `publication_in_progress` (le navigateur réessaie).
La réponse envoyée provient donc toujours d'un seul état publié.
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Optional

_PATH = re.compile(r"^/api/spaces/([a-z0-9][a-z0-9-]{0,63})(?:/|$)")
ATTEMPTS = 4


def _workspace_root(slug: str) -> Optional[Path]:
    from src.workspace.store import workspaces_dir
    root = workspaces_dir() / slug
    try:
        if root.is_symlink() or not (root / "workspace.json").is_file():
            return None
    except OSError:
        return None
    return root


def _model(root: Path) -> Optional[str]:
    """Modèle en service (C00, TRV-02) : une réponse ne mélange jamais deux modèles."""
    from src.models.published import PublishedRunUnreadable, published_run
    try:
        found = published_run(root / "runs")
    except (OSError, PublishedRunUnreadable) as exc:
        return type(exc).__name__                   # l'application répond elle-même le motif
    return found[0].name if found else None


class StableReadMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "GET":
            return await self.app(scope, receive, send)
        match = _PATH.match(scope.get("path", ""))
        root = _workspace_root(match.group(1)) if match else None
        if root is None:
            return await self.app(scope, receive, send)
        from src.workspace.publish import recover_if_idle
        from src.workspace.versions import generation

        for attempt in range(ATTEMPTS):
            served = [False]

            async def replay(served=served):
                # GET : corps vide rejoué une fois par essai ; ensuite les messages réels (déconnexion du
                # client, qu'écoutent par exemple les réponses fichier) — jamais de boucle sur une requête.
                if not served[0]:
                    served[0] = True
                    return {"type": "http.request", "body": b"", "more_body": False}
                return await receive()

            before = generation(root)
            if before[0]:
                # journal présent : publication en cours, ou reliquat d'un arrêt brutal que l'on répare
                # si personne n'opère sur l'espace (verrou non bloquant)
                recover_if_idle(root)
                before = generation(root)
                if before[0]:
                    await asyncio.sleep(0.05 * (attempt + 1))
                    continue
            model = _model(root)
            messages = []

            async def capture(message):
                messages.append(message)

            await self.app(scope, replay, capture)
            if generation(root) == before and _model(root) == model:
                for message in messages:
                    await send(message)
                return
            from src.serve import service
            service.invalidate(match.group(1))
            await asyncio.sleep(0.05 * (attempt + 1))
        body = json.dumps({"detail": {"code": "publication_in_progress",
                                      "message": "Une mise à jour des données est en cours : réessayez dans "
                                                 "un instant."}}, ensure_ascii=False).encode("utf-8")
        await send({"type": "http.response.start", "status": 503,
                    "headers": [(b"content-type", b"application/json; charset=utf-8"),
                                (b"retry-after", b"1"), (b"cache-control", b"no-store"),
                                (b"content-length", str(len(body)).encode("ascii"))]})
        await send({"type": "http.response.body", "body": body})
