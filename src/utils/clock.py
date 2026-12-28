"""Date de référence du serveur pour l'interface (M06-L03, UX-18).

L'âge des données et la fraîcheur des prévisions sont calculés ici, jamais avec l'horloge du navigateur.
Même règle que `src.inventory.recommend._today` (D-M05-89) : date locale du serveur ; `HORIZON_TODAY`
(AAAA-MM-JJ) n'est lu qu'en développement ou en test, jamais en production.
"""
from __future__ import annotations

import datetime as dt
import os


def server_today() -> dt.date:
    forced = os.environ.get("HORIZON_TODAY")
    if forced and os.environ.get("HORIZON_ENV", "production").strip().lower() in ("development", "test"):
        return dt.date.fromisoformat(forced)
    return dt.date.today()
