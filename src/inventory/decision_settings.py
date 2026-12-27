"""Réglages de décision de stock d'un espace (M05-L09-B), déclarés par l'utilisateur, versionnés.

Stockage : `<espace>/inventory/settings.json` (révision courante) et `<espace>/inventory/settings_history.jsonl`
(toutes les révisions, en ajout seul : une correction crée une révision, elle n'efface rien).

Règles :
- **Aucun réglage n'est supposé.** Tant que la révision des commandes n'est pas déclarée, aucune recommandation
  n'est calculée (409 `reglages_absents`).
- Le niveau de service est **fixé à 0,90** : c'est le seul niveau qualifié par la sélection L08-B (D-M05-79). Un autre
  niveau n'est pas proposé, plutôt que présenté comme qualifié.
- La cadence de réentraînement (`refit_every_days`) est une **déclaration du déploiement** : sans elle, un modèle
  M04 à état (LightGBM, ensemble) n'a pas d'historique de prévisions reconstituable (D-M05-75) et ses séries restent
  en C `etalonnage_historique_indisponible`.
- Écriture atomique (temporaire + `os.replace`).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

SCHEMA = "horizon.inventory.settings/1"
FILE = "inventory/settings.json"
HISTORY = "inventory/settings_history.jsonl"
PERIODIC, CONTINUOUS = "periodique", "continue"
LOST_SALES, BACKORDER = "ventes_perdues", "commandes_en_attente"
QUALIFIED_LEVEL = 0.90
WEEKDAYS = ("lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi", "dimanche")


class SettingsError(ValueError):
    """Réglage invalide : message en français, sans valeur brute inattendue."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def read(workspace: Path) -> Optional[Dict[str, Any]]:
    p = Path(workspace) / FILE
    if not p.exists():
        return None
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:                     # illisible : jamais remplacé par des défauts
        raise SettingsError("Réglages de stock illisibles : aucun calcul tant qu'ils ne sont pas réenregistrés.") \
            from exc
    if doc.get("schema") != SCHEMA:
        raise SettingsError("Réglages de stock d'un format inconnu.")
    return doc


def validate(body: Mapping[str, Any]) -> Dict[str, Any]:
    """Contrôle serveur des réglages déclarés ; renvoie la forme normalisée."""
    review = body.get("review")
    if review not in (PERIODIC, CONTINUOUS):
        raise SettingsError("Indiquez comment vous passez vos commandes : à jour fixe (périodique) ou dès que "
                            "nécessaire (continue).")
    weekday, period = body.get("review_weekday"), body.get("review_period_days")
    if review == PERIODIC:
        if not isinstance(weekday, int) or isinstance(weekday, bool) or not 0 <= weekday <= 6:
            raise SettingsError("Révision périodique : indiquez le jour de commande (lundi à dimanche).")
        if not isinstance(period, int) or isinstance(period, bool) or period != 7:
            raise SettingsError("Révision périodique : seule une commande par semaine (7 jours) est prise en charge "
                                "et qualifiée aujourd'hui.")
    else:
        weekday, period = None, None
    mode = body.get("stock_mode")
    if mode not in (LOST_SALES, BACKORDER):
        raise SettingsError("Indiquez ce qui se passe en rupture : la vente est perdue, ou le client attend.")
    level = body.get("service_level", QUALIFIED_LEVEL)
    if level != QUALIFIED_LEVEL:
        raise SettingsError("Seul le niveau 0,90 est qualifié (sélection L08-B) ; aucun autre niveau n'est proposé.")
    refit = body.get("refit_every_days")
    if refit is not None and (not isinstance(refit, int) or isinstance(refit, bool) or not 7 <= refit <= 365):
        raise SettingsError("Cadence de réentraînement : nombre entier de jours entre 7 et 365, ou non déclarée.")
    return {"review": review, "review_weekday": weekday, "review_period_days": period, "stock_mode": mode,
            "service_level": QUALIFIED_LEVEL, "refit_every_days": refit}


def write(workspace: Path, body: Mapping[str, Any], actor: str, origin: str = "saisie") -> Dict[str, Any]:
    """Nouvelle révision (jamais une réécriture de l'historique)."""
    values = validate(body)
    prev = read(workspace)
    rev = int((prev or {}).get("revision", 0)) + 1
    doc = {"schema": SCHEMA, "revision": rev, **values, "updated_by": actor, "updated_at": _now(),
           "origin": origin}
    ws = Path(workspace)
    (ws / HISTORY).parent.mkdir(parents=True, exist_ok=True)
    with open(ws / HISTORY, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(doc, ensure_ascii=False, sort_keys=True) + "\n")
    _atomic_write(ws / FILE, json.dumps(doc, ensure_ascii=False, indent=1, sort_keys=True))
    return doc


def history(workspace: Path) -> list:
    p = Path(workspace) / HISTORY
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def describe(doc: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Lecture métier des réglages (jamais d'hypothèse quand un réglage manque)."""
    if not doc:
        return {"declared": False, "text": "Réglages non déclarés : aucune proposition de commande n'est calculée."}
    if doc["review"] == PERIODIC:
        rv = f"Commande chaque semaine, le {WEEKDAYS[doc['review_weekday']]}"
    else:
        rv = "Commande dès que nécessaire (révision continue)"
    md = ("la vente est perdue en rupture" if doc["stock_mode"] == LOST_SALES
          else "le client attend en rupture (commandes en attente)")
    rf = (f"réentraînement des modèles tous les {doc['refit_every_days']} jours" if doc.get("refit_every_days")
          else "cadence de réentraînement non déclarée")
    return {"declared": True, "revision": doc["revision"],
            "text": f"{rv} ; {md} ; niveau de service visé 0,90 ; {rf}."}
