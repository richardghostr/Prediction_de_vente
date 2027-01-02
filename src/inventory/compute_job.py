"""Calcul des recommandations en tâche de fond (M05-L10-D §13).

Un calcul par espace à la fois (verrou par espace, partagé avec la route synchrone) : un double clic renvoie la
tâche en cours, jamais une seconde. L'état est écrit de façon atomique dans
`<espace>/inventory/recommendations/job.json` : étape, part TERMINÉE (étapes achevées, jamais une estimation du
temps restant), auteur, dates, issue. L'annulation est demandée par un fichier marqueur et prise en compte entre
deux étapes, avant toute écriture : aucun jeu partiel n'est publié et le jeu courant reste consultable pendant le
calcul et après un échec. Reprise : une tâche « en cours » dont le processus ou le fil n'existe plus est déclarée
« interrompue » à la lecture suivante ; elle peut être relancée. Les permissions sont vérifiées au lancement par la
route (rôle `write`) ; la tâche s'exécute ensuite au nom de son auteur.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from src.inventory import recommend as R

RUNNING, DONE, FAILED, CANCELLED, INTERRUPTED = "en_cours", "termine", "echec", "annule", "interrompu"
STATE_TEXT = {RUNNING: "Calcul en cours", DONE: "Calcul terminé", FAILED: "Calcul en échec",
              CANCELLED: "Calcul annulé : le jeu précédent reste en vigueur",
              INTERRUPTED: "Calcul interrompu (redémarrage du service) : relancez-le"}
_locks: Dict[str, threading.Lock] = {}
_guard = threading.Lock()
_threads: Dict[str, threading.Thread] = {}


def lock_for(slug: str) -> threading.Lock:
    with _guard:
        return _locks.setdefault(slug, threading.Lock())


def _dir(ws) -> Path:
    return Path(ws.path) / R.DIR


def _state_path(ws) -> Path:
    return _dir(ws) / "job.json"


def _cancel_path(ws) -> Path:
    return _dir(ws) / "job.cancel"


RETRIES, PAUSE_S = 50, 0.05


def _write(ws, st: Dict[str, Any]) -> None:
    """Écriture atomique. Sous Windows, `os.replace` est refusé (accès refusé) si une requête d'état lit `job.json` à
    cet instant : on réessaie brièvement (même motif que `src/workspace/jobs.py`, M01), jamais un échec du calcul
    (STK-24, recette L10-BIS : l'annulation d'un calcul relu du cache finissait en « erreur interne »)."""
    path = _state_path(ws)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(st, ensure_ascii=False, allow_nan=False))
        for attempt in range(RETRIES):
            try:
                os.replace(tmp, path)
                return
            except PermissionError:
                if attempt == RETRIES - 1:
                    raise
                time.sleep(PAUSE_S)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _read(p: Path) -> Dict[str, Any]:
    """Lecture tolérante au remplacement concurrent (Windows) ; un contenu réellement illisible reste signalé."""
    for attempt in range(RETRIES):
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except PermissionError:
            if attempt == RETRIES - 1:
                raise
            time.sleep(PAUSE_S)
    raise OSError("job.json illisible")


def status(ws) -> Optional[Dict[str, Any]]:
    p = _state_path(ws)
    if not p.exists():
        return None
    try:
        st = _read(p)
    except (OSError, ValueError):
        return {"state": INTERRUPTED, "state_text": "État du calcul illisible : relancez-le.", "job_id": None}
    if st.get("state") == RUNNING:
        th = _threads.get(st.get("job_id") or "")
        dead = th is None or (th.ident is not None and not th.is_alive())   # créé mais pas encore démarré = vivant
        if dead and st.get("pid") == os.getpid():
            # M06-L10-K : le fil a pu écrire son état final puis se terminer entre la lecture
            # ci-dessus et ce contrôle. Relire avant de conclure, sinon un calcul terminé
            # serait écrasé par « interrompu ».
            try:
                st = _read(p)
            except (OSError, ValueError):
                return {"state": INTERRUPTED, "state_text": "État du calcul illisible : relancez-le.",
                        "job_id": None}
            th = _threads.get(st.get("job_id") or "")
            dead = th is None or (th.ident is not None and not th.is_alive())
        if st.get("state") == RUNNING and (st.get("pid") != os.getpid() or dead):
            st.update(state=INTERRUPTED, finished_at=R._now())
            _write(ws, st)
    st["state_text"] = STATE_TEXT.get(st.get("state"), st.get("state"))
    st["cancel_requested"] = _cancel_path(ws).exists() and st.get("state") == RUNNING
    return st


def start(ws, *, organization_id: str, actor: str, decision_date: Optional[str],
          on_done: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
    """Lance le calcul ; renvoie (état, créé ?). Une tâche déjà en cours est renvoyée telle quelle."""
    lock = lock_for(ws.slug)
    if not lock.acquire(blocking=False):
        cur = status(ws)
        if cur is not None and cur.get("state") == RUNNING:
            return {**cur, "created": False}
        raise R.RecommendationError("calcul_en_cours", "Un calcul est déjà en cours pour cet espace.", 409)
    try:
        prev = R.current_id(Path(ws.path))
        job = {"job_id": uuid.uuid4().hex[:16], "state": RUNNING, "step": None, "step_text": "Démarrage",
               "progress": 0.0, "started_at": R._now(), "finished_at": None, "by": actor, "pid": os.getpid(),
               "decision_date": decision_date, "previous_set": prev, "set_id": None, "error": None}
        if _cancel_path(ws).exists():
            _cancel_path(ws).unlink()
    except BaseException:
        lock.release()
        raise
    labels = {k: lab for k, lab, _ in R.STEPS}

    def progress(step: str, part: float) -> None:
        job.update(step=step, step_text=labels.get(step, step), progress=part)
        _write(ws, job)

    def run() -> None:
        try:
            head = R.compute(ws, organization_id=organization_id, actor=actor, decision_date=decision_date,
                             progress=progress, cancel=lambda: _cancel_path(ws).exists())
            job.update(state=DONE, progress=1.0, set_id=head.get("set_id"), finished_at=R._now())
            if on_done is not None:
                try:
                    on_done(head)
                except Exception as exc:                      # le jeu est publié ; le suivi est signalé
                    job["error"] = {"code": "suivi_non_enregistre", "message": str(exc)[:300]}
        except R.RecommendationError as exc:
            job.update(state=CANCELLED if exc.code == R.CANCELLED else FAILED, finished_at=R._now(),
                       error={"code": exc.code, "message": str(exc)})
        except Exception as exc:                              # jamais silencieux : l'échec est publié
            job.update(state=FAILED, finished_at=R._now(),
                       error={"code": "erreur_interne", "message": type(exc).__name__})
        finally:
            _write(ws, job)
            if _cancel_path(ws).exists():
                _cancel_path(ws).unlink()
            lock.release()

    th = threading.Thread(target=run, name=f"horizon-inventory-{ws.slug}", daemon=True)
    _threads[job["job_id"]] = th                  # enregistré AVANT l'état : jamais lu comme interrompu
    try:
        _write(ws, job)
        th.start()
    except BaseException:
        _threads.pop(job["job_id"], None)
        lock.release()
        raise
    return {**job, "state_text": STATE_TEXT[RUNNING], "created": True}


def cancel(ws) -> Dict[str, Any]:
    st = status(ws)
    if st is None or st.get("state") != RUNNING:
        raise R.RecommendationError("aucun_calcul_en_cours", "Aucun calcul en cours à annuler.", 409)
    _cancel_path(ws).write_text(R._now(), encoding="utf-8")
    return {**st, "cancel_requested": True}
