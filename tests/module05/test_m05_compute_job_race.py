"""M06-L10-K : reproduction déterministe de l'intermittence de `test_background_compute_over_http`.

Course observée en CI (run 53138327624) : `status()` lit `job.json` encore « en cours » (dernière écriture de
progression), le fil de calcul écrit « terminé » puis se termine, et `status()` — voyant le fil mort — réécrivait
« interrompu » par-dessus le résultat. Le test force cet entrelacement sans aucun délai arbitraire : la lecture de
`status()` est suspendue jusqu'à la fin réelle du fil."""
import threading
from pathlib import Path
from types import SimpleNamespace

from src.inventory import compute_job as CJ


def _ws(tmp_path: Path):
    return SimpleNamespace(slug=f"race-{tmp_path.name}", path=str(tmp_path))


def test_status_never_overwrites_a_finished_job_read_while_running(tmp_path, monkeypatch):
    ws = _ws(tmp_path)
    release = threading.Event()

    def compute(ws_, *, progress, cancel, **_):
        progress("entete", 0.9)                  # dernière écriture « en cours » (étape Publication)
        release.wait(10)
        return {"set_id": "set-1"}

    monkeypatch.setattr(CJ.R, "compute", compute)
    monkeypatch.setattr(CJ.R, "current_id", lambda p: None)
    job = CJ.start(ws, organization_id="org", actor="qa", decision_date=None)
    th = CJ._threads[job["job_id"]]

    real_read = CJ._read
    calls = []

    def stale_read(p):                           # 1re lecture : « en cours », puis le fil finit et meurt
        calls.append(p)
        if len(calls) > 1:                       # lectures suivantes : état réel du disque
            return real_read(p)
        st = real_read(p)
        assert st["state"] == CJ.RUNNING
        release.set()
        th.join(10)
        assert not th.is_alive()
        return st

    monkeypatch.setattr(CJ, "_read", stale_read)
    first = CJ.status(ws)
    monkeypatch.setattr(CJ, "_read", real_read)
    final = CJ.status(ws)
    assert first["state"] == CJ.DONE and first["set_id"] == "set-1", first
    assert final["state"] == CJ.DONE and final["progress"] == 1.0 and final["set_id"] == "set-1", final


def test_a_thread_that_died_without_writing_is_still_reported_interrupted(tmp_path, monkeypatch):
    """La correction ne masque pas une vraie interruption : état « en cours » sans fil vivant ni écriture finale."""
    ws = _ws(tmp_path)
    CJ._write(ws, {"job_id": "orphelin", "state": CJ.RUNNING, "pid": __import__("os").getpid(), "progress": 0.5})
    st = CJ.status(ws)
    assert st["state"] == CJ.INTERRUPTED
