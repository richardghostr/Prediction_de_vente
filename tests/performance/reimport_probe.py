"""Profil cProfile du seul réimport identique (M03-L08, analyse) : 500 000 lignes, flux incrémental complet,
worker exécuté dans ce processus ; seul l'appel d'import du réimport est profilé.

Usage (à lancer seul, sur un arbre de travail qui n'est pas en cours de modification) :
  python -X utf8 tests/performance/reimport_probe.py 500000
Résultat L08 : log de maintenance 152 (synthèse dans docs/module_03/INGESTION_PROGRESSIVE.md §6)."""
import cProfile, io, json, pstats, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_ingestion as bi

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
import tempfile
tmp = Path(tempfile.mkdtemp(prefix="horizon-bench-l08-reimport-"))
bi.isolated_env(tmp)
import logging
logging.disable(logging.WARNING)
from src.serve import web
from src.workspace import import_worker
from fastapi import HTTPException
from src.workspace.import_limits import ImportWorkerFailure
def inline(operation, payload, **_kw):
    try:
        return json.loads(json.dumps(import_worker.dispatch(operation, payload), default=str, ensure_ascii=False))
    except ImportWorkerFailure as exc:
        raise HTTPException(exc.status_code, exc.detail) from exc
web._bounded_import = inline
client, sid, _ = bi.client_and_space("Reimport probe")
orig_post = client.post
state = {"profile": False}
prof = cProfile.Profile()
def post(url, *a, **k):
    if state["profile"] and url.endswith("/import"):
        t0 = time.perf_counter(); prof.enable()
        try:
            return orig_post(url, *a, **k)
        finally:
            prof.disable(); state["seconds"] = time.perf_counter() - t0
    return orig_post(url, *a, **k)
client.post = post
_timed = bi._timed
def timed(label, steps, call):
    state["profile"] = label == "identical_reimport.import"
    return _timed(label, steps, call)
bi._timed = timed
flow = bi.run_flow("incremental", rows, client, sid)
print(json.dumps({"steps": flow["steps"], "outcomes": flow.get("outcomes"), "profiled_s": round(state.get("seconds", 0), 2)}))
s = io.StringIO()
st = pstats.Stats(prof, stream=s).sort_stats("cumulative")
st.print_stats(r"src[\\/]", 45)
print(s.getvalue()[-9000:])
import shutil; shutil.rmtree(tmp, ignore_errors=True)
