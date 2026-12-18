"""Répartition de l'espace disque d'un espace synthétique après le flux incrémental (M03-L08-H).

Usage (seul, sur un arbre de travail figé) :
  python -X utf8 tests/performance/disk_usage_probe.py [lignes=100000]
Écrit un JSON sur la sortie standard : octets par répertoire de l'espace (2 niveaux), nombre de versions,
octets de la table active non compressée. Aucune suppression : le dossier temporaire synthétique est retiré à
la fin, rien d'autre n'est touché.
"""
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_ingestion as bi  # noqa: E402

rows = int(sys.argv[1]) if len(sys.argv) > 1 else 100_000
tmp = Path(tempfile.mkdtemp(prefix="horizon-bench-l08-disk-"))
try:
    bi.isolated_env(tmp)
    import logging
    logging.disable(logging.WARNING)
    client, sid, _ = bi.client_and_space("Disque L08")
    flow = bi.run_flow("incremental", rows, client, sid)
    from src.workspace.store import get_workspace
    ws = get_workspace(sid)
    by_dir = defaultdict(int)
    files = defaultdict(int)
    for p in ws.path.rglob("*"):
        if p.is_file():
            rel = p.relative_to(ws.path).parts
            key = "/".join(rel[:2]) if len(rel) > 1 else rel[0]
            by_dir[key] += p.stat().st_size
            files[key] += 1
    total = sum(by_dir.values())
    versions = sorted(d.name for d in (ws.path / "datasets").iterdir()) if (ws.path / "datasets").is_dir() else []
    audit = ws.path / "versions" / "audit.jsonl"
    print(json.dumps({"rows": rows, "outcomes": flow.get("outcomes"), "total_bytes": total, "versions": len(versions),
                      "by_dir": {k: {"bytes": v, "files": files[k], "share": round(v / total, 3)}
                                 for k, v in sorted(by_dir.items(), key=lambda x: -x[1])}},
                     ensure_ascii=False, indent=1))
finally:
    shutil.rmtree(tmp, ignore_errors=True)
