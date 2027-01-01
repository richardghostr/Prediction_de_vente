"""M06-L09-SEC / SEC-D (UX-76) : mesure de `GET /api/spaces` avant / après, par palier d'espaces visibles.

Usage : python -X utf8 tests/performance/benchmark_spaces_sec_d.py [paliers…] [--save fichier.json]
Par défaut : 10 100 500 1000. Chaque palier crée, dans un dossier QA marqué `.horizon-owner.json` (hors dépôt, supprimé
à la fin), une base d'identité et N espaces synthétiques rattachés à une organisation dont un compte est membre.

Mesures (médiane de 5 répétitions, cache disque chaud : le cache du système n'est pas vidé) :
- `avant` : implémentation M02 antérieure (copie de référence du test d'équivalence) ;
- `apres` : implémentation courante ;
- décomposition de l'ancienne : requête SQL, parcours du dossier (`list_workspaces`), contrôles et lectures de
  `workspace.json`, rôle par espace (`memberships_for`, une connexion chacun), tri ; sérialisation JSON ;
- `http_*` : requête HTTP complète (middleware de session compris) par TestClient, avant et après.
Aucune donnée réelle ; aucune graine (données déterministes)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import statistics
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
REPEAT = 5


def _median(fn):
    out = []
    for _ in range(REPEAT):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return round(statistics.median(out), 1)


def run_tier(n: int, base: Path) -> dict:
    d = base / f"palier-{n}"
    d.mkdir()
    os.environ["HORIZON_SECURITY_DB"] = str(d / "sec.sqlite")
    os.environ["WORKSPACES_DIR"] = str(d / "ws")
    from src.security import auth
    from src.workspace.store import create_workspace, list_workspaces
    from tests.unit.test_m06_l09_sec_spaces import reference_accessible_spaces
    auth.initialize_database()
    pw = secrets.token_urlsafe(20)                                   # synthétique, jamais écrit
    admin = auth.create_initial_platform_admin(f"bench-{n}@example.invalid", "Banc", pw)
    org = auth.create_organization(f"Banc SEC-D {n}")
    root = auth.Principal(admin, "", "Banc", True)
    tok, _ = auth.create_invitation(root, org, f"membre-{n}@example.invalid", "analyst")
    uid = auth.accept_invitation(tok, "Membre", pw)["user"]["id"]
    member = auth.Principal(uid, f"membre-{n}@example.invalid", "Membre", False)
    for i in range(n):
        ws = create_workspace(f"Espace {i:04d}")
        auth.create_workspace_binding(ws.slug, org, admin)
    assert auth.accessible_spaces(member) == reference_accessible_spaces(member)
    assert len(auth.accessible_spaces(member)) == n

    # décomposition de l'ancienne implémentation
    def sql():
        with auth.connection() as db:
            db.execute("""SELECT b.workspace_slug,b.organization_id,o.name FROM workspace_bindings b
                JOIN memberships m ON m.organization_id=b.organization_id AND m.user_id=?
                JOIN organizations o ON o.id=b.organization_id JOIN users u ON u.id=m.user_id
                WHERE o.status='active' AND u.status='active'""", (uid,)).fetchall()
    slugs = [w.slug for w in list_workspaces()]
    listing = auth.accessible_spaces(member)
    existing = {w.slug: w for w in list_workspaces()}
    parts = {
        "sql_ms": _median(sql),
        "parcours_dossier_ms": _median(list_workspaces),
        "controles_et_metadonnees_ms": _median(lambda: [(auth._workspace_path(s), existing[s].name, existing[s].has_data)
                                                       for s in slugs]),
        "role_par_espace_ms": _median(lambda: [auth.memberships_for(uid) for _ in slugs]),
        "serialisation_json_ms": _median(lambda: json.dumps(listing)),
    }
    res = {"espaces": n, "avant_ms": _median(lambda: reference_accessible_spaces(member)),
           "apres_ms": _median(lambda: auth.accessible_spaces(member)), "decomposition_avant": parts,
           "connexions_sqlite_avant": 1 + n, "connexions_sqlite_apres": 1}
    # HTTP complet
    from fastapi.testclient import TestClient
    from src.serve.api import app
    c = TestClient(app)
    assert c.post("/api/auth/login", json={"email": member.email, "password": pw}).status_code == 200
    real = auth.accessible_spaces
    try:
        auth.accessible_spaces = reference_accessible_spaces
        res["http_avant_ms"] = _median(lambda: c.get("/api/spaces").raise_for_status())
    finally:
        auth.accessible_spaces = real
    res["http_apres_ms"] = _median(lambda: c.get("/api/spaces").raise_for_status())
    assert len(c.get("/api/spaces").json()) == n
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tiers", nargs="*", type=int, default=[10, 100, 500, 1000])
    ap.add_argument("--save")
    a = ap.parse_args()
    qa = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Horizon-QA"
    qa.mkdir(exist_ok=True)
    base = Path(tempfile.mkdtemp(prefix="horizon-qa-sec-d-", dir=qa))
    (base / ".horizon-owner.json").write_text(json.dumps({"owner": "horizon", "project": "prediction-de-vente",
                                                          "kind": "qa-run"}), encoding="utf-8")
    os.environ.update({"HORIZON_ENV": "test", "HORIZON_COOKIE_SECURE": "0", "HORIZON_WARMUP": "0",   # comme conftest
                       "HORIZON_INVENTORY_PREFETCH": "0", "HORIZON_ENFORCE_TRAINING_CONTEXT": "0"})
    results = []
    try:
        for n in a.tiers:
            r = run_tier(n, base)
            results.append(r)
            print(json.dumps(r, ensure_ascii=False))
    finally:
        marker = base / ".horizon-owner.json"
        if json.loads(marker.read_text(encoding="utf-8")).get("kind") == "qa-run":
            shutil.rmtree(base)
    if a.save:
        Path(a.save).write_text(json.dumps({"schema": "mesure-ux76/1", "repetitions": REPEAT, "cache_disque": "chaud",
                                            "paliers": results}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
