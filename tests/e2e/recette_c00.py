"""Recette transversale C00 (TRV-01 à TRV-04), autonome : serveur et worker isolés, données synthétiques jetables.

  python tests/e2e/recette_c00.py <rapport.json>

Import M03, publication, entraînement M04 réel et borné, prévision, recommandations M05, calendrier modifié,
fraîcheur (interface de programmation et écran), recalcul, sauvegarde, restauration, second serveur sur la copie
restaurée, suppression et recréation d'un espace. Données de `run_ui_audit.py` (graine d'interface 6401, aucune graine
scientifique). Aucun niveau n'est forcé : les niveaux sont rapportés tels quels.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(HERE)]
import run_ui_audit as H  # noqa: E402

OUT = Path(sys.argv[1]).resolve()
steps = []
VOLATILE = {"computed_at", "set_id", "timings", "duration_s", "elapsed_s", "performance", "timing", "generated_at",
            "computed_by", "decision_id", "recommendation_id", "id", "digest"}


def step(label, ok, detail=""):
    steps.append({"etape": len(steps) + 1, "label": label, "ok": bool(ok), "detail": detail})
    print(("OK " if ok else "KO ") + f"{len(steps):02d} {label} — {str(detail)[:220]}", flush=True)


def stable(x):
    if isinstance(x, dict):
        return {k: stable(v) for k, v in x.items() if k not in VOLATILE}
    return [stable(v) for v in x] if isinstance(x, list) else x


def get(a, url, **kw):
    r = a.get(url, **kw)
    assert r.status_code == 200, f"{url} : {r.status_code} {r.text[:300]}"
    return r.json()


def start(ws: Path, tmp: Path, log, worker=True):
    port = H.free_port()
    env = {**os.environ, "WORKSPACES_DIR": str(ws), "HORIZON_SECURITY_DB": str(ws / ".horizon-security.sqlite"),
           "PIPELINE_CONFIG": str(tmp / "pipeline.yaml"), "HORIZON_TODAY": H.TODAY, "HORIZON_ENV": "development",
           "HORIZON_COOKIE_SECURE": "0", "HORIZON_WARMUP": "0", "HORIZON_ALLOWED_HOSTS": "127.0.0.1,localhost",
           "HORIZON_MAX_WORKERS": "1", "HORIZON_NUMERIC_THREADS": "1", "HORIZON_PERSISTENT_QUEUE": "1",
           "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    procs = []
    if not (tmp / "creds.json").exists():
        subprocess.run([sys.executable, str(HERE / "run_ui_audit.py"), "--prepare", str(tmp / "creds.json")], env=env,
                       cwd=ROOT, check=True)
    cmds = [["-m", "uvicorn", "src.serve.api:app", "--host", "127.0.0.1", "--port", str(port)]]
    if worker:
        cmds.append(["-m", "src.workspace.queue_worker"])
    for c in cmds:
        procs.append(subprocess.Popen([sys.executable, *c], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
    H.wait_http(f"http://127.0.0.1:{port}")
    return port, procs, env


def recs(a, sid):
    """Recommandations servies, une par référence, avec la quantité telle que publiée."""
    return {f"{r['store_id']}|{r['product_id']}": stable(r)
            for r in get(a, f"/api/spaces/{sid}/inventory/items", params={"size": 200})["rows"]}


def picture(a, sid):
    """Tout ce qui doit être identique avant sauvegarde et après restauration."""
    return {"ventes": stable(get(a, f"/api/spaces/{sid}/analytics/sales")),
            "previsions": stable(get(a, f"/api/spaces/{sid}/forecasts/overview", params={"horizon": 7})),
            "recommandations": recs(a, sid),
            "jeu": get(a, f"/api/spaces/{sid}/inventory/recommendations"),
            "calendrier": get(a, f"/api/spaces/{sid}/calendar")["calendar"],
            "vues": get(a, f"/api/spaces/{sid}/analytics/views"),
            "versions": get(a, f"/api/spaces/{sid}/versions"),
            "journal": get(a, f"/api/spaces/{sid}/inventory/journal")}


def screen(port, tmp, sid, text, *view):
    p = subprocess.run([shutil.which("node") or "node", str(HERE / "recette_c00_ui.mjs"), str(port), str(tmp / "creds.json"),
                        sid, text, *view], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=120)
    return p.returncode == 0, (p.stdout + p.stderr).strip()[:400]


def run(tmp: Path, log, procs: list):
    ws = tmp / "ws"
    ws.mkdir()
    shutil.copyfile(ROOT / "configs" / "pipeline.yaml", tmp / "pipeline.yaml")
    port, started, env = start(ws, tmp, log)
    procs += started
    cred = json.loads((tmp / "creds.json").read_text(encoding="utf-8"))
    a = H.client(f"http://127.0.0.1:{port}", cred["a"])
    new = {"name": "Recette C00", "organization_id": cred["a"]["org"]}
    sid = a.post("/api/spaces", json=new).json()["id"]
    H.guided_import(a, sid, H.frame())
    step("import guidé et publication (M03)", get(a, f"/api/spaces/{sid}/versions").get("current"))
    t0 = time.time()
    state = H.train(a, sid)
    step("entraînement réel par la file (M04)", state.startswith("done"), f"{state}, {time.time() - t0:.0f} s")
    fo = get(a, f"/api/spaces/{sid}/forecasts/overview", params={"horizon": 7})
    step("prévisions servies par le modèle en service", bool(fo.get("context")), (fo.get("context") or {}).get("model"))
    H.stock_setup(a, sid)
    first, doc1 = recs(a, sid), get(a, f"/api/spaces/{sid}/inventory/recommendations")
    step("recommandations calculées (M05), à jour", doc1["stale"]["freshness"]["status"] == "actuelle",
         {"niveaux": dict(Counter(str(r.get("level")) for r in first.values())), "references": len(first)})
    runs = {"previsions": fo["context"]["model"]["run_id"], "stocks": doc1["set"]["run_id"]}
    step("même modèle en service côté prévisions et côté stocks", runs["previsions"] == runs["stocks"], runs)
    a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}).raise_for_status()
    step("recalcul sans changement : mêmes recommandations", recs(a, sid) == first)
    step("écran : décision du jour", *screen(port, tmp, sid, "Décision du jour"))

    cal = {"version": 1, "entries": [{"kind": "weekly_closed", "weekdays": [6], "known_since": "2023-01-01",
                                      "source": "recette"}]}
    a.put(f"/api/spaces/{sid}/calendar", json={"calendar": cal}).raise_for_status()
    doc2 = get(a, f"/api/spaces/{sid}/inventory/recommendations")
    step("calendrier modifié : jeu périmé, cause nommée",
         doc2["stale"]["changes"] == ["calendrier d'activité : réglage modifié"], doc2["stale"]["changes"])
    v = a.post(f"/api/spaces/{sid}/inventory/recommendations/verify", json={"set_id": doc2["set"]["set_id"]})
    step("jeu périmé refusé comme décision actuelle", v.status_code == 409, v.status_code)
    step("écran : recommandations périmées", *screen(port, tmp, sid, "Recommandations périmées"))
    a.post(f"/api/spaces/{sid}/inventory/recommendations/compute", json={}).raise_for_status()
    doc3, second = get(a, f"/api/spaces/{sid}/inventory/recommendations"), recs(a, sid)
    step("recalcul : jeu de nouveau à jour", doc3["stale"]["freshness"]["status"] == "actuelle",
         {"fiches différentes": sum(second[k] != first[k] for k in first), "references": len(first)})
    step("écran : décision du jour après recalcul", *screen(port, tmp, sid, "Décision du jour"))

    r = a.post(f"/api/spaces/{sid}/analytics/views", json={"name": "Vue C00", "params": {}})
    step("vue d'analyse enregistrée", r.status_code == 201, r.status_code)
    before = picture(a, sid)
    from src.workspace.backup import create_backup, restore_backup, verify_backup
    made = create_backup(ws, tmp / "sauvegarde")                  # serveur et worker en marche
    step("sauvegarde en ligne vérifiée", not verify_backup(tmp / "sauvegarde") and made["preferences"] >= 1,
         {k: made[k] for k in ("workspaces", "files", "databases", "preferences", "not_copied")})
    restored = tmp / "restaure" / "ws"
    restore_backup(tmp / "sauvegarde", restored)
    for p in reversed(started):
        H.stop(p)
    port2, started2, env2 = start(restored, tmp, log, worker=False)
    procs += started2
    b = H.client(f"http://127.0.0.1:{port2}", cred["a"])
    after = picture(b, sid)
    step("restauration servie par un nouveau serveur : tout est identique", after == before,
         {"differents": [k for k in before if after[k] != before[k]], "controles": sorted(before)})
    step("écran restauré : décision du jour", *screen(port2, tmp, sid, "Décision du jour"))

    run_json = restored / sid / "runs" / runs["stocks"] / "run.json"
    good = run_json.read_bytes()
    run_json.write_bytes(good[:40])
    s = b.get(f"/api/spaces/{sid}")
    step("modèle endommagé : espace lisible, aucune prévision servie",
         s.status_code == 200 and s.json()["model_error"]
         and b.get(f"/api/spaces/{sid}/forecasts/overview").status_code == 409, s.json().get("model_error"))
    for view, text in (("dashboard", "modèle illisible"), ("forecasts", "Prévisions indisponibles"),
                       ("models", "Modèle illisible")):
        step(f"écran « {view} » : modèle illisible annoncé", *screen(port2, tmp, sid, text, view,
                                                                     "?tab=preparer" if view == "models" else ""))
    run_json.write_bytes(good)
    step("modèle réparé : mêmes prévisions", picture(b, sid)["previsions"] == before["previsions"])

    viewer = H.client(f"http://127.0.0.1:{port2}", cred["v"])
    step("lecteur : suppression refusée", viewer.request("DELETE", f"/api/spaces/{sid}", json={"confirm": new["name"]}).status_code == 403)
    d = b.request("DELETE", f"/api/spaces/{sid}", json={"confirm": new["name"]})
    again = b.post("/api/spaces", json=new).json()["id"]
    step("espace supprimé puis recréé sous un nouvel identifiant, sans vue ni donnée héritée",
         d.status_code == 200 and again != sid and get(b, f"/api/spaces/{again}/analytics/views")["views"] == [],
         {"suppression": d.status_code, "ancien": sid, "nouveau": again})
    o = subprocess.run([sys.executable, "-m", "src.security.orphans"], env=env2, cwd=ROOT, capture_output=True, text=True)
    step("diagnostic des orphelins : aucun", o.returncode == 0, o.stdout.strip()[:300])


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="horizon-qa-c00-"))
    (tmp / ".horizon-owner.json").write_text(
        '{"owner": "horizon", "project": "prediction-de-vente", "kind": "qa-run"}', encoding="utf-8")
    procs, t0, error = [], time.time(), None
    log = open(tmp / "server.log", "wb")
    try:
        run(tmp, log, procs)
    except Exception as exc:                                       # rapporté, jamais masqué
        error = f"{type(exc).__name__}: {exc}"
    finally:
        for p in reversed(procs):
            H.stop(p)
        log.close()
    ok = not error and all(s["ok"] for s in steps)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    OUT.write_text(json.dumps({"sha": sha, "ok": sum(s["ok"] for s in steps), "total": len(steps), "erreur": error,
                               "duree_s": round(time.time() - t0), "etapes": steps}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"{sum(s['ok'] for s in steps)}/{len(steps)} {error or ''}")
    if ok:
        H.remove_tree(tmp)
    else:
        print(f"dossier conservé : {tmp}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
