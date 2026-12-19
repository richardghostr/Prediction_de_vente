"""Sonde SEC-06 : réactivité de l'API sous une charge HTTP modérée et bornée, pendant un import réel.

À lancer contre un serveur ISOLÉ (données synthétiques), après `tests/e2e/http_recette.py prepare` :

  python tests/performance/http_load_probe.py PORT [--rows 200000] [--clients 6] [--requests 30]

Charge volontairement bornée (au plus clients × requests requêtes de lecture, plus quelques refus attendus) pour
ne pas saturer la machine. Mesure : latences (médiane, p95, max) et codes HTTP pendant l'import, refus
attendus (401 sans session, 403 lecteur, 404 autre organisation, 413 dépôt trop gros), et absence d'état partiel :
la version active n'existe qu'après la publication réussie. Résultat JSON sur la sortie standard.
"""
import argparse
import io
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests" / "e2e"))

from http_recette import client  # noqa: E402  (identifiants synthétiques de `prepare`)


def sales_csv(rows: int) -> bytes:
    out = io.StringIO()
    out.write("date,magasin,produit,quantite\n")
    stores, products = 10, max(1, rows // (10 * 365) + 1)
    n = 0
    day = 0
    while n < rows:
        d = time.strftime("%Y-%m-%d", time.gmtime(1672531200 + 86400 * (day % 900)))
        for s in range(stores):
            for p in range(products):
                if n >= rows:
                    break
                out.write(f"{d},M{s:02d},P{p:04d},{(n * 7 + s + p) % 13}\n")
                n += 1
        day += 1
    return out.getvalue().encode()


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(round(q * (len(values) - 1))))] * 1000, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("port", type=int)
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--clients", type=int, default=6)
    ap.add_argument("--requests", type=int, default=30)
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"

    a, ca = client(args.port, "a")
    v, _ = client(args.port, "v")
    b, _ = client(args.port, "b")
    sid = a.post("/api/spaces", json={"name": f"Sonde charge {time.time_ns()}", "organization_id": ca["org"]}).json()["id"]
    data = sales_csv(args.rows)
    up = a.post(f"/api/spaces/{sid}/upload", files={"file": ("ventes.csv", data, "text/csv")})
    up.raise_for_status()
    up = up.json()

    before = a.get(f"/api/spaces/{sid}/training-consent").json().get("dataset_version_id")
    result = {}
    importing = threading.Event()

    def do_import():
        importing.set()
        t0 = time.perf_counter()
        r = a.post(f"/api/spaces/{sid}/import", json={"upload_id": up["upload_id"], "mapping": up["mapping"],
                                                      "holidays": "none", "missing_days": "zero"})
        result["import"] = {"status": r.status_code, "seconds": round(time.perf_counter() - t0, 2)}

    lat, codes, during = [], {}, []
    lock = threading.Lock()

    def reader(i):
        c, _ = client(args.port, "a")
        anon = httpx.Client(base_url=base, timeout=60)
        for k in range(args.requests):
            url = ("/health/ready", f"/api/spaces/{sid}", "/api/spaces")[k % 3]
            cl = anon if url.startswith("/health") else c
            t0 = time.perf_counter()
            r = cl.get(url)
            dt = time.perf_counter() - t0
            with lock:
                lat.append(dt)
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
                if "import" not in result:
                    during.append(dt)

    th = threading.Thread(target=do_import)
    th.start()
    importing.wait()
    time.sleep(0.3)
    with ThreadPoolExecutor(max_workers=args.clients) as pool:
        list(pool.map(reader, range(args.clients)))
    # refus attendus pendant ou juste après la charge
    refusals = {
        "sans_session_401": httpx.get(f"{base}/api/spaces/{sid}", timeout=30).status_code,
        "lecteur_ecriture_403": v.post(f"/api/spaces/{sid}/training-consent",
                                       json={"dataset_version_id": "x", "confirm": True}).status_code,
        "autre_organisation_404": b.get(f"/api/spaces/{sid}").status_code,
    }
    th.join(timeout=900)
    # le serveur de la sonde est lancé avec un plafond de dépôt ABAISSÉ (HORIZON_MAX_UPLOAD_BYTES) : jamais relevé
    limit = int(os.environ.get("HORIZON_PROBE_UPLOAD_LIMIT", str(16 * 1024 * 1024)))
    try:
        r = a.post(f"/api/spaces/{sid}/upload",
                   files={"file": ("trop-gros.csv", b"date,magasin,produit,quantite\n" + b"0" * (limit + 1024 * 1024),
                                   "text/csv")})
        refusals["depot_trop_gros_413"] = r.status_code
    except httpx.HTTPError as e:  # le serveur peut couper la connexion après le refus
        refusals["depot_trop_gros_413"] = f"connexion close ({type(e).__name__})"
    after = a.get(f"/api/spaces/{sid}/training-consent").json().get("dataset_version_id")
    out = {
        "rows": args.rows, "clients": args.clients, "requests": len(lat), "codes": codes,
        "latency_ms": {"median": pct(lat, 0.5), "p95": pct(lat, 0.95), "max": pct(lat, 1.0)},
        "during_import": {"requests": len(during), "median_ms": pct(during, 0.5), "p95_ms": pct(during, 0.95)},
        "import": result.get("import"), "refusals": refusals,
        "version_before": before, "version_after": after,
        "no_partial_state": before is None and (after is not None) == (result.get("import", {}).get("status") == 200),
    }
    print(json.dumps(out, ensure_ascii=False))
    ok = (out["no_partial_state"] and set(codes) <= {200} and refusals["sans_session_401"] == 401
          and refusals["autre_organisation_404"] == 404 and refusals["lecteur_ecriture_403"] == 403
          and refusals["depot_trop_gros_413"] == 413)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
