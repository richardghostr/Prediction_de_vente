"""Banc du référentiel produits (M06-L09-BIS, `docs/module_06/PROTOCOLE_PERF_L09_BIS.md`) : 100, 1 000, 10 000 et
50 000 références.

Jeu synthétique déterministe (graine de développement 6409, aucune graine réservée) : référentiel à 6 niveaux
(départements, rayons, familles, sous-familles, catégories, marques), 5 % des produits vendus non classés, codes à
zéros initiaux. Ventes fournies au format publié (`sales_daily`) directement au moteur d'analyse, comme le banc L06 :
produits vendus = min(N, 10 000) × 1 magasin × 56 jours (volume de ventes borné et déclaré : la variable mesurée est la
taille du RÉFÉRENTIEL). Le référentiel est réellement écrit (dépôt, aperçu, publication transactionnelle
`ImportTransaction`) dans un dossier QA possédé (`qa_owned`), supprimé à la fin.

Mesures par palier (fonctions, dans le processus ; réseau local et navigateur : `tests/e2e/perf_m06_l09_bis.mjs`) :
  - aperçu (lecture M03 + contrôles + fusion) et publication ;
  - première page de la liste à froid (caches vidés) puis à chaud (20 répétitions, p50 / p95) ;
  - recherche, filtre par famille, filtre « vendus non classés », fiche produit (p50 / p95, valeurs variées) ;
  - analyse par famille (UX-59 : avec et sans dimension de classification) ;
  - sérialisation JSON stricte de la première page ; export CSV ;
  - pic de mémoire de travail du processus.

    python -X utf8 tests/performance/benchmark_catalog_l09_bis.py [--paliers 100,1000,10000,50000] [--save f.json]
"""
import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
import time
import types
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SEED = 6409
END = dt.date(2025, 8, 23)
DAYS = 56
MIN_FREE = {100: 0.4, 1000: 0.5, 10000: 0.9, 50000: 1.3}          # Gio libres exigés avant le palier


def free_gib() -> float:
    from src.utils.memory import available_bytes
    b = available_bytes()
    return float("inf") if b is None else b / 2 ** 30


def peak_rss() -> int:
    from tests.performance.benchmark_assembly import peak_rss as _p
    return _p()


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def timed(fn, n=20):
    out = []
    for i in range(n):
        t = time.perf_counter()
        fn(i)
        out.append((time.perf_counter() - t) * 1000)
    return {"p50_ms": round(statistics.median(out), 2), "p95_ms": round(pct(out, 0.95), 2), "n": n}


def catalog_csv(n: int):
    import numpy as np
    rng = np.random.default_rng(SEED)
    deps = [f"Département {i}" for i in range(6)]
    lines = ["Code;Libellé;Département;Rayon;Famille;Sous-famille;Catégorie;Marque"]
    for i in range(n):
        d = int(rng.integers(0, 6))
        a = d * 5 + int(rng.integers(0, 5))
        f = a * 6 + int(rng.integers(0, 6))
        lines.append(f"{i:07d};Produit {i} — gamme {f % 17};{deps[d]};Rayon {a};Famille {f};Sous-famille {f * 3 + i % 3};"
                     f"Catégorie {i % 40};Marque {int(rng.integers(0, 300))}")
    return "\n".join(lines) + "\n"


def sales_data(n: int):
    import numpy as np
    import pandas as pd
    from src.analytics import sales as A
    rng = np.random.default_rng(SEED)
    n_sold = min(n, 10_000)
    # 95 % des vendus sont au référentiel (codes 0..), 5 % hors référentiel (codes « V… » : non classés)
    codes = [f"{i:07d}" for i in range(int(n_sold * 0.95))] + [f"V{i:06d}" for i in range(n_sold - int(n_sold * 0.95))]
    dates = pd.date_range(END - dt.timedelta(days=DAYS - 1), END)
    P = np.repeat(np.arange(len(codes)), DAYS)
    D = np.tile(np.arange(DAYS), len(codes))
    q = rng.poisson(2.0, len(P)).astype(float)
    df = pd.DataFrame({"date": dates[D], "store_id": "M01", "product_id": np.array(codes, dtype=object)[P],
                       "quantity": q, "price": 2.5, "price_source": "observed", "on_promo": 0.0,
                       "day_status": "observed"})
    units = [{"store_id": "M01", "product_id": c, "unit": "piece", "currency": "EUR"} for c in codes]
    D_ = A._prepare(("bench", "dsv-bench", "m"), "dsv-bench", df, {"products": {}, "stores": {}, "units": {"series": units}},
                    {"stats": {"target": "quantity_sold"}})
    return D_, codes


def one(n: int) -> dict:
    from tests.performance.qa_owned import owned_dir, remove_owned
    from src.analytics import sales as A
    from src.catalog import query as Q
    from src.catalog import store as S
    work = owned_dir("horizon-qa-catalog-bench-")
    out = {"references": n, "days": DAYS}
    try:
        ws = types.SimpleNamespace(path=work / "espace", slug="espace")
        ws.path.mkdir()
        t = time.perf_counter()
        D, sold = sales_data(n)
        A.load = lambda _ws: D                      # ventes fournies au moteur (processus dédié au banc)
        out["sales_prepare_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["sold_products"] = len(sold)
        text = catalog_csv(n)
        out["file_bytes"] = len(text.encode("utf-8"))
        uid = uuid.uuid4().hex
        d = S.pending_dir(ws.path) / uid
        d.mkdir(parents=True)
        (d / "referentiel.csv").write_text(text, encoding="utf-8")
        (d / "meta.json").write_text(json.dumps({"name": "referentiel.csv", "sha256": "x", "organization_id": "o"}),
                                     encoding="utf-8")
        mapping = {"product_id": "Code", "label": "Libellé", "department": "Département", "aisle": "Rayon",
                   "family": "Famille", "subfamily": "Sous-famille", "category": "Catégorie", "brand": "Marque"}
        t = time.perf_counter()
        pv = S.build_preview(ws, uid, mapping, "update", "o")
        out["preview_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["preview_blocking"] = pv["blocking"]
        t = time.perf_counter()
        res = S.publish(ws, uid, mapping, "update", pv["token"], organization_id="o", actor="bench")
        out["publish_ms"] = round((time.perf_counter() - t) * 1000, 1)
        assert res["status"] == "publie"
        # première page à froid : caches du référentiel et de la table de travail vidés
        Q.invalidate()
        t = time.perf_counter()
        first = Q.listing(ws)
        out["first_page_cold_ms"] = round((time.perf_counter() - t) * 1000, 1)
        t = time.perf_counter()
        body = json.dumps(first, ensure_ascii=False, allow_nan=False)
        out["first_page_json_ms"] = round((time.perf_counter() - t) * 1000, 2)
        out["first_page_json_bytes"] = len(body.encode("utf-8"))
        out["first_page_warm"] = timed(lambda i: Q.listing(ws))
        words = ["Produit 1", "gamme 3", "0000042", "Marque 12", "introuvable"]
        out["search_warm"] = timed(lambda i: Q.listing(ws, q=words[i % len(words)]))
        fams = [f"Famille {k}" for k in range(0, 180, 9)]
        out["filter_family_warm"] = timed(lambda i: Q.listing(ws, filters={"family": [fams[i % len(fams)]]}))
        out["filter_unclassified_warm"] = timed(lambda i: Q.listing(ws, status="unclassified"))
        codes = [f"{k:07d}" for k in range(0, min(n, len(sold)), max(1, min(n, len(sold)) // 20))][:20]
        out["product_sheet_warm"] = timed(lambda i: Q.product(ws, codes[i % len(codes)]))
        A.invalidate()
        t = time.perf_counter()
        A.analyze(ws, period="last28", dimension="family", size=50)
        out["analysis_family_cold_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["analysis_family_warm"] = timed(lambda i: A.analyze(ws, period="last28", dimension="family", size=50), 10)
        out["analysis_product_warm"] = timed(lambda i: A.analyze(ws, period="last28", dimension="product", size=50), 10)
        out["analysis_filtered_warm"] = timed(lambda i: A.analyze(ws, period="last28", dimension="product",
                                                                  cat_filters={"aisle": ["Rayon 3"]}, size=50), 10)
        t = time.perf_counter()
        csv_text, _ = Q.export_csv(ws)
        out["export_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["export_bytes"] = len(csv_text.encode("utf-8"))
        out["peak_rss_mib"] = round(peak_rss() / 2 ** 20, 1)
        out["counts"] = first["counts"]
    finally:
        remove_owned(work)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paliers", default="100,1000,10000,50000")
    ap.add_argument("--un", type=int)
    ap.add_argument("--save")
    a = ap.parse_args()
    if a.un:
        print(json.dumps(one(a.un)))
        return 0
    res = []
    for n in [int(x) for x in a.paliers.split(",")]:
        free = free_gib()
        if free < MIN_FREE.get(n, 1.5):
            res.append({"references": n, "skipped": f"RAM libre {free:.2f} Gio < {MIN_FREE.get(n)} Gio"})
            print(f"{n} : ignoré (RAM libre {free:.2f} Gio)")
            continue
        p = subprocess.run([sys.executable, "-X", "utf8", __file__, "--un", str(n)], capture_output=True, text=True,
                           timeout=1800)
        if p.returncode:
            res.append({"references": n, "error": p.stderr[-800:]})
            print(f"{n} : ÉCHEC\n{p.stderr[-800:]}")
            continue
        r = json.loads(p.stdout.strip().splitlines()[-1])
        r["free_gib_before"] = round(free, 2)
        res.append(r)
        print(f"{n:>6} réf. : aperçu {r['preview_ms']} ms · publication {r['publish_ms']} ms · 1re page froid "
              f"{r['first_page_cold_ms']} ms / chaud p95 {r['first_page_warm']['p95_ms']} ms · recherche p95 "
              f"{r['search_warm']['p95_ms']} ms · filtre p95 {r['filter_family_warm']['p95_ms']} ms · fiche p95 "
              f"{r['product_sheet_warm']['p95_ms']} ms · analyse famille p95 {r['analysis_family_warm']['p95_ms']} ms "
              f"· pic {r['peak_rss_mib']} Mio")
    if a.save:
        Path(a.save).write_text(json.dumps({"protocol": "PROTOCOLE_PERF_L09_BIS.md", "seed": SEED, "paliers": res},
                                           ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
