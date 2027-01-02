"""Banc du moteur d'analyses commerciales (M06-L06 §M) : 100, 1 000 et 10 000 références magasin × produit.

Jeu LÉGER et synthétique (graine 20261229, aucune graine scientifique), produit directement au format publié
(`sales_daily`) : 10 magasins, statuts observés / zéro / inconnu / fermé / rupture, 3 % de prix reportés, deux
unités, une seule devise. Historique de 400 jours jusqu'à 1 000 références et de 180 jours à 10 000, déclaré dans
le rapport pour tenir la mémoire. Aucun espace, serveur ni fichier n'est écrit : seul le moteur est mesuré.

Mesures, par palier :
  - première ouverture = relecture de la table CSV (`delta.read_sales_csv`, même code que la route) + préparation ;
  - analyse complète à froid puis à chaud : indicateurs, contributions, prix-volume, courbe, tableau ;
  - filtres : magasin, recherche texte sur toute la population, filtre du tableau, tri, dimension « série » ;
  - export CSV complet ;
  - sérialisation JSON stricte (`allow_nan=False`), en octets et en millisecondes ;
  - pic de mémoire de travail du processus.

Cibles L06 : analyse < 2 s, filtre < 500 ms. Les temps HTTP et navigateur sont mesurés par la recette
`tests/e2e/recette_m06_l06.mjs` et rapportés à part.

    python -X utf8 tests/performance/perf_m06_l06.py [--paliers 100,1000,10000] [--save f.json]

Un palier par processus (`--un N`), lancé en séquence, avec un garde-fou de mémoire libre avant chaque palier.
"""
import argparse
import datetime as dt
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SEED = 20261229
STORES = 10
END = dt.date(2025, 8, 23)
MIN_FREE = {100: 0.5, 1000: 0.8, 10000: 1.4}          # Gio libres exigés avant le palier


def peak_rss() -> int:
    from tests.performance.benchmark_assembly import peak_rss as _p
    return _p()


def free_gib() -> float:
    from src.utils.memory import available_bytes
    b = available_bytes()
    return float("inf") if b is None else b / 2 ** 30


def frame(n_refs: int):
    import numpy as np
    import pandas as pd
    days = 400 if n_refs <= 1000 else 180
    rng = np.random.default_rng(SEED)
    n_prod = max(1, n_refs // STORES)
    stores = np.array([f"M{i + 1:02d}" for i in range(STORES)], dtype=object)
    prods = np.array([f"P{i:05d}" for i in range(n_prod)], dtype=object)
    dates = pd.date_range(END - dt.timedelta(days=days - 1), END)
    S, P, D = (x.ravel() for x in np.meshgrid(np.arange(STORES), np.arange(n_prod), np.arange(days), indexing="ij"))
    n = S.size
    lam = 0.5 + rng.gamma(1.5, 2.0, size=STORES * n_prod)[S * n_prod + P]
    q = rng.poisson(lam).astype(float)
    u = rng.random(n)
    status = np.where(u < 0.02, "unknown", np.where(u < 0.03, "closed", np.where(u < 0.04, "stockout",
                      np.where(q == 0, "explicit_zero", "observed")))).astype(object)
    q = np.where(status == "unknown", np.nan, np.where(status == "closed", 0.0, q))
    base_price = (1.0 + (P % 37) * 0.25)
    price = base_price * np.where(D >= days - 14, 1.05, 1.0)
    src = np.where(rng.random(n) < 0.03, "carried_forward", "observed").astype(object)
    df = pd.DataFrame({"date": dates[D].strftime("%Y-%m-%d"), "store_id": stores[S], "product_id": prods[P],
                       "quantity": q, "price": price.round(2), "price_source": src,
                       "on_promo": (rng.random(n) < 0.05).astype(float), "day_status": status})
    labels = {"products": {}, "stores": {}, "units": {"series": [
        {"store_id": s, "product_id": p, "unit": "kg" if i % 10 == 0 else "pièce", "currency": "EUR"}
        for s in stores for i, p in enumerate(prods)]}}
    return df, labels, days


def timed(fn, reps=1):
    out, res = [], None
    for _ in range(reps):
        t0 = time.perf_counter()
        res = fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return res, out


def one(n_refs: int) -> dict:
    from src.analytics import sales as A
    from src.ingestion import delta
    df, labels, days = frame(n_refs)
    raw = df.to_csv(index=False).encode("utf-8")
    rows = len(df)
    del df
    rec = {"references": n_refs, "rows": rows, "days": days, "csv_mio": round(len(raw) / 2 ** 20, 1)}

    def open_cold(reader):
        d = reader(raw)
        return A._prepare(("bench", "dsv", "m"), "dsv", d, labels, {"stats": {"target": "quantity_sold"}})
    # M06-L07 (UX-59) : lecteur typé du moteur (`A.read_table`) ; l'ancien chemin (lecteur M03) est mesuré à côté
    _, t_old = timed(lambda: open_cold(delta.read_sales_csv))
    rec["premiere_ouverture_lecteur_m03_ms"] = round(t_old[0])
    D, t = timed(lambda: open_cold(A.read_table))
    rec["premiere_ouverture_ms"] = round(t[0])
    A.invalidate()
    A.load = lambda ws: D                                    # le moteur lit la table préparée (aucun espace)

    def run(name, reps=5, **kw):
        r, t = timed(lambda: A.analyze(None, **kw), reps)
        rec[name] = {"premier_ms": round(t[0]), "mediane_ms": round(statistics.median(t[1:] or t)),
                     "max_ms": round(max(t[1:] or t))}
        return r
    A._agg_cache.clear()
    r0 = run("analyse_froid", reps=1)
    run("analyse_chaud")
    run("comparaison_n1", compare="yoy" if days >= 400 else "previous")
    run("filtre_magasin", stores=["M03"])
    run("filtre_recherche", q="P0001")
    run("filtre_tableau", table_q="P00")
    run("tri_baisse", sort="baisse")
    run("dimension_serie", dimension="series", size=200)
    run("chiffre_affaires", measure="revenue")
    run("annee_par_mois", period="ytd", compare="previous", grain="month")
    (csv, _), t = timed(lambda: A.export_csv(None, dimension="series"), 3)
    rec["export_series_ms"] = {"premier_ms": round(t[0]), "mediane_ms": round(statistics.median(t[1:]))}
    rec["export_lignes"] = csv.count("\n") - 2
    js, t = timed(lambda: json.dumps(r0, allow_nan=False, ensure_ascii=False), 5)
    rec["json_ko"] = round(len(js.encode("utf-8")) / 1024, 1)
    rec["json_ms"] = round(statistics.median(t))
    rec["pic_memoire_mio"] = round(peak_rss() / 2 ** 20)
    worst_analysis = max(rec[k]["max_ms"] for k in ("analyse_chaud", "comparaison_n1", "chiffre_affaires",
                                                     "annee_par_mois", "dimension_serie"))
    worst_filter = max(rec[k]["max_ms"] for k in ("filtre_magasin", "filtre_recherche", "filtre_tableau", "tri_baisse"))
    rec["cible_analyse_2s"] = {"pire_ms": max(worst_analysis, rec["analyse_froid"]["premier_ms"]),
                               "tenue": max(worst_analysis, rec["analyse_froid"]["premier_ms"]) < 2000}
    rec["cible_filtre_500ms"] = {"pire_ms": worst_filter, "tenue": worst_filter < 500}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paliers", default="100,1000,10000")
    ap.add_argument("--un", type=int)
    ap.add_argument("--save")
    a = ap.parse_args()
    if a.un:
        print(json.dumps(one(a.un), ensure_ascii=False))
        return
    out = {"seed": SEED, "date": dt.datetime.now().isoformat(timespec="seconds"), "paliers": []}
    for n in (int(x) for x in a.paliers.split(",")):
        free = free_gib()
        if free < MIN_FREE.get(n, 1.0):
            out["paliers"].append({"references": n, "refus": f"RAM libre {free:.2f} Gio < {MIN_FREE.get(n, 1.0)} Gio"})
            print(f"palier {n} refusé : RAM libre {free:.2f} Gio", flush=True)
            continue
        p = subprocess.run([sys.executable, "-X", "utf8", __file__, "--un", str(n)], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        if p.returncode != 0:
            out["paliers"].append({"references": n, "erreur": p.stderr[-800:]})
            print(p.stderr[-800:], flush=True)
            continue
        rec = json.loads(p.stdout.strip().splitlines()[-1])
        out["paliers"].append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
