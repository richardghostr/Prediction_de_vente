"""M06-L10-H (UX-59) : décomposition de la première ouverture des analyses commerciales, par palier.

Même jeu synthétique que `perf_m06_l06.py` (graine 20261229, aucune graine scientifique), un palier par processus,
garde-fou de mémoire libre. Étapes mesurées séparément (ms), dans l'ordre du premier appel de la route :
  lecture (`read_table`), préparation (`_prepare`), rapprochement du référentiel (table de correspondance puis clés
  de classification des séries, référentiel synthétique : une famille pour 10 produits, 10 % non classés),
  agrégation (`analyze` par produit, à froid puis à chaud), agrégation par famille (à froid), sérialisation JSON.
Le transfert et le rendu sont mesurés dans le navigateur (`perf_m06_l10.mjs`) et publiés à part.

    python -X utf8 tests/performance/decompose_ux59.py [--paliers 100,1000,10000] [--save f.json]
"""
import argparse
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("perf_m06_l06", HERE / "perf_m06_l06.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def ms(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, round((time.perf_counter() - t0) * 1000.0, 1)


def one(n: int) -> dict:
    from src.analytics import sales as A
    df, labels, days = B.frame(n)
    raw = df.to_csv(index=False).encode("utf-8")
    rec = {"references": n, "rows": len(df), "days": days, "csv_mio": round(len(raw) / 2 ** 20, 1)}
    del df
    d, rec["lecture_ms"] = ms(lambda: A.read_table(raw))
    D, rec["preparation_ms"] = ms(lambda: A._prepare(("ux59", "dsv", "m"), "dsv", d, labels,
                                                       {"stats": {"target": "quantity_sold"}}))
    d = None          # libère la table lue (pas de `del` : la fermeture ci-dessus la référence)
    prods = sorted(D.series["product_id"].unique())
    fam = {p: f"Famille {i // 10}" for i, p in enumerate(prods) if i % 10 != 9}
    cat = {"info": {"id": "v1", "fingerprint": "fp-ux59", "published_at": "2027-01-01T00:00:00Z", "active": True},
           "maps": {"family": fam}, "dims": ["family"], "labels": {}}
    A.invalidate()
    A.load = lambda ws: D
    A.classification = lambda ws, version=None: None
    _, rec["agregation_froid_ms"] = ms(lambda: A.analyze(None))
    r, rec["agregation_chaud_ms"] = ms(lambda: A.analyze(None))
    _, rec["rapprochement_cles_ms"] = ms(lambda: A._cat_keys(D, cat, "family"))
    A.invalidate()
    A.load = lambda ws: D
    A.classification = lambda ws, version=None: cat
    _, rec["agregation_famille_froid_ms"] = ms(lambda: A.analyze(None, dimension="family"))
    s, rec["json_ms"] = ms(lambda: json.dumps(r, allow_nan=False, ensure_ascii=False))
    rec["json_kio"] = round(len(s.encode("utf-8")) / 1024, 1)
    rec["pic_memoire_mio"] = round(B.peak_rss() / 2 ** 20)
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
    out = []
    for n in [int(x) for x in a.paliers.split(",")]:
        free = B.free_gib()
        if free < 1.0:
            out.append({"references": n, "refus": f"RAM libre {free:.2f} Gio < 1,0 Gio"})
            print(json.dumps(out[-1], ensure_ascii=False), flush=True)
            continue
        p = subprocess.run([sys.executable, "-X", "utf8", __file__, "--un", str(n)], capture_output=True, text=True,
                           encoding="utf-8", cwd=str(ROOT))
        rec = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 else {"references": n, "erreur": p.stderr[-400:]}
        rec["ram_libre_avant_gio"] = round(free, 2)
        out.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    if a.save:
        Path(a.save).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
