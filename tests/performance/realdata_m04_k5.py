"""K5 (protocole de la consolidation complémentaire §6 et §6-bis) : jeux commerciaux réels publics.

Étapes, par jeu (`online_retail_ii`, `iowa_liquor`) :

1. `download` : téléchargement du brut dans `%LOCALAPPDATA%/Horizon-QA/datasets-publics/<jeu>/raw/`, empreinte
   SHA-256, manifeste (URL, licence, attribution, date). Jamais dans le dépôt.
2. `prepare` : audit et contrôle qualité du brut ; choix des séries sur la SEULE période de développement ;
   extrait des LIGNES DE TRANSACTION des séries retenues, période de développement (`dev/`) et partie finale
   SCELLÉE (`sealed/`, empreinte publiée, jamais relue par ce script ni par les bancs) ; ingestion de l'extrait de
   développement par le module 03 (`ingest.normalize` : rapport qualité, décisions explicites et tracées, rien de
   destructeur d'office) ; écriture de l'historique canonique normalisé `dev/canonical.csv`.

Aucune donnée personnelle : l'identifiant client d'Online Retail II n'est jamais chargé (colonnes lues par
nom) ; noms et adresses des magasins d'Iowa ne sont jamais chargés.

    python -X utf8 tests/performance/realdata_m04_k5.py download --jeu online_retail_ii
    python -X utf8 tests/performance/realdata_m04_k5.py prepare --jeu online_retail_ii
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
BASE = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Horizon-QA" / "datasets-publics"
SEED = 32801
DATASETS: Dict[str, Dict[str, Any]] = {
    "online_retail_ii": {
        "files": {"online_retail_ii.zip": "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"},
        "licence": "CC BY 4.0",
        "licence_check": "CC BY 4.0 lue le 2026-12-26 sur archive.ics.uci.edu/dataset/502/online+retail+ii",
        "attribution": ("Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository. "
                        "https://doi.org/10.24432/C5CG6D"),
        "final_start": "2011-09-10", "n_products": 60},
    "iowa_liquor": {
        "files": {"iowa_2024_1261.zip": "https://idh-be.iowa.gov/api/v1/datasets/1261/rows.csv",
                  "iowa_2025_1262.zip": "https://idh-be.iowa.gov/api/v1/datasets/1262/rows.csv"},
        "licence": "CC BY 4.0",
        "attribution": "State of Iowa, Department of Revenue — Iowa Liquor Sales 2024 et 2025 (Iowa Data Hub)",
        "licence_check": ("CC BY 4.0 lue le 2026-12-26 sur catalog.data.gov/dataset/iowa-liquor-sales-2024 et -2025 "
                          "(creativecommons.org/licenses/by/4.0) ; métadonnées du Data Hub sans licence "
                          "(termsOfUseId vide) ; l'entrée parente du catalogue indique CC0, plus permissive"),
        "start": "2024-01-01", "end": "2025-12-31", "final_start": "2025-10-01", "n_stores": 16, "n_dev": 12,
        "n_products": 10},
}
# Décisions qualité du module 03 par règle (anomalies sans option par défaut), fixées après lecture du rapport et
# AVANT toute mesure de modèle ; chaque choix est publié dans `dev/preparation.json`.
# Iowa : achats agrégés par magasin, produit et jour ; 17 valeurs nettes négatives (retours à l'État), seule option
# admise « net » (journal 314) : la cible est l'achat net, décision publiée.
DECISIONS: Dict[str, Dict[str, str]] = {"online_retail_ii": {}, "iowa_liquor": {"returns.net_only": "net"}}
TECHNICAL = re.compile(r"^\d{5}[A-Z]{0,2}$")          # codes article d'Online Retail II ; le reste est technique


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _write_json(p: Path, doc: Dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, p)


def _write_csv(df: pd.DataFrame, p: Path) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, p)
    return _sha256(p)


def download(jeu: str) -> Dict[str, Any]:
    spec = DATASETS[jeu]
    raw = BASE / jeu / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    man_path = BASE / jeu / "manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    man.update(jeu=jeu, licence=spec["licence"], licence_check=spec["licence_check"],
               attribution=spec["attribution"], files=man.get("files", {}))
    for name, url in spec["files"].items():
        dest = raw / name
        if not dest.exists():
            tmp = dest.with_name(name + ".part")
            req = urllib.request.Request(url, headers={"User-Agent": "horizon-qa"})
            with urllib.request.urlopen(req, timeout=600) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            os.replace(tmp, dest)
        man["files"][name] = {"url": url, "bytes": dest.stat().st_size, "sha256": _sha256(dest),
                              "downloaded": man["files"].get(name, {}).get("downloaded")
                              or datetime.date.today().isoformat()}
    _write_json(man_path, man)
    print(json.dumps(man["files"], indent=1))
    return man


# ------------------------------------------------------------------------------------------- Online Retail II
def _online_retail_raw() -> pd.DataFrame:
    z = BASE / "online_retail_ii" / "raw" / "online_retail_ii.zip"
    with zipfile.ZipFile(z) as f:
        name = next(n for n in f.namelist() if n.lower().endswith(".xlsx"))
        with f.open(name) as x:
            book = pd.read_excel(x, sheet_name=None, engine="openpyxl",
                                 usecols=["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"],
                                 dtype={"Invoice": str, "StockCode": str})
    parts = [b.assign(_sheet=s) for s, b in book.items()]
    return pd.concat(parts, ignore_index=True)


def prepare_online_retail() -> Dict[str, Any]:
    spec = DATASETS["online_retail_ii"]
    root = BASE / "online_retail_ii"
    df = _online_retail_raw()
    audit: Dict[str, Any] = {"rows_raw": int(len(df)), "sheets": sorted(df["_sheet"].unique().tolist())}
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["Invoice"] = df["Invoice"].astype(str).str.strip()
    df["date"] = pd.to_datetime(df["InvoiceDate"]).dt.normalize()
    # les deux feuilles se recouvrent (décembre 2010). Soustraction exacte de multiensembles : une ligne de la
    # 2e feuille n'est retirée que si la même ligne, au même rang d'occurrence, existe dans la 1re ; un doublon
    # interne à une feuille est gardé (il relève de la règle de doublons du module 03).
    key = ["Invoice", "StockCode", "Quantity", "InvoiceDate", "Price"]
    first_sheet = sorted(df["_sheet"].unique())[0]
    df["_occ"] = df.groupby(["_sheet"] + key, dropna=False).cumcount()
    in_first = pd.MultiIndex.from_frame(df.loc[df["_sheet"] == first_sheet, key + ["_occ"]])
    dup_cross = (df["_sheet"] != first_sheet) & pd.MultiIndex.from_frame(df[key + ["_occ"]]).isin(in_first)
    sheet_ranges = df.groupby("_sheet")["date"].agg(["min", "max"]).astype(str).to_dict("index")
    audit.update(sheet_ranges=sheet_ranges, overlap_duplicates_removed=int(dup_cross.sum()),
                 overlap_rule="soustraction exacte (ligne, rang d'occurrence) de la 2e feuille par la 1re")
    df = df[~dup_cross].drop(columns=["_occ"])
    cancel = df["Invoice"].str.startswith("C")
    audit.update(cancellation_lines=int(cancel.sum()), negative_quantity_lines=int((df["Quantity"] < 0).sum()),
                 zero_or_negative_price_lines=int((df["Price"] <= 0).sum()),
                 technical_code_lines=int((~df["StockCode"].str.match(TECHNICAL)).sum()),
                 exact_duplicate_lines=int(df.duplicated(key).sum()),
                 date_min=str(df["date"].min().date()), date_max=str(df["date"].max().date()),
                 products=int(df["StockCode"].nunique()), currency="GBP", unit="pièce (non déclarée)")
    cut = pd.Timestamp(spec["final_start"])
    dev = df[df["date"] < cut]
    sale = dev[~dev["Invoice"].str.startswith("C") & (dev["Quantity"] > 0) & (dev["Price"] > 0)
               & dev["StockCode"].str.match(TECHNICAL)]
    active = sale.groupby("StockCode")["date"].nunique().sort_values(ascending=False, kind="mergesort")
    chosen = sorted(active.index[:spec["n_products"]])
    open_days = sorted(str(d.date()) for d in dev["date"].unique())    # jours facturés (tous produits)
    audit.update(shop_days_dev=len(open_days), dev_end=str((cut - pd.Timedelta(days=1)).date()),
                 chosen_products=len(chosen), chosen_active_days_min=int(active.iloc[spec["n_products"] - 1]))
    lines = df[df["StockCode"].isin(chosen)][["Invoice", "date", "StockCode", "Quantity", "Price"]].copy()
    lines["date"] = lines["date"].dt.strftime("%Y-%m-%d")
    lines = lines.rename(columns={"Invoice": "Facture", "date": "Date", "StockCode": "Article",
                                  "Quantity": "Quantite", "Price": "Prix"})
    dev_lines, fin_lines = lines[lines["Date"] < spec["final_start"]], lines[lines["Date"] >= spec["final_start"]]
    sealed = {"file": "sealed/transactions_final.csv", "rows": int(len(fin_lines)),
              "sha256": _write_csv(fin_lines, root / "sealed" / "transactions_final.csv")}
    del fin_lines
    dev_sha = _write_csv(dev_lines, root / "dev" / "transactions.csv")
    _write_json(root / "dev" / "open_days.json", {"open_days": open_days})
    del dev_lines
    return _ingest_m03(root, "online_retail_ii", root / "dev" / "transactions.csv",
                       {"date": "Date", "product_id": "Article", "quantity": "Quantite", "price": "Prix"},
                       audit, sealed, dev_sha, closed_days_unknown=open_days)


# ------------------------------------------------------------------------------------------- Iowa
def _iowa_chunks(path: Path):
    cols = ["ordered_on", "store_no", "item_no", "sales_bottles", "sales_dollars"]
    with zipfile.ZipFile(path) as f:
        for name in sorted(n for n in f.namelist() if n.lower().endswith(".csv")):
            with f.open(name) as x:
                yield from pd.read_csv(x, usecols=cols, dtype={"store_no": str, "item_no": str},
                                       chunksize=500_000)


def prepare_iowa() -> Dict[str, Any]:
    spec = DATASETS["iowa_liquor"]
    root = BASE / "iowa_liquor"
    agg, audit = [], {"rows_raw": 0, "files": sorted(spec["files"])}
    neg = 0
    for name in sorted(spec["files"]):
        for c in _iowa_chunks(root / "raw" / name):
            audit["rows_raw"] += int(len(c))
            neg += int((c["sales_bottles"] < 0).sum())
            c = c.assign(date=pd.to_datetime(c["ordered_on"]).dt.strftime("%Y-%m-%d"))
            agg.append(c.groupby(["store_no", "item_no", "date"], as_index=False)[
                ["sales_bottles", "sales_dollars"]].sum())
    d = pd.concat(agg, ignore_index=True).groupby(["store_no", "item_no", "date"], as_index=False).sum()
    d = d[(d["date"] >= spec["start"]) & (d["date"] <= spec["end"])]
    audit.update(negative_bottle_lines=neg, store_item_days=int(len(d)), stores=int(d["store_no"].nunique()),
                 items=int(d["item_no"].nunique()), date_min=d["date"].min(), date_max=d["date"].max(),
                 currency="USD", unit="bouteille")
    dev = d[d["date"] < spec["final_start"]]
    weeks = pd.to_datetime(dev["date"]).dt.to_period("W")
    n_weeks = weeks.nunique()
    act = dev.assign(w=weeks).groupby("store_no")["w"].nunique()
    eligible = sorted(act[act >= 0.8 * n_weeks].index)
    rng = np.random.default_rng(SEED)
    drawn = list(rng.choice(eligible, size=spec["n_stores"], replace=False))
    dev_stores, fin_stores = sorted(drawn[:spec["n_dev"]]), sorted(drawn[spec["n_dev"]:])
    audit.update(eligible_stores=len(eligible), dev_weeks=int(n_weeks))
    keep = []
    for s in dev_stores + fin_stores:
        top = dev[dev["store_no"] == s].groupby("item_no")["sales_bottles"].sum().sort_values(
            ascending=False, kind="mergesort").index[:spec["n_products"]]
        keep += [(s, i) for i in top]
    k = pd.MultiIndex.from_tuples(keep, names=["store_no", "item_no"])
    sel = d.set_index(["store_no", "item_no"]).loc[lambda x: x.index.isin(k)].reset_index()
    sel = sel.rename(columns={"date": "Date", "store_no": "Magasin", "item_no": "Article",
                              "sales_bottles": "Bouteilles", "sales_dollars": "Montant"})
    sel["Prix"] = np.where(sel["Bouteilles"] > 0, sel["Montant"] / sel["Bouteilles"].where(sel["Bouteilles"] > 0),
                           np.nan)
    is_final = (sel["Date"] >= spec["final_start"]) | sel["Magasin"].isin(fin_stores)
    fin, devl = sel[is_final], sel[~is_final]
    sealed = {"file": "sealed/achats_final.csv", "rows": int(len(fin)), "final_stores": len(fin_stores),
              "sha256": _write_csv(fin, root / "sealed" / "achats_final.csv")}
    devl = devl.drop(columns=["Montant"])
    dev_sha = _write_csv(devl, root / "dev" / "achats.csv")
    audit.update(dev_stores=len(dev_stores), series_dev=int(devl.groupby(["Magasin", "Article"]).ngroups))
    del devl
    return _ingest_m03(root, "iowa_liquor", root / "dev" / "achats.csv",
                       {"date": "Date", "store_id": "Magasin", "product_id": "Article", "quantity": "Bouteilles",
                        "price": "Prix"}, audit, sealed, dev_sha, closed_days_unknown=None)


# ------------------------------------------------------------------------------------------- module 03
def _ingest_m03(root: Path, jeu: str, dev_csv: Path, mapping: Dict[str, Optional[str]], audit: Dict[str, Any],
                sealed: Dict[str, Any], dev_sha: str, closed_days_unknown: Optional[List[str]]) -> Dict[str, Any]:
    """Normalisation par le module 03 : jours manquants = 0 (journal de transactions exhaustif, choix explicite) ;
    anomalies sans option par défaut : décision lue dans `DECISIONS` (par règle), jamais devinée ; une règle
    absente de la table arrête la préparation en publiant la question."""
    from src.workspace import assemble, ingest
    raw, profile = assemble.read_csv_profiled(dev_csv, {"rows": 0, "cells": 0})     # lecteur unifié (L02)
    if profile.ambiguities:                           # aucune réponse devinée à une question de lecture
        raise SystemExit(f"questions de lecture non résolues : {profile.ambiguities}")
    _, first = ingest.normalize(raw, mapping, "zero", require_decisions=False)
    dq = first["data_quality"]
    pending = [a for a in dq.get("anomalies", []) if a["id"] in set(dq.get("pending", []))]
    table = DECISIONS[jeu]
    missing = sorted({a["rule_id"] for a in pending} - set(table))
    questions = [{"id": a["id"], "rule_id": a["rule_id"], "rows": a.get("rows"), "options": a.get("options"),
                  "description": a.get("description"), "decision": table.get(a["rule_id"])} for a in pending]
    if missing:                                       # aucune décision devinée : la table est complétée à la main
        print(json.dumps(questions, ensure_ascii=False, indent=1))
        raise SystemExit(f"décision qualité absente de DECISIONS[{jeu!r}] : {missing}")
    decisions = {a["id"]: table[a["rule_id"]] for a in pending}
    df, report = ingest.normalize(raw, mapping, "zero", decisions=decisions)
    out = df.copy()
    n_closed = 0
    if closed_days_unknown is not None:               # boutique fermée : aucun jour facturé, vente inconnue
        dcol = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
        closed = ~dcol.isin(set(closed_days_unknown))
        n_closed = int(closed.sum())
        out.loc[closed, "quantity"] = np.nan
    canon_sha = _write_csv(out, root / "dev" / "canonical.csv")
    doc = {"jeu": jeu, "created": datetime.datetime.now().isoformat(timespec="seconds"), "seed": SEED,
           "audit": audit, "sealed": sealed, "dev_extract_sha256": dev_sha, "mapping": mapping,
           "m03": {"reader": {"encoding": profile.encoding.get("name"), "rows": profile.rows,
                              "ambiguities": 0},
                   "missing_days": "zero (choix explicite : journal exhaustif)", "questions": questions,
                   "decisions": decisions, "stats": report.get("stats"), "rows_out": int(len(out)),
                   "series": int(out.groupby([c for c in ("store_id", "product_id") if c in out.columns]).ngroups),
                   "closed_days_set_unknown_rows": n_closed,
                   "notes": report.get("notes")},
           "canonical_sha256": canon_sha}
    _write_json(root / "dev" / "preparation.json", {**doc, "m03_quality": report["data_quality"]})
    print(json.dumps({k: v for k, v in doc.items() if k != "audit"}, ensure_ascii=False, indent=1, default=str))
    return doc


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("download", "prepare"))
    ap.add_argument("--jeu", choices=tuple(DATASETS), required=True)
    a = ap.parse_args(argv)
    if a.phase == "download":
        download(a.jeu)
    elif a.jeu == "online_retail_ii":
        prepare_online_retail()
    else:
        prepare_iowa()
    return 0


if __name__ == "__main__":
    sys.exit(main())
