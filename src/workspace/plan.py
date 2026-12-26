"""Plans futurs : promotions et prix décidés à l'avance, appliqués aux prévisions.

Le modèle (LightGBM / XGBoost : src.models.registry.COVARIATE_MODELS) a appris l'effet des
promotions et des prix à partir de l'historique, et le test a été mesuré avec les vraies valeurs
de ces jours-là (src/evaluation/backtest.py). Sans
plan, la production suppose « dernier prix connu, aucune promotion » : sur les jours de promotion,
les prévisions sont alors nettement trop basses (mesures : docs/methodology.md § 12).

Un plan se dépose comme l'historique (CSV, Excel, ZIP, plusieurs fichiers ; colonnes reconnues par
src/workspace/assemble.py). Formes acceptées, ligne par ligne :
  - un jour :       date, produit, [magasin], [promotion], [prix]
  - une période :   début, fin, produit, [magasin], [promotion], [prix]
Sans magasin, la ligne vaut pour tous les magasins qui vendent le produit. Sans colonne promotion,
une ligne d'un fichier de promotions signifie « en promotion ». Un prix vaut à partir de sa date
jusqu'au prix suivant (ou jusqu'à la fin de sa période si une fin est donnée).

Chaque dépôt est une « source » enregistrée à part (fichiers d'origine conservés tels quels) ; le
plan appliqué est leur superposition, le plus récent l'emportant jour par jour. Rien n'est
modifié dans l'historique des ventes ni dans le modèle.

    workspaces/<slug>/plan/
        plan.json                    sources (nom, date, couverture, constats)
        sources/<id>.csv             plan quotidien résolu : date, store_id, product_id, on_promo, price
        originaux/<id>/              fichiers déposés, tels quels
"""
from __future__ import annotations

import datetime
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.workspace import assemble as asm
from src.workspace import colmatch

MAX_DAYS = 90                      # = src.inference.predict.MAX_HORIZON
MAX_PERIOD_DAYS = 366
PRICE_RATIO = 3.0                  # prix planifié hors de [1/3 ; 3] × dernier prix connu : signalé
COLS = ["date", "store_id", "product_id", "on_promo", "price"]


class PlanError(ValueError):
    """Plan inutilisable ; le message s'adresse à l'utilisateur."""


def _fr(d) -> str:
    return pd.Timestamp(d).strftime("%d/%m/%Y")


def _int(n) -> str:
    return f"{int(n):,}".replace(",", " ")


# ---------------------------------------------------------------------------
# Lecture : fichiers → lignes canoniques (avant rattachement aux séries)
# ---------------------------------------------------------------------------
def history_frame(cfg) -> pd.DataFrame:
    """Ventes publiées utiles aux plans (date, séries, cible, variables connues à l'avance, stock), sans cache.

    Partagé par l'API (`src/serve/service.py`, avec son cache) et le worker d'import (M03-L09, ING-23) : le
    worker n'importe plus le service des pages."""
    from src.data.load import load_sales
    from src.forecasting.target import TargetPolicy
    D = cfg.data
    # M04-L02 : zéros imputés conservés avec leur statut ; `forecast` applique ensuite la politique DU RUN
    # (un modèle antérieur garde l'historique de son entraînement).
    df = load_sales(cfg, policy=TargetPolicy(kind=TargetPolicy.from_config(cfg).kind, imputed="admit")).df
    cols = [D.date_col, *D.series_cols, D.target, *D.known_future] + ([D.stock_col] if D.stock_col else []) \
        + ["day_status"]
    df = df[[c for c in cols if c in df.columns]].copy()
    for c in D.series_cols:
        df[c] = df[c].astype(str)
    return df.reset_index(drop=True)


def plannable_columns(cfg, history: pd.DataFrame) -> List[str]:
    """Variables que l'entreprise peut décider à l'avance ET dont le modèle a pu apprendre l'effet :
    connues à l'avance, non reconstituées des tickets, et présentes (non nulles) dans l'historique."""
    from src.forecasting.availability import planned_columns
    D = cfg.data
    out = []
    for c in planned_columns(D):          # M04-L02 : le prix est toujours reporté, jamais planifié
        if c not in history:
            continue
        if c == "on_promo" and not (history[c].fillna(0) > 0).any():
            continue
        out.append(c)
    return out


def window(data_end) -> Tuple[pd.Timestamp, pd.Timestamp]:
    """Jours qu'un plan peut couvrir : du lendemain des dernières ventes à + MAX_DAYS."""
    end = pd.Timestamp(data_end)
    return end + pd.Timedelta(days=1), end + pd.Timedelta(days=MAX_DAYS)


def read(files: Iterable[Tuple[str, Any]], memory: Optional[Dict[str, str]] = None, data_end=None
         ) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """Lit les fichiers d'un plan. Renvoie (lignes, description des fichiers, remarques)."""
    tables, notes = asm.read_tables(files)
    return from_tables(tables, memory, notes, data_end=data_end)


def from_tables(tables: List["asm.Table"], memory: Optional[Dict[str, str]] = None,
                notes: Optional[List[str]] = None, only_roles: Tuple[str, ...] = ("promotions", "prices"),
                data_end=None) -> Tuple[pd.DataFrame, List[Dict[str, Any]], List[str]]:
    """`data_end` : fin des ventes. Les dates jour/mois ambiguës d'un plan ne sont lues que si une seule
    lecture les place dans les jours à venir (asm.window_order) ; sans `data_end`, elles restent inconnues."""
    notes = list(notes or [])
    parts, info = [], []
    for t in tables:
        g, _ = asm.guess_columns_scored(t.df, memory)
        _sparse_store(t.df, g)
        role, why = asm.classify(t, g)
        entry = {"name": t.name, "rows": len(t.df), "role": role, "notes": list(t.notes),
                 "used": {k: g.get(k) for k in ("date", "start", "end", "store_id", "product_id", "promo", "price")
                          if g.get(k)}}
        info.append(entry)
        if role not in only_roles:
            entry["problem"] = ("Ni promotion ni prix daté reconnu : fichier non utilisé." if role != "sales" else
                                "Ce fichier ressemble à des ventes (il a des quantités) : un plan contient des "
                                "promotions ou des prix à venir, pas des ventes.")
            continue
        if not (g.get("date") or g.get("start")):
            entry["problem"] = "Aucune date reconnue : indiquez une colonne date, ou début et fin."
            continue
        ents = {t.id: {"notes": entry["notes"]}}
        df = t.df.assign(_tid=t.id)
        promo_like = role == "promotions"
        orders = None
        if data_end is not None:
            dcols = [g[k] for k in ("date", "start", "end") if g.get(k)]
            o = asm.window_order([df[c] for c in dcols], *window(data_end), what=f"« {t.name} »")
            orders = {t.id: {c: o for c in dcols}} if o else None
        base = asm._standardize(df, g, "promotions" if promo_like else "prices", ents, orders=orders)
        if promo_like and g.get("price"):            # prix promotionnel dans le fichier de promotions
            base["price"] = asm._standardize(df, g, "prices", ents, orders=orders)["price"].reindex(base.index)
        if promo_like and g.get("promo"):
            # un NOMBRE d'articles en promotion (ex. Favorita) est gardé tel quel : l'import des
            # calendriers le réduit à oui/non, ce qui effacerait l'intensité apprise par le modèle
            num = asm._num(df[g["promo"]]).reindex(base.index)
            if (num > 1).any():
                base["on_promo"] = num.where(num.notna(), base["on_promo"])
        if promo_like and "on_promo" not in base:
            base["on_promo"] = 1.0                   # ligne d'un fichier de promotions = en promotion
        entry["period"] = (_span(base))
        parts.append(base.drop(columns="_tid"))
    if not parts:
        raise PlanError("Aucun fichier de promotions ou de prix à venir reconnu. Il faut au moins un produit, "
                        "une date (ou un début et une fin), et une promotion ou un prix.")
    rows = pd.concat(parts, ignore_index=True)
    return rows, info, notes


def _sparse_store(df: pd.DataFrame, g: Dict[str, Optional[str]]) -> None:
    """Dans un plan, la colonne magasin est souvent presque vide (vide = tous les magasins) : son contenu
    ne suffit pas à la reconnaître. Un nom sans ambiguïté (« magasin », « store »…) suffit alors ;
    sinon une ligne prévue pour un seul magasin s'appliquerait à tous."""
    if g.get("store_id"):
        return
    used = {v for v in g.values() if v}
    for col in df.columns:
        if col not in used and colmatch.name_scores(col).get("store_id", 0) >= 1.0:
            g["store_id"] = col
            return


def _span(df: pd.DataFrame) -> Optional[List[str]]:
    d = pd.concat([df[c] for c in ("date", "start", "end") if c in df]).dropna()
    return [str(d.min().date()), str(d.max().date())] if len(d) else None


# ---------------------------------------------------------------------------
# Rattachement aux séries de l'entreprise → plan quotidien
# ---------------------------------------------------------------------------
def _norm(x: str) -> str:
    return re.sub(r"\s+", " ", str(x).strip().lower())


def _lookup(known: Iterable[str]) -> Dict[str, str]:
    """Valeur d'un plan → identifiant de l'historique : identique, à la casse près, ou code entre
    parenthèses quand l'historique affiche « Nom (code) »."""
    out: Dict[str, str] = {}
    for k in known:
        out.setdefault(_norm(k), k)
        m = re.search(r"\(([^()]+)\)\s*$", k)
        if m:
            out.setdefault(_norm(m.group(1)), k)
            out.setdefault(_norm(k[:m.start()]), k)
    return out


def resolve(rows: pd.DataFrame, history: pd.DataFrame, data_end, plannable: List[str]
            ) -> Tuple[pd.DataFrame, List[Dict[str, str]], Dict[str, Any]]:
    """Plan quotidien pour les séries connues, du lendemain de `data_end` à + MAX_DAYS jours.
    `history` : date, store_id, product_id, [price], [on_promo] (ventes importées).
    Renvoie (plan, constats en français, statistiques)."""
    findings: List[Dict[str, str]] = []
    if not plannable:
        raise PlanError("Le modèle n'a appris l'effet d'aucune variable que vous pouvez décider à l'avance "
                        "(ni promotion, ni prix fixé par vous) : un plan n'aurait aucun effet sur les prévisions.")
    first, last = pd.Timestamp(data_end) + pd.Timedelta(days=1), pd.Timestamp(data_end) + pd.Timedelta(days=MAX_DAYS)
    r = rows.copy()
    has_promo = "on_promo" in r and "on_promo" in plannable
    has_price = "price" in r and r["price"].notna().any() and "price" in plannable
    ignored = [c for c in ("on_promo", "price") if c in r and r[c].notna().any() and c not in plannable]
    for c in ignored:
        findings.append({"level": "warning", "text": {
            "price": "Prix ignorés : le modèle ne s'appuie pas sur des prix décidés à l'avance (vos prix sont lus "
                     "dans les tickets de caisse, il n'a donc pas pu apprendre l'effet d'un prix fixé par vous).",
            "on_promo": "Promotions ignorées : vos ventes ne contenaient aucune promotion, le modèle n'a pas pu "
                        "en apprendre l'effet."}[c]})
    if not (has_promo or has_price):
        raise PlanError("Ce plan ne contient rien que le modèle sache utiliser. "
                        + " ".join(f["text"] for f in findings))

    # 1. Produits et magasins
    r["_row"] = np.arange(len(r))                # ligne du fichier (les constats comptent en lignes)
    prods = _lookup(history["product_id"].unique())
    r["product_id"] = r["product_id"].astype(str)
    r["_p"] = r["product_id"].map(lambda v: prods.get(_norm(v)))
    unknown = sorted(r.loc[r["_p"].isna(), "product_id"].unique())
    if unknown:
        ex = ", ".join(f"« {u} »" for u in unknown[:5])
        findings.append({"level": "warning", "text": (
            f"{_int(len(unknown))} produit(s) inconnu(s) de vos ventes, ignoré(s) : {ex}"
            + ("…" if len(unknown) > 5 else "") + ". Utilisez les mêmes codes ou noms que dans vos ventes.")})
    r = r[r["_p"].notna()]
    stores = history["store_id"].unique()
    pairs = history[["store_id", "product_id"]].drop_duplicates()
    if "store_id" in r:                          # cellule vide = tous les magasins
        r["store_id"] = r["store_id"].where(~r["store_id"].astype(str).str.strip().str.lower()
                                            .isin(["", "nan", "none", "nat", "tous", "all", "*"]))
    if "store_id" in r and r["store_id"].notna().any():
        look = _lookup(stores)
        r["_s"] = r["store_id"].astype(str).map(lambda v: look.get(_norm(v)))
        if len(stores) == 1 and r["_s"].isna().all():
            r["_s"] = stores[0]                      # un seul magasin : le code du plan importe peu
        bad = sorted(r.loc[r["_s"].isna() & r["store_id"].notna(), "store_id"].astype(str).unique())
        if bad:
            findings.append({"level": "warning", "text": (
                f"Magasin(s) inconnu(s), ligne(s) ignorée(s) : {', '.join('« ' + b + ' »' for b in bad[:5])}.")})
        all_stores = r["store_id"].isna()
        r = r[r["_s"].notna() | all_stores]
    else:
        r["_s"] = np.nan
    # sans magasin : tous les magasins qui vendent le produit
    multi = r[r["_s"].isna()].drop(columns="_s").merge(
        pairs.rename(columns={"store_id": "_s", "product_id": "_p"}), on="_p")
    r = pd.concat([r[r["_s"].notna()], multi], ignore_index=True)

    # 2. Jours
    r = r.reset_index(drop=True)
    if "start" in r and "end" in r:
        per = r["start"].notna() & r["end"].notna()
    else:
        per = pd.Series(False, index=r.index)
    if "date" not in r:
        r["date"] = r["start"] if "start" in r else pd.NaT
    r["date"] = r["date"].where(r["date"].notna(), r["start"] if "start" in r else pd.NaT)
    p = r[per].copy()
    if len(p):
        bad = (p["end"] < p["start"]) | ((p["end"] - p["start"]).dt.days > MAX_PERIOD_DAYS)
        if bad.any():
            findings.append({"level": "warning", "text": (
                f"{_int(bad.sum())} période(s) ignorée(s) : fin avant le début, ou plus d'un an.")})
        p = p[~bad]
        past_periods = int(p.loc[p["end"] < first, "_row"].nunique())
        # bornées à la fenêtre utile (évite d'étaler des années de jours passés)
        a = p["start"].clip(lower=first)
        b = p["end"].clip(upper=last)
        keep = a <= b
        p, a, b = p[keep], a[keep], b[keep]
        n = (b - a).dt.days.to_numpy() + 1
        p = p.loc[p.index.repeat(n)].copy()
        p["date"] = np.concatenate([pd.date_range(x, y).to_numpy() for x, y in zip(a, b)]) if len(n) else []
        p["_until"] = p["end"]
    else:
        past_periods = 0
    s = r[~per].copy()
    s["_until"] = pd.NaT
    days = pd.concat([p, s], ignore_index=True)
    days = days.dropna(subset=["date"])
    days["date"] = pd.to_datetime(days["date"]).dt.normalize()
    past = int(days.loc[days["date"] < first, "_row"].nunique())
    far = int(days.loc[days["date"] > last, "_row"].nunique())
    if past or past_periods:
        findings.append({"level": "info", "text": (
            f"{_int(past + past_periods)} ligne(s) portant sur des jours déjà passés (avant le {_fr(first)}) "
            "ignorée(s) : ces jours sont dans votre historique.")})
    if far:
        findings.append({"level": "info", "text": (
            f"{_int(far)} ligne(s) au-delà du {_fr(last)} ignorée(s) : les prévisions vont jusqu'à 90 jours. "
            "Déposez-les à nouveau plus tard.")})

    # 3. Valeurs par jour et par série : promotion = jour donné ; prix = jusqu'au prix suivant
    key = ["date", "_s", "_p"]
    out_cols = {}
    if has_promo:
        pr = days.dropna(subset=["on_promo"])
        pr = pr[(pr["date"] >= first) & (pr["date"] <= last)]
        out_cols["on_promo"] = pr.groupby(key)["on_promo"].max()
    if has_price:
        pz = days.dropna(subset=["price"])
        bad = pz["price"] <= 0
        if bad.any():
            findings.append({"level": "warning", "text": f"{_int(bad.sum())} prix nul(s) ou négatif(s) ignoré(s)."})
        pz = pz[~bad]
        # prix ponctuel (sans fin) : vaut jusqu'au prix suivant de la série, ou la fin de la fenêtre
        grid = []
        for (st, pd_), g in pz.groupby(["_s", "_p"], sort=False):
            g = g.sort_values("date")
            pt = g[g["_until"].isna()]
            if len(pt):
                rng = pd.date_range(max(first, pt["date"].min()), last)
                ff = pt.groupby("date")["price"].last().reindex(pd.date_range(pt["date"].min(), last)).ffill()
                grid.append(pd.DataFrame({"date": rng, "_s": st, "_p": pd_, "price": ff.reindex(rng).to_numpy(),
                                          "_rank": 0}))
            pp = g[g["_until"].notna() & (g["date"] >= first)]
            if len(pp):
                grid.append(pp[["date", "_s", "_p", "price"]].assign(_rank=1))   # période : prioritaire
        if grid:
            gz = pd.concat(grid, ignore_index=True)
            gz = gz[(gz["date"] >= first) & (gz["date"] <= last)].dropna(subset=["price"])
            out_cols["price"] = gz.sort_values("_rank").groupby(key)["price"].last()
    if not out_cols or all(v.empty for v in out_cols.values()):
        raise PlanError("Aucun jour à venir dans ce plan pour vos produits"
                        + f" (vos ventes s'arrêtent le {_fr(data_end)} ; le plan doit porter sur les jours "
                          f"suivants, jusqu'au {_fr(last)})."
                        + (" " + " ".join(f["text"] for f in findings) if findings else ""))
    plan = pd.concat(out_cols, axis=1).reset_index().rename(columns={"_s": "store_id", "_p": "product_id"})
    for c in ("on_promo", "price"):
        if c not in plan:
            plan[c] = np.nan
    plan = plan[COLS].sort_values(["date", "store_id", "product_id"]).reset_index(drop=True)
    # promotion « oui » = niveau habituel de promotion de la série, quand l'historique la mesure
    # autrement qu'en 0/1 (ex. nombre d'articles en promotion) — comme le simulateur. Si le plan donne
    # lui-même des nombres, ils sont gardés.
    counts_given = "on_promo" in rows and (rows["on_promo"] > 1).any()
    if not counts_given and "on_promo" in history and history["on_promo"].max() > 1:
        lvl = history[history["on_promo"] > 0].groupby(["store_id", "product_id"])["on_promo"].median()
        ref = lvl.reindex(pd.MultiIndex.from_frame(plan[["store_id", "product_id"]])).to_numpy(float)
        one = plan["on_promo"].to_numpy(float) == 1
        plan.loc[one & np.isfinite(ref), "on_promo"] = ref[one & np.isfinite(ref)]

    # 4. Contrôles de vraisemblance
    if has_price and plan["price"].notna().any() and "price" in history:
        lastp = history.dropna(subset=["price"]).sort_values("date").groupby(["store_id", "product_id"])["price"].last()
        ref = lastp.reindex(pd.MultiIndex.from_frame(plan[["store_id", "product_id"]])).to_numpy(float)
        ratio = plan["price"].to_numpy(float) / ref
        odd = np.isfinite(ratio) & ((ratio > PRICE_RATIO) | (ratio < 1 / PRICE_RATIO))
        if odd.any():
            ex = plan.loc[odd, "product_id"].iloc[0]
            findings.append({"level": "warning", "text": (
                f"{_int(odd.sum())} jour(s) avec un prix très éloigné du dernier prix connu (plus de 3 fois plus "
                f"haut ou plus bas, par exemple « {ex} ») : vérifiez l'unité (centimes, prix au lot…). Le modèle n'a "
                "jamais vu de tels écarts, sa réaction y est incertaine.")})
    stats = summarize(plan)
    findings.insert(0, {"level": "good", "text": describe(stats)})
    return plan, findings, stats


def summarize(plan: pd.DataFrame) -> Dict[str, Any]:
    promo = plan[plan["on_promo"].fillna(0) > 0] if "on_promo" in plan else plan.iloc[:0]
    price = plan[plan["price"].notna()] if "price" in plan else plan.iloc[:0]
    return {"rows": int(len(plan)),
            "period": [str(plan["date"].min().date()), str(plan["date"].max().date())] if len(plan) else None,
            "n_products": int(plan["product_id"].nunique()),
            "n_series": int(plan.groupby(["store_id", "product_id"]).ngroups) if len(plan) else 0,
            "promo_days": int(len(promo)), "promo_products": int(promo["product_id"].nunique()),
            "price_days": int(len(price)), "price_products": int(price["product_id"].nunique())}


def describe(s: Dict[str, Any]) -> str:
    bits = []
    if s["promo_days"]:
        bits.append(f"{_int(s['promo_products'])} produit(s) en promotion ({_int(s['promo_days'])} jour(s) "
                    "× magasin)")
    if s["price_days"]:
        bits.append(f"des prix fixés pour {_int(s['price_products'])} produit(s)")
    per = f" du {_fr(s['period'][0])} au {_fr(s['period'][1])}" if s["period"] else ""
    return "Plan reconnu" + per + " : " + " ; ".join(bits) + "."


# ---------------------------------------------------------------------------
# Enregistrement (une source par dépôt) et plan appliqué
# ---------------------------------------------------------------------------
def plan_dir(ws_path: Path) -> Path:
    return Path(ws_path) / "plan"


def _meta_path(ws_path: Path) -> Path:
    return plan_dir(ws_path) / "plan.json"


def load_meta(ws_path: Path) -> Dict[str, Any]:
    p = _meta_path(ws_path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"sources": []}


def _save_meta(ws_path: Path, meta: Dict[str, Any]) -> None:
    p = _meta_path(ws_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def add_prepared_source(ws_path: Path, prepared_csv: Path, findings: List[Dict[str, str]],
                         stats: Dict[str, Any], name: str, files: Optional[List[Path]] = None,
                         origin: str = "dépôt") -> Dict[str, Any]:
    """Publish a worker-generated plan only after the API has rechecked authorization."""
    sid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    directory = plan_dir(ws_path)
    source_path = directory / "sources" / f"{sid}.csv"
    originals_path = directory / "originaux" / sid
    source_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        prepared_csv.replace(source_path)
        if files:
            originals_path.mkdir(parents=True, exist_ok=True)
            for file_path in files:
                shutil.copy2(file_path, originals_path / Path(file_path).name)
        meta = load_meta(ws_path)
        src = {"id": sid, "name": name, "origin": origin,
               "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
               "stats": stats, "findings": findings}
        meta["sources"].append(src)
        _save_meta(ws_path, meta)
        return src
    except BaseException:
        source_path.unlink(missing_ok=True)
        shutil.rmtree(originals_path, ignore_errors=True)
        raise


def add_source(ws_path: Path, plan: pd.DataFrame, findings: List[Dict[str, str]], stats: Dict[str, Any],
               name: str, files: Optional[List[Path]] = None, origin: str = "dépôt") -> Dict[str, Any]:
    """Enregistre un plan résolu ; copie les fichiers d'origine (jamais modifiés)."""
    sid = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    d = plan_dir(ws_path)
    (d / "sources").mkdir(parents=True, exist_ok=True)
    plan.assign(date=plan["date"].dt.strftime("%Y-%m-%d")).to_csv(d / "sources" / f"{sid}.csv", index=False)
    if files:
        o = d / "originaux" / sid
        o.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy2(f, o / Path(f).name)
    meta = load_meta(ws_path)
    src = {"id": sid, "name": name, "origin": origin,
           "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
           "stats": stats, "findings": findings}
    meta["sources"].append(src)
    _save_meta(ws_path, meta)
    return src


def remove_source(ws_path: Path, sid: Optional[str] = None) -> int:
    """Retire une source du plan appliqué (ou toutes). Les fichiers d'origine sont conservés."""
    meta = load_meta(ws_path)
    keep = [s for s in meta["sources"] if sid is not None and s["id"] != sid]
    gone = len(meta["sources"]) - len(keep)
    d = plan_dir(ws_path)
    for s in meta["sources"]:
        if s not in keep:
            (d / "sources" / f"{s['id']}.csv").unlink(missing_ok=True)
    meta["sources"] = keep
    _save_meta(ws_path, meta)
    return gone


def effective(ws_path: Path) -> Optional[pd.DataFrame]:
    """Plan appliqué : sources superposées, la plus récente l'emportant pour chaque valeur donnée."""
    meta = load_meta(ws_path)
    parts = []
    for i, s in enumerate(meta["sources"]):
        p = plan_dir(ws_path) / "sources" / f"{s['id']}.csv"
        if p.exists():
            parts.append(pd.read_csv(p, parse_dates=["date"], dtype={"store_id": str, "product_id": str})
                         .assign(_order=i))
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True).sort_values("_order")
    out = df.groupby(["date", "store_id", "product_id"], as_index=False)[["on_promo", "price"]].last()
    return out[COLS]


def stamp(ws_path: Path) -> str:
    p = _meta_path(ws_path)
    return str(p.stat().st_mtime_ns) if p.exists() else "0"


def template(history: pd.DataFrame, data_end, plannable: List[str]) -> str:
    """Modèle de fichier (CSV ; séparateur point-virgule pour Excel en français)."""
    first = pd.Timestamp(data_end) + pd.Timedelta(days=1)
    prods = list(history["product_id"].drop_duplicates()[:2]) or ["PRODUIT"]
    head = ["produit", "magasin", "debut", "fin"] + (["promotion"] if "on_promo" in plannable else []) \
        + (["prix"] if "price" in plannable else [])
    lines = [";".join(head)]
    for i, p in enumerate(prods):
        a, b = first + pd.Timedelta(days=7 * i + 3), first + pd.Timedelta(days=7 * i + 9)
        row = [str(p), "", a.strftime("%d/%m/%Y"), b.strftime("%d/%m/%Y")]
        if "on_promo" in plannable:
            row.append("oui")
        if "price" in plannable:
            pr = history.loc[history["product_id"] == p, "price"].dropna() if "price" in history else pd.Series()
            row.append(f"{pr.iloc[-1] * 0.9:.2f}".replace(".", ",") if len(pr) else "")
        lines.append(";".join(row))
    return "\n".join(lines) + "\n"
