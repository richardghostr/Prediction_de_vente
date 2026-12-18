"""Import guidé de l'historique de ventes d'une entreprise.

1. `suggest_mapping` propose une correspondance colonnes du fichier → champs
   attendus ; l'utilisateur la confirme (rien n'est deviné en silence).
2. `normalize` produit un historique quotidien canonique :
   - lignes multiples d'un même jour/produit (tickets, retours) agrégées :
     quantité sommée, prix moyen pondéré par les quantités, promo max, stock = dernière valeur ;
   - total journalier négatif (plus de retours que de ventes) → quantité inconnue ;
   - jours absents : « zéro vente » (exports qui n'écrivent que les jours vendus)
     ou « inconnus », au choix explicite de l'utilisateur ;
   chaque transformation est comptée et reportée dans `notes`.
3. `plan_splits` découpe chronologiquement selon la durée d'historique (les
   dernières semaines = test, les précédentes = validation) et adapte la config.
4. `ingest` enchaîne le tout dans un espace : fichier déposé conservé tel quel,
   configuration générée, empreintes, audit qualité.
"""
from __future__ import annotations

import json
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.config import DEFAULT_CONFIG, load_config
from src.data.load import DataValidationError, import_sources, validate_frame, verify_checksums
from src.data.quality import quality_report
from src.workspace import clean
from src.workspace.publish import ImportTransaction
from src.workspace.store import Workspace, atomic_write_text

# champ canonique : (libellé, obligatoire, synonymes reconnus)
FIELDS: Dict[str, Tuple[str, bool, List[str]]] = {
    "date": ("Date", True, ["date", "jour", "day", "ds", "fecha", "datevente", "orderdate", "salesdate"]),
    "product_id": ("Produit / article / famille", True,
                   ["productid", "product", "produit", "article", "item", "itemid", "itemnbr", "sku", "ean",
                    "family", "famille", "codearticle", "reference"]),
    "quantity": ("Quantité vendue (unités)", True,
                 ["quantity", "quantite", "qty", "qte", "units", "unitsales", "sales", "ventes", "volume"]),
    "store_id": ("Magasin (facultatif)", False,
                 ["storeid", "store", "storenbr", "magasin", "shop", "boutique", "site", "pointdevente"]),
    "price": ("Prix unitaire (facultatif)", False, ["price", "prix", "unitprice", "prixunitaire", "sellprice"]),
    "on_promo": ("Promotion (facultatif)", False,
                 ["onpromo", "promo", "promotion", "onpromotion", "ispromo", "enpromo"]),
    "stock": ("Stock fin de journée (facultatif)", False,
              ["stock", "stocklevel", "inventory", "onhand", "stockfin", "stockfinjournee"]),
}
SINGLE_STORE = "MAGASIN"
MIN_DAYS = 140
TRUE_WORDS = {"true", "vrai", "yes", "oui", "y", "o", "x"}
FALSE_WORDS = {"false", "faux", "no", "non", "n", ""}


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


def suggest_mapping(columns: List[str]) -> Dict[str, Optional[str]]:
    """Correspondance proposée (champ → colonne du fichier), sur noms exacts normalisés."""
    by_norm = {_norm(c): c for c in columns}
    used, out = set(), {}
    for field, (_, _, synonyms) in FIELDS.items():
        out[field] = None
        for syn in [field.replace("_", ""), *synonyms]:
            col = by_norm.get(syn)
            if col is not None and col not in used:
                out[field] = col
                used.add(col)
                break
    return out


# ---------------------------------------------------------------------------
def _to_number(s: pd.Series, convention: Optional[str] = None) -> pd.Series:
    """Nombres d'une colonne (lecteur M03-L02 : convention profilée sur la colonne, non finis rejetés)."""
    from src.ingestion import numbers, reader
    if reader.enabled():
        return numbers.to_float_series(s, convention)
    return _legacy_to_number(s)


def _legacy_to_number(s: pd.Series) -> pd.Series:
    if s.dtype == object:
        s = s.astype(str).str.strip().str.replace(" ", "", regex=False).str.replace(" ", "", regex=False)
        s = s.str.replace(",", ".", regex=False).replace({"": np.nan, "nan": np.nan, "None": np.nan})
    return pd.to_numeric(s, errors="coerce")


def _parse_dates(s: pd.Series, order: Optional[str] = None) -> Tuple[pd.Series, str]:
    """Dates d'un fichier, formats mêlés acceptés ligne à ligne (voir clean.parse_text_dates).
    `order` : ordre jour/mois confirmé par l'utilisateur (« day_first » / « month_first »)."""
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s).dt.normalize(), "date"
    codes, uniq = pd.factorize(s.astype(str).str.strip())       # valeurs distinctes seulement
    parsed, fmt = clean.parse_text_dates(pd.Series(uniq), order=order)
    out = pd.Series(parsed.to_numpy()[codes], index=s.index)
    rows = pd.Series(fmt.to_numpy()[codes])                     # format de chaque ligne
    ambiguous = int((rows == "?").sum())
    if ambiguous:
        # lisibles dans les deux ordres, sans ordre confirmé : jamais choisies, jamais écartées (ING-21, D29)
        raise DataValidationError(
            f"{ambiguous} date(s) peuvent se lire jour/mois ou mois/jour (aucun jour ne dépasse 12) : "
            "précisez l'ordre des dates avant l'import.")
    return out, clean.describe_formats(rows[(rows != "") & (rows != "?")].value_counts().to_dict()) or "inconnu"


def _numbers(s: pd.Series, convention: Optional[str], what: str, notes: List[str]) -> pd.Series:
    """Nombres d'une colonne + constats : non finis rejetés (ING-30), ambiguïtés non tranchées (ING-09)."""
    from src.ingestion import numbers, reader
    if not reader.enabled():
        return _legacy_to_number(s)
    parsed = numbers.parse_series(s, convention)
    if parsed.profile.non_finite:
        notes.append(f"{clean._int(parsed.profile.non_finite)} valeur(s) de {what} non finie(s) (inf, NaN…) "
                     "rejetée(s) : laissée(s) inconnue(s).")
    if parsed.unresolved:
        notes.append(f"{clean._int(parsed.unresolved)} valeur(s) de {what} ambiguë(s) (« 1.234 » : 1,234 ou 1 234 ?) "
                     "laissée(s) inconnue(s) faute de séparateur décimal confirmé.")
    if parsed.incompatible:
        notes.append(f"{clean._int(parsed.incompatible)} valeur(s) de {what} incompatible(s) avec le séparateur "
                     "décimal confirmé : laissée(s) inconnue(s).")
    return parsed.values


def detect_period(dates: pd.Series) -> Optional[str]:
    """« hebdomadaires » ou « mensuelles » si les dates DISTINCTES du fichier sont espacées d'au moins
    6 jours ET tombent presque toutes sur un même jour (de semaine ou du mois), sinon None.
    Des ventes quotidiennes rares (un produit vendu une fois par semaine, à des jours variables)
    ne sont pas des données hebdomadaires : elles restent acceptées."""
    d = pd.Series(pd.to_datetime(dates).dropna().unique()).sort_values()
    if len(d) < 4 or d.diff().dt.days.median() < 6:
        return None
    if d.dt.dayofweek.value_counts(normalize=True).iloc[0] >= 0.8:
        return "hebdomadaires"
    if d.dt.day.value_counts(normalize=True).iloc[0] >= 0.8 or d.dt.is_month_end.mean() >= 0.8:
        return "mensuelles"
    return None


def normalize(raw: pd.DataFrame, mapping: Dict[str, Optional[str]],
              missing_days: str = "zero", *, number_conventions: Optional[Dict[str, str]] = None,
              date_orders: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Historique quotidien canonique + rapport des transformations.

    `number_conventions` / `date_orders` : réponses de l'utilisateur aux questions du profil de lecture
    (M03-L02), par nom de colonne du fichier ; absentes, seule la convention prouvée par la colonne vaut."""
    number_conventions = number_conventions or {}
    date_orders = date_orders or {}
    if missing_days not in ("zero", "unknown"):
        raise ValueError("missing_days doit valoir 'zero' ou 'unknown'")
    missing = [FIELDS[f][0] for f, (_, req, _) in FIELDS.items() if req and not mapping.get(f)]
    if missing:
        raise DataValidationError(f"Champs obligatoires non associés : {missing}")
    cols = [c for c in mapping.values() if c]
    if len(set(cols)) != len(cols):
        raise DataValidationError("Une même colonne du fichier est associée à plusieurs champs.")
    for f, c in mapping.items():
        if c and c not in raw.columns:
            raise DataValidationError(f"Colonne {c!r} absente du fichier")

    notes: List[str] = []
    n_in = len(raw)
    # 1. lignes brutes : doublons d'export, annulations, tests, codes écrits de plusieurs façons
    raw, line_notes = clean.clean_lines(raw, mapping)
    notes += line_notes
    df = pd.DataFrame({f: raw[c] for f, c in mapping.items() if c})
    if "store_id" not in df:
        df["store_id"] = SINGLE_STORE
        notes.append(f"Pas de colonne magasin : un magasin unique « {SINGLE_STORE} » est supposé.")

    df["date"], fmt = _parse_dates(df["date"], date_orders.get(mapping["date"]))
    bad = int(df["date"].isna().sum())
    if bad > 0.01 * n_in:
        raise DataValidationError(f"{bad} dates illisibles sur {n_in} lignes (format détecté : {fmt}).")
    if bad:
        notes.append(f"{clean._int(bad)} ligne(s) à date illisible ignorée(s).")
        df = df[df["date"].notna()]
    notes.append(f"Format de date : {fmt}." if "," not in fmt else
                 f"Dates écrites en plusieurs formats, toutes lues : {fmt}.")
    no_store = df["store_id"].isna() | (df["store_id"].astype(str).str.strip() == "")
    if no_store.any():
        df = df[~no_store]
        notes.append(f"{int(no_store.sum())} ligne(s) sans magasin (introuvable ailleurs dans le fichier) écartée(s).")
    for c in ("store_id", "product_id"):
        df[c] = df[c].astype(str).str.strip()
    df = df[(df["product_id"] != "") & (df["product_id"].str.lower() != "nan")]

    df["quantity"] = _numbers(df["quantity"], number_conventions.get(mapping["quantity"]), "quantité", notes)
    bad_q = int(df["quantity"].isna().sum())
    if bad_q:
        notes.append(f"{clean._int(bad_q)} quantité(s) vide(s) ou illisible(s) : laissées inconnues.")
    if "price" in df:
        df["price"] = _numbers(df["price"], number_conventions.get(mapping.get("price") or ""), "prix", notes)
        bad_p = int((df["price"] <= 0).sum())
        if bad_p:
            notes.append(f"{clean._int(bad_p)} prix nul(s) ou négatif(s) considérés comme inconnus.")
            df.loc[df["price"] <= 0, "price"] = np.nan
    if "on_promo" in df:
        df["on_promo"], promo_notes = clean.to_promo(df["on_promo"], mapping.get("on_promo") or "")
        notes += promo_notes
    if "stock" in df:
        df["stock"] = _numbers(df["stock"], number_conventions.get(mapping.get("stock") or ""), "stock", notes)

    # 2. valeurs : dates isolées, retours, quantités et prix démesurés
    keys = ["store_id", "product_id", "date"]
    line_level = bool(df.duplicated(keys).mean() > 0.05)     # tickets / lignes de commande
    df, value_notes = clean.clean_values(df, line_level)
    notes += value_notes

    # Agrégation au jour (tickets, retours, doublons)
    dup = int(df.duplicated(keys).sum())
    if dup:
        agg: Dict[str, Any] = {"quantity": lambda s: s.sum(min_count=1), "_unknown": "max"}
        if "price" in df:
            df["_rev"] = df["price"] * df["quantity"].clip(lower=0)
            df["_qp"] = df["quantity"].clip(lower=0).where(df["price"].notna())
            agg.update(_rev="sum", _qp="sum", price="mean")
        if "on_promo" in df:
            agg["on_promo"] = "max"
        if "stock" in df:
            agg["stock"] = "last"
        df = df.groupby(keys, sort=False).agg(agg).reset_index()
        if "price" in df:
            w = df["_rev"] / df["_qp"].replace(0, np.nan)
            df["price"] = w.fillna(df["price"])
            df = df.drop(columns=["_rev", "_qp"])
        notes.append(f"{clean._int(dup)} ligne(s) d'un même jour et produit agrégée(s) (quantités sommées).")
    df.loc[df["_unknown"].astype(bool), "quantity"] = np.nan
    df = df.drop(columns="_unknown")
    neg = int((df["quantity"] < 0).sum())
    if neg:
        df.loc[df["quantity"] < 0, "quantity"] = np.nan
        notes.append(f"{clean._int(neg)} jour(s) au total négatif (retours > ventes) : quantité considérée inconnue.")

    # Une série commence à sa première vente : les zéros antérieurs (article pas encore
    # référencé, magasin pas encore ouvert) ne sont pas des « ventes nulles ».
    first_sale = df[df["quantity"] > 0].groupby(["store_id", "product_id"])["date"].min().rename("_first")
    df = df.join(first_sale, on=["store_id", "product_id"])
    never = df["_first"].isna()
    n_never = int(df[never].groupby(["store_id", "product_id"]).ngroups)
    lead = int((~never & (df["date"] < df["_first"])).sum())
    df = df[~never & (df["date"] >= df["_first"])].drop(columns="_first")
    if n_never:
        notes.append(f"{clean._int(n_never)} série(s) sans aucune vente écartée(s) (rien à prévoir).")
    if lead:
        notes.append(f"{clean._int(lead)} ligne(s) antérieure(s) à la première vente de leur série ignorée(s) "
                     "(article pas encore référencé ou magasin pas encore ouvert).")
    if df.empty:
        raise DataValidationError("Aucune vente positive dans le fichier.")

    # Fréquence : quotidienne obligatoire
    freq = detect_period(df["date"])
    if freq:
        raise DataValidationError(f"Les données semblent {freq} (toutes les dates tombent sur le même "
                                  "jour de la semaine ou du mois) : seul le quotidien est pris en charge pour "
                                  "l'instant. Si vous avez les ventes jour par jour, importez-les.")

    # Jours absents
    end = df["date"].max()
    df["_orig"] = True
    parts, added = [], 0
    for (store, prod), g in df.groupby(["store_id", "product_id"], sort=True):
        full = pd.date_range(g["date"].min(), end, freq="D")
        if len(full) != len(g):
            added += len(full) - len(g)
            g = g.set_index("date").reindex(full).rename_axis("date").reset_index()
            g["store_id"], g["product_id"] = store, prod
            if missing_days == "zero":
                g.loc[g["_orig"].isna(), "quantity"] = 0.0
            if "price" in g:
                g["price"] = g["price"].ffill().bfill()
            if "on_promo" in g:
                g["on_promo"] = g["on_promo"].fillna(0.0)
            if "stock" in g:
                g["stock"] = g["stock"].ffill()
        parts.append(g)
    df = pd.concat(parts, ignore_index=True).drop(columns="_orig")
    if added:
        what = "comptés comme zéro vente" if missing_days == "zero" else "laissés inconnus"
        notes.append(f"{clean._int(added)} jour(s) absent(s) du fichier (entre la 1re vente de chaque série "
                     f"et la fin) {what}.")

    order = ["date", "store_id", "product_id", "quantity", "price", "on_promo", "stock"]
    df = df[[c for c in order if c in df.columns]].sort_values(["store_id", "product_id", "date"])
    stats = {
        "rows_in": n_in, "rows_out": len(df),
        "n_series": int(df.groupby(["store_id", "product_id"]).ngroups),
        "n_stores": int(df["store_id"].nunique()), "n_products": int(df["product_id"].nunique()),
        "start": str(df["date"].min().date()), "end": str(end.date()),
        "days": int((end - df["date"].min()).days) + 1,
        "zero_share": round(float((df["quantity"] == 0).mean()), 4),
        "stockout_days": int((df["stock"] <= 0).sum()) if "stock" in df else None,
    }
    return df.reset_index(drop=True), {"notes": notes, "stats": stats}


# ---------------------------------------------------------------------------
PROFILES = [
    # (historique minimal en jours, nom, jours de validation, jours de test, ajustements de config)
    (730, "long (≥ 2 ans)", 91, 91, {}),
    (365, "moyen (1 à 2 ans)", 56, 56, {}),
    (MIN_DAYS, "court (< 1 an)", 28, 28,
     {"features": {"lags": [7, 14], "windows": [7]}, "validation": {"inner_holdout_days": 14}}),
]


def plan_splits(start: pd.Timestamp, end: pd.Timestamp) -> Dict[str, Any]:
    days = int((end - start).days) + 1
    if days < MIN_DAYS:
        raise DataValidationError(f"Historique de {days} jours : il en faut au moins {MIN_DAYS} (20 semaines) "
                                  "pour entraîner, valider et tester honnêtement.")
    for min_days, name, v, t, overrides in PROFILES:
        if days >= min_days:
            break
    test_start = end - pd.Timedelta(days=t - 1)
    val_start = test_start - pd.Timedelta(days=v)
    d = lambda x: str(pd.Timestamp(x).date())  # noqa: E731
    return {"profile": name, "days": days, "overrides": overrides,
            "train": [d(start), d(val_start - pd.Timedelta(days=1))],
            "validation": [d(val_start), d(test_start - pd.Timedelta(days=1))],
            "test": [d(test_start), d(end)]}


def _merge(base: Dict, over: Dict) -> Dict:
    for k, v in over.items():
        base[k] = _merge(dict(base.get(k) or {}), v) if isinstance(v, dict) else v
    return base


def build_config(ws: Workspace, columns: List[str], plan: Dict[str, Any], holidays: str) -> Dict[str, Any]:
    raw = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["schema_version"] = 1
    raw["path_base"] = "workspace"
    raw["data"] = {
        "original_dir": "data/original",
        "sources_dir": "data/sources",
        "files": {"train": "train.csv", "validation": "validation.csv", "test": "test.csv"},
        "date_col": "date", "series_cols": ["store_id", "product_id"], "target": "quantity",
        "known_future": [c for c in ("price", "on_promo") if c in columns],
        # prix tiré des ventes (ticket moyen du jour) : il ne change que les jours de vente, sa valeur
        # future n'est pas connue → dernière valeur connue, au backtest comme en production
        "carried_forward": ["price"] if "price" in columns else [],
        "stock_col": "stock" if "stock" in columns else None,
        "excluded_series": [],
    }
    raw["features"]["calendar_events"] = holidays != "none"
    if holidays != "none":
        raw["features"]["holiday_country"] = holidays
    raw["paths"] = {"runs_dir": "runs", "reports_dir": "reports"}
    return _merge(raw, plan["overrides"])


def ingest(ws: Workspace, raw: pd.DataFrame, mapping: Dict[str, Optional[str]], *,
           missing_days: str = "zero", holidays: str = "FR",
           upload_name: str = "ventes.csv", upload_bytes: Optional[bytes] = None,
           upload_path: Optional[Path] = None, number_conventions: Optional[Dict[str, str]] = None,
           date_orders: Optional[Dict[str, str]] = None,
           reading: Optional[Dict[str, Any]] = None,
           mapping_spec: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Importe un historique dans l'espace et prépare l'entraînement (sans le lancer).

    `reading` : profil de lecture de la source (M03-L02), publié avec l'import dans workspace.json.
    `mapping_spec` : correspondance validée (`MappingSpec`, M03-L03), publiée dans la même transaction."""
    from src.features.calendar import supported_countries
    if holidays != "none" and holidays not in supported_countries():
        raise DataValidationError(f"Pays inconnu pour les jours fériés : {holidays}")
    df, report = normalize(raw, mapping, missing_days, number_conventions=number_conventions,
                           date_orders=date_orders)
    plan = plan_splits(pd.Timestamp(report["stats"]["start"]), pd.Timestamp(report["stats"]["end"]))
    upload_relative = Path("upload") / re.sub(r"[^\w.\-]", "_", upload_name)

    # ING-05 : tout le nouvel état est préparé dans un mini-espace isolé, validé, puis publié en une
    # transaction journalisée (src/workspace/publish.py). Une panne avant ou pendant la publication laisse
    # l'espace exactement dans son état antérieur : données, configuration, exclusions, qualité, métadonnées.
    with ImportTransaction(ws.path) as tx:
        stage = Workspace(ws.slug, tx.root)
        shutil.copyfile(ws.meta_path, stage.meta_path)       # rend les chemins relatifs au mini-espace
        up = tx.root / upload_relative
        up.parent.mkdir(parents=True, exist_ok=True)
        if upload_path is not None:
            shutil.copyfile(upload_path, up)
        elif upload_bytes is not None:
            up.write_bytes(upload_bytes)
        else:
            raw.to_csv(up, index=False)

        raw_cfg = build_config(ws, list(df.columns), plan, holidays)
        stage.config_path.write_text(yaml.safe_dump(raw_cfg, allow_unicode=True, sort_keys=False),
                                     encoding="utf-8")
        cfg = load_config(stage.config_path)
        for directory in (cfg.data.original_dir, cfg.data.sources_dir):
            directory.resolve().relative_to(tx.root.resolve())   # jamais d'écriture hors de la préparation
            directory.mkdir(parents=True, exist_ok=True)

        out = df.assign(date=df["date"].dt.strftime("%Y-%m-%d"))
        for split in ("train", "validation", "test"):
            a, b = plan[split]
            part = out[(out["date"] >= a) & (out["date"] <= b)]
            part.to_csv(cfg.data.original_dir / f"{split}.csv", index=False)
        import_sources(cfg, force=True)

        train = df[df["date"] <= pd.Timestamp(plan["train"][1])]
        train, _ = validate_frame(train, cfg, "train")
        quality = quality_report(train, cfg)
        (tx.root / "quality.json").write_text(
            json.dumps(quality, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

        stage.update_meta(mapping=mapping, missing_days=missing_days, holidays=holidays, upload=up.name,
                          plan={k: v for k, v in plan.items() if k != "overrides"}, stats=report["stats"],
                          notes=report["notes"], proposed_exclusions=quality["corrupted"],
                          proposed_unreliable=quality.get("collapsed_periods", []), reading=reading,
                          mapping_spec=mapping_spec)

        # validation complète de l'état préparé avant de toucher à l'espace
        verify_checksums(load_config(stage.config_path))
        tx.publish(["data/original", "data/sources", upload_relative.as_posix(), "pipeline.yaml",
                    "quality.json", "workspace.json"])
    return {"plan": plan, **report, "quality": quality}


def upgrade_config(ws: Workspace) -> bool:
    """Met la configuration d'un espace créé par une version antérieure au niveau actuel, avant un
    entraînement : candidats et modèles par défaut, prix tiré des ventes traité comme « reporté »
    (correction de fuite : sa valeur future trahissait les jours de vente). Données et choix de
    l'utilisateur (exclusions, périodes non fiables, pays, profil d'historique) inchangés."""
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    default = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    before = yaml.safe_dump(raw, sort_keys=True)
    raw["models"] = default["models"]
    # la règle de sélection est une méthode, pas un choix de l'entreprise : celle par défaut s'applique
    raw["selection"] = dict(default["selection"])
    d = raw["data"]
    if "carried_forward" not in d:
        d["carried_forward"] = ["price"] if "price" in (d.get("known_future") or []) else []
    if yaml.safe_dump(raw, sort_keys=True) == before:
        return False
    atomic_write_text(ws.config_path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
    return True


def set_unreliable(ws: Workspace, periods: List[Dict[str, str]]) -> None:
    """Écrit les périodes non fiables validées par l'utilisateur (cible inconnue sur ces jours)."""
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    raw["data"]["unreliable_periods"] = [dict(p) for p in periods]
    atomic_write_text(ws.config_path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))


def set_exclusions(ws: Workspace, keys: List[str], reason: str = "exclue par l'utilisateur après l'audit qualité"):
    """Écrit la quarantaine décidée par l'utilisateur dans la configuration de l'espace."""
    raw = yaml.safe_load(ws.config_path.read_text(encoding="utf-8"))
    excl = []
    for k in keys:
        store, prod = k.split(" / ", 1)
        excl.append({"store_id": store, "product_id": prod, "reason": reason})
    raw["data"]["excluded_series"] = excl
    atomic_write_text(ws.config_path, yaml.safe_dump(raw, allow_unicode=True, sort_keys=False))
