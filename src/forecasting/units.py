"""Unités et devises des séries, de l'import jusqu'aux prévisions (M04-L09, ML-32).

Source : `labels.json` de la version de données (clé `units`, écrite par `ingest` depuis L09). L'entraînement en
fige une copie dans le run (`units.json`) : une prévision utilise les unités de SON run, jamais celles d'un import
postérieur. Un run antérieur à L09, ou un import sans colonne d'unité, a des unités « inconnues » : les totaux
restent calculés mais le statut `inconnue` est publié (limite explicite, aucune réécriture rétroactive).

Règle : deux unités (ou deux devises) différentes ne sont jamais additionnées ; aucune conversion.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import pandas as pd

UNKNOWN = "inconnue"
STATUS_UNKNOWN = "inconnue"
STATUS_ONE = "unique"
STATUS_MANY = "plusieurs"
MOTIF_OLD_RUN = "unités non enregistrées pour ce modèle (entraîné avant M04-L09)"
MOTIF_NO_COLUMN = ("unités non fournies à l'import (pas de colonne d'unité, ou import antérieur à M04-L09) : les "
                   "totaux supposent que toutes les quantités sont dans la même unité")


def _unknown(motif: str) -> Dict[str, Any]:
    return {"status": STATUS_UNKNOWN, "motif": motif, "unit_column": None, "currency_column": None, "series": []}


def for_training(cfg) -> Dict[str, Any]:
    """Unités de la version de données active de l'espace (lues à côté de `pipeline.yaml`)."""
    path = Path(cfg.source_file).parent / "labels.json"
    try:
        doc = (json.loads(path.read_text(encoding="utf-8")) or {}).get("units")
    except (OSError, ValueError):
        doc = None
    if not doc or not doc.get("series"):
        return _unknown(MOTIF_NO_COLUMN)
    return {"status": "connue", "motif": None, "unit_column": doc.get("unit_column"),
            "currency_column": doc.get("currency_column"), "series": list(doc["series"])}


def for_run(run_dir: Path) -> Dict[str, Any]:
    p = Path(run_dir) / "units.json"
    if not p.exists():
        return _unknown(MOTIF_OLD_RUN)
    return json.loads(p.read_text(encoding="utf-8"))


def frame(doc: Optional[Dict[str, Any]], series_cols: Sequence[str]) -> Optional[pd.DataFrame]:
    """Une ligne par série : colonnes de série, `unit`, `currency` (None si inconnue) ; None si rien de connu."""
    if not doc or not doc.get("series"):
        return None
    series_cols = list(series_cols)
    f = pd.DataFrame(doc["series"])
    out = pd.DataFrame({series_cols[0]: f["store_id"].astype(str), series_cols[-1]: f["product_id"].astype(str)})
    has_unit = bool(doc.get("unit_column"))
    out["unit"] = f["unit"] if has_unit else None
    out["currency"] = f["currency"] if doc.get("currency_column") else None
    return out


def key_map(doc: Optional[Dict[str, Any]], series_cols: Sequence[str]) -> Optional[Dict[str, str]]:
    """Unité de chaque série, indexée par la clé de série (`join_key`) ; « inconnue » si non renseignée.

    None quand la version n'a pas de colonne d'unité (espace sans unités : comportement antérieur conservé).
    Porté par le modèle (`registry.make_model`, ML-53) pour que la validation et la production appliquent la même
    règle d'unité au repli « même produit », sans que l'unité devienne une variable du modèle."""
    f = frame(doc, series_cols)
    if f is None or not (doc or {}).get("unit_column"):
        return None
    from src.data.keys import join_key
    units = f["unit"].where(f["unit"].notna(), UNKNOWN).astype(str)
    return dict(zip(join_key(f, series_cols), units))


def unit_per_row(df: pd.DataFrame, series_cols: Sequence[str], doc: Optional[Dict[str, Any]]) -> Optional[pd.Series]:
    """Unité de chaque ligne de `df` (index conservé), « inconnue » si non renseignée ; None sans unités."""
    f = frame(doc, series_cols)
    if f is None or not (doc or {}).get("unit_column"):
        return None
    cols = list(series_cols)
    key = df[cols].astype(str).apply(tuple, axis=1)
    m = {tuple(r[c] for c in cols): r["unit"] for _, r in f.iterrows()}
    return key.map(m).fillna(UNKNOWN).rename("unit")


def attach(history: pd.DataFrame, doc: Optional[Dict[str, Any]], series_cols: Sequence[str]) -> pd.DataFrame:
    """Historique avec les colonnes `unit` / `currency` de chaque série (inchangé si unités inconnues)."""
    f = frame(doc, series_cols)
    if f is None:
        return history
    cols = list(series_cols)
    h = history.drop(columns=[c for c in ("unit", "currency") if c in history.columns])
    keys = h[cols].astype(str)
    m = keys.merge(f, on=cols, how="left")
    out = h.copy()
    for c in ("unit", "currency"):
        if m[c].notna().any():
            out[c] = m[c].fillna(UNKNOWN).to_numpy(object)
    return out


def status_of(values: pd.Series) -> Dict[str, Any]:
    """Statut d'une colonne d'unités (ou de devises) d'un jeu de prévisions."""
    v = sorted(set(values.fillna(UNKNOWN).astype(str)))
    known = [x for x in v if x != UNKNOWN]
    if not known:
        return {"status": STATUS_UNKNOWN, "values": []}
    return {"status": STATUS_MANY if len(v) > 1 else STATUS_ONE, "values": v}


def describe(doc: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Résumé publié dans `run.json` et `model_info` : statut, unités, devises, motif."""
    if not doc or not doc.get("series"):
        d = doc or _unknown(MOTIF_OLD_RUN)
        return {"status": STATUS_UNKNOWN, "units": [], "currencies": [], "motif": d.get("motif")}
    f = pd.DataFrame(doc["series"])
    u = status_of(f["unit"]) if doc.get("unit_column") else {"status": STATUS_UNKNOWN, "values": []}
    c = status_of(f["currency"]) if doc.get("currency_column") else {"status": STATUS_UNKNOWN, "values": []}
    motif = None
    if u["status"] == STATUS_MANY:
        motif = "plusieurs unités : les totaux sont publiés par unité, jamais additionnés"
    elif u["status"] == STATUS_UNKNOWN:
        motif = MOTIF_NO_COLUMN
    return {"status": u["status"], "units": u["values"], "currency_status": c["status"],
            "currencies": c["values"], "motif": motif}
