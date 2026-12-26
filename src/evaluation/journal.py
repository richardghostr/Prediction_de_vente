"""Journal des prévisions ÉMISES (M04-L13, ML-50).

Le suivi historique (`tracking.track`) rejoue le modèle en service sur le panel ACTUEL : une vente corrigée
après coup change la « prévision passée ». Le journal conserve au contraire ce qui a réellement été montré
ou exporté, au moment où le service l'a calculé, et ne le réécrit jamais.

Une émission = (run, version de données, origine, horizon, scénario). Elle est écrite une seule fois, de façon
atomique, dans `<run>/journal/<issue_id>.csv` (lignes) et `<issue_id>.json` (métadonnées). Une émission déjà
écrite n'est jamais modifiée : une correction des données produit une NOUVELLE émission (autre version).

Réels : à la première évaluation où un réel est connu, il est figé comme « réel initial » (avec la version de
données qui l'a fourni) dans `<issue_id>.actuals.csv`. Une valeur différente lue plus tard est publiée comme
« réel corrigé », à côté, jamais à la place. Les indicateurs du journal sont calculés sur les réels INITIAUX ;
ceux sur les réels corrigés sont publiés à part, avec le nombre de lignes corrigées.

Aucune information postérieure à l'émission n'entre dans la prévision journalisée : elle est copiée telle
quelle depuis le calcul du service. Aucun réentraînement n'est déclenché d'ici.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCHEMA = 1
DIRNAME = "journal"
SANS_PLAN = "sans_plan"
INTERVAL_COLS = ("mediane", "bas_80", "haut_80", "bas_95", "haut_95")
_REQUIRED = ("issue_id", "origin", "issued_at", "date_col", "series_cols", "scenario", "dataset_version_id", "model")


def issue_id(run_id: str, dataset_version_id: Optional[str], origin: str, horizon: int, scenario: str) -> str:
    raw = "|".join([str(run_id), str(dataset_version_id or "non_versionne"), str(origin), str(int(horizon)),
                    str(scenario)])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def _atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def journal_dir(run_dir: Path) -> Path:
    return Path(run_dir) / DIRNAME


def record(run_dir: Path, per: pd.DataFrame, *, run: Dict[str, Any], info: Dict[str, Any], date_col: str,
           series_cols: Sequence[str], horizon: int, dataset_version_id: Optional[str], dataset_status: str,
           scenario: str = SANS_PLAN, quantiles: Optional[Dict[float, np.ndarray]] = None,
           issued_at: Optional[str] = None) -> Dict[str, Any]:
    """Enregistre une émission si elle n'existe pas déjà ; ne réécrit jamais une émission existante.

    `per` : prévision par série et par jour telle que le service la publie (colonne `pred`, `h`).
    `quantiles` : niveaux étalonnés alignés sur `per` (absents = NaN, jamais 0).
    """
    origin = str(info.get("origin"))
    iid = issue_id(run["run_id"], dataset_version_id, origin, horizon, scenario)
    d = journal_dir(run_dir)
    meta_path = d / f"{iid}.json"
    if meta_path.exists():
        return {"issue_id": iid, "written": False}
    d.mkdir(parents=True, exist_ok=True)
    cols = [date_col, *series_cols, "h", "pred"]
    rows = per[cols + [c for c in ("unit", "fallback_method") if c in per.columns]].copy()
    rows[date_col] = pd.to_datetime(rows[date_col]).dt.strftime("%Y-%m-%d")
    q = quantiles or {}
    for name, a in zip(INTERVAL_COLS, (0.5, 0.1, 0.9, 0.025, 0.975)):
        v = q.get(a)
        rows[name] = np.asarray(v, float) if v is not None else np.nan
    meta = {
        "schema": SCHEMA, "issue_id": iid,
        "issued_at": issued_at or datetime.datetime.now().isoformat(timespec="seconds"),
        "origin": origin, "horizon": int(horizon), "scenario": scenario,
        "run_id": run["run_id"], "model": run.get("selected"),
        "trained_through": info.get("trained_through"),
        "dataset_version_id": dataset_version_id, "dataset_status": dataset_status,
        "evaluated_horizon": info.get("evaluated_horizon"),
        "abstained_series": list(info.get("abstained_series") or []),
        "units": (info.get("units") or {}).get("status"),
        "n_rows": int(len(rows)), "date_col": date_col, "series_cols": list(series_cols),
        "intervals": "étalonnés (validation)" if any(q.get(a) is not None for a in (0.1, 0.9)) else "non étalonnés",
    }
    # lignes d'abord, métadonnées ensuite : une émission sans métadonnées n'existe pas
    tmp_rows = d / f"{iid}.csv"
    _atomic_text(tmp_rows, rows.to_csv(index=False))
    _atomic_text(meta_path, json.dumps(meta, ensure_ascii=False, indent=1, allow_nan=False))
    return {"issue_id": iid, "written": True}


def scan(run_dir: Path) -> Tuple[List[Dict[str, Any]], int]:
    """Émissions lisibles, triées, et nombre de métadonnées illisibles (M04-L14, ML-52).

    Illisible = JSON invalide (écriture tronquée, disque), schéma inconnu, champs obligatoires absents ou lignes
    absentes. Une telle émission n'est jamais interprétée : elle est comptée, et la semaine retombe en rejeu.
    Les temporaires (`*.json.<pid>.tmp`) ne sont pas des métadonnées.
    """
    d = journal_dir(run_dir)
    if not d.exists():
        return [], 0
    out, bad = [], 0
    for p in sorted(d.glob("*.json")):
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
            ok = (isinstance(m, dict) and m.get("schema") == SCHEMA and all(k in m for k in _REQUIRED)
                  and m["issue_id"] == p.stem and (d / f"{m['issue_id']}.csv").exists())
        except (OSError, ValueError):
            ok = False
        if ok:
            out.append(m)
        else:
            bad += 1
    return sorted(out, key=lambda m: (m["origin"], m["issued_at"], m["issue_id"])), bad


def issues(run_dir: Path) -> List[Dict[str, Any]]:
    return scan(run_dir)[0]


def load_rows(run_dir: Path, meta: Dict[str, Any]) -> pd.DataFrame:
    rows = pd.read_csv(journal_dir(run_dir) / f"{meta['issue_id']}.csv",
                       dtype={c: str for c in meta["series_cols"]})
    rows[meta["date_col"]] = pd.to_datetime(rows[meta["date_col"]])
    return rows


def actuals(run_dir: Path, meta: Dict[str, Any], history: pd.DataFrame, target: str,
            dataset_version_id: Optional[str]) -> pd.DataFrame:
    """Réels des lignes journalisées : initial (figé à la première lecture) et actuel (peut être corrigé).

    Renvoie une ligne par ligne journalisée : `y_initial`, `version_initial`, `y_current`, `corrected`.
    Un réel inconnu (jour absent ou NaN) reste NaN : jamais 0.
    """
    D, S = meta["date_col"], meta["series_cols"]
    rows = load_rows(run_dir, meta)
    h = history[[D, *S, target]].copy()
    h[D] = pd.to_datetime(h[D])
    for c in S:
        h[c] = h[c].astype(str)
    h = h.groupby([D, *S], as_index=False)[target].sum(min_count=1)
    cur = rows.merge(h.rename(columns={target: "y_current"}), on=[D, *S], how="left")
    path = journal_dir(run_dir) / f"{meta['issue_id']}.actuals.csv"
    if path.exists():
        init = pd.read_csv(path, dtype={c: str for c in S})
        init[D] = pd.to_datetime(init[D])
    else:
        init = pd.DataFrame(columns=[D, *S, "y_initial", "version_initial"])
    cur = cur.merge(init, on=[D, *S], how="left")
    new = cur["y_initial"].isna() & cur["y_current"].notna()
    if new.any():
        add = cur.loc[new, [D, *S, "y_current"]].rename(columns={"y_current": "y_initial"})
        add["version_initial"] = dataset_version_id or "non_versionne"
        merged = pd.concat([init, add], ignore_index=True) if len(init) else add.reset_index(drop=True)
        out = merged.assign(**{D: pd.to_datetime(merged[D]).dt.strftime("%Y-%m-%d")})
        _atomic_text(path, out.to_csv(index=False))
        cur.loc[new, "y_initial"] = cur.loc[new, "y_current"]
        cur.loc[new, "version_initial"] = add["version_initial"].to_numpy()
    yi, yc = cur["y_initial"].astype(float), cur["y_current"].astype(float)
    cur["corrected"] = yi.notna() & ~np.isclose(yi.fillna(0), yc.fillna(np.inf), rtol=0, atol=1e-9)
    return cur
