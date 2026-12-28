"""Cache disque de la reconstitution M04 utilisée par les recommandations (M05-L10-BIS, STK-23).

Le calcul des recommandations reconstitue, origine par origine, les prévisions que M04 aurait émises
(`src.forecasting.backcast`). Ce coût (≈ 30 % du calcul à 1 000 références) est le même tant que rien de ce que la
reconstitution lit n'a changé : un second calcul après un nouveau relevé de stock, une contrainte ou un réglage de
commande peut le réutiliser.

Règles :
- réutilisation **à l'identique seulement** : la clé couvre tout ce que la reconstitution lit (organisation, espace,
  version des données, run et modèle retenu, configuration `pipeline.yaml` dont la politique de cible, réglages
  `settings.yaml` dont le calendrier d'activité, la règle Z1 et les exclusions, procédure dont la cadence de
  réentraînement, origine, horizon d'étalonnage, versions du moteur et du contrat, code source du calcul, contenu
  complet du panel lu, toutes colonnes). Une seule différence : recalcul complet, motif publié. Jamais de
  réutilisation partielle : une correction historique invalide tout, une donnée postérieure à une origine ne peut
  donc jamais modifier la connaissance de cette origine par le cache ;
- les relevés, commandes, réceptions, contraintes, promotions et réglages de commande ne sont pas lus par la
  reconstitution (scénario « sans plan ») : les modifier n'invalide pas le cache ;
- stockage sans `pickle` (aucun code exécuté à la lecture) : tableaux numériques `.npz` et index JSON ; une empreinte
  SHA-256 du fichier de données est vérifiée avant usage (fichier altéré ou incomplet = recalcul) ;
- une entrée par espace, remplacée atomiquement ; aucune donnée personnelle ; supprimable sans perte (recalcul).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

DIR = "inventory/cache"
DATA = f"{DIR}/reconstitution.npz"
INDEX = f"{DIR}/reconstitution.json"
FORMAT = 1
# L10-BIS : paquets ENTIERS dont dépend la reconstitution (modèles, caractéristiques, données, évaluation,
# prévision, utilitaires) + les deux modules M05 qui la pilotent ; tout changement de code invalide le cache.
_PACKAGES = ("src/forecasting", "src/evaluation", "src/models", "src/features", "src/data", "src/utils")
_EXTRA = ("src/inventory/recommend.py", "src/inventory/recon_cache.py")
_ROOT_ = Path(__file__).resolve().parents[2]
_SOURCES = tuple(sorted(str(f.relative_to(_ROOT_)).replace("\\", "/") for d in _PACKAGES
                        for f in (_ROOT_ / d).rglob("*.py") if "__pycache__" not in f.parts)) + _EXTRA
_ROOT = Path(__file__).resolve().parents[2]
_CODE: Optional[str] = None


def code_digest() -> str:
    """Empreinte du code source du calcul (version de l'algorithme, même sans changement de numéro de version)."""
    global _CODE
    if _CODE is None:
        h = hashlib.sha256()
        for rel in _SOURCES:
            p = _ROOT / rel
            h.update(rel.encode())
            h.update(p.read_bytes() if p.exists() else b"<absent>")
        _CODE = h.hexdigest()
    return _CODE


def _file_digest(path: Optional[Path]) -> Optional[str]:
    if path is None or not Path(path).exists():
        return None
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def panel_digest(panel: pd.DataFrame) -> str:
    """Empreinte du panel lu : toutes les colonnes, tous les types, l'ordre des lignes compris."""
    h = hashlib.sha256()
    h.update(json.dumps([[str(c), str(t)] for c, t in panel.dtypes.items()]).encode())
    h.update(pd.util.hash_pandas_object(panel, index=False).to_numpy().tobytes())
    return h.hexdigest()


def key(*, organization_id: str, workspace: str, dataset_version_id: Optional[str], run_id: Optional[str],
        run: Dict[str, Any], config_path: Optional[Path], settings_path: Optional[Path], procedure: Dict[str, Any],
        origin: pd.Timestamp, h_cal: int, engine_version: Any, backcast_version: Any,
        panel: pd.DataFrame) -> Dict[str, Any]:
    comp = {"format": FORMAT, "organization_id": organization_id, "workspace": workspace,
            "dataset_version_id": dataset_version_id, "run_id": run_id,
            "run_dataset_version_id": run.get("dataset_version_id"), "selected": run.get("selected"),
            "config_sha256": _file_digest(config_path), "settings_sha256": _file_digest(settings_path),
            "procedure": procedure, "origin": str(pd.Timestamp(origin).date()), "h_cal": int(h_cal),
            "engine_version": engine_version, "backcast_version": backcast_version, "code_sha256": code_digest(),
            "panel_sha256": panel_digest(panel)}
    comp["digest"] = hashlib.sha256(json.dumps(comp, sort_keys=True, default=str).encode()).hexdigest()
    return comp


# ------------------------------------------------------------------------------------------- sérialisation
def _encode(df: pd.DataFrame, prefix: str, arrays: Dict[str, np.ndarray]) -> Optional[Dict[str, Any]]:
    """Colonnes → tableaux numériques. None si une colonne n'est pas représentable exactement (pas de cache)."""
    meta: List[Dict[str, Any]] = []
    for i, c in enumerate(df.columns):
        s = df[c]
        name = f"{prefix}{i}"
        kind = s.dtype.kind
        if kind == "M":
            if getattr(s.dt, "tz", None) is not None:
                return None
            ns = s.to_numpy().astype("datetime64[ns]").astype(np.int64)
            day = 86_400 * 10 ** 9
            if len(ns) and not s.isna().any() and (ns % day == 0).all() and \
                    np.abs(ns // day).max() < 2 ** 31:          # dates à minuit : jours entiers, valeur exacte
                arrays[name] = (ns // day).astype(np.int32)
                meta.append({"col": str(c), "kind": "days", "dtype": str(s.dtype)})
            else:
                arrays[name] = ns
                meta.append({"col": str(c), "kind": "datetime", "dtype": str(s.dtype)})
        elif kind in "iu":
            v = s.to_numpy()
            small = next((t for t in (np.int8, np.int16, np.int32) if len(v) and
                          np.iinfo(t).min <= v.min() and v.max() <= np.iinfo(t).max), None)
            arrays[name] = v.astype(small) if small is not None else v      # entier plus petit, valeur exacte
            meta.append({"col": str(c), "kind": "native", "dtype": str(s.dtype)})
        elif kind in "fb":
            arrays[name] = s.to_numpy()
            meta.append({"col": str(c), "kind": "native", "dtype": str(s.dtype)})
        elif kind == "O":
            vals = s.to_numpy(object)
            na_none = np.array([v is None for v in vals], bool)
            na_nan = np.array([isinstance(v, float) and v != v for v in vals], bool)
            ok = ~(na_none | na_nan)
            if not all(isinstance(v, str) for v in vals[ok]):
                return None
            if ok.any():
                uniq, inv = np.unique(vals[ok].astype(str), return_inverse=True)
            else:
                uniq, inv = np.array([], str), np.array([], int)
            codes = np.full(len(vals), -1, np.int32)
            codes[ok] = inv.reshape(-1)
            codes[na_nan] = -2
            arrays[name] = codes
            meta.append({"col": str(c), "kind": "text", "values": uniq.tolist()})
        else:
            return None
    return {"columns": meta, "rows": int(len(df))}


def _decode(meta: Dict[str, Any], prefix: str, arrays) -> pd.DataFrame:
    data = {}
    for i, m in enumerate(meta["columns"]):
        a = arrays[f"{prefix}{i}"]
        if m["kind"] == "days":
            data[m["col"]] = pd.Series((a.astype(np.int64) * 86_400 * 10 ** 9).astype("datetime64[ns]")).astype(
                m["dtype"]).to_numpy()
        elif m["kind"] == "datetime":
            data[m["col"]] = pd.Series(a.astype("datetime64[ns]")).astype(m["dtype"]).to_numpy()
        elif m["kind"] == "native":
            data[m["col"]] = a.astype(m["dtype"])
        else:
            pool = np.empty(len(m["values"]) + 2, dtype=object)
            pool[:len(m["values"])] = m["values"]
            pool[-1], pool[-2] = None, np.nan              # code -1 = None, -2 = NaN
            data[m["col"]] = pool[a]
        if len(data[m["col"]]) != meta["rows"]:
            raise ValueError("cache incohérent")
    return pd.DataFrame(data, columns=[m["col"] for m in meta["columns"]])


def _atomic_bytes(path: Path, blob: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(blob)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def save(ws_path: Path, k: Dict[str, Any], rows: pd.DataFrame, em: pd.DataFrame, sel: Dict[str, Any],
         binfo: Dict[str, Any]) -> bool:
    """Enregistre l'entrée (données d'abord, index ensuite : un index ne désigne jamais des données absentes)."""
    arrays: Dict[str, np.ndarray] = {}
    mr, me = _encode(rows, "r", arrays), _encode(em, "e", arrays)
    if mr is None or me is None:
        return False
    buf = io.BytesIO()
    np.savez(buf, allow_pickle=False, **arrays)
    blob = buf.getvalue()
    _atomic_bytes(Path(ws_path) / DATA, blob)
    index = {"key": k, "data_sha256": hashlib.sha256(blob).hexdigest(), "rows": mr, "emission": me,
             "selection": sel, "info": binfo, "bytes": len(blob)}
    _atomic_bytes(Path(ws_path) / INDEX, json.dumps(index, ensure_ascii=False, sort_keys=True, default=str).encode())
    return True


def load(ws_path: Path, k: Dict[str, Any]) -> Tuple[Optional[Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any],
                                                                   Dict[str, Any]]], str]:
    """(rows, em, sel, binfo) et « reutilise », ou (None, motif) : absent, cle_differente, donnees_alterees."""
    ip, dp = Path(ws_path) / INDEX, Path(ws_path) / DATA
    if not ip.exists() or not dp.exists():
        return None, "absent"
    try:
        index = json.loads(ip.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "index_illisible"
    if (index.get("key") or {}).get("digest") != k["digest"]:
        return None, "cle_differente"
    blob = dp.read_bytes()
    if hashlib.sha256(blob).hexdigest() != index.get("data_sha256"):
        return None, "donnees_alterees"
    try:
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            rows = _decode(index["rows"], "r", z)
            em = _decode(index["emission"], "e", z)
    except (ValueError, KeyError, OSError):
        return None, "donnees_illisibles"
    return (rows, em, index.get("selection") or {}, index.get("info") or {}), "reutilise"


def changed_components(ws_path: Path, k: Dict[str, Any]) -> List[str]:
    """Composantes de la clé qui diffèrent de l'entrée enregistrée (motif d'invalidation lisible)."""
    try:
        old = json.loads((Path(ws_path) / INDEX).read_text(encoding="utf-8")).get("key") or {}
    except (OSError, ValueError):
        return []
    return sorted(c for c in k if c != "digest" and old.get(c) != k.get(c))
