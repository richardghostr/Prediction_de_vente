"""Identifiants et empreintes canoniques (lot M03-L01).

- `new_import_id()` : identifiant d'import unique (aléatoire, horodaté) ; il nomme un *événement*.
- `canonical_fingerprint(df)` : empreinte SHA-256 du **contenu** canonique, indépendante de l'ordre des
  lignes et des colonnes et du type pandas de stockage (date texte ISO ou datetime64, entier ou décimal).
  Calcul vectorisé, colonne par colonne, sans boucle Python par ligne.
- `dataset_version_id(df, metadata)` : identifiant de version **déterministe** = contenu + métadonnées
  sémantiques du jeu (cible, unité, devise, niveaux, politique d'imputation). Même entrée + mêmes décisions
  → même identifiant (idempotence nécessaire aux lots L06-L07).
"""
from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from src.ingestion.contract import FIELD_BY_NAME, PRIMARY_KEY, DatasetMetadata, dumps, to_document

_SEMANTIC_METADATA = ("time_granularity", "entity_level", "product_level", "target_measure", "unit_of_measure",
                      "currency", "imputation_policy", "calendar_convention", "contract_name", "contract_version")
_NAN = np.float64("nan")


def new_import_id(now: Optional[datetime] = None) -> str:
    t = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"imp-{t}-{secrets.token_hex(6)}"


def _canonical(name: str, s: pd.Series) -> pd.Series:
    """Colonne → représentation canonique : float64 (mesures), texte ISO (dates), texte (le reste)."""
    is_date = pd.api.types.is_datetime64_any_dtype(s) or FIELD_BY_NAME.get(name, None) is not None \
        and FIELD_BY_NAME[name].dtype == "date"
    if is_date:
        d = s if pd.api.types.is_datetime64_any_dtype(s) else \
            pd.to_datetime(s.astype("string"), format="%Y-%m-%d", errors="coerce")
        if d.notna().sum() == s.notna().sum():          # sinon : textes non conformes, gardés tels quels
            if isinstance(d.dtype, pd.DatetimeTZDtype):
                return d.astype(str).where(d.notna(), "")
            out = np.datetime_as_string(d.to_numpy(dtype="datetime64[ns]"), unit="D")
            return pd.Series(np.where(d.isna().to_numpy(), "", out), index=s.index, dtype=object)
    if pd.api.types.is_bool_dtype(s):
        return s.astype(object).map({True: "true", False: "false"}).where(s.notna(), "")
    if pd.api.types.is_numeric_dtype(s):
        arr = s.to_numpy(dtype="float64", na_value=_NAN) + 0.0      # -0.0 → 0.0
        return pd.Series(arr, index=s.index)
    return s.astype(object).map(lambda v: v.value if hasattr(v, "value") else v).where(s.notna(), "").astype(str)


def canonical_fingerprint(df: pd.DataFrame) -> str:
    """SHA-256 hexadécimal du contenu canonique (colonnes triées par nom, lignes triées par clé puis
    contenu). Chaque colonne texte est hachée avec les longueurs de ses valeurs (aucune ambiguïté de
    séparateur) ; chaque colonne numérique par ses octets float64 (NaN normalisé)."""
    cols = sorted(map(str, df.columns))
    canon = pd.DataFrame({c: _canonical(c, df[c]) for c in cols}, index=range(len(df)))
    order = [c for c in PRIMARY_KEY if c in canon] + [c for c in cols if c not in PRIMARY_KEY]
    if order and len(canon):
        canon = canon.sort_values(order, kind="mergesort", na_position="first").reset_index(drop=True)
    h = hashlib.sha256()
    h.update(f"rows={len(canon)};cols={len(cols)}\n".encode("ascii"))
    for c in cols:
        s = canon[c]
        h.update(c.encode("utf-8") + b"\x00")
        if pd.api.types.is_float_dtype(s):
            arr = s.to_numpy(dtype="float64")
            arr = np.where(np.isnan(arr), _NAN, arr)
            h.update(b"f")
            h.update(arr.astype("<f8").tobytes())
        else:
            # longueurs en caractères + concaténation : découpage unique (UTF-8 se décode sans ambiguïté)
            h.update(b"s")
            h.update(s.str.len().to_numpy(dtype="<i8").tobytes())
            h.update("".join(s.tolist()).encode("utf-8", errors="surrogatepass"))
    return h.hexdigest()


def dataset_version_id(df: pd.DataFrame, metadata: DatasetMetadata) -> str:
    doc = to_document(metadata)
    semantic = {k: doc[k] for k in _SEMANTIC_METADATA}
    h = hashlib.sha256()
    h.update(canonical_fingerprint(df).encode("ascii"))
    h.update(dumps(semantic).encode("utf-8"))
    return "dsv-" + h.hexdigest()[:24]
