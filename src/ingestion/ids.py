"""Identifiants et empreintes canoniques (lot M03-L01).

- `new_import_id()` : identifiant d'import unique (aléatoire, horodaté) ; il nomme un *événement*.
- `canonical_fingerprint(df)` : empreinte SHA-256 du **contenu** canonique, indépendante de l'ordre des
  lignes et des colonnes et du type pandas de stockage (date texte ISO ou datetime64, entier ou décimal).
  Calcul vectorisé, colonne par colonne, sans boucle Python par ligne.
- `dataset_version_id(df, metadata)` : identifiant de version **déterministe** = contenu + métadonnées
  sémantiques du jeu (cible, unité, devise, niveaux, politique d'imputation). Même entrée + mêmes décisions
  → même identifiant (idempotence nécessaire aux lots L06-L07).

Formats d'empreinte (M03-L06, constat L01 sur la précision) :

- `canonical-v1` (`canonical_fingerprint_v1`) : mesures converties en float64. Deux entiers distincts au-delà
  de 2^53 (9007199254740992 et 9007199254740993) y deviennent identiques. Conservé pour relire d'éventuelles
  empreintes anciennes ; il n'identifie plus aucune version.
- `canonical-v2` (défaut, `canonical_fingerprint`) : chaque mesure est écrite par sa **valeur exacte** en texte
  décimal (entier : chiffres exacts, quelle que soit sa taille ; flottant entier : l'entier qu'il représente
  exactement ; autre flottant : écriture décimale la plus courte qui le relit à l'identique ; `Decimal` :
  forme normalisée). Deux valeurs égales mathématiquement ont la même empreinte (1 et 1.0, Decimal("1.50")
  et Decimal("1.5")) ; deux valeurs différentes jamais. Manquant = marqueur dédié, distinct de « » et de 0.
"""
from __future__ import annotations

import hashlib
import math
import secrets
from decimal import Decimal
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd

from src.ingestion.exact import factorize as exact_factorize
from src.ingestion.contract import FIELD_BY_NAME, PRIMARY_KEY, DatasetMetadata, dumps, to_document

_SEMANTIC_METADATA = ("time_granularity", "entity_level", "product_level", "target_measure", "unit_of_measure",
                      "currency", "imputation_policy", "calendar_convention", "contract_name", "contract_version")
_NAN = np.float64("nan")
FINGERPRINT_VERSION = "canonical-v2"
_MISSING = "\x00NA"                  # marqueur de valeur manquante (aucun texte valide ne l'égale)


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


def _exact_text(v) -> str:
    """Valeur numérique → texte décimal EXACT (aucune conversion avec perte)."""
    if v is None or v is pd.NA or v is pd.NaT:
        return _MISSING
    if isinstance(v, (bool, np.bool_)):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, Decimal):
        if not v.is_finite():
            return _MISSING if v.is_nan() else ("inf" if v > 0 else "-inf")
        if v == v.to_integral_value():
            return str(int(v))
        return format(v.normalize(), "f")
    f = float(v)
    if math.isnan(f):
        return _MISSING
    if math.isinf(f):
        return "inf" if f > 0 else "-inf"
    if f.is_integer():
        return str(int(f))                       # 9007199254740992.0 → « 9007199254740992 », exact
    return repr(f)                               # écriture la plus courte qui relit ce flottant à l'identique


def _exact_numbers(s: pd.Series) -> pd.Series:
    if pd.api.types.is_integer_dtype(s) and not s.isna().any():
        return pd.Series(s.to_numpy().astype(str), index=s.index, dtype=object)   # int64 : chiffres exacts
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        # M03-L08 : même écriture exacte, calculée une fois par VALEUR distincte (égalité exacte des flottants ;
        # 0.0 et -0.0, toutes les valeurs manquantes : même texte), puis redistribuée par code.
        codes, uniques = exact_factorize(s, use_na_sentinel=False)
        texts = np.array([_exact_text(v) for v in uniques], dtype=object)
        return pd.Series(texts[codes] if len(codes) else np.array([], dtype=object), index=s.index, dtype=object)
    return s.astype(object).map(_exact_text)


def _canonical_v2(name: str, s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return _exact_numbers(s)
    if s.dtype == object and len(s) and s.map(lambda v: isinstance(v, (int, float, Decimal, np.number))
                                              and not isinstance(v, bool)).all():
        return _exact_numbers(s)
    out = _canonical(name, s)
    if pd.api.types.is_float_dtype(out):           # cas résiduel : jamais en float64
        return _exact_numbers(out)
    if pd.api.types.is_datetime64_any_dtype(s):
        return out
    # le NUL d'un texte est doublé : aucun texte ne peut égaler le marqueur de valeur manquante
    return out.astype(str).str.replace("\x00", "\x00\x00", regex=False).where(s.notna(), _MISSING)


HASH_CHUNK_ROWS = 65_536


def _canonical_codes(name: str, s: pd.Series) -> "tuple[np.ndarray, np.ndarray]":
    """Colonne → (codes, textes canoniques distincts TRIÉS) : texte de la ligne i = textes[codes[i]]. L'ordre
    des codes est l'ordre des textes (comparaison Python, comme `sort_values`)."""
    text = _canonical_v2(name, s).astype(str)
    codes, uniques = exact_factorize(text, sort=True)
    return codes.astype(np.int64, copy=False), np.asarray(uniques, dtype=object)


def canonical_fingerprint(df: pd.DataFrame) -> str:
    """Empreinte `canonical-v2` (défaut) : SHA-256 du contenu canonique EXACT, indépendante de l'ordre des
    lignes et des colonnes et du type de stockage, sans aucune conversion numérique avec perte.

    M03-L08 (ING-16) : mêmes octets hachés, dans le même ordre, qu'avec la table canonique entière (référence
    conservée dans les tests) ; mais chaque colonne est réduite à des codes entiers et à ses textes distincts,
    le tri est stable sur les codes (`lexsort`, équivalent du tri fusion multi-colonnes) et le texte est haché
    par blocs : plus de table de chaînes complète ni de chaîne unique de toute une colonne en mémoire."""
    cols = sorted(map(str, df.columns))
    n = len(df)
    encoded = {c: _canonical_codes(c, df[c]) for c in cols}
    order = [c for c in PRIMARY_KEY if c in encoded] + [c for c in cols if c not in PRIMARY_KEY]
    perm = np.lexsort([encoded[c][0] for c in reversed(order)]) if order and n else np.arange(n)
    h = hashlib.sha256()
    h.update(f"{FINGERPRINT_VERSION};rows={n};cols={len(cols)}\n".encode("ascii"))
    for c in cols:
        codes, texts = encoded.pop(c)
        ordered = codes[perm]
        del codes
        lengths = np.fromiter((len(t) for t in texts), dtype=np.int64, count=len(texts))
        h.update(c.encode("utf-8") + b"\x00s")
        h.update((lengths[ordered] if n else np.array([], dtype=np.int64)).astype("<i8").tobytes())
        for start in range(0, n, HASH_CHUNK_ROWS):
            chunk = texts[ordered[start:start + HASH_CHUNK_ROWS]]
            h.update("".join(chunk.tolist()).encode("utf-8", errors="surrogatepass"))
    return h.hexdigest()


def canonical_fingerprint_v1(df: pd.DataFrame) -> str:
    """Format `canonical-v1` (L01), conservé pour compatibilité : mesures en float64, donc AVEC PERTE au-delà
    de 2^53. Ne sert plus à identifier une version. SHA-256 hexadécimal du contenu canonique (colonnes triées
    par nom, lignes triées par clé puis contenu). Chaque colonne texte est hachée avec les longueurs de ses
    valeurs (aucune ambiguïté de séparateur) ; chaque colonne numérique par ses octets float64."""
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
