"""Moteur différentiel d'ingestion (M03-L07-B).

Compare la version de données ACTIVE (« parent ») avec les nouvelles ventes normalisées d'un dépôt, jour par
jour, magasin par magasin, produit par produit — jamais sur des agrégats globaux : deux jeux peuvent avoir le
même total et des ventes différentes.

Clé d'un fait : (magasin, produit, jour). La table normalisée n'a qu'une ligne par clé (les lignes d'un même
jour sont additionnées à la normalisation : deux transactions identiques et légitimes comptent deux fois, leur
multiplicité est déjà dans la quantité du jour). Valeurs comparées, écrites EXACTEMENT (`ids._canonical_v2`) :
quantité, retours, statut du jour (un zéro écrit n'est pas un jour inconnu), promotion, stock, et le prix
OBSERVÉ (un prix reporté depuis un jour précédent n'est pas un fait du fichier).

Classes d'une clé :
- `added` : absente de la version active ;
- `identical` : présente, mêmes valeurs ;
- `changed` : présente, au moins une valeur différente (dont `completed` : jour inconnu qui devient connu) ;
- `parent_only` : présente dans la version active seulement.

Modes (application pure, sur des DataFrames ; la publication reste dans `src/workspace/ingest.py`) :
- `append` : ajoute les clés nouvelles ; refusé si une clé commune diffère ;
- `correction` : remplace la PORTÉE déclarée (période × magasins, et séries du fichier ou toutes les séries de
  ces magasins) par le contenu du fichier ; rien hors de la portée ne change (vérifié : `check_outside`) ;
- `replace` : le fichier devient le jeu actif (l'ancienne version reste restaurable).

Empreintes par série et par mois (`series_month_fingerprints`) : SHA-256 des faits exacts de chaque série,
mois par mois ; elles démontrent qu'une correction laisse intactes les parties qu'elle ne vise pas.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from src.ingestion.exact import factorize as exact_factorize
from src.ingestion.ids import _canonical_v2

KEYS = ["store_id", "product_id", "date"]
SERIES = ["store_id", "product_id"]
VALUE_COLUMNS = ("quantity", "quantity_returned", "day_status", "on_promo", "stock", "price_observed")
ORDER = ["date", "store_id", "product_id", "quantity", "quantity_returned", "price", "price_source",
         "on_promo", "stock", "day_status"]
NUMERIC = ("quantity", "quantity_returned", "price", "on_promo", "stock")
TEXT = ("store_id", "product_id", "day_status", "price_source")
OBSERVED_PRICE = "observed"
CARRIED_PRICE = "carried_forward"
UNKNOWN_PRICE = "unknown"
UNKNOWN_DAY = "unknown"
IMPUTED_DAY = "imputed"
MODES = ("append", "correction", "replace")
SERIES_SCOPES = ("series", "stores")
DELTA_SCHEMA = "horizon.import-delta/1.0"
MAX_LISTED = 50


class DeltaError(ValueError):
    """Mode impossible ou portée invalide : `code` stable, message compréhensible."""

    def __init__(self, code: str, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}


# --------------------------------------------------------------------------- lecture et faits exacts
def _exact_float(text: pd.Series) -> pd.Series:
    """Texte d'une mesure → float64 EXACT (UX-60, M06-L08, D-M06-82).

    `pd.to_numeric` (analyseur C de pandas) relisait environ 14 % des flottants longs écrits par pandas à 1 ulp
    près : un ajout pur paraissait « modifier » des valeurs inchangées, et `apply` recopiait ces valeurs décalées
    dans la version suivante. La validation reste celle de `to_numeric` (mêmes textes acceptés, mêmes refus) ;
    la valeur retenue est celle de l'analyse correctement arrondie de Python (`float`), identique à
    `read_csv(float_precision="round_trip")` (`analytics.sales.read_table`)."""
    s = text.replace("", np.nan)
    checked = pd.to_numeric(s, errors="raise")                         # refus inchangés (aucune valeur nouvelle)
    exact = s.astype("float64")
    # garde-fou : un texte accepté ne change jamais de nature (manquant / fini / infini) entre les deux lectures
    a, b = checked.astype("float64").to_numpy(), exact.to_numpy()
    if not np.array_equal(np.isnan(a), np.isnan(b)) or not np.array_equal(np.isinf(a), np.isinf(b)):
        raise ValueError("lecture numérique incohérente entre l'analyse pandas et l'analyse exacte")
    return exact


def read_sales_csv(data: bytes) -> pd.DataFrame:
    """Table normalisée d'une version (CSV) → DataFrame typé, identifiants laissés TELS QUELS (« 00123 »,
    « NA » restent des textes), mesures exactes (les flottants écrits par pandas se relisent à l'identique)."""
    import io
    df = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False, na_values=[], encoding="utf-8")
    for c in NUMERIC:
        if c in df:
            df[c] = _exact_float(df[c])
    for c in ("day_status", "price_source"):
        if c in df:
            df[c] = df[c].replace("", np.nan)
    df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d")
    return df


def _date_text(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.dt.strftime("%Y-%m-%d")
    return s.astype(str).str[:10]


def facts(df: pd.DataFrame) -> pd.DataFrame:
    """Faits comparables : clés en texte, valeurs en écriture canonique exacte (manquant = marqueur dédié)."""
    out = pd.DataFrame({"store_id": df["store_id"].astype(str).to_numpy(),
                        "product_id": df["product_id"].astype(str).to_numpy(),
                        "date": _date_text(df["date"]).to_numpy()})
    for c in VALUE_COLUMNS:
        if c == "price_observed":
            if "price" not in df:
                continue
            src = df["price"].where(df.get("price_source", pd.Series(OBSERVED_PRICE, index=df.index))
                                    .eq(OBSERVED_PRICE))
        elif c in df:
            src = df[c]
        else:
            continue
        out[c] = _canonical_v2(c, src.reset_index(drop=True)).to_numpy()
    return out


def _row_digests(f: pd.DataFrame) -> pd.Series:
    cols = [c for c in f.columns if c not in ("store_id", "product_id")]
    joined = f[cols[0]].astype(str)
    for c in cols[1:]:
        joined = joined + "\x1f" + f[c].astype(str)
    return joined.map(lambda t: hashlib.sha256(t.encode("utf-8", "surrogatepass")).hexdigest())


FINGERPRINT_CHUNK_ROWS = 100_000


def _series_chunks(df: pd.DataFrame, rows: int) -> Iterable[np.ndarray]:
    """Positions des lignes, par paquets de séries COMPLÈTES d'environ `rows` lignes (ordre d'origine conservé
    dans chaque paquet). Une série n'est jamais coupée : ses empreintes ne dépendent que d'elle."""
    groups = pd.DataFrame({"s": df["store_id"].astype(str).to_numpy(), "p": df["product_id"].astype(str).to_numpy()}) \
        .groupby(["s", "p"], sort=False).indices
    batch: List[np.ndarray] = []
    size = 0
    for positions in groups.values():
        batch.append(positions)
        size += len(positions)
        if size >= rows:
            yield np.sort(np.concatenate(batch))
            batch, size = [], 0
    if batch:
        yield np.sort(np.concatenate(batch))


def series_month_fingerprints(df: pd.DataFrame, *, chunk_rows: int = FINGERPRINT_CHUNK_ROWS
                              ) -> Dict[str, Dict[str, str]]:
    """{"magasin\\x1fproduit": {"AAAA-MM": sha256}} : faits exacts de chaque série, mois par mois.

    M03-L08 (ING-16) : calcul par paquets de séries entières (mémoire bornée par `chunk_rows`) ; résultat
    identique au calcul sur la table entière, puisque chaque empreinte ne dépend que des faits de sa série."""
    if df is None or not len(df):
        return {}
    if len(df) <= chunk_rows:
        return _series_month_fingerprints(df)
    out: Dict[str, Dict[str, str]] = {}
    for positions in _series_chunks(df, chunk_rows):
        out.update(_series_month_fingerprints(df.iloc[positions]))
    return out


def _series_month_fingerprints(df: pd.DataFrame) -> Dict[str, Dict[str, str]]:
    f = facts(df).sort_values(KEYS, kind="mergesort").reset_index(drop=True)
    columns = "|".join(c for c in f.columns if c not in ("store_id", "product_id"))
    f["_d"] = _row_digests(f)
    f["_m"] = f["date"].str[:7]
    out: Dict[str, Dict[str, str]] = {}
    for (s, p, m), g in f.groupby(["store_id", "product_id", "_m"], sort=True):
        h = hashlib.sha256(columns.encode("utf-8"))
        h.update("".join(g["_d"].tolist()).encode("ascii"))
        out.setdefault(f"{s}\x1f{p}", {})[m] = h.hexdigest()
    return out


# --------------------------------------------------------------------------- comparaison
@dataclass
class Delta:
    """Comparaison d'un dépôt avec la version active (aucune donnée nominative au-delà des identifiants)."""
    merged: pd.DataFrame = field(repr=False)
    new_columns: List[str]
    parent_columns: List[str]
    deposit_range: Tuple[Optional[str], Optional[str]]
    parent_range: Tuple[Optional[str], Optional[str]]
    # M03-L08 : partitions (série × mois) jugées SANS jointure détaillée — nouvelles, disparues ou d'empreinte
    # identique — résumées par leurs effectifs ; `merged` ne contient plus que les partitions qui diffèrent.
    partitions: Optional[pd.DataFrame] = field(default=None, repr=False)
    deposit_series: Set[Tuple[str, str]] = field(default_factory=set, repr=False)
    parent_series: Set[Tuple[str, str]] = field(default_factory=set, repr=False)

    def mask(self, cls: str) -> pd.Series:
        return self.merged["_class"].eq(cls)

    @property
    def counts(self) -> Dict[str, int]:
        c = self.merged["_class"].value_counts()
        out = {k: int(c.get(k, 0)) for k in ("added", "identical", "changed", "parent_only")}
        if self.partitions is not None and len(self.partitions):
            for k in ("added", "identical", "parent_only"):
                out[k] += int(self.partitions[k].sum())
        return out

    @property
    def completed(self) -> int:
        return int(self.merged["_completed"].sum())

    @property
    def unrelated(self) -> bool:
        """Dépôt sans AUCUNE série (magasin × produit) commune avec la version active, sur une période qui la
        recouvre : nouveaux magasins/produits à ajouter, ou identifiants renommés (l'ajout dédoublerait alors
        l'historique sous deux clés). Indécidable sans l'utilisateur."""
        n = self.counts
        if not n["parent_only"] or not n["added"]:
            return False
        (a, b), (c, d) = self.deposit_range, self.parent_range
        if a is None or c is None or a > d or c > b:
            return False
        return not self.deposit_series & self.parent_series

    @property
    def proposal(self) -> str:
        """`unchanged` (rien de nouveau), `append` (seulement des ajouts), `decision` (des ventes déjà
        présentes diffèrent : correction ou remplacement, à choisir explicitement) ou `identify` (aucune série
        commune sur une période qui se recouvre : ajout de nouvelles références ou remplacement, à choisir)."""
        n = self.counts
        if n["changed"]:
            return "decision"
        if self.unrelated:
            return "identify"
        return "append" if n["added"] else "unchanged"


def _text_of_dates(s: pd.Series) -> np.ndarray:
    """Dates → texte AAAA-MM-JJ, calculé une fois par date distincte (même résultat que `_date_text`)."""
    codes, uniques = exact_factorize(s, use_na_sentinel=False)
    texts = _date_text(pd.Series(uniques)).to_numpy(dtype=object)
    return texts[codes] if len(codes) else np.array([], dtype=object)


def keys_frame(df: pd.DataFrame) -> pd.DataFrame:
    """(magasin, produit, jour) en texte exact, comme dans `facts`, sans calculer les valeurs."""
    return pd.DataFrame({"store_id": df["store_id"].astype(str).to_numpy(),
                         "product_id": df["product_id"].astype(str).to_numpy(),
                         "date": _text_of_dates(df["date"])}, index=df.index)


def _series_set(k: pd.DataFrame) -> Set[Tuple[str, str]]:
    return set(map(tuple, k[SERIES].drop_duplicates().to_numpy().tolist()))


def _range(k: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    return (str(k["date"].min()), str(k["date"].max())) if len(k) else (None, None)


def _duplicate_keys() -> DeltaError:
    return DeltaError("duplicate_keys", "Plusieurs lignes pour le même jour, magasin et produit : la table "
                                        "normalisée devait n'en avoir qu'une.")


def compare(parent: Optional[pd.DataFrame], new: pd.DataFrame, *, identical: bool = False) -> Delta:
    """Compare clé par clé, en ne joignant que les partitions (série × mois) qui l'exigent (M03-L08-D).

    1. partitions du dépôt et de la version active ; 2. une partition présente d'un seul côté est entièrement
    « ajoutée » ou « absente du dépôt » ; 3. une partition commune est comparée par son empreinte exacte
    (`series_month_fingerprints`, recalculée ici depuis les tables, jamais lue d'un manifeste) : empreintes
    égales = mêmes jours, mêmes valeurs, donc « identique » ; 4. seules les partitions qui diffèrent passent
    par la jointure détaillée (`compare_full`). Classes, effectifs et résumé identiques à `compare_full`.

    `identical=True` : réservé à l'appelant qui a établi que les deux tables ont la même empreinte canonique
    (celle du dépôt recalculée, celle de la version active enregistrée par Horizon dans son manifeste vérifié,
    jamais une empreinte fournie par le client) ; toutes les partitions communes sont alors « identiques » sans
    calcul d'empreinte série × mois. Les clés, partitions, séries et périodes restent lues des tables."""
    kn = keys_frame(new)
    if kn.duplicated(KEYS).any():
        raise _duplicate_keys()
    if parent is None or not len(parent):
        delta = compare_full(parent, new.iloc[0:0])
        kn["_month"] = kn["date"].str[:7]
        part = kn.groupby(SERIES + ["_month"], sort=False).size().rename("added").reset_index()
        part["identical"] = part["parent_only"] = 0
        delta.partitions, delta.deposit_series = part, _series_set(kn)
        delta.deposit_range, delta.new_columns = _range(kn), sorted(set(new.columns))
        return delta
    kp = keys_frame(parent)
    if kp.duplicated(KEYS).any():
        raise _duplicate_keys()
    kn["_month"] = kn["date"].str[:7]
    kp["_month"] = kp["date"].str[:7]
    part_cols = SERIES + ["_month"]
    gn = kn.groupby(part_cols, sort=False).size()
    go = kp.groupby(part_cols, sort=False).size()
    common = gn.index.intersection(go.index)
    in_n = pd.MultiIndex.from_frame(kn[part_cols]).isin(common)
    in_o = pd.MultiIndex.from_frame(kp[part_cols]).isin(common)
    if identical:
        same = list(common)
    else:
        fpn = series_month_fingerprints(new[in_n]) if in_n.any() else {}
        fpo = series_month_fingerprints(parent[in_o]) if in_o.any() else {}
        same = [key for key in common
                if fpn.get(f"{key[0]}\x1f{key[1]}", {}).get(key[2]) == fpo.get(f"{key[0]}\x1f{key[1]}", {}).get(key[2])]
    differ = common.difference(pd.MultiIndex.from_tuples(same, names=part_cols)) if same else common
    detail_n = pd.MultiIndex.from_frame(kn[part_cols]).isin(differ)
    detail_o = pd.MultiIndex.from_frame(kp[part_cols]).isin(differ)
    delta = compare_full(parent[detail_o], new[detail_n])
    rows = []
    only_new = gn[~gn.index.isin(common)]
    only_old = go[~go.index.isin(common)]
    identical = gn[gn.index.isin(pd.MultiIndex.from_tuples(same, names=part_cols))] if same else gn.iloc[0:0]
    for counts, column in ((only_new, "added"), (identical, "identical"), (only_old, "parent_only")):
        if len(counts):
            frame = counts.rename(column).reset_index()
            rows.append(frame)
    part = pd.concat(rows, ignore_index=True).fillna(0) if rows else \
        pd.DataFrame(columns=part_cols + ["added", "identical", "parent_only"])
    for column in ("added", "identical", "parent_only"):
        part[column] = part[column].astype("int64") if column in part else 0
    delta.partitions = part
    delta.deposit_series, delta.parent_series = _series_set(kn), _series_set(kp)
    delta.deposit_range, delta.parent_range = _range(kn), _range(kp)
    delta.new_columns, delta.parent_columns = sorted(set(new.columns)), sorted(set(parent.columns))
    return delta


def compare_full(parent: Optional[pd.DataFrame], new: pd.DataFrame) -> Delta:
    """Comparaison clé par clé par jointure externe complète (référence ; utilisée par `compare` sur les seules
    partitions qui diffèrent). `parent` None : premier import (tout est ajouté)."""
    fn = facts(new)
    if parent is None or not len(parent):
        fp = fn.iloc[0:0].copy()
    else:
        fp = facts(parent)
    if fn.duplicated(KEYS).any() or (len(fp) and fp.duplicated(KEYS).any()):
        raise DeltaError("duplicate_keys", "Plusieurs lignes pour le même jour, magasin et produit : la table "
                                           "normalisée devait n'en avoir qu'une.")
    values = [c for c in VALUE_COLUMNS if c in fn.columns or c in fp.columns]
    m = fp.merge(fn, on=KEYS, how="outer", suffixes=("_old", "_new"), indicator=True)
    from src.ingestion.ids import _MISSING
    diff = pd.Series(False, index=m.index)
    changed_cols: Dict[str, pd.Series] = {}
    for c in values:
        old = m[f"{c}_old"] if f"{c}_old" in m else pd.Series(_MISSING, index=m.index)
        nw = m[f"{c}_new"] if f"{c}_new" in m else pd.Series(_MISSING, index=m.index)
        both = m["_merge"].eq("both")
        d = both & (old.fillna(_MISSING).astype(str) != nw.fillna(_MISSING).astype(str))
        changed_cols[c] = d
        diff |= d
    cls = np.select([m["_merge"].eq("right_only"), m["_merge"].eq("left_only"), diff],
                    ["added", "parent_only", "changed"], default="identical")
    m["_class"] = cls
    old_status = m["day_status_old"] if "day_status_old" in m else pd.Series("", index=m.index)
    new_status = m["day_status_new"] if "day_status_new" in m else pd.Series("", index=m.index)
    m["_completed"] = m["_class"].eq("changed") & old_status.isin([UNKNOWN_DAY, IMPUTED_DAY]) \
        & ~new_status.isin([UNKNOWN_DAY, IMPUTED_DAY])
    for c, d in changed_cols.items():
        m[f"_chg_{c}"] = d
    m["_month"] = m["date"].str[:7]

    def rng(f: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
        return (str(f["date"].min()), str(f["date"].max())) if len(f) else (None, None)
    return Delta(merged=m, new_columns=sorted(set(new.columns)), parent_columns=sorted(set(parent.columns))
                 if parent is not None else [], deposit_range=rng(fn), parent_range=rng(fp),
                 partitions=None, deposit_series=_series_set(fn), parent_series=_series_set(fp))


def _num(text: Any) -> Optional[float]:
    try:
        v = float(text)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def summary(delta: Delta, *, labels: Optional[Dict[str, Dict[str, str]]] = None) -> Dict[str, Any]:
    """Résumé lisible et strictement JSON : périodes, séries, références, quantités avant/après par mois et par
    magasin, attributs modifiés. Listes bornées (`MAX_LISTED`)."""
    m = delta.merged
    per_month: Dict[str, List[Any]] = {}
    for month, g in m.groupby("_month", sort=True):
        c = g["_class"].value_counts()
        q_old = g.loc[g["_class"].eq("changed"), "quantity_old"].map(_num).dropna().sum() \
            if "quantity_old" in g else 0.0
        q_new = g.loc[g["_class"].eq("changed"), "quantity_new"].map(_num).dropna().sum() \
            if "quantity_new" in g else 0.0
        per_month[month] = [int(c.get(k, 0)) for k in ("added", "identical", "changed", "parent_only")] \
            + [q_old, q_new]
    if delta.partitions is not None and len(delta.partitions):     # partitions jugées sans jointure
        sums = delta.partitions.groupby("_month", sort=True)[["added", "identical", "parent_only"]].sum()
        for month, row in sums.iterrows():
            entry = per_month.setdefault(month, [0, 0, 0, 0, 0.0, 0.0])
            entry[0] += int(row["added"])
            entry[1] += int(row["identical"])
            entry[3] += int(row["parent_only"])
    months: List[Dict[str, Any]] = []
    for month in sorted(per_month):
        added, same, changed, only, q_old, q_new = per_month[month]
        if added + same + changed == 0:
            continue                                     # mois que le fichier ne touche pas
        status = ("new" if added and not (same or changed or only) else
                  "corrected" if changed else
                  "identical" if not added else "overlapping")
        months.append({"month": month, "status": status, "added": added, "identical": same, "changed": changed,
                       "quantity_before": round(float(q_old), 6), "quantity_after": round(float(q_new), 6)})
    new_series, old_series = set(delta.deposit_series), set(delta.parent_series)
    stores_new = {s for s, _ in new_series} - {s for s, _ in old_series}
    products_new = {p for _, p in new_series} - {p for _, p in old_series}
    changed = m[m["_class"].eq("changed")]
    by_store = []
    if len(changed):
        g = changed.assign(_qo=changed["quantity_old"].map(_num) if "quantity_old" in changed else np.nan,
                           _qn=changed["quantity_new"].map(_num) if "quantity_new" in changed else np.nan)
        for (store, month), x in g.groupby(["store_id", "_month"], sort=True):
            by_store.append({"store_id": store, "month": month, "days": int(len(x)),
                             "products": int(x["product_id"].nunique()),
                             "quantity_before": round(float(x["_qo"].dropna().sum()), 6),
                             "quantity_after": round(float(x["_qn"].dropna().sum()), 6)})
    attributes = {c[5:]: int(m[c].sum()) for c in m.columns if c.startswith("_chg_") and int(m[c].sum())}
    labels = labels or {}
    lp = (labels.get("products") or {})
    ls = (labels.get("stores") or {})

    def show(items: Iterable[Tuple[str, str]]) -> List[Dict[str, str]]:
        out = []
        for s, p in sorted(items)[:MAX_LISTED]:
            out.append({"store_id": s, "product_id": p, "store_label": ls.get(s), "product_label": lp.get(p)})
        return out
    removed_cols = sorted(set(delta.parent_columns) - set(delta.new_columns) - {"price_source"})
    added_cols = sorted(set(delta.new_columns) - set(delta.parent_columns) - {"price_source"}) \
        if delta.parent_columns else []
    return {
        "schema": DELTA_SCHEMA,
        "counts": {**delta.counts, "completed": delta.completed},
        "proposal": delta.proposal,
        "deposit_period": list(delta.deposit_range), "active_period": list(delta.parent_range),
        "months": months[-120:],
        "series": {"in_deposit": len(new_series), "new": len(new_series - old_series),
                   "absent_from_deposit": len(old_series - new_series),
                   "new_list": show(new_series - old_series),
                   "absent_list": show(old_series - new_series)},
        "references": {"new_stores": sorted(stores_new)[:MAX_LISTED],
                       "new_products": sorted(products_new)[:MAX_LISTED]},
        "changes_by_store_month": by_store[:MAX_LISTED * 4],
        "attributes_changed": attributes,
        "columns": {"added": added_cols, "removed": removed_cols},
    }


# --------------------------------------------------------------------------- application d'un mode
@dataclass
class Scope:
    """Portée d'une correction : période [start, end] (jours inclus), magasins visés, et séries visées :
    `series` = seulement les séries présentes dans le fichier ; `stores` = toutes les séries de ces magasins
    (une série de ces magasins absente du fichier perd ses ventes sur la période : « supprimées »)."""
    start: str
    end: str
    stores: List[str]
    series_scope: str = "series"

    def to_dict(self) -> Dict[str, Any]:
        return {"start": self.start, "end": self.end, "stores": list(self.stores), "series_scope": self.series_scope}


def default_scope(new: pd.DataFrame) -> Scope:
    """Portée proposée : période du fichier, magasins du fichier, séries du fichier. Un magasin absent du
    fichier n'est jamais visé (sa correction ne peut pas venir d'un fichier qui ne le contient pas)."""
    dates = _date_text(new["date"])
    return Scope(start=str(dates.min()), end=str(dates.max()),
                 stores=sorted(new["store_id"].astype(str).unique().tolist()), series_scope="series")


def parse_scope(doc: Optional[Dict[str, Any]], new: pd.DataFrame) -> Scope:
    base = default_scope(new)
    if not doc:
        return base
    try:
        start = str(pd.Timestamp(doc.get("start") or base.start).date())
        end = str(pd.Timestamp(doc.get("end") or base.end).date())
    except (TypeError, ValueError) as exc:
        raise DeltaError("invalid_scope", "Période de correction illisible.") from exc
    stores = doc.get("stores")
    stores = base.stores if stores is None else [str(s) for s in stores]
    mode = str(doc.get("series_scope") or "series")
    if start > end or not stores or mode not in SERIES_SCOPES or len(stores) > 10000:
        raise DeltaError("invalid_scope", "Portée de correction invalide : période, magasins et séries visées "
                                          "doivent être précisés.")
    return Scope(start=start, end=end, stores=sorted(set(stores)), series_scope=mode)


def _in_scope(f: pd.DataFrame, scope: Scope, deposit_series: Set[Tuple[str, str]]) -> pd.Series:
    within = f["date"].between(scope.start, scope.end) & f["store_id"].isin(scope.stores)
    if scope.series_scope == "series":
        keys = pd.Series(list(zip(f["store_id"], f["product_id"])), index=f.index)
        within &= keys.isin(deposit_series)
    return within


def regularize(df: pd.DataFrame, missing_days: str, unknown_series: Set[Tuple[str, str]]) -> pd.DataFrame:
    """Rétablit une ligne par jour pour chaque série, de sa première vente à la fin du jeu (comme la
    normalisation) : un jour comblé suit la politique de l'espace (`zero` → 0 « imputed », sinon inconnu),
    sauf pour une série ABSENTE du dépôt, toujours inconnue (rien n'est inventé). Les prix sont recalculés :
    prix observés gardés, reportés vers l'avant seulement (jamais depuis le futur)."""
    df = df.sort_values(["store_id", "product_id", "date"], kind="mergesort").reset_index(drop=True)
    end = df["date"].max()
    parts = []
    for (store, prod), g in df.groupby(["store_id", "product_id"], sort=True):
        full = pd.date_range(g["date"].min(), end, freq="D")
        if len(full) != len(g):
            g = g.set_index("date").reindex(full).rename_axis("date").reset_index()
            filled = g["store_id"].isna()
            g["store_id"], g["product_id"] = store, prod
            zero = missing_days == "zero" and (store, prod) not in unknown_series
            g.loc[filled, "quantity"] = 0.0 if zero else np.nan
            g.loc[filled, "day_status"] = IMPUTED_DAY if zero else UNKNOWN_DAY
            if "quantity_returned" in g:
                g.loc[filled, "quantity_returned"] = np.nan
            if "on_promo" in g:
                g.loc[filled, "on_promo"] = 0.0
            if "stock" in g:
                g.loc[filled, "stock"] = g["stock"].ffill()[filled]
            if "price_source" in g:
                g.loc[filled, "price_source"] = np.nan
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    if "price" in out:
        observed = out["price_source"].eq(OBSERVED_PRICE) if "price_source" in out else out["price"].notna()
        out["price"] = out["price"].where(observed)
        out["price"] = out.groupby(["store_id", "product_id"])["price"].ffill()
        out["price_source"] = np.where(observed, OBSERVED_PRICE,
                                       np.where(out["price"].notna(), CARRIED_PRICE, UNKNOWN_PRICE))
    return out[[c for c in ORDER if c in out.columns]].sort_values(["store_id", "product_id", "date"]) \
        .reset_index(drop=True)


def apply(parent: Optional[pd.DataFrame], new: pd.DataFrame, mode: str, *, missing_days: str,
          scope: Optional[Scope] = None, delta: Optional[Delta] = None,
          fingerprints: Optional[Dict[str, Any]] = None) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Nouvelle table complète selon le mode, et bilan {added, replaced, removed, kept}. Vérifie qu'aucun fait
    hors de la portée n'a changé (`check_outside`). `fingerprints` (dict fourni par l'appelant) reçoit les
    empreintes série × mois avant/après calculées par ce contrôle, réutilisées à la publication (M03-L08)."""
    if mode not in MODES:
        raise DeltaError("invalid_mode", "Mode d'import inconnu.")
    if parent is None or not len(parent) or mode == "replace":
        return regularize(new, missing_days, set()), {"added": int(len(new)), "replaced": 0, "removed": 0,
                                                      "kept": 0, "mode": mode}
    delta = delta or compare(parent, new)
    # M03-L08 : clés exactes seulement (mêmes textes que `facts`), sans écrire toutes les valeurs
    fp, fn = keys_frame(parent), keys_frame(new)
    deposit_series = set(zip(fn["store_id"], fn["product_id"]))
    parent_series = set(zip(fp["store_id"], fp["product_id"]))
    unknown_series = parent_series - deposit_series
    p = parent.reset_index(drop=True)
    n = new.reset_index(drop=True)
    if mode == "append":
        if delta.counts["changed"]:
            raise DeltaError("append_conflict", f"{delta.counts['changed']} jour(s) déjà importé(s) diffèrent dans ce "
                             "fichier : un simple ajout les ignorerait. Choisissez une correction ou un "
                             "remplacement.", {"changed": delta.counts["changed"]})
        keys_old = pd.MultiIndex.from_frame(fp[KEYS])
        add = ~pd.MultiIndex.from_frame(fn[KEYS]).isin(keys_old)
        combined = pd.concat([p, n[add]], ignore_index=True)
        stats = {"added": int(add.sum()), "replaced": 0, "removed": 0, "kept": int(len(p)), "mode": mode}
        del fp, fn, keys_old, add
        out = regularize(combined, missing_days, unknown_series)
        del combined
        check_outside(parent, out, None, deposit_series, fingerprints=fingerprints)
        return out, stats
    scope = scope or default_scope(new)
    outside = ~_in_scope(fn, scope, deposit_series)
    if outside.any():
        ex = fn[outside].iloc[0]
        raise DeltaError("deposit_outside_scope",
                         f"Le fichier contient {int(outside.sum())} jour(s) hors de la portée de correction "
                         f"(par exemple le {ex['date']} pour {ex['store_id']} / {ex['product_id']}) : précisez la "
                         "période et les magasins à corriger.", {"rows": int(outside.sum())})
    target = _in_scope(fp, scope, deposit_series)
    keys_new = pd.MultiIndex.from_frame(fn[KEYS])
    kept_old = pd.MultiIndex.from_frame(fp[KEYS]).isin(keys_new)
    cls_old = delta.merged.set_index(KEYS)["_class"].reindex(pd.MultiIndex.from_frame(fp[KEYS])).to_numpy()
    replaced = int((target.to_numpy() & kept_old & (cls_old == "changed")).sum())
    removed = int((target.to_numpy() & ~kept_old).sum())
    stats = {"added": int((~pd.MultiIndex.from_frame(fn[KEYS]).isin(pd.MultiIndex.from_frame(fp[KEYS]))).sum()),
             "replaced": replaced, "removed": removed, "kept": int((~target).sum()), "mode": mode,
             "scope": scope.to_dict()}
    del fp, fn
    out = regularize(pd.concat([p[~target.to_numpy()], n], ignore_index=True), missing_days, unknown_series)
    check_outside(parent, out, scope, deposit_series, fingerprints=fingerprints)
    return out, stats


def _in_partitions(df: pd.DataFrame, wanted: Set[Tuple[str, str]]) -> np.ndarray:
    k = keys_frame(df)
    labels = (k["store_id"] + "\x1f" + k["product_id"]).to_numpy()
    return pd.MultiIndex.from_arrays([labels, k["date"].str[:7].to_numpy()]).isin(list(wanted))


def check_outside(parent: pd.DataFrame, result: pd.DataFrame, scope: Optional[Scope],
                  deposit_series: Set[Tuple[str, str]], *, fingerprints: Optional[Dict[str, Any]] = None) -> None:
    """Invariant : chaque fait de la version active HORS de la portée se retrouve à l'identique (aucune
    modification, aucune disparition). Une violation est une erreur de programmation : rien n'est publié.

    M03-L08 : les empreintes exactes série × mois des deux tables sont comparées d'abord ; une partition dont
    l'empreinte est identique a exactement les mêmes faits (rien n'y a changé ni disparu). Le contrôle ligne à
    ligne (`_check_outside_exact`) ne porte que sur les partitions dont l'empreinte diffère."""
    before = series_month_fingerprints(parent)
    after = series_month_fingerprints(result)
    if fingerprints is not None:
        fingerprints.update(before=before, after=after)
    suspect = {(key, month) for key, months in before.items() for month, digest in months.items()
               if after.get(key, {}).get(month) != digest}
    if not suspect:
        return
    _check_outside_exact(parent[_in_partitions(parent, suspect)], result[_in_partitions(result, suspect)],
                         scope, deposit_series)


def _check_outside_exact(parent: pd.DataFrame, result: pd.DataFrame, scope: Optional[Scope],
                         deposit_series: Set[Tuple[str, str]]) -> None:
    fp, fr = facts(parent), facts(result)
    if scope is not None:
        fp = fp[~_in_scope(fp, scope, deposit_series)]
    common = [c for c in fp.columns if c in fr.columns]
    m = fp[common].merge(fr[common], on=KEYS, how="left", suffixes=("", "_r"), indicator=True)
    lost = m["_merge"].eq("left_only")
    bad = lost.copy()
    for c in common:
        if c in KEYS:
            continue
        bad |= m[c].astype(str) != m[f"{c}_r"].astype(str)
    if bad.any():
        raise DeltaError("outside_scope_modified",
                         f"Contrôle interne : {int(bad.sum())} fait(s) hors de la portée auraient changé. Rien n'est "
                         "publié.", {"rows": int(bad.sum())})


def unchanged_months(before: Dict[str, Dict[str, str]], after: Dict[str, Dict[str, str]]) -> Dict[str, int]:
    """Bilan des empreintes série × mois : identiques, modifiées, nouvelles, disparues."""
    same = changed = added = gone = 0
    for key in set(before) | set(after):
        b, a = before.get(key, {}), after.get(key, {})
        for month in set(b) | set(a):
            if month not in a:
                gone += 1
            elif month not in b:
                added += 1
            elif a[month] == b[month]:
                same += 1
            else:
                changed += 1
    return {"identical": same, "changed": changed, "new": added, "removed": gone}
