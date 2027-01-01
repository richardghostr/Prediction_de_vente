"""Contrat `horizon.catalog` v1 : champs, correspondance des colonnes, validation et contrôles de qualité (M06-L09-BIS).

Règles (contrat §2, §5) :
- seul `product_id` est obligatoire ; codes comparés à l'identique (zéros initiaux, casse, Unicode, espaces internes) ;
  code vide, espace de bord, préfixe `__` : ligne rejetée, jamais nettoyée ;
- doublon identique : fusionné et compté ; doublon contradictoire : bloquant (aucune classification par magasin) ;
- texte trop long : bloquant, jamais tronqué ;
- aucun score global : chaque problème est décrit (problème, conséquence, lignes, correction, contrôle suivant).
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import pandas as pd

from src.workspace.colmatch import norm

VERSION = "1"
FIELDS: Tuple[str, ...] = ("product_id", "label", "department", "aisle", "family", "subfamily", "category", "brand")
DIMENSIONS: Tuple[str, ...] = ("department", "aisle", "family", "subfamily", "category", "brand")
HIERARCHY: Tuple[str, ...] = ("department", "aisle", "family", "subfamily", "category")   # ordre de navigation
LABELS: Dict[str, str] = {"product_id": "Code produit", "label": "Libellé commercial",
                          "department": "Département ou univers", "aisle": "Rayon", "family": "Famille",
                          "subfamily": "Sous-famille", "category": "Catégorie", "brand": "Marque"}
PLURALS: Dict[str, str] = {"department": "départements", "aisle": "rayons", "family": "familles",
                           "subfamily": "sous-familles", "category": "catégories", "brand": "marques"}
UNCLASSIFIED = "__non_classe__"
MAX_LABEL = 200
MAX_VALUE = 120
MAX_CODE = 120
MAX_ROWS = 200_000
MASSIVE_SHARE = 0.20
BLOCKING, WARNING, INFO = "bloquant", "avertissement", "information"
SURE, LIKELY = "sûr", "probable"

# Noms normalisés (`colmatch.norm`) : égalité = sûr ; contenu dans le nom (≥ 4 caractères) = probable.
# Français et anglais (décision 1) ; vocabulaire propre, séparé du moteur M03 (propositions de ventes inchangées).
VOCAB: Dict[str, Tuple[str, ...]] = {
    "product_id": ("codeproduit", "produit", "codearticle", "article", "reference", "ref", "sku", "ean", "gencod",
                   "productid", "productcode", "itemcode", "itemid", "item", "product", "code"),
    "label": ("libelle", "libellecommercial", "designation", "nomproduit", "description", "intitule", "label",
              "productname", "itemname", "name", "nom", "title"),
    "department": ("departement", "univers", "secteur", "pole", "department", "dept", "division", "universe"),
    "aisle": ("rayon", "lineaire", "aisle", "shelf", "section"),
    "family": ("famille", "family", "productfamily", "group", "productgroup"),
    "subfamily": ("sousfamille", "sousfam", "subfamily", "subgroup", "subfam"),
    "category": ("categorie", "cat", "category", "productcategory", "class", "segment"),
    "brand": ("marque", "fabricant", "brand", "manufacturer", "make"),
}
_PROBABLE_ORDER = ("subfamily", "product_id", "label", "department", "aisle", "family", "category", "brand")


class CatalogError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.code, self.status, self.details = code, status, details or {}


def propose(columns: Iterable[Any]) -> List[Dict[str, Any]]:
    """Proposition explicable : une ligne par colonne reconnue (champ, niveau en mots, raison). Jamais appliquée sans
    confirmation ; une colonne n'est proposée que pour un champ, un champ que pour une colonne.

    Niveau « sûr » : nom normalisé identique à un mot du vocabulaire. Niveau « probable » : le nom contient un mot du
    vocabulaire (≥ 4 caractères) ; le mot le plus long l'emporte, à égalité celui placé en tête du nom
    (« Catégorie produit » → catégorie, « Libellé produit » → libellé)."""
    cols = [str(c) for c in columns]
    out: List[Dict[str, Any]] = []
    taken: set = set()

    def add(c: str, fld: str, level: str) -> None:
        out.append({"column": c, "field": fld, "level": level, "label": LABELS[fld],
                    "reason": f"nom de colonne {'identique' if level == SURE else 'proche'} de « {LABELS[fld]} »"})
        taken.add(fld)
    for c in cols:
        n = norm(c)
        for fld in _PROBABLE_ORDER:
            if fld not in taken and n in VOCAB[fld]:
                add(c, fld, SURE)
                break
    for c in cols:
        if any(p["column"] == c for p in out):
            continue
        n = norm(c)
        best = None
        for fld in _PROBABLE_ORDER:
            if fld in taken:
                continue
            for w in VOCAB[fld]:
                if len(w) >= 4 and w in n:
                    score = (len(w), n.startswith(w))
                    if best is None or score > best[0]:
                        best = (score, fld)
        if best is not None:
            add(c, best[1], LIKELY)
    return out


def validate_mapping(mapping: Mapping[str, Optional[str]], columns: Iterable[Any]) -> Dict[str, str]:
    """Correspondance confirmée (champ → colonne) : champs connus, colonnes existantes, code associé, et une colonne
    jamais associée à deux champs (ambiguïté entre deux dimensions : bloquant)."""
    cols = {str(c) for c in columns}
    clean: Dict[str, str] = {}
    for fld, col in (mapping or {}).items():
        if col in (None, ""):
            continue
        if fld not in FIELDS:
            raise CatalogError("champ_inconnu", f"Champ inconnu : {fld}.")
        if str(col) not in cols:
            raise CatalogError("colonne_absente", f"La colonne « {col} » n'existe pas dans le fichier.")
        clean[fld] = str(col)
    if "product_id" not in clean:
        raise CatalogError("code_non_associe", "Associez la colonne qui contient le code produit : c'est la seule "
                                               "information obligatoire.")
    seen: Dict[str, str] = {}
    for fld, col in clean.items():
        if col in seen:
            raise CatalogError("colonne_en_double",
                               f"La colonne « {col} » est associée à « {LABELS[seen[col]]} » et à « {LABELS[fld]} » : "
                               "une colonne ne peut décrire qu'un seul niveau.")
        seen[col] = fld
    return clean


def _issue(code: str, level: str, problem: str, consequence: str, fix: str, check: str,
           rows: Optional[List[int]] = None, count: int = 0, examples: Optional[List[str]] = None) -> Dict[str, Any]:
    return {"code": code, "level": level, "problem": problem, "consequence": consequence,
            "rows": (rows or [])[:5], "count": int(count), "fix": fix, "next_check": check,
            "examples": (examples or [])[:5]}


def _text(v: Any) -> Optional[str]:
    if v is None or (isinstance(v, float) and v != v):
        return None
    s = str(v)
    return None if s == "" else s


def normalize(raw: pd.DataFrame, mapping: Mapping[str, Optional[str]]) -> Tuple[pd.DataFrame, List[Dict[str, Any]],
                                                                                   Dict[str, Any]]:
    """Fichier lu (texte exact, lecteur M03) → table canonique (une ligne par code, colonnes associées seulement).

    Renvoie (table, problèmes, effectifs). Aucune valeur n'est modifiée : pas de découpe, pas de casse, pas de
    nettoyage d'espaces. Les lignes rejetées sont comptées et citées par numéro (ligne 1 = première ligne de
    données)."""
    m = validate_mapping(mapping, raw.columns)
    if len(raw) > MAX_ROWS:
        raise CatalogError("fichier_trop_long", f"Plus de {MAX_ROWS:,} lignes : découpez le fichier.".replace(",", " "))
    if raw.empty:
        raise CatalogError("fichier_vide", "Le fichier ne contient aucune ligne de données.")
    fields = [f for f in FIELDS if f in m]
    df = pd.DataFrame({f: raw[m[f]].map(_text) for f in fields})
    df.index = pd.RangeIndex(1, len(df) + 1)
    issues: List[Dict[str, Any]] = []
    code = df["product_id"]
    empty = code.isna()
    edge = ~empty & (code.str.strip() != code)
    reserved = ~empty & code.str.startswith("__")
    toolong = ~empty & (code.str.len() > MAX_CODE)
    if empty.any():
        issues.append(_issue("code_vide", WARNING, f"{int(empty.sum())} ligne(s) sans code produit.",
                             "Ces lignes sont ignorées : elles ne classent aucun produit.",
                             "Renseignez le code dans le fichier ou supprimez ces lignes.",
                             "Redéposez le fichier et vérifiez que le nombre de lignes ignorées est nul.",
                             list(df.index[empty]), int(empty.sum())))
    if edge.any():
        issues.append(_issue("espace_de_bord", BLOCKING,
                             f"{int(edge.sum())} code(s) commencent ou finissent par une espace.",
                             "Un tel code ne peut pas correspondre à un code de vente (refusé par le contrat des "
                             "ventes) ; il n'est jamais nettoyé d'office.",
                             "Corrigez ces codes dans le fichier source.",
                             "Redéposez le fichier : le problème doit avoir disparu.",
                             list(df.index[edge]), int(edge.sum())))
    if reserved.any():
        issues.append(_issue("prefixe_reserve", BLOCKING, f"{int(reserved.sum())} code(s) commencent par « __ ».",
                             "Ce préfixe est réservé par Horizon (produits agrégés).",
                             "Renommez ces codes dans le fichier source.", "Redéposez le fichier.",
                             list(df.index[reserved]), int(reserved.sum())))
    if toolong.any():
        issues.append(_issue("code_trop_long", BLOCKING, f"{int(toolong.sum())} code(s) de plus de {MAX_CODE} "
                             "caractères.", "Ils ne seraient jamais tronqués : la publication est bloquée.",
                             "Vérifiez la colonne associée au code (peut-être une description).",
                             "Redéposez le fichier.", list(df.index[toolong]), int(toolong.sum())))
    for f in fields[1:]:
        limit = MAX_LABEL if f == "label" else MAX_VALUE
        long_ = df[f].notna() & (df[f].str.len() > limit)
        if long_.any():
            issues.append(_issue(f"{f}_trop_long", BLOCKING, f"{int(long_.sum())} valeur(s) de « {LABELS[f]} » "
                                 f"dépassent {limit} caractères.", "Aucune valeur n'est tronquée : la publication "
                                 "est bloquée.", "Raccourcissez ces valeurs ou vérifiez l'association de la colonne.",
                                 "Redéposez le fichier.", list(df.index[long_]), int(long_.sum())))
        missing = df[f].isna() & ~empty
        if missing.any():
            issues.append(_issue(f"{f}_manquant", INFO, f"« {LABELS[f]} » non renseigné pour {int(missing.sum())} "
                                 "référence(s).", "Ces références apparaîtront « Non renseigné » pour ce niveau ; "
                                 "en mise à jour, une valeur existante est conservée.",
                                 "Complétez la colonne si l'information existe.",
                                 "Consultez le filtre « Produits non classés » après publication.",
                                 list(df.index[missing]), int(missing.sum())))
    valid = df[~empty & ~edge & ~reserved & ~toolong]
    # doublons : identiques (fusionnés) / contradictoires (bloquant)
    dup = valid[valid.duplicated("product_id", keep=False)]
    if not dup.empty:
        full = dup.fillna("\x00")
        same = full.duplicated(keep="first")
        groups = full.groupby("product_id", sort=True).nunique(dropna=False)
        contra_codes = groups[(groups > 1).any(axis=1)].index.tolist()
        identical = int(same.sum()) - int(full[full["product_id"].isin(contra_codes)].duplicated(keep="first").sum())
        if identical:
            issues.append(_issue("doublon_identique", INFO, f"{identical} ligne(s) répètent à l'identique une ligne "
                                 "précédente.", "Elles sont fusionnées (comptées une seule fois).",
                                 "Aucune action requise.", "—", count=identical))
        if contra_codes:
            rows = [int(i) for i in dup.index[dup["product_id"].isin(contra_codes)]]
            issues.append(_issue("doublon_contradictoire", BLOCKING,
                                 f"{len(contra_codes)} code(s) apparaissent avec des classifications différentes.",
                                 "Horizon ne choisit jamais une ligne d'office ; une vente ne peut appartenir qu'à un "
                                 "groupe (aucune classification par magasin en v1) : publication bloquée.",
                                 "Gardez une seule ligne par code dans le fichier.",
                                 "Redéposez le fichier ; le contrôle « doublon contradictoire » doit être absent.",
                                 rows, len(contra_codes), [str(c) for c in contra_codes]))
    canonical = valid.drop_duplicates(keep="first").drop_duplicates("product_id", keep="first")
    # deux dimensions identiques sur toutes les lignes renseignées
    dims = [f for f in DIMENSIONS if f in canonical]
    for i, a in enumerate(dims):
        for b in dims[i + 1:]:
            both = canonical[a].notna() & canonical[b].notna()
            if both.sum() >= 2 and (canonical.loc[both, a] == canonical.loc[both, b]).all():
                issues.append(_issue("dimensions_identiques", WARNING,
                                     f"« {LABELS[a]} » et « {LABELS[b]} » ont exactement les mêmes valeurs.",
                                     "Les deux niveaux regrouperaient les ventes de la même façon.",
                                     "Vérifiez que chaque colonne est associée au bon niveau.",
                                     "Revoyez l'association des colonnes avant de publier."))
    stats = {"rows_read": int(len(raw)), "rows_rejected": int((empty | edge | reserved | toolong).sum()),
             "references": int(len(canonical)), "fields": fields}
    out = canonical.set_index("product_id", drop=False).sort_index(kind="stable")
    out.index.name = None
    return out.reset_index(drop=True), issues, stats


def blocking(issues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [i for i in issues if i["level"] == BLOCKING]


_NUM = re.compile(r"^[0-9]+$")


def lost_zero_candidates(file_codes: Iterable[str], sold_codes: Iterable[str]) -> List[Tuple[str, str]]:
    """Codes numériques du fichier qui, zéros initiaux retirés, égalent un code vendu DIFFÉRENT (ex. « 123 » dans le
    fichier, « 00123 » dans les ventes) : perte probable des zéros par un tableur. Jamais corrigé d'office."""
    sold = set(sold_codes)
    by_value: Dict[str, List[str]] = {}
    for s in sold:
        if _NUM.match(s):
            by_value.setdefault(s.lstrip("0") or "0", []).append(s)
    out = []
    for c in file_codes:
        if c in sold or not _NUM.match(c):
            continue
        for s in by_value.get(c.lstrip("0") or "0", []):
            if s != c:
                out.append((c, s))
    return sorted(out)
