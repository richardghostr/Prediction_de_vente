"""Reconnaissance des colonnes : quelle colonne d'un fichier client porte quelle information.

Chaque entreprise nomme ses colonnes à sa façon (« ID produit », « Code art. », « StockCode »,
« Qté vendue », « Quantity », « PU TTC »…) : aucune liste de noms ne peut être complète. Le
score d'un couple (colonne, information) combine trois indices indépendants, puis une
affectation globale attribue chaque colonne au plus une fois, les plus sûres d'abord.

1. **Le nom, mot par mot.** L'en-tête est découpé (« IdProduit », « id_produit », « ID produit »
   → id + produit), les mots collés sont séparés (« qtevendue » → qte + vendue), les
   abréviations (« prod », « desig ») et fautes de frappe (« quantitée ») sont rapprochées du
   vocabulaire (français, anglais, espagnol). Chaque mot donne un *sujet* (produit, magasin,
   vente, client…) ou un *qualificatif* (identifiant, nom, date…), et c'est la combinaison qui
   compte : « ID produit » est l'identifiant du produit, « ID vente » un numéro de ticket, à ne
   surtout pas prendre pour un produit.
2. **Le contenu.** Part de dates lisibles, de nombres, d'entiers, de valeurs positives, de
   oui/non, de codes courts, de textes avec espaces ; nombre de valeurs distinctes. Une colonne
   « Prix » remplie de dates n'est pas un prix, quel que soit son nom.
3. **La mémoire de l'entreprise.** Les corrections faites par l'utilisateur sont retenues (nom
   normalisé → information) et priment pour ses dépôts suivants : on ne lui repose pas la
   question.

Score = 0,6 × nom + 0,4 × contenu (0 si le contenu est incompatible). Sans aucun nom parlant
(« A », « Col3 »), le contenu seul peut désigner la date, le produit ou la quantité, avec une
confiance basse (« à vérifier »). Les informations *absorbantes* (ticket, client, lieu, numéro
de ligne) sont reconnues pour ne pas être confondues avec un produit ou une quantité, et ne
sont jamais utilisées.

Confiance (0-1) rendue avec chaque choix : ≥ 0,75 sûr, ≥ 0,5 probable, sinon à vérifier.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# Informations utilisées par l'application
CONCEPTS = ["date", "start", "end", "quantity", "stock", "price", "promo", "store_id", "product_id",
            "product_label", "store_label"]
# Reconnues pour éviter les confusions, jamais utilisées
ABSORB = ["transaction", "customer", "place", "row"]

# Vocabulaire : mot normalisé (minuscules, sans accents) → catégorie
VOCAB: Dict[str, List[str]] = {
    "product": ["produit", "product", "article", "item", "sku", "ean", "gencod", "upc", "barcode", "reference",
                "famille", "family", "producto", "art", "prod", "referencia", "marchandise", "plu", "stockcode"],
    "store": ["magasin", "store", "shop", "boutique", "site", "pointdevente", "pdv", "etablissement", "agence",
              "tienda", "sucursal", "outlet", "branch", "succursale", "mag", "depot", "entrepot", "warehouse",
              "enseigne"],
    "sale": ["vente", "ventes", "sales", "sale", "venta", "ventas"],
    "doc": ["ticket", "facture", "invoice", "transaction", "order", "commande", "receipt", "recu",
            "factura", "pedido", "caisse", "panier", "basket"],
    "customer": ["client", "customer", "acheteur", "cliente", "consommateur", "membre", "member", "fidelite"],
    "place": ["pays", "country", "ville", "city", "region", "adresse", "address", "departement", "zone",
              "province", "pais", "ciudad", "localite", "codepostal"],
    "qty": ["quantite", "quantity", "qty", "qte", "qt", "cantidad", "units", "unites", "unite", "unidades",
            "volume", "nb", "nombre", "pieces", "colis", "vendu", "vendus", "vendue", "vendues", "sold",
            "count", "quantita", "menge"],
    "stock": ["stock", "inventaire", "inventory", "onhand", "existencias", "existencia", "disponible", "dispo"],
    "price": ["prix", "price", "tarif", "precio", "pu", "pv", "puttc", "puht", "pvttc", "unitprice", "pvc"],
    "promo": ["promo", "promotion", "remise", "discount", "offre", "soldes", "onpromotion", "onpromo",
              "promocion", "reduction", "rabais"],
    "date": ["date", "jour", "day", "fecha", "datum", "dt", "ds", "dia", "horodatage", "timestamp"],
    "start": ["debut", "start", "from", "desde", "inicio", "depuis", "begin", "du"],
    "end": ["fin", "end", "to", "hasta", "until", "jusqu", "jusquau", "au"],
    "id": ["id", "code", "cod", "ref", "num", "numero", "no", "nr", "nbr", "nro", "key", "cle", "identifiant",
           "ident", "codigo", "n", "matricule", "uid"],
    "label": ["libelle", "designation", "description", "desc", "nom", "name", "label", "intitule",
              "descripcion", "titre", "title", "lib", "libel"],
    "line": ["ligne", "line", "row", "index", "rang", "linea"],
}
_WORD: Dict[str, str] = {w: cat for cat, ws in VOCAB.items() for w in ws}
_LONG = sorted((w for w in _WORD if len(w) >= 4), key=len, reverse=True)

# Noms entiers reconnus tels quels (compatibilité, noms très courants collés sans séparateur)
EXACT: Dict[str, str] = {
    "storenbr": "store_id", "storeid": "store_id", "itemnbr": "product_id", "unitsales": "quantity",
    "onpromotion": "promo", "stockcode": "product_id", "datevente": "date", "orderdate": "date",
    "salesdate": "date", "invoicedate": "date", "id": "row", "sales": "quantity", "ventes": "quantity",
    "family": "product_id", "famille": "product_id",
}


def norm(s: Any) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]", "", s)


# ---------------------------------------------------------------------------
# 1. Le nom
# ---------------------------------------------------------------------------
def _word_cat(t: str, fuzzy: bool = True) -> Optional[str]:
    """Catégorie d'un mot : exact, puis forme longue (« produits », « quantites »), abréviation
    sans ambiguïté (« desig » → designation), faute de frappe (« quantitee »)."""
    if t in _WORD:
        return _WORD[t]
    if not fuzzy or len(t) < 3:
        return None
    longer = {_WORD[w] for w in _LONG if t.startswith(w) and len(t) - len(w) <= 3}
    if len(longer) == 1:
        return longer.pop()
    abbrev = {_WORD[w] for w in _LONG if w.startswith(t)} if len(t) >= 4 else set()
    if len(abbrev) == 1:
        return abbrev.pop()
    if len(t) >= 5:
        close = difflib.get_close_matches(t, _LONG, n=3, cutoff=0.85)
        cats = {_WORD[w] for w in close}
        if len(cats) == 1:
            return cats.pop()
    return None


def _split_glued(t: str, depth: int = 0) -> Optional[List[str]]:
    """« idproduit » → [id, produit] ; « qtevendue » → [qte, vendue]. Mots exacts seulement."""
    if t in _WORD:
        return [t]
    if depth > 3:
        return None
    for i in range(len(t) - 1, 1, -1):
        if t[:i] in _WORD:
            rest = _split_glued(t[i:], depth + 1)
            if rest:
                return [t[:i]] + rest
    return None


def tokens(name: Any) -> List[str]:
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(name))
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    out: List[str] = []
    for t in re.split(r"[^a-z]+", s):
        if not t:
            continue
        out += (_split_glued(t) if t not in _WORD and len(t) > 4 else None) or [t]
    return out


def categories(name: Any) -> List[str]:
    return [c for c in (_word_cat(t) for t in tokens(name)) if c]


def name_scores(name: Any) -> Dict[str, float]:
    """Information → score de nom (0-1). C'est la combinaison des mots qui décide."""
    cats = set(categories(name))
    s: Dict[str, float] = {}

    def put(k: str, v: float) -> None:
        s[k] = max(s.get(k, 0.0), v)

    ex = EXACT.get(norm(name))
    if ex:
        put(ex, 1.0)
    if not cats:
        return s
    has = cats.__contains__
    if has("date"):
        if has("start"):
            put("start", 1.0)
        elif has("end") and not (has("stock") or has("qty")):
            put("end", 1.0)
        else:
            put("date", 1.0)
    elif has("start") and not (has("qty") or has("stock") or has("price")):
        put("start", 0.7)
    elif has("end") and not (has("qty") or has("stock") or has("price")):
        put("end", 0.7)
    if has("date"):
        return s
    if has("qty") and not has("price"):
        put("stock" if has("stock") else "quantity", 1.0)
    if has("stock") and not has("qty"):
        if has("id"):                       # « StockCode » : un code article
            put("product_id", 0.7)
            put("stock", 0.3)
        else:
            put("stock", 1.0)
    if has("price") and not has("promo"):
        put("price", 1.0)
    if has("promo"):
        put("promo", 1.0)
    measure = has("qty") or has("price") or has("promo") or has("stock")
    if has("product") and not measure:      # « Nb articles », « Prix article » : une mesure, pas le produit
        if has("label"):
            put("product_label", 1.0)
        elif has("id") or not (has("store") or has("doc") or has("customer")):
            put("product_id", 1.0 if has("id") else 0.9)
            put("product_label", 0.4)
    if has("store") and not measure:
        if has("label"):
            put("store_label", 1.0)
        elif not has("product"):
            put("store_id", 1.0 if has("id") or len(cats) == 1 else 0.8)
            put("store_label", 0.3)
    if has("label") and not (has("product") or has("store") or has("customer") or has("doc")):
        put("product_label", 0.8)
        put("store_label", 0.3)
    if has("doc") or (has("sale") and has("id")):
        put("transaction", 1.0)
    elif has("sale") and not has("qty"):
        put("quantity", 0.7)
        put("transaction", 0.4)
    if has("customer"):
        put("customer", 1.0)
    if has("place") and not (has("store") or has("product")):
        put("place", 1.0)
    if has("line"):
        put("row", 0.9)
    if cats == {"id"}:
        put("row", 0.5)
        put("product_id", 0.3)
    return s


# ---------------------------------------------------------------------------
# 2. Le contenu
# ---------------------------------------------------------------------------
TRUE_FALSE = {"oui", "non", "yes", "no", "true", "false", "vrai", "faux", "o", "n", "y", "x", "si",
              "0", "1", "0.0", "1.0"}


def profile(s: pd.Series, parse_dates) -> Dict[str, float]:
    """Ce que contient une colonne, sur un échantillon (3 000 valeurs)."""
    v = s.dropna()
    v = v[v.astype(str).str.strip() != ""]
    if v.empty:
        return {"filled": 0.0, "date": 0.0, "num": 0.0, "int": 0.0, "pos": 0.0, "flag": 0.0, "card": 0.0,
                "n": 0, "code": 0.0, "text": 0.0}
    filled = len(v) / max(len(s), 1)
    smp = v.sample(3000, random_state=0) if len(v) > 3000 else v
    txt = smp.astype(str).str.strip()
    low = txt.str.lower()
    num = pd.to_numeric(txt.str.replace("%", "", regex=False).str.replace(" ", "", regex=False)
                        .str.replace(" ", "", regex=False).str.replace(",", ".", regex=False), errors="coerce")
    ok = num.dropna()
    return {
        "filled": filled,
        "date": float(parse_dates(smp).notna().mean()),
        "num": float(num.notna().mean()),
        "int": float((ok == ok.round()).mean()) if len(ok) else 0.0,
        "pos": float((ok >= 0).mean()) if len(ok) else 0.0,
        "flag": float(low.isin(TRUE_FALSE).mean()),
        "card": smp.nunique() / len(smp),
        "n": int(v.nunique()),
        "code": float(txt.str.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.\-/]{0,24}").mean()),
        "text": float(txt.str.contains(r"[A-Za-zÀ-ÿ]{2,}.*\s", regex=True).mean()),
    }


def content_score(concept: str, k: Dict[str, float]) -> float:
    """Compatibilité du contenu (0 = impossible, 1 = typique)."""
    if k["filled"] < 0.3:
        return 0.0
    dated = k["date"] >= 0.5
    if concept in ("date", "start", "end"):
        return k["date"] if k["date"] >= 0.9 else 0.0
    if concept in ("quantity", "stock"):
        if k["num"] < 0.9 or dated:
            return 0.0
        return 0.5 + 0.3 * k["int"] + 0.2 * k["pos"]
    if concept == "price":
        if k["num"] < 0.9 or dated:
            return 0.0
        return 0.6 + 0.2 * (1 - k["int"]) + 0.2 * k["pos"]
    if concept == "promo":
        return 1.0 if k["flag"] >= 0.9 else 0.6 if k["num"] >= 0.9 else 0.0
    if concept == "product_id":
        if dated or k["n"] < 1 or (k["num"] >= 0.9 and k["int"] < 0.5):
            return 0.0
        return 0.5 + 0.3 * k["code"] + 0.2 * (k["card"] < 0.95)
    if concept == "store_id":
        if dated or (k["num"] >= 0.9 and k["int"] < 0.5):
            return 0.0
        return 0.9 if k["n"] <= 2000 else 0.4
    if concept in ("product_label", "store_label"):
        if k["num"] >= 0.5 or dated:
            return 0.0
        return 0.5 + 0.5 * k["text"]
    if concept == "row":
        return 1.0 if k["card"] >= 0.99 and k["int"] >= 0.99 else 0.5
    return 0.0 if dated and concept != "transaction" else 0.8     # ticket, client, lieu


# ---------------------------------------------------------------------------
# 3. Affectation
# ---------------------------------------------------------------------------
NAME_W, CONTENT_W = 0.6, 0.4


def match(df: pd.DataFrame, parse_dates, memory: Optional[Dict[str, str]] = None
          ) -> Tuple[Dict[str, Optional[str]], Dict[str, float]]:
    """(information → colonne, information → confiance 0-1). `memory` : nom normalisé → information."""
    memory = memory or {}
    cols = list(df.columns)
    prof = {c: profile(df[c], parse_dates) for c in cols}
    names = {c: name_scores(c) for c in cols}
    order = CONCEPTS + ABSORB
    cands = []
    for i, c in enumerate(cols):
        remembered = memory.get(norm(c))
        for k in order:
            if remembered == k:
                cands.append((1.5, -order.index(k), -i, k, c))
                continue
            ns = names[c].get(k, 0.0)
            if ns <= 0:
                continue
            cs = content_score(k, prof[c])
            if cs > 0:
                cands.append((NAME_W * ns + CONTENT_W * cs, -order.index(k), -i, k, c))
    cands.sort(reverse=True)
    out: Dict[str, Optional[str]] = {k: None for k in CONCEPTS}
    conf: Dict[str, float] = {}
    used: set = set()
    for score, _, _, k, c in cands:
        if c in used or (k in out and out[k] is not None):
            continue
        used.add(c)
        if k in out:
            out[k] = c
            conf[k] = round(min(score, 1.0), 2)

    # Sans nom parlant : le contenu seul, pour l'essentiel (date, produit, quantité)
    mute = [c for c in cols if c not in used and not names[c] and not memory.get(norm(c))]
    if not out["date"] and not out["start"]:
        for c in mute:
            if prof[c]["date"] >= 0.98 and prof[c]["num"] < 0.5:
                out["date"], conf["date"] = c, 0.45
                used.add(c)
                break
    if not out["quantity"]:
        best = [c for c in mute if c not in used and content_score("quantity", prof[c]) >= 0.95
                and prof[c]["card"] < 0.5]
        if len(best) == 1:
            out["quantity"], conf["quantity"] = best[0], 0.35
            used.add(best[0])
    if not out["product_id"]:
        best = [c for c in mute if c not in used and prof[c]["num"] < 0.9
                and content_score("product_id", prof[c]) >= 0.9]
        if len(best) == 1:
            out["product_id"], conf["product_id"] = best[0], 0.35
            used.add(best[0])
    # Pas de code article : le nom du produit sert d'identifiant
    if not out["product_id"] and out["product_label"]:
        out["product_id"] = out["product_label"]
        conf["product_id"] = round(conf.get("product_label", 0.5) * 0.8, 2)
    return out, conf


def level(c: Optional[float]) -> str:
    return "sure" if (c or 0) >= 0.75 else "probable" if (c or 0) >= 0.5 else "check"
