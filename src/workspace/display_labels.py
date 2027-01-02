"""M06-L11 : libellés d'affichage d'une référence (nom du magasin, nom du produit) lus dans `labels.json`, vue de la
version de données pointée (M03-L05, colonnes « nom du magasin » / « nom du produit » du fichier importé).

Lecture seule ; jamais de libellé inventé ni rapproché : un code absent, une valeur vide ou un fichier illisible donnent
`None`. Les codes sont comparés tels qu'écrits (« 007 » ≠ « 7 »). Un nom porté par plusieurs magasins est signalé
(`store_label_unique`), jamais fusionné.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

SOURCE = "fichier de ventes"
_NONE = {"store_label": None, "product_label": None, "store_label_unique": None, "source": None}


def _txt(v: Any) -> Optional[str]:
    return v.strip() if isinstance(v, str) and v.strip() else None


@lru_cache(maxsize=8)
def _load(path: str, stamp: Tuple[int, int]) -> Optional[Tuple[Dict[str, str], Dict[str, str], frozenset]]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    stores = {str(k): t for k, v in ((doc.get("stores") or {}) if isinstance(doc, dict) else {}).items()
              if (t := _txt(v))}
    products = {str(k): t for k, v in ((doc.get("products") or {}) if isinstance(doc, dict) else {}).items()
                if (t := _txt(v))}
    seen, dup = set(), set()
    for t in stores.values():
        (dup if t.casefold() in seen else seen).add(t.casefold())
    return stores, products, frozenset(dup)


def display_labels(ws_path, store: str, product: str) -> Dict[str, Any]:
    p = Path(ws_path) / "labels.json"
    try:
        st = p.stat()
    except OSError:
        return dict(_NONE)
    got = _load(str(p), (st.st_mtime_ns, st.st_size))     # clé = fichier + horodatage : une nouvelle version relit
    if got is None:
        return dict(_NONE)
    stores, products, dup = got
    sl, pl = stores.get(str(store)), products.get(str(product))
    return {"store_label": sl, "product_label": pl,
            "store_label_unique": None if sl is None else sl.casefold() not in dup,
            "source": SOURCE if (sl or pl) else None}
