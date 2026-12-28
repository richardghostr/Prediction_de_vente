"""Correspondance des colonnes d'un fichier opérationnel vers le contrat `horizon.inventory` (M05-L01).

Même principes que le mapping adaptatif M03 (`src/ingestion/mapping.py`) :

- noms comparés après la normalisation de `colmatch.norm` ;
- niveaux en mots, jamais de probabilité ;
- validation côté serveur ;
- aucune proposition n'est appliquée sans confirmation.

Vocabulaire propre aux données de stock (FR, EN, ES, DE, PT). Il est séparé du moteur M03 pour ne pas modifier les
propositions faites sur les fichiers de ventes ni le jeu de mapping figé.

Une colonne nommée seulement « stock » n'a pas de sens précis (physique, disponible, fin ou début de journée) : elle
est proposée « à confirmer » et la mesure doit être déclarée explicitement.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Tuple

from src.inventory import contract as C
from src.workspace.colmatch import norm

SURE, LIKELY, CONFIRM = "sûr", "probable", "à confirmer"

# champ -> noms normalisés (correspondance exacte = sûr ; contenu dans le nom = probable)
VOCAB: Dict[str, Tuple[str, ...]] = {
    "organization_id": ("organisation", "organization", "organizacion", "organisationid"),
    "effective_date": ("date", "dateeffet", "datereleve", "datecommande", "datereception", "effectivedate", "fecha",
                       "datum", "data"),
    "known_at": ("connule", "dateconnaissance", "enregistrele", "saisiele", "knownat", "recordedat", "registrado",
                 "erfasstam", "registadoem"),
    "source": ("source", "origine", "systeme", "fuente", "quelle", "fonte"),
    "store_id": ("magasin", "codemagasin", "entrepot", "depot", "site", "store", "storeid", "warehouse", "tienda",
                 "almacen", "filiale", "lager", "loja", "armazem"),
    "product_id": ("produit", "codeproduit", "article", "codearticle", "reference", "sku", "ean", "product",
                   "productid", "item", "producto", "artikel", "produto"),
    "supplier_id": ("fournisseur", "codefournisseur", "supplier", "vendor", "proveedor", "lieferant", "fornecedor"),
    "measure": ("mesure", "typestock", "naturestock", "measure", "stocktype"),
    "quantity": ("quantite", "qte", "qty", "quantity", "cantidad", "menge", "quantidade"),
    "unit": ("unite", "unit", "uom", "unidad", "einheit", "unidade"),
    "order_id": ("commande", "numerocommande", "nocommande", "bondecommande", "po", "ponumber", "purchaseorder",
                 "orderid", "pedido", "bestellung", "encomenda"),
    "line_id": ("ligne", "lignecommande", "line", "lineid", "linea", "position", "linha"),
    "ordered_quantity": ("quantitecommandee", "qtecommandee", "orderedqty", "orderedquantity", "cantidadpedida",
                         "bestellmenge", "quantidadeencomendada"),
    "cancelled_quantity": ("quantiteannulee", "qteannulee", "cancelledqty", "cancelledquantity", "cantidadcancelada",
                           "storniertemenge", "quantidadecancelada"),
    "order_date": ("datecommande", "orderdate", "fechapedido", "bestelldatum", "dataencomenda"),
    "expected_receipt_date": ("datereceptionprevue", "datelivraisonprevue", "livraisonprevue", "expecteddate",
                              "expectedreceiptdate", "duedate", "eta", "fechaprevista", "liefertermin",
                              "dataprevista"),
    "status": ("statut", "etat", "status", "estado", "zustand"),
    "receipt_id": ("reception", "numeroreception", "bonreception", "receipt", "receiptid", "grn", "recepcion",
                   "wareneingang", "recebimento"),
    "received_quantity": ("quantiterecue", "qterecue", "receivedqty", "receivedquantity", "cantidadrecibida",
                          "eingangsmenge", "quantidaderecebida"),
    "nominal_days": ("delai", "delaijours", "delainominal", "leadtime", "leadtimedays", "plazo", "lieferzeit",
                     "prazo"),
    "pack_size": ("colisage", "conditionnement", "pcb", "packsize", "casepack", "empaque", "verpackungseinheit",
                  "embalagem"),
    "min_order_quantity": ("minimumcommande", "qtemin", "moq", "minorderqty", "minimumorder", "pedidominimo",
                           "mindestmenge", "encomendaminima"),
    "order_multiple": ("multiple", "multiplecommande", "ordermultiple", "multiplo", "vielfaches"),
    "max_order_quantity": ("plafond", "qtemax", "maxorderqty", "maximumorder", "pedidomaximo", "hoechstmenge"),
    "review_period_days": ("frequencerevision", "periodicite", "reviewperiod", "reviewperioddays", "periodorevision"),
    "kind": ("type", "nature", "kind", "tipo", "art"),
    "day_status": ("ouvertferme", "statutjour", "daystatus", "open", "ouvert", "abierto", "geoeffnet", "aberto"),
    "amount": ("montant", "cout", "prix", "amount", "cost", "importe", "betrag", "valor"),
    "currency": ("devise", "monnaie", "currency", "moneda", "waehrung", "moeda"),
    "lot_id": ("lot", "numerolot", "batch", "lote", "charge"),
    "promotion_id": ("promotion", "promo", "operation", "idpromotion", "aktion", "promocion", "promocao"),
    "start_date": ("debut", "datedebut", "startdate", "inicio", "beginn"),
    "end_date": ("fin", "datefin", "enddate", "fim", "ende"),
    "description": ("libelle", "description", "label", "descripcion", "beschreibung"),
    "shelf_life_days": ("dureevie", "dlcjours", "shelflife", "shelflifedays", "vidautil", "haltbarkeit"),
    "expiry_date": ("dlc", "dluo", "ddm", "datelimite", "expiry", "expirydate", "bestbefore", "caducidad",
                    "verfallsdatum", "validade"),
    "lot_quantity": ("quantitelot", "lotqty", "lotquantity", "cantidadlote", "chargenmenge"),
    "value_status": ("statutvaleur", "valuestatus", "fiabilite"),
    "setting": ("reglage", "parametre", "setting", "ajuste", "einstellung", "configuracao"),
    "value": ("valeur", "value", "valor", "wert"),
}
AMBIGUOUS_STOCK = ("stock", "stocks", "inventaire", "inventory", "onhand", "soh", "existencias", "bestand",
                   "estoque")


def propose(columns: Iterable[Any], kind: str) -> List[Dict[str, Any]]:
    """Proposition explicable : une ligne par colonne reconnue (champ, niveau en mots, raison)."""
    allowed = {f.name for f in C.fields(kind)}
    out: List[Dict[str, Any]] = []
    taken: set = set()
    cols = list(columns)
    for level in (SURE, LIKELY):
        for c in cols:
            if any(p["column"] == c for p in out):
                continue
            n = norm(c)
            for fld, words in VOCAB.items():
                if fld not in allowed or fld in taken:
                    continue
                hit = (n in words) if level == SURE else any(w in n for w in words if len(w) >= 4)
                if hit:
                    out.append({"column": c, "field": fld, "level": level,
                                "reason": f"nom de colonne {'identique' if level == SURE else 'proche'} de "
                                          f"« {fld} »"})
                    taken.add(fld)
                    break
    for c in cols:
        if kind == "stock_snapshot" and "quantity" not in taken and norm(c) in AMBIGUOUS_STOCK \
                and not any(p["column"] == c for p in out):
            out.append({"column": c, "field": "quantity", "level": CONFIRM,
                        "reason": "« stock » sans précision : indiquez s'il s'agit du stock physique, disponible, "
                                  "de début ou de fin de journée (champ « measure »)",
                        "question": "measure"})
            taken.add("quantity")
    return out


def validate_mapping(kind: str, mapping: Dict[str, Optional[str]], constants: Optional[Dict[str, Any]] = None,
                     columns: Optional[Iterable[Any]] = None) -> List[str]:
    """Contrôle serveur d'une correspondance confirmée : champs du contrat, pas de doublon, colonnes existantes,
    champs obligatoires couverts par une colonne ou une constante déclarée."""
    constants = constants or {}
    errors: List[str] = []
    defs = {f.name: f for f in C.fields(kind)}
    targets = [f for f in mapping.values() if f]
    for f in set(targets) | set(constants):
        if f not in defs:
            errors.append(f"Champ hors contrat : {f}.")
    dup = sorted({f for f in targets if targets.count(f) > 1} | (set(targets) & set(constants)))
    if dup:
        errors.append(f"Champ attribué deux fois : {', '.join(dup)}.")
    if columns is not None:
        known = set(columns)
        missing_cols = [c for c in mapping if c not in known]
        if missing_cols:
            errors.append(f"Colonne(s) absente(s) du fichier : {', '.join(map(str, missing_cols))}.")
    for name, f in defs.items():
        implicit = name in ("organization_id", "known_at", "source")       # fournis par l'import
        if f.required and name not in targets and name not in constants and not implicit:
            errors.append(f"Champ obligatoire non couvert : {name}.")
    for name, value in constants.items():
        f = defs.get(name)
        if f is not None and f.choices and str(value).lower() not in f.choices:
            errors.append(f"Valeur déclarée hors liste pour {name} ({', '.join(f.choices)}).")
    return errors
