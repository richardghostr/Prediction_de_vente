"""Dictionnaire métier du mapping (M03-L03) : concepts, vocabulaire multilingue, lecture des en-têtes.

Trois tables, toutes extensibles sans toucher au moteur (`mapping.py`) :

1. **`CONCEPTS`** : les notions qu'un historique de ventes peut contenir (date de vente, date de commande,
   quantité vendue, quantité retournée, prix TTC, chiffre d'affaires, stock final, code-barres…). Chaque
   concept dit ce que son contenu doit être (`content`) et quel champ d'import il alimente (`field`), ou
   aucun (`None`) : il est alors *reconnu* (pour éviter une confusion, l'expliquer, le garder pour plus tard)
   mais jamais utilisé. Aucun champ du contrat `horizon.sales` n'est inventé : le chiffre d'affaires, les
   retours, les commandes, les devises sont reconnus, pas importés.
2. **`VOCABULARY`** : par langue (fr, en, es, de, pt), mot normalisé → *classe de mot* (QTY, PRICE, MONEY,
   STOCK, RETURN, ORDER, DATE, PRODUCT…). C'est la combinaison des classes d'un en-tête qui désigne le
   concept (« Qté retournée » = QTY + RETURN → quantité retournée, jamais quantité vendue). Ajouter une
   langue = ajouter une entrée, le moteur ne change pas.
3. **`PHRASES`** : par langue, en-têtes entiers reconnus tels quels (abréviations : « CA », « PU TTC »,
   « qte », « EAN »…), y compris ceux qui restent **ambigus** (« Sales », « Ventes », « Volume »,
   « Amount ») : ils proposent plusieurs concepts et c'est le contenu, les relations ou l'utilisateur qui
   tranchent.

Lecture d'un en-tête (`HeaderName`) : nom original conservé, position, identifiant stable (`c<position>`),
clé normalisée pour la recherche et la mémoire (casse, accents, espaces Unicode, tirets, points, CamelCase),
unité ou devise entre parenthèses / crochets / suffixe (« Unit Price (€) », « Revenue_USD », « Poids [kg] »)
mise à part. Deux colonnes de même clé normalisée ne sont jamais réunies : la collision est signalée.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Tuple

# ---------------------------------------------------------------------------
# 1. Concepts
# ---------------------------------------------------------------------------
# Contenus attendus
DATE, NUMBER, IDENT, TEXT, FLAG, ANY = "date", "number", "ident", "text", "flag", "any"
# Familles de confusion (les paires sensibles se décident entre familles)
QTY, MONEY, PRICE, STOCK_F, DATE_F, PRODUCT_F, STORE_F, OTHER = (
    "qty", "money", "price", "stock", "date", "product", "store", "other")


@dataclass(frozen=True)
class Concept:
    key: str
    label: str                  # libellé français montré à l'utilisateur
    group: str                  # dimension | measure | metadata
    content: str                # contenu attendu (DATE, NUMBER…)
    family: str
    field: Optional[str] = None             # champ alimenté directement (vocabulaire de l'assemblage)
    fallback: Optional[str] = None          # champ alimenté à défaut d'un concept direct
    fallback_confirm: bool = False          # ce repli demande une confirmation explicite
    usable: bool = True                     # False : reconnu pour une évolution ultérieure seulement


_C = [
    # dimensions
    Concept("sale_date", "Date de vente", "dimension", DATE, DATE_F, field="date"),
    Concept("order_date", "Date de commande", "dimension", DATE, DATE_F, fallback="date"),
    Concept("invoice_date", "Date de facturation", "dimension", DATE, DATE_F, fallback="date"),
    Concept("delivery_date", "Date de livraison", "dimension", DATE, DATE_F, fallback="date", fallback_confirm=True),
    Concept("period", "Période (semaine, mois)", "dimension", DATE, DATE_F, fallback="date"),
    Concept("period_start", "Début de période", "dimension", DATE, DATE_F, field="start"),
    Concept("period_end", "Fin de période", "dimension", DATE, DATE_F, field="end"),
    Concept("product_id", "Identifiant produit", "dimension", IDENT, PRODUCT_F, field="product_id"),
    Concept("sku", "Référence (SKU)", "dimension", IDENT, PRODUCT_F, field="product_id"),
    Concept("barcode", "Code-barres", "dimension", IDENT, PRODUCT_F, fallback="product_id"),
    Concept("product_name", "Nom du produit", "dimension", TEXT, PRODUCT_F, field="product_label",
            fallback="product_id"),
    Concept("category", "Catégorie / famille", "dimension", TEXT, PRODUCT_F, fallback="product_id"),
    Concept("subcategory", "Sous-catégorie", "dimension", TEXT, PRODUCT_F, fallback="product_id"),
    Concept("brand", "Marque", "dimension", TEXT, OTHER, usable=False),
    Concept("store_id", "Identifiant magasin", "dimension", IDENT, STORE_F, field="store_id"),
    Concept("store_name", "Nom du magasin", "dimension", TEXT, STORE_F, field="store_label", fallback="store_id"),
    Concept("region", "Région / lieu", "dimension", TEXT, OTHER, usable=False),
    Concept("channel", "Canal de vente", "dimension", TEXT, OTHER, usable=False),
    # mesures
    Concept("quantity_sold", "Quantité vendue", "measure", NUMBER, QTY, field="quantity"),
    Concept("quantity_gross", "Quantité brute", "measure", NUMBER, QTY, field="quantity"),
    Concept("quantity_net", "Quantité nette", "measure", NUMBER, QTY, field="quantity"),
    Concept("quantity_returned", "Quantité retournée", "measure", NUMBER, QTY, usable=False),
    Concept("quantity_ordered", "Quantité commandée", "measure", NUMBER, QTY, fallback="quantity",
            fallback_confirm=True),
    Concept("quantity_delivered", "Quantité livrée", "measure", NUMBER, QTY, usable=False),
    Concept("unit_price", "Prix unitaire", "measure", NUMBER, PRICE, field="price"),
    Concept("unit_price_net", "Prix unitaire HT", "measure", NUMBER, PRICE, field="price"),
    Concept("unit_price_gross", "Prix unitaire TTC", "measure", NUMBER, PRICE, field="price"),
    Concept("cost_price", "Prix d'achat / coût", "measure", NUMBER, PRICE, usable=False),
    Concept("revenue", "Chiffre d'affaires", "measure", NUMBER, MONEY, usable=False),
    Concept("revenue_net", "Chiffre d'affaires HT", "measure", NUMBER, MONEY, usable=False),
    Concept("revenue_gross", "Chiffre d'affaires TTC", "measure", NUMBER, MONEY, usable=False),
    Concept("amount", "Montant (nature à préciser)", "measure", NUMBER, MONEY, usable=False),
    Concept("profit", "Marge / bénéfice", "measure", NUMBER, MONEY, usable=False),
    Concept("tax", "Taxe (TVA)", "measure", NUMBER, MONEY, usable=False),
    Concept("discount", "Remise (montant)", "measure", NUMBER, MONEY, fallback="promo"),
    Concept("discount_rate", "Pourcentage de remise", "measure", NUMBER, OTHER, field="promo"),
    Concept("promotion", "Promotion", "measure", FLAG, OTHER, field="promo"),
    Concept("stock_available", "Stock disponible", "measure", NUMBER, STOCK_F, field="stock"),
    Concept("stock_start", "Stock initial", "measure", NUMBER, STOCK_F, fallback="stock", fallback_confirm=True),
    Concept("stock_end", "Stock final", "measure", NUMBER, STOCK_F, field="stock"),
    # métadonnées
    Concept("currency", "Devise", "metadata", TEXT, OTHER, usable=False),
    Concept("unit_of_measure", "Unité de mesure", "metadata", TEXT, OTHER, usable=False),
    Concept("transaction_id", "Identifiant de transaction (ticket)", "metadata", ANY, OTHER, usable=False),
    Concept("order_id", "Identifiant de commande", "metadata", ANY, OTHER, usable=False),
    Concept("customer", "Client", "metadata", ANY, OTHER, usable=False),
    Concept("row", "Numéro de ligne", "metadata", ANY, OTHER, usable=False),
]
CONCEPTS: Dict[str, Concept] = {c.key: c for c in _C}

# Champs du vocabulaire de l'assemblage (`assemble.CONCEPTS`) ; l'import d'un fichier seul dit `on_promo`
FIELDS = ("date", "start", "end", "quantity", "stock", "price", "promo", "store_id", "product_id",
          "product_label", "store_label")
FIELD_LABELS = {"date": "Date de vente", "start": "Début de période", "end": "Fin de période",
                "quantity": "Quantité vendue (unités)", "stock": "Stock", "price": "Prix unitaire",
                "promo": "Promotion", "store_id": "Magasin", "product_id": "Produit",
                "product_label": "Nom du produit", "store_label": "Nom du magasin"}
REQUIRED_FIELDS = ("date", "product_id", "quantity")


def feeds(concept: str) -> List[Tuple[str, bool, bool]]:
    """(champ, direct ?, confirmation requise ?) alimentés par un concept."""
    c = CONCEPTS[concept]
    out: List[Tuple[str, bool, bool]] = []
    if c.field:
        out.append((c.field, True, False))
    if c.fallback and c.fallback != c.field:
        out.append((c.fallback, False, c.fallback_confirm))
    return out


# ---------------------------------------------------------------------------
# 2. Vocabulaire par langue : mot normalisé → classe
# ---------------------------------------------------------------------------
LANGUAGES = ("fr", "en", "es", "de", "pt")
LANGUAGE_LABELS = {"fr": "français", "en": "anglais", "es": "espagnol", "de": "allemand", "pt": "portugais"}

VOCABULARY: Dict[str, Dict[str, List[str]]] = {
    "fr": {
        "QTY": ["quantite", "quantites", "qte", "qt", "qtes", "nb", "nbre", "unites", "pieces", "colis",
                "volume", "quantitee"],
        "SOLD": ["vendu", "vendus", "vendue", "vendues"],
        "SALES": ["vente", "ventes"],
        "MONEY": ["montant", "montants", "total", "valeur", "somme"],
        "REVENUE": ["ca", "chiffre", "affaires", "recette", "recettes"],
        "PRICE": ["prix", "tarif", "pu", "pv", "pvc"],
        "UNIT": ["unitaire", "unit", "unite"],
        "STOCK": ["stock", "stocks", "inventaire", "dispo", "disponible", "reserve"],
        "RETURN": ["retour", "retours", "retourne", "retournee", "retournes", "rendu", "avoir", "avoirs"],
        "ORDER": ["commande", "commandes", "commandee", "commandees", "cde", "cmd", "bon"],
        "DELIVER": ["livraison", "livre", "livree", "livrees", "expedition", "expedie"],
        "INVOICE": ["facture", "factures", "facturation", "fact"],
        "DATE": ["date", "jour", "dt", "horodatage"],
        "PERIOD": ["periode", "mois", "semaine", "annee", "trimestre"],
        "START": ["debut", "depuis", "deb"],
        "END": ["fin", "jusqu", "jusquau"],
        "PRODUCT": ["produit", "produits", "article", "articles", "art", "prod", "marchandise", "item"],
        "SKU": ["sku", "reference", "ref", "refs", "plu"],
        "BARCODE": ["ean", "gencod", "gencode", "barre", "barres", "codebarre", "cb"],
        "STORE": ["magasin", "magasins", "boutique", "site", "pdv", "etablissement", "agence", "succursale",
                  "mag", "enseigne", "point", "depot", "entrepot"],
        "ID": ["id", "code", "numero", "num", "no", "n", "identifiant", "ident", "cle", "matricule"],
        "LABEL": ["libelle", "designation", "desig", "description", "desc", "nom", "intitule", "titre", "lib"],
        "CATEGORY": ["categorie", "famille", "rayon", "gamme", "segment", "univers", "departement"],
        "SUB": ["sous", "souscategorie", "sousfamille"],
        "BRAND": ["marque", "fabricant"],
        "REGION": ["region", "pays", "ville", "zone", "secteur", "localite", "codepostal", "adresse"],
        "CHANNEL": ["canal", "circuit"],
        "CURRENCY": ["devise", "monnaie"],
        "UOM": ["udm", "uom"],
        "PROMO": ["promo", "promotion", "promotions", "offre", "operation", "soldes", "promotionnel"],
        "DISCOUNT": ["remise", "remises", "rabais", "reduction", "ristourne", "escompte"],
        "RATE": ["taux", "pourcentage", "pct", "pourcent"],
        "TAX": ["tva", "taxe", "taxes"],
        "TAX_INCL": ["ttc"],
        "TAX_EXCL": ["ht"],
        "NET": ["net", "nette", "nets"],
        "GROSS": ["brut", "brute", "bruts"],
        "INITIAL": ["initial", "initiale", "ouverture", "veille"],
        "FINAL": ["final", "finale", "cloture", "soir"],
        "COST": ["cout", "achat", "revient", "pa"],
        "PROFIT": ["marge", "benefice"],
        "CUSTOMER": ["client", "clients", "acheteur", "consommateur", "membre", "fidelite"],
        "TRANSACTION": ["ticket", "transaction", "caisse", "panier", "recu"],
        "LINE": ["ligne", "rang", "index"],
        "WEIGHT": ["poids", "kg", "kilo", "kilos", "gramme", "grammes", "litre", "litres"],
    },
    "en": {
        "QTY": ["quantity", "quantities", "qty", "units", "pieces", "pcs", "count", "volume"],
        "SOLD": ["sold"],
        "SALES": ["sales", "sale"],
        "MONEY": ["amount", "total", "value", "sum"],
        "REVENUE": ["revenue", "revenues", "turnover", "gmv", "income", "takings"],
        "PRICE": ["price", "prices"],
        "UNIT": ["unit", "per", "each"],
        "STOCK": ["stock", "inventory", "onhand", "hand", "available", "soh"],
        "RETURN": ["return", "returns", "returned", "refund", "refunds", "refunded"],
        "ORDER": ["order", "orders", "ordered", "purchase", "po"],
        "DELIVER": ["delivery", "delivered", "ship", "shipped", "shipping", "shipment", "dispatch"],
        "INVOICE": ["invoice", "invoiced", "billing", "bill"],
        "DATE": ["date", "day", "ds", "timestamp", "dt"],
        "PERIOD": ["period", "month", "week", "year", "quarter"],
        "START": ["start", "begin", "beginning"],
        "END": ["end", "until", "through"],
        "PRODUCT": ["product", "products", "item", "items", "article", "goods", "merchandise"],
        "SKU": ["sku", "skus", "stockcode", "reference", "ref", "plu", "partnumber", "part"],
        "BARCODE": ["ean", "upc", "gtin", "barcode", "barcodes"],
        "STORE": ["store", "stores", "shop", "shops", "outlet", "branch", "location", "site", "warehouse"],
        "ID": ["id", "code", "no", "nr", "nbr", "num", "number", "key", "identifier", "uid"],
        "LABEL": ["name", "label", "description", "desc", "title"],
        "CATEGORY": ["category", "categories", "family", "department", "dept", "segment", "class", "group"],
        "SUB": ["sub", "subcategory"],
        "BRAND": ["brand", "manufacturer", "make"],
        "REGION": ["region", "country", "city", "state", "zone", "area", "address", "postcode", "zip"],
        "CHANNEL": ["channel"],
        "CURRENCY": ["currency", "ccy"],
        "UOM": ["uom"],
        "PROMO": ["promo", "promotion", "promotions", "onpromotion", "onpromo", "deal", "offer", "campaign"],
        "DISCOUNT": ["discount", "discounts", "markdown", "rebate"],
        "RATE": ["pct", "percent", "percentage", "ratio", "rate"],
        "TAX": ["tax", "vat", "gst"],
        "TAX_INCL": ["incl", "inc"],
        "TAX_EXCL": ["excl", "ex"],
        "NET": ["net"],
        "GROSS": ["gross"],
        "INITIAL": ["opening", "initial", "beginning"],
        "FINAL": ["closing", "final", "ending", "eod"],
        "COST": ["cost", "cogs", "purchase"],
        "PROFIT": ["profit", "margin"],
        "CUSTOMER": ["customer", "customers", "client", "buyer", "member", "loyalty"],
        "TRANSACTION": ["transaction", "receipt", "ticket", "basket", "till", "pos"],
        "LINE": ["line", "row", "index"],
        "WEIGHT": ["weight", "kg", "kgs", "lb", "lbs", "grams", "liters", "litres"],
    },
    "es": {
        "QTY": ["cantidad", "cantidades", "cant", "unidades", "uds", "piezas", "volumen"],
        "SOLD": ["vendido", "vendidos", "vendida", "vendidas"],
        "SALES": ["venta", "ventas"],
        "MONEY": ["importe", "monto", "total", "valor", "suma"],
        "REVENUE": ["facturacion", "ingresos", "ingreso", "recaudacion"],
        "PRICE": ["precio", "precios", "tarifa", "pvp"],
        "UNIT": ["unitario", "unidad"],
        "STOCK": ["stock", "existencias", "existencia", "inventario", "disponible"],
        "RETURN": ["devolucion", "devoluciones", "devuelto", "devueltos", "devuelta", "devueltas"],
        "ORDER": ["pedido", "pedidos", "pedida", "pedidas", "encargo", "orden"],
        "DELIVER": ["entrega", "entregado", "entregada", "envio", "despacho"],
        "INVOICE": ["factura", "facturas", "facturado", "facturada"],
        "DATE": ["fecha", "dia"],
        "PERIOD": ["periodo", "mes", "semana", "ano", "trimestre"],
        "START": ["inicio", "desde"],
        "END": ["fin", "hasta"],
        "PRODUCT": ["producto", "productos", "articulo", "articulos", "item", "mercancia"],
        "SKU": ["sku", "referencia", "ref"],
        "BARCODE": ["ean", "barras", "codigobarras"],
        "STORE": ["tienda", "tiendas", "sucursal", "local", "almacen", "punto"],
        "ID": ["id", "codigo", "cod", "numero", "num", "no", "nro", "clave", "identificador"],
        "LABEL": ["nombre", "descripcion", "denominacion", "titulo"],
        "CATEGORY": ["categoria", "familia", "seccion", "departamento", "linea", "segmento"],
        "SUB": ["sub", "subcategoria", "subfamilia"],
        "BRAND": ["marca", "fabricante"],
        "REGION": ["region", "pais", "ciudad", "provincia", "zona", "direccion"],
        "CHANNEL": ["canal"],
        "CURRENCY": ["moneda", "divisa"],
        "UOM": ["udm"],
        "PROMO": ["promo", "promocion", "promociones", "oferta", "ofertas"],
        "DISCOUNT": ["descuento", "descuentos", "rebaja", "rebajas"],
        "RATE": ["porcentaje", "tasa", "pct"],
        "TAX": ["iva", "impuesto", "impuestos"],
        "TAX_INCL": ["coniva"],
        "TAX_EXCL": ["siniva"],
        "NET": ["neto", "neta", "netos"],
        "GROSS": ["bruto", "bruta", "brutos"],
        "INITIAL": ["inicial", "apertura"],
        "FINAL": ["final", "cierre"],
        "COST": ["coste", "costo", "compra"],
        "PROFIT": ["margen", "beneficio", "ganancia"],
        "CUSTOMER": ["cliente", "clientes", "comprador", "socio"],
        "TRANSACTION": ["ticket", "transaccion", "recibo", "caja"],
        "LINE": ["linea", "fila"],
        "WEIGHT": ["peso", "kg", "kilos", "gramos", "litros"],
    },
    "de": {
        "QTY": ["menge", "mengen", "anzahl", "stueck", "stk", "stck", "einheiten", "volumen"],
        "SOLD": ["verkauft", "verkaufte", "verkaufs", "abverkauf", "absatz"],
        "SALES": ["verkauf", "verkaeufe"],
        "MONEY": ["betrag", "summe", "gesamt", "wert", "gesamtbetrag"],
        "REVENUE": ["umsatz", "umsaetze", "erloes", "erloese", "einnahmen"],
        "PRICE": ["preis", "preise", "vk", "vkpreis", "einzelpreis", "stueckpreis"],
        "UNIT": ["einzel", "einzelpreis", "stueckpreis", "je"],
        "STOCK": ["bestand", "lagerbestand", "lager", "vorrat", "verfuegbar", "inventur"],
        "RETURN": ["retoure", "retouren", "rueckgabe", "rueckgaben", "zurueck", "storno"],
        "ORDER": ["bestellung", "bestellungen", "bestell", "bestellt", "auftrag", "auftrags"],
        "DELIVER": ["liefer", "lieferung", "geliefert", "versand", "auslieferung"],
        "INVOICE": ["rechnung", "rechnungs", "faktura", "berechnet"],
        "DATE": ["datum", "tag", "zeitpunkt"],
        "PERIOD": ["periode", "monat", "woche", "jahr", "quartal", "zeitraum"],
        "START": ["beginn", "start"],
        "END": ["ende"],
        "PRODUCT": ["artikel", "produkt", "produkte", "ware", "waren", "posten"],
        "SKU": ["sku", "artikelnr", "artnr", "referenz", "ref"],
        "BARCODE": ["ean", "gtin", "strichcode", "barcode"],
        "STORE": ["filiale", "filialen", "geschaeft", "laden", "markt", "standort", "niederlassung"],
        "ID": ["id", "nr", "nummer", "code", "schluessel", "kennung"],
        "LABEL": ["name", "bezeichnung", "beschreibung", "titel"],
        "CATEGORY": ["kategorie", "warengruppe", "gruppe", "sortiment", "abteilung", "segment"],
        "SUB": ["unter", "unterkategorie", "untergruppe"],
        "BRAND": ["marke", "hersteller"],
        "REGION": ["region", "land", "stadt", "ort", "bundesland", "gebiet", "plz", "adresse"],
        "CHANNEL": ["kanal", "vertriebskanal", "vertriebsweg"],
        "CURRENCY": ["waehrung"],
        "UOM": ["einheit", "mengeneinheit", "me"],
        "PROMO": ["aktion", "aktionen", "angebot", "angebote", "promo", "promotion"],
        "DISCOUNT": ["rabatt", "rabatte", "nachlass", "skonto", "preisnachlass"],
        "RATE": ["prozent", "satz", "quote", "anteil"],
        "TAX": ["mwst", "ust", "steuer", "mehrwertsteuer"],
        "TAX_INCL": ["inkl"],
        "TAX_EXCL": ["exkl", "zzgl"],
        "NET": ["netto"],
        "GROSS": ["brutto"],
        "INITIAL": ["anfangs", "anfangsbestand", "eroeffnung"],
        "FINAL": ["end", "endbestand", "schluss", "schlussbestand"],
        "COST": ["kosten", "einkauf", "ek", "einkaufspreis"],
        "PROFIT": ["marge", "gewinn", "deckungsbeitrag"],
        "CUSTOMER": ["kunde", "kunden", "kaeufer"],
        "TRANSACTION": ["beleg", "bon", "kassenbon", "transaktion", "kasse", "quittung"],
        "LINE": ["zeile", "position", "pos"],
        "WEIGHT": ["gewicht", "kg", "kilo", "gramm", "liter"],
    },
    "pt": {
        "QTY": ["quantidade", "quantidades", "qtd", "qtde", "quant", "unidades", "pecas", "volume"],
        "SOLD": ["vendido", "vendidos", "vendida", "vendidas"],
        "SALES": ["venda", "vendas"],
        "MONEY": ["valor", "montante", "total", "soma"],
        "REVENUE": ["faturamento", "faturacao", "receita", "receitas", "rendimento"],
        "PRICE": ["preco", "precos", "tarifa"],
        "UNIT": ["unitario", "unitaria", "unidade"],
        "STOCK": ["estoque", "stock", "inventario", "disponivel", "existencias"],
        "RETURN": ["devolucao", "devolucoes", "devolvido", "devolvidos", "devolvida", "devolvidas"],
        "ORDER": ["pedido", "pedidos", "encomenda", "encomendas", "encomendado"],
        "DELIVER": ["entrega", "entregue", "entregues", "envio", "expedicao"],
        "INVOICE": ["fatura", "faturas", "nota", "faturado"],
        "DATE": ["data", "dia"],
        "PERIOD": ["periodo", "mes", "semana", "ano", "trimestre"],
        "START": ["inicio", "desde"],
        "END": ["fim", "ate"],
        "PRODUCT": ["produto", "produtos", "artigo", "artigos", "item", "mercadoria"],
        "SKU": ["sku", "referencia", "ref"],
        "BARCODE": ["ean", "barras", "codigobarras"],
        "STORE": ["loja", "lojas", "filial", "ponto", "armazem"],
        "ID": ["id", "codigo", "cod", "numero", "num", "no", "nr", "chave", "identificador"],
        "LABEL": ["nome", "descricao", "designacao", "titulo"],
        "CATEGORY": ["categoria", "familia", "secao", "departamento", "linha", "segmento"],
        "SUB": ["sub", "subcategoria", "subfamilia"],
        "BRAND": ["marca", "fabricante"],
        "REGION": ["regiao", "pais", "cidade", "estado", "zona", "endereco", "cep"],
        "CHANNEL": ["canal"],
        "CURRENCY": ["moeda", "divisa"],
        "UOM": ["udm"],
        "PROMO": ["promo", "promocao", "promocoes", "oferta", "ofertas"],
        "DISCOUNT": ["desconto", "descontos", "abatimento"],
        "RATE": ["percentual", "porcentagem", "percentagem", "taxa", "pct"],
        "TAX": ["iva", "imposto", "impostos", "icms"],
        "TAX_INCL": ["comiva"],
        "TAX_EXCL": ["semiva"],
        "NET": ["liquido", "liquida", "liquidos"],
        "GROSS": ["bruto", "bruta", "brutos"],
        "INITIAL": ["inicial", "abertura"],
        "FINAL": ["final", "fecho", "fechamento"],
        "COST": ["custo", "compra"],
        "PROFIT": ["margem", "lucro"],
        "CUSTOMER": ["cliente", "clientes", "comprador"],
        "TRANSACTION": ["talao", "recibo", "transacao", "caixa", "cupom", "cupao"],
        "LINE": ["linha"],
        "WEIGHT": ["peso", "kg", "quilos", "gramas", "litros"],
    },
}

# En-têtes entiers (clé normalisée, mots séparés par un espace) → concepts proposés.
# Plusieurs concepts = en-tête ambigu : le contenu, les relations ou l'utilisateur tranchent.
PHRASES: Dict[str, Dict[str, List[str]]] = {
    "fr": {
        "ca": ["revenue"], "chiffre d affaires": ["revenue"], "ca ttc": ["revenue_gross"],
        "ca ht": ["revenue_net"], "pu": ["unit_price"], "pu ttc": ["unit_price_gross"],
        "pu ht": ["unit_price_net"], "pv": ["unit_price"], "pv ttc": ["unit_price_gross"], "pvc": ["unit_price"],
        "qte": ["quantity_sold"], "qt": ["quantity_sold"], "ventes": ["quantity_sold", "revenue"],
        "vente": ["quantity_sold", "revenue"], "volume": ["quantity_sold"], "montant": ["amount"],
        "total": ["amount"], "valeur": ["amount"], "date": ["sale_date"], "jour": ["sale_date"],
        "pdv": ["store_id"], "ean": ["barcode"], "gencod": ["barcode"], "code barre": ["barcode"],
        "famille": ["category"], "rayon": ["category"], "nb tickets": ["transaction_id"],
        "remise": ["discount"], "promo": ["promotion"], "stock": ["stock_available"],
        "designation": ["product_name"], "libelle": ["product_name"], "article": ["product_id"],
        "reference": ["sku"], "ref": ["sku"], "magasin": ["store_id"], "pa": ["cost_price"],
        "point de vente": ["store_id"], "pointdevente": ["store_id"], "du": ["period_start"],
        "au": ["period_end"], "date du jour": ["sale_date"], "canal de vente": ["channel"],
    },
    "en": {
        "sales": ["quantity_sold", "revenue"], "sale": ["quantity_sold", "revenue"],
        "unit sales": ["quantity_sold"], "units": ["quantity_sold"], "volume": ["quantity_sold"],
        "amount": ["amount"], "total": ["amount"], "value": ["amount"], "sales amount": ["revenue"],
        "total amount": ["revenue"], "line total": ["revenue"], "net sales": ["revenue_net", "quantity_net"],
        "gross sales": ["revenue_gross", "quantity_gross"], "revenue": ["revenue"], "date": ["sale_date"],
        "day": ["sale_date"], "ds": ["sale_date"], "sku": ["sku"], "ean": ["barcode"], "upc": ["barcode"],
        "gtin": ["barcode"], "plu": ["sku"], "family": ["category"], "store": ["store_id"],
        "on promotion": ["promotion"], "onpromotion": ["promotion"], "discount": ["discount"],
        "description": ["product_name"], "id": ["row"], "stock": ["stock_available"],
        "invoice": ["transaction_id"], "invoice no": ["transaction_id"], "order id": ["order_id"],
        "price": ["unit_price"], "rate": ["unit_price"], "cost": ["cost_price"], "from": ["period_start"],
        "to": ["period_end"], "valid from": ["period_start"], "valid to": ["period_end"],
        "point of sale": ["store_id"], "pos": ["store_id"], "sales channel": ["channel"],
    },
    "es": {
        "ventas": ["quantity_sold", "revenue"], "venta": ["quantity_sold", "revenue"],
        "importe": ["amount"], "total": ["amount"], "fecha": ["sale_date"], "pvp": ["unit_price_gross"],
        "unidades vendidas": ["quantity_sold"], "familia": ["category"], "punto de venta": ["store_id"],
        "canal de venta": ["channel"],
    },
    "de": {
        "umsatz": ["revenue"], "menge": ["quantity_sold"], "datum": ["sale_date"], "vk": ["unit_price"],
        "vk preis": ["unit_price"], "ek": ["cost_price"], "verkauf": ["quantity_sold", "revenue"],
        "betrag": ["amount"], "warengruppe": ["category"], "ab": ["period_start"], "von": ["period_start"],
        "bis": ["period_end"],
    },
    "pt": {
        "vendas": ["quantity_sold", "revenue"], "venda": ["quantity_sold", "revenue"], "valor": ["amount"],
        "total": ["amount"], "data": ["sale_date"], "faturamento": ["revenue"], "receita": ["revenue"],
        "ponto de venda": ["store_id"], "canal de venda": ["channel"], "de": ["period_start"],
        "ate": ["period_end"],
    },
}

# ---------------------------------------------------------------------------
# Index construits une fois
# ---------------------------------------------------------------------------
WORD_CLASSES: Dict[str, FrozenSet[str]] = {}
WORD_LANGS: Dict[str, FrozenSet[str]] = {}
_wc: Dict[str, set] = {}
_wl: Dict[str, set] = {}
for _lang, _classes in VOCABULARY.items():
    for _cls, _words in _classes.items():
        for _w in _words:
            _wc.setdefault(_w, set()).add(_cls)
            _wl.setdefault(_w, set()).add(_lang)
WORD_CLASSES = {w: frozenset(c) for w, c in _wc.items()}
WORD_LANGS = {w: frozenset(c) for w, c in _wl.items()}
PHRASE_CONCEPTS: Dict[str, Tuple[str, ...]] = {}
PHRASE_LANGS: Dict[str, FrozenSet[str]] = {}
_pl: Dict[str, set] = {}
for _lang, _phrases in PHRASES.items():
    for _p, _cs in _phrases.items():
        PHRASE_CONCEPTS[_p] = tuple(dict.fromkeys(PHRASE_CONCEPTS.get(_p, ()) + tuple(_cs)))
        _pl.setdefault(_p, set()).add(_lang)
PHRASE_LANGS = {p: frozenset(ls) for p, ls in _pl.items()}
_LONG_WORDS = sorted((w for w in WORD_CLASSES if len(w) >= 4), key=len, reverse=True)

# Unités et devises reconnues dans un en-tête (« (€) », « [kg] », « _USD »)
CURRENCY_MARKS = {"€": "EUR", "eur": "EUR", "euro": "EUR", "euros": "EUR", "$": "USD", "usd": "USD",
                  "£": "GBP", "gbp": "GBP", "chf": "CHF", "brl": "BRL", "r$": "BRL", "mxn": "MXN",
                  "cad": "CAD", "xof": "XOF", "xaf": "XAF", "fcfa": "XAF", "mad": "MAD", "dzd": "DZD",
                  "tnd": "TND", "cfa": "XAF"}
UNIT_MARKS = {"kg": "kg", "kgs": "kg", "g": "g", "gr": "g", "l": "l", "litre": "l", "litres": "l", "ml": "ml",
              "lb": "lb", "lbs": "lb", "u": "unité", "pcs": "unité", "pc": "unité", "%": "%", "pct": "%"}
TECHNICAL_AFFIXES = {"col", "fld", "field", "champ", "var", "attr", "x", "f", "c", "tbl", "dim", "fact", "src"}


def fold(text: str) -> str:
    """Minuscules sans accents, espaces Unicode → espace ordinaire (pour la recherche dans le vocabulaire)."""
    t = unicodedata.normalize("NFKD", str(text))
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = t.replace("ß", "ss").replace("æ", "ae").replace("œ", "oe").replace("Œ", "oe").replace("Æ", "ae")
    t = re.sub(r"[\s\u00a0\u2000-\u200b\u202f\u205f\u3000]+", " ", t)
    return t.lower()


def memory_key(text: str) -> str:
    """Clé de mémoire d'un en-tête : casse, accents, espaces et ponctuation ignorés, écritures non latines
    gardées (« Qté vendue » = « QTE_VENDUE » ; « 数量 » reste « 数量 », jamais une clé vide)."""
    t = fold(unicodedata.normalize("NFKC", str(text)))
    return re.sub(r"[\W_]+", "", t, flags=re.UNICODE)


def _split_glued(t: str, depth: int = 0) -> Optional[List[str]]:
    """« qtevendue » → [qte, vendue] ; « verkaufsmenge » → [verkaufs, menge]. Mots exacts seulement."""
    if t in WORD_CLASSES:
        return [t]
    if depth > 3 or len(t) < 4:
        return None
    for i in range(len(t) - 2, 1, -1):
        head = t[:i]
        if head in WORD_CLASSES and len(head) >= 2:
            rest = _split_glued(t[i:], depth + 1)
            if rest:
                return [head] + rest
    return None


def _fuzzy(t: str) -> Optional[str]:
    """Pluriel, faute de frappe ou abréviation sans ambiguïté (« produits », « quantitee », « desig »)."""
    if len(t) < 4:
        return None
    longer = {w for w in _LONG_WORDS if t.startswith(w) and len(t) - len(w) <= 2}
    if len(longer) == 1:
        return longer.pop()
    abbrev = {w for w in _LONG_WORDS if w.startswith(t)} if len(t) >= 4 else set()
    if abbrev and len({WORD_CLASSES[w] for w in abbrev}) == 1:
        return sorted(abbrev, key=len)[0]
    if len(t) >= 6:
        import difflib
        close = difflib.get_close_matches(t, _LONG_WORDS, n=3, cutoff=0.86)
        if close and len({WORD_CLASSES[w] for w in close}) == 1:
            return close[0]
    return None


@dataclass(frozen=True)
class HeaderName:
    """Un en-tête lu : original, position, identifiant stable, formes de recherche, unité ou devise."""
    column_id: str
    position: int
    original: str
    key: str                    # clé de mémoire (memory_key)
    words: Tuple[str, ...]      # mots reconnus (après découpage et rapprochement)
    raw_words: Tuple[str, ...]  # mots du nom, avant rapprochement
    phrase: str                 # mots du nom séparés par un espace, sans unité ni affixe technique
    currency: Optional[str] = None
    unit: Optional[str] = None
    classes: FrozenSet[str] = field(default_factory=frozenset)
    languages: FrozenSet[str] = field(default_factory=frozenset)
    fuzzy: Tuple[Tuple[str, str], ...] = ()     # (mot écrit, mot rapproché)


def read_header(name: str, position: int) -> HeaderName:
    original = str(name)
    text = original
    currency = unit = None
    # unités ou devises entre parenthèses / crochets
    for inner in re.findall(r"[\(\[\{]([^\)\]\}]{1,12})[\)\]\}]", text):
        mark = fold(inner).strip()
        if mark in CURRENCY_MARKS or inner.strip() in CURRENCY_MARKS:
            currency = CURRENCY_MARKS.get(mark) or CURRENCY_MARKS.get(inner.strip())
            text = text.replace(f"({inner})", " ").replace(f"[{inner}]", " ")
        elif mark in UNIT_MARKS:
            unit = UNIT_MARKS[mark]
            text = text.replace(f"({inner})", " ").replace(f"[{inner}]", " ")
    for sym in ("€", "$", "£", "%"):
        if sym in text:
            if sym == "%":
                unit = unit or "%"
            else:
                currency = currency or CURRENCY_MARKS[sym]
            text = text.replace(sym, " ")
    # CamelCase : « QuantiteVendue » → « Quantite Vendue » ; « SKUCode » → « SKU Code »
    text = re.sub(r"([a-zà-ÿ])([A-ZÀ-Þ])", r"\1 \2", text)
    text = re.sub(r"([A-ZÀ-Þ]+)([A-ZÀ-Þ][a-zà-ÿ])", r"\1 \2", text)
    text = re.sub(r"([A-Za-z])(\d)", r"\1 \2", text)
    folded = fold(text)
    raw = [t for t in re.split(r"[^a-z0-9]+", folded) if t]
    # suffixes / préfixes de devise ou d'unité (« Revenue_USD », « poids_kg »), affixes techniques (« col_ »)
    kept: List[str] = []
    for i, t in enumerate(raw):
        edge = i == 0 or i == len(raw) - 1
        if len(raw) > 1 and edge and t in CURRENCY_MARKS and t not in WORD_CLASSES:
            currency = currency or CURRENCY_MARKS[t]
            continue
        if len(raw) > 1 and edge and t in UNIT_MARKS and t not in WORD_CLASSES and t not in ("u",):
            unit = unit or UNIT_MARKS[t]
            continue
        if len(raw) > 1 and edge and t in TECHNICAL_AFFIXES and t not in WORD_CLASSES:
            continue
        if t.isdigit():
            continue
        kept.append(t)
    words: List[str] = []
    fuzzy: List[Tuple[str, str]] = []
    for t in kept:
        if t in WORD_CLASSES:
            words.append(t)
            continue
        glued = _split_glued(t) if len(t) > 4 else None
        if glued:
            words += glued
            continue
        near = _fuzzy(t)
        if near:
            words.append(near)
            fuzzy.append((t, near))
        else:
            words.append(t)
    classes = frozenset(c for w in words for c in WORD_CLASSES.get(w, ()))
    langs = frozenset(lg for w in words for lg in WORD_LANGS.get(w, ()))
    phrase = " ".join(kept)
    if phrase in PHRASE_LANGS:
        langs = langs | PHRASE_LANGS[phrase]
    return HeaderName(column_id=f"c{position}", position=position, original=original, key=memory_key(original),
                      words=tuple(words), raw_words=tuple(kept), phrase=phrase, currency=currency, unit=unit,
                      classes=classes, languages=langs, fuzzy=tuple(fuzzy))


def read_headers(names: List[str]) -> Tuple[List[HeaderName], List[Tuple[str, ...]]]:
    """En-têtes lus + collisions (colonnes distinctes de même clé normalisée : jamais réunies)."""
    heads = [read_header(n, i) for i, n in enumerate(names)]
    by_key: Dict[str, List[str]] = {}
    for h in heads:
        if h.key:
            by_key.setdefault(h.key, []).append(h.column_id)
    return heads, [tuple(ids) for ids in by_key.values() if len(ids) > 1]


# ---------------------------------------------------------------------------
# Concepts désignés par le nom : la combinaison des classes de mots décide
# ---------------------------------------------------------------------------
CODE_WORDS = frozenset({"code", "codigo", "cod", "kode", "codice"})


def name_evidence(h: HeaderName) -> Dict[str, Tuple[float, str]]:
    """Concept → (force du nom 0-1, raison en français). 1,0 = en-tête connu tel quel ; 0,85 = combinaison
    de mots sans équivoque ; 0,6-0,7 = indice partiel ; les en-têtes ambigus proposent plusieurs concepts."""
    out: Dict[str, Tuple[float, str]] = {}

    def put(concept: str, value: float, why: str) -> None:
        if value > out.get(concept, (0.0, ""))[0]:
            out[concept] = (value, why)

    if h.phrase in PHRASE_CONCEPTS:
        cs = PHRASE_CONCEPTS[h.phrase]
        if h.currency:            # « Ventes (€) » : une devise exclut la lecture en unités
            cs = tuple(c for c in cs if CONCEPTS[c].family not in (QTY, STOCK_F)) or cs
        for c in cs:
            put(c, 1.0 if len(cs) == 1 else 0.6,
                f"« {h.original} » est un nom connu" + (" mais ambigu" if len(cs) > 1 else ""))
    C = h.classes
    has = C.__contains__
    quoted = f"« {h.original} »"
    # mesure : « Prix article », « Nb articles » ne désignent pas le produit. « vente » seul n'en fait pas une
    # (« Point de vente », « Date de vente », « Canal de vente »).
    measure = has("QTY") or has("PRICE") or has("MONEY") or has("REVENUE") or has("STOCK") or has("DISCOUNT") \
        or has("PROMO") or has("TAX") or has("PROFIT") or has("COST")
    money = has("MONEY") or has("REVENUE") or h.currency is not None
    context = has("STORE") or has("CHANNEL") or has("DATE") or has("PERIOD") or has("CUSTOMER") or \
        has("REGION") or has("TRANSACTION") or has("ID") or has("CATEGORY") or has("PRODUCT")
    # dates
    if has("DATE") or (has("PERIOD") and not measure):
        if has("START"):
            put("period_start", 0.95, f"{quoted} désigne un début de période")
        elif has("END") and not (has("STOCK") or has("QTY")):
            put("period_end", 0.95, f"{quoted} désigne une fin de période")
        elif has("DELIVER"):
            put("delivery_date", 0.95, f"{quoted} désigne une date de livraison")
        elif has("INVOICE"):
            put("invoice_date", 0.95, f"{quoted} désigne une date de facturation")
        elif has("ORDER"):
            put("order_date", 0.95, f"{quoted} désigne une date de commande")
        elif has("DATE"):
            put("sale_date", 0.95 if not measure else 0.7, f"{quoted} contient le mot « date »"
                if "date" in h.words else f"{quoted} désigne une date")
        else:
            put("period", 0.8, f"{quoted} désigne une période")
        if has("DATE") and not (has("QTY") or has("PRICE") or has("MONEY")):
            return out
    elif has("START") and not measure and len(C) <= 2:
        put("period_start", 0.6, f"{quoted} évoque un début")
    elif has("END") and not measure and len(C) <= 2:
        put("period_end", 0.6, f"{quoted} évoque une fin")
    # quantités
    qty_word = has("QTY") or (has("SOLD") and not money and not has("PRICE") and not has("DATE"))
    if qty_word and not has("PRICE") and not (has("MONEY") or has("REVENUE")):
        if has("STOCK"):
            put("stock_available", 0.9, f"{quoted} désigne une quantité en stock")
        elif has("RETURN"):
            put("quantity_returned", 0.95, f"{quoted} désigne une quantité retournée")
        elif has("ORDER") and not has("SOLD"):
            put("quantity_ordered", 0.9, f"{quoted} désigne une quantité commandée")
        elif has("DELIVER"):
            put("quantity_delivered", 0.9, f"{quoted} désigne une quantité livrée")
        elif has("NET"):
            put("quantity_net", 0.9, f"{quoted} désigne une quantité nette")
        elif has("GROSS"):
            put("quantity_gross", 0.9, f"{quoted} désigne une quantité brute")
        elif has("WEIGHT") and not has("QTY"):
            put("quantity_sold", 0.7, f"{quoted} désigne un poids vendu")
        else:
            strong = has("SOLD") or has("SALES") or (has("QTY") and not has("PRODUCT") and not has("TRANSACTION"))
            put("quantity_sold", 0.9 if strong else 0.7,
                f"{quoted} désigne une quantité" + (" vendue" if has("SOLD") or has("SALES") else ""))
    elif has("WEIGHT") and not money and not has("PRICE"):
        put("quantity_sold", 0.6, f"{quoted} désigne un poids (vente au poids ?)")
    elif has("RETURN") and not money and not has("PRICE") and not has("DATE"):
        put("quantity_returned", 0.85, f"{quoted} désigne des retours")
    # stock
    if has("STOCK") and not qty_word and not has("PRICE") and not money:
        if has("ID") or "stockcode" in h.words:
            put("sku", 0.8, f"{quoted} est un code d'article (« StockCode »)")
            put("stock_available", 0.3, f"{quoted} contient « stock »")
        elif has("INITIAL") or has("START"):
            put("stock_start", 0.9, f"{quoted} désigne un stock initial")
        elif has("FINAL") or has("END"):
            put("stock_end", 0.95, f"{quoted} désigne un stock final")
        else:
            put("stock_available", 0.9, f"{quoted} désigne un stock")
    # prix
    unit_marker = has("UNIT")
    if has("PRICE") or (unit_marker and money):
        if has("COST"):
            put("cost_price", 0.9, f"{quoted} désigne un prix d'achat (coût)")
        elif has("TAX_INCL") or (has("GROSS") and not has("QTY")):
            put("unit_price_gross", 0.9, f"{quoted} désigne un prix TTC")
        elif has("TAX_EXCL") or has("NET"):
            put("unit_price_net", 0.9, f"{quoted} désigne un prix HT")
        elif has("QTY") or has("SALES") and has("MONEY"):
            put("unit_price", 0.5, f"{quoted} mêle prix et quantité")
        else:
            put("unit_price", 0.9, f"{quoted} désigne un prix")
    elif has("COST"):
        put("cost_price", 0.8, f"{quoted} désigne un coût")
    # montants
    if (has("MONEY") or has("REVENUE")) and not has("PRICE") and not unit_marker:
        if has("DISCOUNT"):
            put("discount", 0.9, f"{quoted} désigne un montant de remise")
        elif has("TAX") and not has("TAX_INCL"):
            put("tax", 0.85, f"{quoted} désigne un montant de taxe")
        elif has("PROFIT"):
            put("profit", 0.9, f"{quoted} désigne une marge")
        elif has("RETURN"):
            put("amount", 0.6, f"{quoted} désigne un montant de retours")
        elif has("TAX_INCL") or has("GROSS"):
            put("revenue_gross", 0.9, f"{quoted} désigne un chiffre d'affaires TTC")
        elif has("TAX_EXCL") or has("NET"):
            put("revenue_net", 0.9, f"{quoted} désigne un chiffre d'affaires HT")
        elif has("REVENUE") or has("SALES") or has("SOLD"):
            put("revenue", 0.9, f"{quoted} désigne un chiffre d'affaires")
        elif not qty_word:
            put("amount", 0.8, f"{quoted} désigne un montant (chiffre d'affaires, prix ou autre ?)")
    # « Sales » / « Ventes » seul (ou avec une devise) : quantité ou chiffre d'affaires
    if has("SALES") and not qty_word and not has("PRICE") and not (has("MONEY") or has("REVENUE")) \
            and not context:
        if h.currency:
            put("revenue", 0.9, f"{quoted} porte une devise ({h.currency}) : un montant")
        else:
            put("quantity_sold", 0.6, f"{quoted} peut désigner des unités vendues")
            put("revenue", 0.6, f"{quoted} peut désigner un chiffre d'affaires")
    if h.currency and not (has("PRICE") or has("MONEY") or has("REVENUE") or has("SALES") or has("COST")
                           or has("DISCOUNT") or has("TAX") or has("PROFIT")):
        put("amount", 0.7, f"{quoted} porte une devise ({h.currency})")
    # promotions et remises
    if has("PROMO"):
        put("promotion", 0.95, f"{quoted} désigne une promotion")
    if has("DISCOUNT") and not money:
        if has("RATE") or h.unit == "%":
            put("discount_rate", 0.95, f"{quoted} désigne un pourcentage de remise")
        else:
            put("discount_rate", 0.7, f"{quoted} désigne une remise (taux ou montant)")
            put("discount", 0.6, f"{quoted} désigne une remise (taux ou montant)")
    if has("TAX") and not (money or has("PRICE")):
        put("tax", 0.7, f"{quoted} désigne une taxe")
    if has("PROFIT") and not money:
        put("profit", 0.85, f"{quoted} désigne une marge")
    # produits
    if has("BARCODE") and not measure:
        put("barcode", 0.95, f"{quoted} désigne un code-barres")
    if (has("SKU") or "stockcode" in h.words) and not measure:
        put("sku", 0.95, f"{quoted} désigne une référence d'article")
    if has("CATEGORY") and not measure:
        if has("SUB"):
            put("subcategory", 0.9, f"{quoted} désigne une sous-catégorie")
        else:
            put("category", 0.9, f"{quoted} désigne une catégorie ou une famille")
    if has("BRAND") and not measure:
        put("brand", 0.9, f"{quoted} désigne une marque")
    if has("PRODUCT") and not measure and not has("CATEGORY") and not has("SOLD"):
        if has("LABEL"):
            put("product_name", 0.95, f"{quoted} désigne le nom du produit")
        elif has("ID") or not (has("STORE") or has("TRANSACTION") or has("CUSTOMER") or has("ORDER")):
            put("product_id", 0.95 if has("ID") else 0.85, f"{quoted} désigne le produit")
            put("product_name", 0.4, f"{quoted} peut être le nom du produit")
    # magasins
    if has("STORE") and not measure and not has("PRODUCT"):
        if has("LABEL"):
            put("store_name", 0.95, f"{quoted} désigne le nom du magasin")
        else:
            put("store_id", 0.95 if has("ID") or len(C) == 1 else 0.8, f"{quoted} désigne le magasin")
            put("store_name", 0.3, f"{quoted} peut être le nom du magasin")
    if has("LABEL") and not (has("PRODUCT") or has("STORE") or has("CUSTOMER") or has("TRANSACTION")
                             or has("CATEGORY") or has("BRAND") or has("REGION") or has("CHANNEL")):
        put("product_name", 0.8, f"{quoted} désigne un libellé (produit ?)")
        put("store_name", 0.3, f"{quoted} désigne un libellé")
    # métadonnées
    if has("REGION") and not (has("STORE") or has("PRODUCT")):
        put("region", 0.9, f"{quoted} désigne un lieu")
    if has("CHANNEL"):
        put("channel", 0.9, f"{quoted} désigne un canal de vente")
    if has("CURRENCY") and not has("PRICE"):
        put("currency", 0.95, f"{quoted} désigne une devise")
    if has("UOM") or h.phrase in ("unite de mesure", "unit of measure", "unidad de medida", "unidade de medida"):
        put("unit_of_measure", 0.9, f"{quoted} désigne une unité de mesure")
    if has("CUSTOMER"):
        put("customer", 0.95, f"{quoted} désigne un client")
    if has("TRANSACTION") or (has("INVOICE") and not has("DATE")) or \
            ((has("SALES") or has("SOLD")) and has("ID") and not has("PRODUCT")):
        put("transaction_id", 0.95, f"{quoted} désigne un ticket ou une transaction")
    if has("ORDER") and has("ID") and not (has("QTY") or has("DATE")):
        put("order_id", 0.95, f"{quoted} désigne une commande")
    elif has("ORDER") and not (measure or has("DATE") or has("SOLD") or has("PRODUCT") or has("CUSTOMER")):
        # « Commandes fournisseur » : des quantités commandées, pas des ventes (confirmation si choisi)
        put("quantity_ordered", 0.75, f"{quoted} désigne des commandes, pas des ventes")
        put("order_id", 0.4, f"{quoted} peut désigner un numéro de commande")
    if has("LINE"):
        put("row", 0.9, f"{quoted} désigne un numéro de ligne")
    if C and C <= {"ID"}:
        if h.words and set(h.words) <= CODE_WORDS:
            # « Code », « Código » seuls : dans un fichier de ventes, en général le code de l'article
            put("product_id", 0.7, f"{quoted} est un code (de l'article ?)")
            put("row", 0.3, f"{quoted} est un code sans précision")
        else:
            put("row", 0.5, f"{quoted} est un identifiant sans précision")
            put("product_id", 0.4, f"{quoted} est un identifiant sans précision")
    if h.unit == "%" and "discount" in out:
        # « Remise % » : un taux, pas un montant
        put("discount_rate", out["discount"][0], f"{quoted} désigne un pourcentage de remise")
        out["discount"] = (0.5, out["discount"][1])
    return out
