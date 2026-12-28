"""Contrat versionné `horizon.inventory` (M05-L01, D-M05-05).

Huit tables facultatives : relevés de stock, lignes de commande, réceptions, délais fournisseur, contraintes de
commande, calendriers (ouverture et livraison, distincts), coûts, péremption. Une entreprise qui n'en fournit aucune
garde Horizon tel quel.

Règles :

- **Provenance sur chaque ligne** : date d'effet (`effective_date`), date de connaissance (`known_at`), source,
  version (attribuée à l'import), unité (pour les quantités), statut de la valeur, statut de validation.
- **Statut de la valeur** : `connue` (relevée), `déclarée` (hypothèse de l'utilisateur), `estimée` (calculée par
  Horizon, jamais importée), `inconnue`. Une cellule vide est `inconnue`, **jamais 0**.
- **Identifiants** gardés tels qu'écrits : Unicode, zéros initiaux, sans conversion numérique.
- **Mesures de stock distinctes** : physique, disponible, réservé, initial, final, en transit. Aucune n'est additionnée
  à une autre : un stock physique et un stock disponible décrivent souvent la même marchandise.
- **Négatifs selon la sémantique** : un stock physique, réservé, initial ou final négatif est rejeté. Un stock
  disponible négatif (vente à découvert, réservation excédentaire) est accepté avec un avertissement. Une quantité
  commandée, reçue ou annulée négative est rejetée.
- **Unités** : jamais converties ; une unité absente ou incompatible avec l'unité de référence du produit est
  rejetée (`check_units`).
- Aucun message de diagnostic ne contient de valeur brute : seulement des numéros de ligne et des comptes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

SCHEMA = "horizon.inventory"
VERSION = "1.2"           # 1.1 (L09-B) : `item_setting` ; 1.2 (L10-B) : `promotion` ; lots antérieurs relus tels quels

KNOWN, DECLARED, ESTIMATED, UNKNOWN = "connue", "déclarée", "estimée", "inconnue"
VALUE_STATUSES = (KNOWN, DECLARED, ESTIMATED, UNKNOWN)
IMPORTABLE_STATUSES = (KNOWN, DECLARED, UNKNOWN)          # « estimée » est réservé au moteur
VALID, WARNING, REJECTED = "valide", "avertissement", "rejetée"

STOCK_MEASURES = ("physique", "disponible", "reserve", "initial", "final", "en_transit", "attente_clients")
# attente_clients (M05-L08-A, STK-14a) : commandes clients en attente au moment du relevé (≥ 0), jamais déduites du
# disponible
NEGATIVE_ALLOWED = {"disponible"}                          # avertissement seulement
ORDER_STATUSES = ("ouverte", "partiellement_recue", "recue", "annulee")
CALENDAR_KINDS = ("ouverture", "livraison")
PROMOTION_STATUSES = ("prevue", "annulee")              # M05-L10-B : une annulation est une nouvelle version
CALENDAR_STATUSES = ("ouvert", "ferme")
COST_KINDS = ("achat_unitaire", "possession_taux_annuel", "commande_fixe", "rupture_unitaire")
# M05-L09-B : réglages déclarés par article. Valeur connue / inconnue / contrainte explicitement inexistante
# (« aucun_… » = oui) / hypothèse (statut « déclarée ») ; une case vide n'est jamais 0.
ITEM_SETTINGS = {
    "fournisseur": "Fournisseur de réapprovisionnement (identifiant) ; lève l'ambiguïté entre plusieurs fournisseurs.",
    "convention_delai": "jours_calendaires ou jours_de_livraison : unité du délai déclaré.",
    "capacite_stockage": "Capacité de stockage (nombre, avec l'unité de la série).",
    "stock_minimal": "Stock minimal déclaré (nombre, avec l'unité de la série).",
    "aucun_minimum": "oui : aucun minimum de commande (contrainte explicitement inexistante).",
    "aucun_multiple": "oui : aucun multiple de commande.",
    "aucun_conditionnement": "oui : aucun conditionnement (pas d'une unité).",
    "aucun_plafond": "oui : aucun plafond de commande.",
    "nature_unite": "denombrable ou divisible : nature de l'unité de commande.",
    "commandes_ouvertes": "aucune : aucune commande fournisseur en cours (déclaré).",
}
ITEM_SETTING_VALUES = {"convention_delai": ("jours_calendaires", "jours_de_livraison"),
                       "aucun_minimum": ("oui",), "aucun_multiple": ("oui",), "aucun_conditionnement": ("oui",),
                       "aucun_plafond": ("oui",), "nature_unite": ("denombrable", "divisible"),
                       "commandes_ouvertes": ("aucune",)}
ITEM_SETTING_NUMERIC = ("capacite_stockage", "stock_minimal")


@dataclass(frozen=True)
class FieldDef:
    name: str
    type: str                 # id | date | datetime | decimal | int | enum | text
    required: bool
    description: str
    choices: Tuple[str, ...] = ()


PROVENANCE = (
    FieldDef("organization_id", "id", True, "Organisation propriétaire (contrôlée contre celle de l'espace)."),
    FieldDef("effective_date", "date", True, "Date à laquelle l'information est vraie (relevé, commande, réception)."),
    FieldDef("known_at", "datetime", True, "Date à laquelle l'information est connue d'Horizon ou de l'entreprise."),
    FieldDef("source", "text", True, "Origine : fichier, système, saisie."),
    FieldDef("value_status", "enum", False, "connue, déclarée ou inconnue (défaut : connue si renseignée, sinon "
             "inconnue).", IMPORTABLE_STATUSES),
)

TABLES: Dict[str, Dict[str, Any]] = {
    "stock_snapshot": {
        "label": "Relevés de stock",
        "key": ("organization_id", "store_id", "product_id", "measure"),
        "fields": (
            FieldDef("store_id", "id", True, "Magasin ou entrepôt."),
            FieldDef("product_id", "id", True, "Produit, code tel qu'écrit."),
            FieldDef("measure", "enum", True, "Nature de la quantité.", STOCK_MEASURES),
            FieldDef("quantity", "decimal", False, "Quantité ; vide = inconnue (jamais 0)."),
            FieldDef("unit", "text", True, "Unité de la quantité, jamais convertie."),
        ),
        "quantities": ("quantity",),
    },
    "purchase_order_line": {
        "label": "Commandes fournisseur (lignes)",
        "key": ("organization_id", "order_id", "line_id"),
        "fields": (
            FieldDef("order_id", "id", True, "Numéro de commande."),
            FieldDef("line_id", "id", True, "Ligne de commande."),
            FieldDef("supplier_id", "id", True, "Fournisseur."),
            FieldDef("store_id", "id", True, "Magasin ou entrepôt livré."),
            FieldDef("product_id", "id", True, "Produit."),
            FieldDef("ordered_quantity", "decimal", True, "Quantité commandée."),
            FieldDef("cancelled_quantity", "decimal", False, "Quantité annulée (vide = inconnue)."),
            FieldDef("unit", "text", True, "Unité."),
            FieldDef("order_date", "date", True, "Date de commande."),
            FieldDef("expected_receipt_date", "date", False, "Date de réception prévue (peut être future)."),
            FieldDef("status", "enum", True, "État de la ligne.", ORDER_STATUSES),
        ),
        "quantities": ("ordered_quantity", "cancelled_quantity"),
    },
    "receipt": {
        "label": "Réceptions",
        "key": ("organization_id", "receipt_id"),
        "fields": (
            FieldDef("receipt_id", "id", True, "Identifiant de réception."),
            FieldDef("order_id", "id", False, "Commande d'origine (vide = réception hors commande)."),
            FieldDef("line_id", "id", False, "Ligne de commande."),
            FieldDef("store_id", "id", True, "Magasin ou entrepôt."),
            FieldDef("product_id", "id", True, "Produit."),
            FieldDef("received_quantity", "decimal", True, "Quantité reçue (une réception partielle est une ligne)."),
            FieldDef("unit", "text", True, "Unité."),
        ),
        "quantities": ("received_quantity",),
    },
    "lead_time": {
        "label": "Délais fournisseur",
        "key": ("organization_id", "supplier_id", "product_id"),
        "fields": (
            FieldDef("supplier_id", "id", True, "Fournisseur."),
            FieldDef("product_id", "id", False, "Produit (vide = tous les produits du fournisseur)."),
            FieldDef("nominal_days", "decimal", False, "Délai nominal annoncé, en jours."),
        ),
        "quantities": (),
    },
    "order_constraint": {
        "label": "Contraintes de commande",
        "key": ("organization_id", "supplier_id", "product_id"),
        "fields": (
            FieldDef("supplier_id", "id", True, "Fournisseur."),
            FieldDef("product_id", "id", True, "Produit."),
            FieldDef("unit", "text", True, "Unité des quantités ci-dessous."),
            FieldDef("pack_size", "decimal", False, "Conditionnement (colis)."),
            FieldDef("min_order_quantity", "decimal", False, "Quantité minimale."),
            FieldDef("order_multiple", "decimal", False, "Multiple de commande."),
            FieldDef("max_order_quantity", "decimal", False, "Plafond."),
            FieldDef("review_period_days", "decimal", False, "Fréquence de révision, en jours."),
        ),
        "quantities": ("pack_size", "min_order_quantity", "order_multiple", "max_order_quantity"),
    },
    "calendar": {
        "label": "Calendriers d'ouverture et de livraison",
        "key": ("organization_id", "kind", "store_id", "supplier_id"),
        "fields": (
            FieldDef("kind", "enum", True, "ouverture (magasin) ou livraison (réception possible).", CALENDAR_KINDS),
            FieldDef("store_id", "id", True, "Magasin ou entrepôt."),
            FieldDef("supplier_id", "id", False, "Fournisseur (calendrier de livraison propre)."),
            FieldDef("day_status", "enum", True, "ouvert ou fermé ; un jour absent reste inconnu.", CALENDAR_STATUSES),
        ),
        "quantities": (),
    },
    "cost": {
        "label": "Coûts (facultatifs)",
        "key": ("organization_id", "product_id", "supplier_id", "kind"),
        "fields": (
            FieldDef("product_id", "id", True, "Produit."),
            FieldDef("supplier_id", "id", False, "Fournisseur."),
            FieldDef("kind", "enum", True, "Nature du coût.", COST_KINDS),
            FieldDef("amount", "decimal", False, "Montant ; vide = inconnu."),
            FieldDef("currency", "text", False, "Devise ISO 4217 (obligatoire sauf pour un taux)."),
        ),
        "quantities": (),
    },
    "perishability": {
        "label": "Péremption (facultative)",
        "key": ("organization_id", "store_id", "product_id", "lot_id"),
        "fields": (
            FieldDef("store_id", "id", True, "Magasin ou entrepôt."),
            FieldDef("product_id", "id", True, "Produit."),
            FieldDef("lot_id", "id", False, "Lot."),
            FieldDef("shelf_life_days", "decimal", False, "Durée de vie, en jours."),
            FieldDef("expiry_date", "date", False, "Date limite du lot."),
            FieldDef("lot_quantity", "decimal", False, "Quantité du lot."),
            FieldDef("unit", "text", False, "Unité de la quantité du lot."),
        ),
        "quantities": ("lot_quantity",),
    },
    "item_setting": {
        "label": "Réglages par article (facultatifs)",
        "key": ("organization_id", "store_id", "product_id", "setting"),
        "fields": (
            FieldDef("store_id", "id", False, "Magasin ; vide = tous les magasins."),
            FieldDef("product_id", "id", True, "Produit."),
            FieldDef("supplier_id", "id", False, "Fournisseur concerné (facultatif)."),
            FieldDef("setting", "enum", True, "Réglage déclaré.", tuple(ITEM_SETTINGS)),
            FieldDef("value", "text", True, "Valeur déclarée (vide refusé : une absence n'est jamais 0)."),
            FieldDef("unit", "text", False, "Unité d'une capacité ou d'un stock minimal."),
        ),
        "quantities": (),
    },
    "promotion": {
        "label": "Promotions annoncées (facultatives)",
        "key": ("organization_id", "promotion_id", "store_id", "product_id"),
        "fields": (
            FieldDef("promotion_id", "id", True, "Identifiant de l'opération promotionnelle."),
            FieldDef("store_id", "id", False, "Magasin ; vide = tous les magasins."),
            FieldDef("product_id", "id", True, "Produit concerné."),
            FieldDef("start_date", "date", True, "Premier jour de la promotion."),
            FieldDef("end_date", "date", True, "Dernier jour de la promotion (inclus)."),
            FieldDef("status", "enum", True, "prevue ou annulee (une modification ou une annulation est une nouvelle "
                                             "ligne, connue à sa propre date ; le passé n'est jamais réécrit).",
                     PROMOTION_STATUSES),
            FieldDef("description", "text", False, "Libellé de l'opération (facultatif)."),
        ),
        "quantities": (),
    },
}

# champs numériques pour lesquels une valeur négative est une incohérence (rejet de la ligne)
NON_NEGATIVE = {"ordered_quantity", "cancelled_quantity", "received_quantity", "nominal_days", "pack_size",
                "min_order_quantity", "order_multiple", "max_order_quantity", "review_period_days", "amount",
                "shelf_life_days", "lot_quantity"}


class ContractError(ValueError):
    """Table refusée dans son ensemble (message destiné à l'utilisateur, sans valeur brute)."""


def fields(kind: str) -> Tuple[FieldDef, ...]:
    if kind not in TABLES:
        raise ContractError(f"Table inconnue : {kind}. Tables du contrat : {', '.join(TABLES)}.")
    return PROVENANCE + TABLES[kind]["fields"]


def schema() -> Dict[str, Any]:
    """Description publiable du contrat (documentation, interface)."""
    return {"schema": SCHEMA, "version": VERSION, "value_statuses": list(VALUE_STATUSES),
            "tables": {k: {"label": t["label"], "key": list(t["key"]),
                           "fields": [{"name": f.name, "type": f.type, "required": f.required,
                                       "description": f.description,
                                       **({"choices": list(f.choices)} if f.choices else {})}
                                      for f in fields(k)]} for k, t in TABLES.items()}}


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | (s.astype(str).str.strip() == "")


def _rows(mask: pd.Series, limit: int = 5) -> List[int]:
    return [int(i) + 1 for i in np.flatnonzero(mask.to_numpy())[:limit]]


def _decimal(s: pd.Series) -> Tuple[pd.Series, pd.Series]:
    """Nombre strict (point ou virgule décimale) ; renvoie (valeurs, illisibles non vides)."""
    txt = s.astype("string").str.strip().str.replace("\u202f", "", regex=False).str.replace(" ", "", regex=False)
    txt = txt.where(~txt.str.fullmatch(r"-?\d+,\d+", na=False), txt.str.replace(",", ".", regex=False))
    val = pd.to_numeric(txt, errors="coerce")
    bad = val.isna() & ~_blank(s)
    return val.astype(float), bad


@dataclass
class Validation:
    kind: str
    frame: pd.DataFrame                  # lignes normalisées, avec `validation_status` ; rejetées comprises
    issues: List[Dict[str, Any]]
    rejected: int

    @property
    def accepted(self) -> pd.DataFrame:
        return self.frame[self.frame["validation_status"] != REJECTED]

    def to_dict(self) -> Dict[str, Any]:
        return {"schema": SCHEMA, "version": VERSION, "table": self.kind, "rows": int(len(self.frame)),
                "rejected": self.rejected, "issues": self.issues}


def validate(kind: str, df: pd.DataFrame, organization_id: str) -> Validation:
    """Valide une table du contrat (colonnes déjà nommées selon le contrat) pour l'organisation de l'espace.

    Ligne rejetée : champ obligatoire absent, organisation étrangère, date illisible, choix hors liste, négatif
    incohérent, statut « estimée » importé. Une table sans colonne obligatoire ou avec une colonne hors contrat est
    refusée en bloc (`ContractError`)."""
    defs = {f.name: f for f in fields(kind)}
    missing = [n for n, f in defs.items() if f.required and n not in df.columns and n != "organization_id"]
    if missing:
        raise ContractError(f"{TABLES[kind]['label']} : colonne(s) obligatoire(s) absente(s) : {', '.join(missing)}.")
    extra = [c for c in df.columns if c not in defs]
    if extra:
        raise ContractError(f"{TABLES[kind]['label']} : colonne(s) hors contrat : {', '.join(map(str, extra))}.")
    out = pd.DataFrame(index=range(len(df)))
    src = df.reset_index(drop=True)
    reject = pd.Series(False, index=out.index)
    warn = pd.Series(False, index=out.index)
    issues: List[Dict[str, Any]] = []

    def flag(mask: pd.Series, code: str, message: str, level: str = REJECTED) -> None:
        nonlocal reject, warn
        if mask.any():
            issues.append({"code": code, "level": level, "count": int(mask.sum()), "rows": _rows(mask),
                           "message": message})
            if level == REJECTED:
                reject = reject | mask
            else:
                warn = warn | mask

    for name, f in defs.items():
        col = src[name] if name in src.columns else pd.Series([None] * len(src), dtype=object)
        blank = _blank(col)
        if f.type in ("id", "text"):
            # identifiant tel qu'écrit (Unicode, zéros initiaux) ; seuls les blancs de bord sont retirés
            out[name] = col.astype("string").str.strip().where(~blank, None).astype(object)
        elif f.type in ("date", "datetime"):
            val = pd.to_datetime(col.where(~blank, None), errors="coerce", format="mixed", dayfirst=False)
            if getattr(val.dt, "tz", None) is not None:
                val = val.dt.tz_convert("UTC").dt.tz_localize(None)
            flag(val.isna() & ~blank, f"{name}_illisible", f"{name} : date illisible.")
            out[name] = val.dt.normalize() if f.type == "date" else val
        elif f.type == "enum":
            v = col.astype("string").str.strip().str.lower().where(~blank, None).astype(object)
            flag(~blank & ~v.isin(f.choices), f"{name}_hors_liste",
                 f"{name} : valeur hors liste ({', '.join(f.choices)}).")
            out[name] = v
        else:
            val, bad = _decimal(col)
            flag(bad, f"{name}_illisible", f"{name} : nombre illisible.")
            if name in NON_NEGATIVE:
                flag(val < 0, f"{name}_negatif", f"{name} : valeur négative incohérente.")
            out[name] = val
        if f.required and name != "organization_id":
            flag(blank, f"{name}_absent", f"{name} : valeur obligatoire absente.")

    # organisation : celle de l'espace si la colonne manque ; une ligne d'une autre organisation est rejetée
    if "organization_id" not in src.columns:
        out["organization_id"] = organization_id
    else:
        out["organization_id"] = out["organization_id"].where(out["organization_id"].notna(), organization_id)
        flag(out["organization_id"] != organization_id, "organisation_etrangere",
             "Ligne d'une autre organisation : refusée (isolation des organisations).")

    # statut de la valeur : « estimée » n'est jamais importée ; vide → connue si la mesure existe, sinon inconnue
    qty = TABLES[kind]["quantities"]
    vs = out["value_status"]
    flag(vs == ESTIMATED, "statut_estime_importe", "Statut « estimée » réservé au moteur : non importable.")
    main = qty[0] if qty else None
    if main is not None:
        has = out[main].notna()
        default = pd.Series(np.where(has, KNOWN, UNKNOWN), index=out.index, dtype=object)
        out["value_status"] = vs.where(vs.notna(), default)
        flag(out["value_status"].isin([KNOWN, DECLARED]) & ~has, "valeur_absente_mais_connue",
             f"{main} vide avec le statut connue ou déclarée : une absence n'est jamais zéro.")
        flag((out["value_status"] == UNKNOWN) & has, "valeur_presente_mais_inconnue",
             f"{main} renseigné avec le statut inconnue : statut contradictoire.")
    else:
        out["value_status"] = vs.where(vs.notna(), KNOWN)

    _semantic_checks(kind, out, flag)
    status = np.where(reject, REJECTED, np.where(warn, WARNING, VALID))
    out["validation_status"] = status
    return Validation(kind, out, issues, int(reject.sum()))


def _semantic_checks(kind: str, out: pd.DataFrame, flag) -> None:
    if kind == "stock_snapshot":
        q, m = out["quantity"], out["measure"]
        flag((q < 0) & ~m.isin(list(NEGATIVE_ALLOWED)), "stock_negatif",
             "Stock physique, réservé, initial, final ou en transit négatif : incohérent.")
        flag((q < 0) & m.isin(list(NEGATIVE_ALLOWED)), "disponible_negatif",
             "Stock disponible négatif (vente à découvert ou réservation excédentaire) : à vérifier.", WARNING)
    elif kind == "purchase_order_line":
        o, c = out["ordered_quantity"], out["cancelled_quantity"]
        flag(c.notna() & o.notna() & (c > o), "annulation_superieure",
             "Quantité annulée supérieure à la quantité commandée.")
        flag(out["expected_receipt_date"].notna() & (out["expected_receipt_date"] < out["order_date"]),
             "reception_avant_commande", "Réception prévue avant la date de commande.")
        flag((out["status"] == "annulee") & c.notna() & o.notna() & (c < o), "annulation_partielle_statut",
             "Ligne « annulée » avec une annulation partielle : statut à vérifier.", WARNING)
    elif kind == "order_constraint":
        lo, hi = out["min_order_quantity"], out["max_order_quantity"]
        flag(lo.notna() & hi.notna() & (lo > hi), "minimum_superieur_plafond", "Minimum supérieur au plafond.")
        flag((out["pack_size"] == 0) | (out["order_multiple"] == 0), "multiple_nul",
             "Conditionnement ou multiple nul : incohérent.")
    elif kind == "cost":
        need = out["kind"] != "possession_taux_annuel"
        flag(need & out["amount"].notna() & out["currency"].isna(), "devise_absente",
             "Montant sans devise : refusé (aucune devise supposée).")
    elif kind == "perishability":
        flag(out["lot_quantity"].notna() & out["unit"].isna(), "unite_absente", "Quantité de lot sans unité.")
    elif kind == "promotion":
        flag(out["start_date"].notna() & out["end_date"].notna() & (out["end_date"] < out["start_date"]),
             "dates_promotion_incoherentes", "Fin de promotion antérieure à son début.")
    elif kind == "item_setting":
        s, v = out["setting"], out["value"].astype("string").str.strip().str.lower()
        bad = pd.Series(False, index=out.index)
        for name, allowed in ITEM_SETTING_VALUES.items():
            bad |= (s == name) & v.notna() & ~v.isin(list(allowed))
        flag(bad, "valeur_reglage_invalide", "Valeur hors des choix permis pour ce réglage.")
        num = pd.to_numeric(out["value"].astype("string").str.replace(",", ".", regex=False), errors="coerce")
        isnum = s.isin(list(ITEM_SETTING_NUMERIC))
        flag(isnum & v.notna() & (num.isna() | (num < 0)), "valeur_reglage_illisible",
             "Capacité ou stock minimal : nombre positif attendu.")
        flag(isnum & out["unit"].isna(), "unite_absente", "Capacité ou stock minimal sans unité : refusé.")
        out["value"] = out["value"].where(~isnum | num.isna(), num.astype(str))
        choice = s.isin(list(ITEM_SETTING_VALUES))
        out["value"] = out["value"].where(~choice, v)          # choix normalisés (identifiants jamais modifiés)
    flag(out["known_at"].notna() & out["effective_date"].notna() & (out["known_at"] < out["effective_date"])
         & ~_future_allowed(kind, out), "connu_avant_effet",
         "Information connue avant sa date d'effet : seule une commande ou une réception prévue peut l'être.")


def _future_allowed(kind: str, out: pd.DataFrame) -> pd.Series:
    """Une information peut être connue avant sa date d'effet seulement si elle est planifiée : calendriers,
    délais, contraintes, coûts, péremption déclarés à l'avance. Un relevé de stock, une réception ou une commande
    passée (date d'effet = date de commande), jamais. La date de réception PRÉVUE d'une commande peut, elle, être
    future : elle n'est pas la date d'effet de la ligne."""
    allowed = kind not in ("stock_snapshot", "receipt", "purchase_order_line")
    return pd.Series(allowed, index=out.index)


def check_units(frame: pd.DataFrame, reference_units: Mapping[str, str]) -> Tuple[pd.Series, List[Dict[str, Any]]]:
    """Unité de chaque ligne contre l'unité de référence du produit (celle de ses ventes). Aucune conversion.

    Renvoie le masque des lignes incompatibles et le diagnostic. Produit sans unité de référence connue : la ligne
    n'est pas rejetée ici, l'unité déclarée devient la référence (le moteur la contrôlera contre les ventes)."""
    if "unit" not in frame.columns or "product_id" not in frame.columns:
        return pd.Series(False, index=frame.index), []
    ref = frame["product_id"].map(lambda p: reference_units.get(str(p)) if p is not None else None)
    unit = frame["unit"].astype("string").str.strip().str.lower()
    bad = ref.notna() & unit.notna() & (unit != ref.astype("string").str.strip().str.lower())
    issues = ([{"code": "unite_incompatible", "level": REJECTED, "count": int(bad.sum()), "rows": _rows(bad),
                "message": "Unité différente de celle des ventes du produit : refusée, jamais convertie."}]
              if bad.any() else [])
    return bad.fillna(False).astype(bool), issues


def reject_rows(v: Validation, mask: pd.Series, issues: List[Dict[str, Any]]) -> Validation:
    m = mask.reindex(v.frame.index, fill_value=False).to_numpy(bool)
    frame = v.frame.copy()
    frame.loc[m, "validation_status"] = REJECTED
    return Validation(v.kind, frame, v.issues + issues, int((frame["validation_status"] == REJECTED).sum()))


def is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, float) and np.isnan(value))


def quantity_or_none(value: Any) -> Optional[float]:
    """Jamais de 0 à la place d'une valeur absente."""
    return None if is_missing(value) else float(value)
