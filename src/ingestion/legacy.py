"""Adaptateur de compatibilité : historique normalisé actuel → contrat `horizon.sales` (lot M03-L01).

Format source : sortie de `src.workspace.ingest.normalize` ou découpages `data/original/{split}.csv`
(colonnes `date, store_id, product_id, quantity[, price, on_promo, stock]`).

Principes (mission L01 §10) :

- **lecture seule** : le tableau reçu n'est jamais modifié, rien n'est écrit sur disque ;
- **aucune invention** : devise, unité et sémantique de la quantité ne sont jamais supposées ;
- **conversions ambiguës refusées** (`LegacyConversionError`, avec la liste des ambiguïtés) ;
- **pertes signalées** : chaque information que l'ancien format ne contenait pas, ou qu'il a écrasée
  (statut des zéros, provenance des prix), devient un avertissement du rapport de conversion.

L'adaptateur ne remplace ni le pipeline ni le stockage : il sert aux tests de compatibilité et, plus tard,
à la migration explicite des espaces (D07).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from src.ingestion.contract import (
    SINGLE_ENTITY, DatasetMetadata, EntityLevel, ObservationStatus, PriceSource, TransformationRecord,
)

LEGACY_IMPLICIT_STORE = "MAGASIN"          # src.workspace.ingest.SINGLE_STORE (commit 3006a97)
LEGACY_COLUMNS = ("date", "store_id", "product_id", "quantity", "price", "on_promo", "stock")
# colonnes ajoutées par l'import L04 (statut des jours, provenance des prix, lignes négatives à part)
L04_COLUMNS = ("quantity_returned", "price_source", "day_status")
DAY_STATUS_TO_CONTRACT = {"observed": ObservationStatus.OBSERVED, "explicit_zero": ObservationStatus.EXPLICIT_ZERO,
                          "unknown": ObservationStatus.MISSING, "imputed": ObservationStatus.IMPUTED,
                          "closed": ObservationStatus.CLOSED, "stockout": ObservationStatus.STOCKOUT,
                          "invalid": ObservationStatus.INVALID}
PRICE_SOURCES = {"observed": PriceSource.OBSERVED, "carried_forward": PriceSource.CARRIED_FORWARD,
                 "unknown": PriceSource.UNKNOWN}
ADAPTER_VERSION = "1.0.0"


class LegacyConversionError(ValueError):
    def __init__(self, ambiguities: List[str]):
        self.ambiguities = list(ambiguities)
        super().__init__("Conversion refusée, informations ambiguës : " + " | ".join(self.ambiguities))


@dataclass(frozen=True)
class LegacyContext:
    """Ce que l'on sait de l'import historique. Chaque champ à None = inconnu (jamais supposé)."""
    organization_id: str
    workspace_id: str
    quantity_semantics: Optional[str] = None      # "gross" | "net" (ING-07 : l'ancien format ne le dit pas)
    missing_days: Optional[str] = None            # "zero" | "unknown" (workspace.json → missing_days)
    implicit_store: Optional[bool] = None         # True si l'import n'avait pas de colonne magasin
    currency: Optional[str] = None                # obligatoire si la colonne price existe
    unit_of_measure: Optional[str] = None         # facultatif : laissé non déclaré si inconnu


@dataclass
class LegacyConversion:
    frame: pd.DataFrame
    metadata: DatasetMetadata
    losses: List[str] = field(default_factory=list)       # informations perdues ou non reconstructibles


def infer_context_from_meta(meta: dict, organization_id: str, workspace_id: str) -> LegacyContext:
    """Lit `workspace.json` d'un espace existant **sans rien supposer** : seuls les faits enregistrés sont
    repris (correspondance de colonnes, mode des jours absents, note de retours écartés)."""
    mapping = meta.get("mapping") or {}
    notes = " ".join(meta.get("notes") or [])
    implicit = None
    if mapping:
        implicit = not bool(mapping.get("store_id"))
    semantics = "gross" if "ligne(s) de retour (quantité négative) écartée(s)" in notes else None
    target = (meta.get("stats") or {}).get("target")       # imports L04 : cible déclarée
    if target in ("quantity_sold", "quantity_net"):
        semantics = "gross" if target == "quantity_sold" else "net"
    return LegacyContext(organization_id=organization_id, workspace_id=workspace_id,
                         quantity_semantics=semantics, missing_days=meta.get("missing_days"),
                         implicit_store=implicit)


def from_legacy_frame(legacy: pd.DataFrame, ctx: LegacyContext) -> LegacyConversion:
    """Convertit un historique normalisé historique en tableau canonique + métadonnées.

    Lève LegacyConversionError si une information nécessaire n'est pas connue de façon certaine."""
    ambiguities: List[str] = []
    missing_cols = [c for c in ("date", "store_id", "product_id", "quantity") if c not in legacy.columns]
    if missing_cols:
        ambiguities.append(f"colonnes historiques absentes : {missing_cols}")
    extra = [c for c in legacy.columns if c not in LEGACY_COLUMNS + L04_COLUMNS]
    if extra:
        ambiguities.append(f"colonnes inconnues de l'ancien format : {extra}")
    if ctx.quantity_semantics not in ("gross", "net"):
        ambiguities.append("sémantique de « quantity » inconnue (brute ou nette selon le seuil de 5 %, ING-07) : "
                           "préciser quantity_semantics='gross' ou 'net'")
    if ctx.missing_days not in ("zero", "unknown"):
        ambiguities.append("politique des jours absents inconnue : préciser missing_days ('zero' ou 'unknown')")
    if "price" in legacy.columns and legacy["price"].notna().any() and not ctx.currency:
        ambiguities.append("prix présents sans devise connue : préciser currency (aucune devise n'est supposée)")
    stores = set(legacy["store_id"].dropna().astype(str)) if "store_id" in legacy.columns else set()
    if SINGLE_ENTITY in stores and ctx.implicit_store is None:      # identifiant réservé (L04, ING-25)
        ctx = LegacyContext(**{**ctx.__dict__, "implicit_store": True})
    if "day_status" in legacy.columns:
        bad = set(legacy["day_status"].dropna().astype(str)) - set(DAY_STATUS_TO_CONTRACT)
        if bad:
            ambiguities.append(f"statuts de jour inconnus : {sorted(bad)}")
    if LEGACY_IMPLICIT_STORE in stores and ctx.implicit_store is None:
        ambiguities.append(f"magasin « {LEGACY_IMPLICIT_STORE} » : implicite ou vrai magasin de ce nom ? "
                           "préciser implicit_store")
    if ctx.implicit_store and stores - {LEGACY_IMPLICIT_STORE, SINGLE_ENTITY}:
        ambiguities.append("implicit_store=True mais plusieurs magasins présents : hypothèse refusée (D01)")
    if "on_promo" in legacy.columns:
        promo = pd.to_numeric(legacy["on_promo"], errors="coerce")
        if (promo.notna() & ~promo.isin([0, 1])).any():
            ambiguities.append("on_promo contient des valeurs autres que 0/1 (taux de remise ou nombre "
                               "d'articles ?) : conversion en vrai/faux refusée")
    if ambiguities:
        raise LegacyConversionError(ambiguities)

    src = legacy.copy(deep=True)                  # l'entrée n'est jamais modifiée
    losses: List[str] = []
    rules: List[TransformationRecord] = []
    out = pd.DataFrame(index=src.index)
    out["date"] = pd.to_datetime(src["date"], errors="raise").dt.normalize() if not \
        pd.api.types.is_datetime64_any_dtype(src["date"]) else src["date"].dt.normalize()
    implicit = bool(ctx.implicit_store)
    out["entity_id"] = np.where(src["store_id"].astype(str).isin([LEGACY_IMPLICIT_STORE, SINGLE_ENTITY]),
                                SINGLE_ENTITY, src["store_id"].astype(str)) if implicit else src["store_id"].astype(str)
    if implicit:
        rules.append(TransformationRecord("legacy.implicit_store", ADAPTER_VERSION,
                                          f"« {LEGACY_IMPLICIT_STORE} » → {SINGLE_ENTITY} (magasin implicite déclaré)",
                                          int(len(src))))
    out["product_id"] = src["product_id"].astype(str)

    q = pd.to_numeric(src["quantity"], errors="raise").astype("float64")
    target = "quantity_sold" if ctx.quantity_semantics == "gross" else "quantity_net"
    out[target] = q
    if "quantity_returned" in src.columns:
        out["quantity_returned"] = pd.to_numeric(src["quantity_returned"], errors="raise").astype("float64")
    if target == "quantity_net" and "day_status" not in src.columns:
        losses.append("quantités brutes et retours non séparés dans l'ancien format : seule la quantité nette "
                      "est disponible (aucune reconstruction du brut, D02)")

    known = q.notna()
    zero = known & (q == 0)
    if "day_status" in src.columns:              # import L04 : statut conservé, rien à deviner
        out["observation_status"] = src["day_status"].astype(str).map(
            lambda v: DAY_STATUS_TO_CONTRACT[v].value).to_numpy()
        if ctx.missing_days == "zero":
            rules.append(TransformationRecord("legacy.missing_days_zero", ADAPTER_VERSION,
                                              "jours absents complétés à zéro (politique de l'espace)",
                                              int((src["day_status"] == "imputed").sum())))
    status = pd.Series(ObservationStatus.MISSING.value, index=src.index, dtype=object)
    status[known & ~zero] = ObservationStatus.OBSERVED.value
    if "day_status" in src.columns:
        pass
    elif ctx.missing_days == "zero":
        status[zero] = ObservationStatus.IMPUTED.value
        losses.append(f"{int(zero.sum())} zéro(s) : l'ancien format ne distingue pas un zéro écrit d'un jour absent "
                      "complété à zéro ; tous marqués « imputed » (politique legacy.missing_days_zero)")
        rules.append(TransformationRecord("legacy.missing_days_zero", ADAPTER_VERSION,
                                          "jours absents complétés à zéro par l'import historique", int(zero.sum())))
    else:
        status[zero] = ObservationStatus.EXPLICIT_ZERO.value
    if (~known).any() and "day_status" not in src.columns:
        losses.append(f"{int((~known).sum())} quantité(s) inconnue(s) : la cause (jour absent, total négatif, "
                      "valeur aberrante) n'est pas conservée par l'ancien format ; marquées « missing »")
    if "day_status" not in src.columns:
        out["observation_status"] = status

    if "price" in src.columns:
        out["unit_price"] = pd.to_numeric(src["price"], errors="raise").astype("float64")
        if "price_source" in src.columns:        # import L04 : provenance conservée, jamais de prix futur
            ps = src["price_source"].astype(str).map(lambda v: PRICE_SOURCES.get(v, PriceSource.UNKNOWN).value)
            out["price_source"] = np.where(out["unit_price"].notna(), ps, None)
        else:
            out["price_source"] = np.where(out["unit_price"].notna(), PriceSource.UNKNOWN.value, None)
            losses.append("provenance des prix perdue (prix moyen du jour, reporté en avant et en arrière, ING-19) : "
                          "price_source = « unknown »")
    if "on_promo" in src.columns:
        promo = pd.to_numeric(src["on_promo"], errors="coerce")
        out["on_promo"] = pd.array(promo.map({1.0: True, 0.0: False}), dtype="boolean")
    if "stock" in src.columns:
        out["stock_on_hand"] = pd.to_numeric(src["stock"], errors="raise").astype("float64")
    out = out.reset_index(drop=True)

    meta = DatasetMetadata(
        organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        entity_level=EntityLevel.SINGLE_IMPLICIT if implicit else EntityLevel.ENTITY,
        target_measure=target, unit_of_measure=ctx.unit_of_measure, currency=ctx.currency,
        imputation_policy="legacy.missing_days_zero" if ctx.missing_days == "zero" else None,
        transformations=tuple(rules))
    return LegacyConversion(frame=out, metadata=meta, losses=losses)
