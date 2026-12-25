"""Schémas de l'API de prévision.

Un enregistrement = une ligne de l'historique d'une série (magasin × produit) :
mêmes colonnes que les données d'entraînement. `value` est accepté comme alias
de `quantity` (unités vendues) pour compatibilité avec l'ancienne API.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: dt.date
    store_id: str
    product_id: str
    quantity: Optional[float] = Field(None, ge=0, description="Unités vendues (vide = inconnu)")
    price: float = Field(..., gt=0)
    on_promo: float = Field(0, ge=0, le=1)
    # M04-L09 (ML-32) : unité et devise de la série (facultatives) ; jamais additionnées entre elles
    unit: Optional[str] = Field(None, max_length=32)
    currency: Optional[str] = Field(None, max_length=8)

    @model_validator(mode="before")
    @classmethod
    def _alias_value(cls, v: Any) -> Any:
        if isinstance(v, dict) and "quantity" not in v and "value" in v:
            v = {**v, "quantity": v["value"]}
        return v


class FutureRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    date: dt.date
    store_id: str
    product_id: str
    price: Optional[float] = Field(None, gt=0)
    on_promo: Optional[float] = Field(None, ge=0, le=1)


class ForecastRequest(BaseModel):
    records: List[Record] = Field(..., min_length=1, max_length=200_000)
    horizon: int = Field(7, ge=1, le=90)
    future: Optional[List[FutureRecord]] = Field(
        None, description="Plan prix/promo des jours futurs ; à défaut, prix prolongé et pas de promo")

    model_config = ConfigDict(json_schema_extra={"example": {
        "horizon": 7,
        "records": [{"date": "2025-12-30", "store_id": "S001", "product_id": "P001",
                     "quantity": 21, "price": 12.5, "on_promo": 0}],
        "future": [{"date": "2026-01-02", "store_id": "S001", "product_id": "P001", "on_promo": 1}],
    }})


class ForecastRow(BaseModel):
    date: dt.date
    store_id: str
    product_id: str
    h: int
    quantity_pred: float
    price: Optional[float] = None
    on_promo: Optional[float] = None
    revenue_pred: Optional[float] = None
    unit: Optional[str] = None
    currency: Optional[str] = None


class TotalRow(BaseModel):
    date: dt.date
    quantity_pred: float
    unit: Optional[str] = None                    # M04-L09 (ML-32) : un total par jour ET par unité
    currency: Optional[str] = None
    revenue_pred: Optional[float] = None          # null si une contribution n'a pas de prix (M04-L08, ML-30)
    revenue_known: Optional[float] = None
    revenue_rows_without_price: Optional[int] = None
    missing_contributions: Optional[int] = None   # séries en abstention ce jour-là
    partial: Optional[bool] = None


class ForecastResponse(BaseModel):
    per_series: List[ForecastRow]
    total: List[TotalRow]
    warnings: List[str]
    model_info: Dict[str, Any]
