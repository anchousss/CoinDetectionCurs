"""Pydantic-схемы ответов API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class CoinOut(BaseModel):
    bbox: list[float] = Field(..., min_length=4, max_length=4)
    confidence: float = Field(..., ge=0.0, le=1.0)
    diameter_px: float = Field(..., ge=0.0)
    diameter_mm: float | None = Field(default=None, ge=0.0)


class PredictResponse(BaseModel):
    coins: list[CoinOut]
    count: int
    px_per_mm: float | None = None
    annotated_image_b64: str | None = None


class CalibrateResponse(BaseModel):
    px_per_mm: float = Field(..., gt=0.0)
    reference_coin: CoinOut
    coins: list[CoinOut]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class ErrorResponse(BaseModel):
    detail: str
