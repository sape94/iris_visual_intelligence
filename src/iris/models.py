"""Pydantic v2 models defining the typed boundaries between pipeline stages."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, field_validator, model_validator


class OperationMode(str, Enum):
    """The five processing modes supported by the Iris pipeline."""

    DOCUMENT = "document"
    SCENE = "scene"
    ACCESSIBILITY = "accessibility"
    PRODUCT = "product"
    INSPECTION = "inspection"


class ImageSource(BaseModel):
    """Exactly one of ``path`` or ``url`` must be provided."""

    path: Path | None = None
    url: str | None = None

    @model_validator(mode="after")
    def _exactly_one_source(self) -> ImageSource:
        if self.path is not None and self.url is not None:
            raise ValueError("Provide either path or url, not both")
        if self.path is None and self.url is None:
            raise ValueError("Provide at least one of path or url")
        return self


class BoundingBox(BaseModel):
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class DetectedText(BaseModel):
    full_text: str
    blocks: list[str]
    language_hints: list[str]


class DetectedObject(BaseModel):
    name: str
    confidence: float
    bounding_box: BoundingBox

    @field_validator("confidence")
    @classmethod
    def _confidence_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v


class DetectedLabel(BaseModel):
    description: str
    score: float
    topicality: float

    @field_validator("score", "topicality")
    @classmethod
    def _score_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("score and topicality must be between 0.0 and 1.0")
        return v


class ColorProperty(BaseModel):
    red: int
    green: int
    blue: int
    score: float
    pixel_fraction: float

    @field_validator("red", "green", "blue")
    @classmethod
    def _rgb_range(cls, v: int) -> int:
        if not 0 <= v <= 255:
            raise ValueError("RGB values must be between 0 and 255")
        return v

    @field_validator("score", "pixel_fraction")
    @classmethod
    def _fraction_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError("score and pixel_fraction must be between 0.0 and 1.0")
        return v


_SAFE_SEARCH_LEVELS = {"VERY_UNLIKELY", "UNLIKELY", "POSSIBLE", "LIKELY", "VERY_LIKELY"}


class SafeSearchResult(BaseModel):
    adult: str
    violence: str
    racy: str

    @field_validator("adult", "violence", "racy")
    @classmethod
    def _valid_level(cls, v: str) -> str:
        if v not in _SAFE_SEARCH_LEVELS:
            raise ValueError(f"Must be one of {_SAFE_SEARCH_LEVELS}, got {v!r}")
        return v


class PerceptionPayload(BaseModel):
    """Typed boundary between Vision API and Claude — all fields optional."""

    image_hash: str
    width_px: int | None = None
    height_px: int | None = None
    ocr: DetectedText | None = None
    objects: list[DetectedObject] = []
    labels: list[DetectedLabel] = []
    dominant_colors: list[ColorProperty] = []
    safe_search: SafeSearchResult | None = None
    landmark: str | None = None
    annotated_at: datetime


class PipelineConfig(BaseModel):
    """Per-request configuration for a pipeline run."""

    mode: OperationMode
    stream: bool = False
    output_formats: list[Literal["json", "md", "terminal"]] = ["terminal"]
    no_cache: bool = False


class ReasoningResult(BaseModel):
    """Output of Claude's reasoning stage."""

    status: Literal["ok", "failed"]
    content: str
    parsed: dict[str, Any] = {}
    tokens_used: int
    latency_ms: float
    error: str | None = None


class IrisReport(BaseModel):
    """Full pipeline output combining perception and reasoning."""

    image_source: str
    mode: OperationMode
    perception: PerceptionPayload
    reasoning: ReasoningResult
    output: str
    confidence: float
    generated_at: datetime
    vision_latency_ms: float
    claude_latency_ms: float
    vision_feature_count: int = 0
