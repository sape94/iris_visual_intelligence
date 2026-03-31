"""Shared test fixtures for the Iris test suite."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from iris.models import (
    BoundingBox,
    ColorProperty,
    DetectedLabel,
    DetectedObject,
    DetectedText,
    IrisReport,
    OperationMode,
    PerceptionPayload,
    ReasoningResult,
    SafeSearchResult,
)


@pytest.fixture()
def sample_perception_payload() -> PerceptionPayload:
    """A fully populated PerceptionPayload for use in tests."""
    return PerceptionPayload(
        image_hash="abc123def456",
        width_px=1920,
        height_px=1080,
        ocr=DetectedText(
            full_text="Invoice #12345\nTotal: $500.00",
            blocks=["Invoice #12345", "Total: $500.00"],
            language_hints=["en"],
        ),
        objects=[
            DetectedObject(
                name="Table",
                confidence=0.92,
                bounding_box=BoundingBox(x_min=0.1, y_min=0.2, x_max=0.8, y_max=0.9),
            ),
        ],
        labels=[
            DetectedLabel(description="Document", score=0.95, topicality=0.9),
            DetectedLabel(description="Paper", score=0.85, topicality=0.7),
        ],
        dominant_colors=[
            ColorProperty(red=255, green=255, blue=255, score=0.8, pixel_fraction=0.6),
        ],
        safe_search=SafeSearchResult(
            adult="VERY_UNLIKELY",
            violence="VERY_UNLIKELY",
            racy="VERY_UNLIKELY",
        ),
        landmark=None,
        annotated_at=datetime(2026, 1, 15, 10, 30, 0, tzinfo=timezone.utc),
    )


@pytest.fixture()
def sample_reasoning_result() -> ReasoningResult:
    """A successful ReasoningResult for use in tests."""
    return ReasoningResult(
        status="ok",
        content="This is an invoice for $500.00 from Acme Corp.",
        parsed={"total": "$500.00", "vendor": "Acme Corp"},
        tokens_used=150,
        latency_ms=1200.5,
    )


@pytest.fixture()
def sample_iris_report(
    sample_perception_payload: PerceptionPayload,
    sample_reasoning_result: ReasoningResult,
) -> IrisReport:
    """A complete IrisReport combining perception and reasoning fixtures."""
    return IrisReport(
        image_source="/path/to/image.jpg",
        mode=OperationMode.DOCUMENT,
        perception=sample_perception_payload,
        reasoning=sample_reasoning_result,
        output="This is an invoice for $500.00 from Acme Corp.",
        confidence=0.92,
        generated_at=datetime(2026, 1, 15, 10, 30, 5, tzinfo=timezone.utc),
        vision_latency_ms=350.0,
        claude_latency_ms=1200.5,
    )
