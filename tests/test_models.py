"""Tests for all Pydantic models in iris.models."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from iris.models import (
    BoundingBox,
    ColorProperty,
    DetectedLabel,
    DetectedObject,
    DetectedText,
    ImageSource,
    IrisReport,
    OperationMode,
    PerceptionPayload,
    PipelineConfig,
    ReasoningResult,
    SafeSearchResult,
)


# --- OperationMode ---


class TestOperationMode:
    def test_all_modes_exist(self) -> None:
        assert set(OperationMode) == {
            OperationMode.DOCUMENT,
            OperationMode.SCENE,
            OperationMode.ACCESSIBILITY,
            OperationMode.PRODUCT,
            OperationMode.INSPECTION,
        }

    def test_mode_values(self) -> None:
        assert OperationMode.DOCUMENT.value == "document"
        assert OperationMode.SCENE.value == "scene"
        assert OperationMode.ACCESSIBILITY.value == "accessibility"
        assert OperationMode.PRODUCT.value == "product"
        assert OperationMode.INSPECTION.value == "inspection"

    def test_mode_from_string(self) -> None:
        assert OperationMode("document") == OperationMode.DOCUMENT


# --- ImageSource ---


class TestImageSource:
    def test_path_only(self) -> None:
        src = ImageSource(path=Path("/tmp/test.jpg"))
        assert src.path == Path("/tmp/test.jpg")
        assert src.url is None

    def test_url_only(self) -> None:
        src = ImageSource(url="https://example.com/image.jpg")
        assert src.url == "https://example.com/image.jpg"
        assert src.path is None

    def test_both_raises(self) -> None:
        with pytest.raises(ValidationError, match="not both"):
            ImageSource(path=Path("/tmp/test.jpg"), url="https://example.com/image.jpg")

    def test_neither_raises(self) -> None:
        with pytest.raises(ValidationError, match="at least one"):
            ImageSource()


# --- BoundingBox ---


class TestBoundingBox:
    def test_valid_box(self) -> None:
        box = BoundingBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0)
        assert box.x_min == 0.0
        assert box.y_max == 1.0


# --- DetectedText ---


class TestDetectedText:
    def test_construction(self) -> None:
        text = DetectedText(
            full_text="Hello World",
            blocks=["Hello", "World"],
            language_hints=["en"],
        )
        assert text.full_text == "Hello World"
        assert len(text.blocks) == 2

    def test_empty_blocks(self) -> None:
        text = DetectedText(full_text="", blocks=[], language_hints=[])
        assert text.full_text == ""


# --- DetectedObject ---


class TestDetectedObject:
    def test_valid_object(self) -> None:
        obj = DetectedObject(
            name="Cat",
            confidence=0.95,
            bounding_box=BoundingBox(x_min=0.1, y_min=0.2, x_max=0.9, y_max=0.8),
        )
        assert obj.name == "Cat"
        assert obj.confidence == 0.95

    def test_confidence_too_high(self) -> None:
        with pytest.raises(ValidationError, match="confidence"):
            DetectedObject(
                name="Cat",
                confidence=1.5,
                bounding_box=BoundingBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0),
            )

    def test_confidence_negative(self) -> None:
        with pytest.raises(ValidationError, match="confidence"):
            DetectedObject(
                name="Cat",
                confidence=-0.1,
                bounding_box=BoundingBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0),
            )


# --- DetectedLabel ---


class TestDetectedLabel:
    def test_valid_label(self) -> None:
        label = DetectedLabel(description="Dog", score=0.9, topicality=0.8)
        assert label.description == "Dog"

    def test_score_out_of_range(self) -> None:
        with pytest.raises(ValidationError, match="score"):
            DetectedLabel(description="Dog", score=2.0, topicality=0.8)

    def test_topicality_out_of_range(self) -> None:
        with pytest.raises(ValidationError, match="topicality"):
            DetectedLabel(description="Dog", score=0.5, topicality=-0.1)


# --- ColorProperty ---


class TestColorProperty:
    def test_valid_color(self) -> None:
        color = ColorProperty(red=128, green=64, blue=200, score=0.5, pixel_fraction=0.3)
        assert color.red == 128

    def test_rgb_too_high(self) -> None:
        with pytest.raises(ValidationError, match="RGB"):
            ColorProperty(red=256, green=0, blue=0, score=0.5, pixel_fraction=0.3)

    def test_rgb_negative(self) -> None:
        with pytest.raises(ValidationError, match="RGB"):
            ColorProperty(red=-1, green=0, blue=0, score=0.5, pixel_fraction=0.3)

    def test_score_out_of_range(self) -> None:
        with pytest.raises(ValidationError, match="score"):
            ColorProperty(red=0, green=0, blue=0, score=1.5, pixel_fraction=0.3)


# --- SafeSearchResult ---


class TestSafeSearchResult:
    def test_valid_result(self) -> None:
        result = SafeSearchResult(adult="VERY_UNLIKELY", violence="UNLIKELY", racy="POSSIBLE")
        assert result.adult == "VERY_UNLIKELY"

    def test_invalid_level(self) -> None:
        with pytest.raises(ValidationError, match="Must be one of"):
            SafeSearchResult(adult="UNKNOWN", violence="UNLIKELY", racy="POSSIBLE")

    def test_all_valid_levels(self) -> None:
        for level in ("VERY_UNLIKELY", "UNLIKELY", "POSSIBLE", "LIKELY", "VERY_LIKELY"):
            result = SafeSearchResult(adult=level, violence=level, racy=level)
            assert result.adult == level


# --- PerceptionPayload ---


class TestPerceptionPayload:
    def test_minimal_payload(self) -> None:
        payload = PerceptionPayload(
            image_hash="abc123",
            annotated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        assert payload.ocr is None
        assert payload.objects == []
        assert payload.labels == []
        assert payload.dominant_colors == []
        assert payload.safe_search is None
        assert payload.landmark is None
        assert payload.width_px is None
        assert payload.height_px is None

    def test_full_payload(self, sample_perception_payload: PerceptionPayload) -> None:
        assert sample_perception_payload.image_hash == "abc123def456"
        assert sample_perception_payload.ocr is not None
        assert len(sample_perception_payload.objects) == 1
        assert len(sample_perception_payload.labels) == 2

    def test_serialization_round_trip(self, sample_perception_payload: PerceptionPayload) -> None:
        json_str = sample_perception_payload.model_dump_json()
        restored = PerceptionPayload.model_validate_json(json_str)
        assert restored == sample_perception_payload


# --- PipelineConfig ---


class TestPipelineConfig:
    def test_defaults(self) -> None:
        config = PipelineConfig(mode=OperationMode.SCENE)
        assert config.stream is False
        assert config.output_formats == ["terminal"]
        assert config.no_cache is False

    def test_custom_config(self) -> None:
        config = PipelineConfig(
            mode=OperationMode.DOCUMENT,
            stream=True,
            output_formats=["json", "md"],
            no_cache=True,
        )
        assert config.mode == OperationMode.DOCUMENT
        assert config.stream is True
        assert config.no_cache is True


# --- ReasoningResult ---


class TestReasoningResult:
    def test_ok_result(self, sample_reasoning_result: ReasoningResult) -> None:
        assert sample_reasoning_result.status == "ok"
        assert sample_reasoning_result.error is None
        assert sample_reasoning_result.tokens_used == 150

    def test_failed_result(self) -> None:
        result = ReasoningResult(
            status="failed",
            content="",
            tokens_used=0,
            latency_ms=0.0,
            error="API rate limit exceeded",
        )
        assert result.status == "failed"
        assert result.error == "API rate limit exceeded"


# --- IrisReport ---


class TestIrisReport:
    def test_full_report(self, sample_iris_report: IrisReport) -> None:
        assert sample_iris_report.mode == OperationMode.DOCUMENT
        assert sample_iris_report.confidence == 0.92
        assert sample_iris_report.vision_latency_ms == 350.0
        assert sample_iris_report.claude_latency_ms == 1200.5

    def test_serialization_round_trip(self, sample_iris_report: IrisReport) -> None:
        json_str = sample_iris_report.model_dump_json()
        restored = IrisReport.model_validate_json(json_str)
        assert restored == sample_iris_report
