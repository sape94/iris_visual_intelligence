"""Tests for the pipeline orchestrator."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iris.cache import PerceptionCache
from iris.models import (
    ImageSource,
    OperationMode,
    PerceptionPayload,
    PipelineConfig,
    ReasoningResult,
)
from iris.pipeline import run, run_batch


def _make_mock_settings() -> SimpleNamespace:
    """Build a mock Settings object for pipeline tests."""
    return SimpleNamespace(
        anthropic_api_key="test-key",
        claude_model="claude-sonnet-4-5",
        claude_max_tokens=1024,
        claude_timeout_seconds=30,
        vision_max_results=20,
        vision_language_hints="",
        vision_feature_list=["LABEL_DETECTION"],
        max_concurrent_images=2,
        cache_backend="none",
        cache_dir=".iris_cache",
    )


def _make_mock_vision_response() -> SimpleNamespace:
    """Minimal mock Vision API response."""
    return SimpleNamespace(
        full_text_annotation=None,
        text_annotations=[],
        localized_object_annotations=[],
        label_annotations=[
            SimpleNamespace(description="Dog", score=0.95, topicality=0.9),
        ],
        image_properties_annotation=None,
        safe_search_annotation=None,
        landmark_annotations=[],
    )


def _make_mock_claude_response() -> SimpleNamespace:
    """Mock Anthropic API response."""
    return SimpleNamespace(
        content=[SimpleNamespace(text="A dog is in the scene.")],
        usage=SimpleNamespace(input_tokens=50, output_tokens=80),
    )


class TestPipelineRun:
    @pytest.mark.asyncio
    async def test_happy_path(self, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"fake-image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)
        source = ImageSource(path=img)

        with (
            patch("iris.pipeline.VisionClient") as MockVision,
            patch("iris.pipeline.ClaudeClient") as MockClaude,
        ):
            vision_instance = MockVision.return_value
            vision_response = _make_mock_vision_response()
            vision_instance.annotate = AsyncMock(
                return_value=(vision_response, "abc123", b"fake-image-data"),
            )

            claude_instance = MockClaude.return_value
            claude_instance.reason = AsyncMock(
                return_value=ReasoningResult(
                    status="ok",
                    content="A dog is in the scene.",
                    tokens_used=130,
                    latency_ms=500.0,
                ),
            )

            report = await run(source, config, settings)

        assert report.mode == OperationMode.SCENE
        assert report.reasoning.status == "ok"
        assert "dog" in report.output.lower()
        assert report.vision_latency_ms > 0
        assert report.confidence > 0

    @pytest.mark.asyncio
    async def test_mode_passed_through(self, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"fake-image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.DOCUMENT)
        source = ImageSource(path=img)

        with (
            patch("iris.pipeline.VisionClient") as MockVision,
            patch("iris.pipeline.ClaudeClient") as MockClaude,
        ):
            vision_instance = MockVision.return_value
            vision_instance.annotate = AsyncMock(
                return_value=(_make_mock_vision_response(), "abc", b"data"),
            )

            claude_instance = MockClaude.return_value
            claude_instance.reason = AsyncMock(
                return_value=ReasoningResult(
                    status="ok", content="doc",
                    tokens_used=100, latency_ms=300.0,
                ),
            )

            report = await run(source, config, settings)

        assert report.mode == OperationMode.DOCUMENT

    @pytest.mark.asyncio
    async def test_vision_failure_produces_partial_report(self, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"fake-image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)
        source = ImageSource(path=img)

        with patch("iris.pipeline.VisionClient") as MockVision:
            vision_instance = MockVision.return_value
            vision_instance.annotate = AsyncMock(
                side_effect=RuntimeError("Vision API unavailable"),
            )

            report = await run(source, config, settings)

        assert report.reasoning.status == "failed"
        assert "Vision API failed" in (report.reasoning.error or "")

    @pytest.mark.asyncio
    async def test_claude_failure_produces_partial_report(self, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"fake-image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)
        source = ImageSource(path=img)

        with (
            patch("iris.pipeline.VisionClient") as MockVision,
            patch("iris.pipeline.ClaudeClient") as MockClaude,
        ):
            vision_instance = MockVision.return_value
            vision_instance.annotate = AsyncMock(
                return_value=(_make_mock_vision_response(), "abc", b"data"),
            )

            claude_instance = MockClaude.return_value
            claude_instance.reason = AsyncMock(
                return_value=ReasoningResult(
                    status="failed", content="",
                    tokens_used=0, latency_ms=100.0, error="API error",
                ),
            )

            report = await run(source, config, settings)

        assert report.reasoning.status == "failed"
        assert report.confidence == 0.0

    @pytest.mark.asyncio
    async def test_cache_hit_skips_vision(self, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"fake-image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)
        source = ImageSource(path=img)

        cached_payload = PerceptionPayload(
            image_hash="cached-hash",
            annotated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

        mock_cache = MagicMock(spec=PerceptionCache)
        mock_cache.get = AsyncMock(return_value=cached_payload)
        mock_cache.set = AsyncMock()

        with (
            patch("iris.pipeline.VisionClient") as MockVision,
            patch("iris.pipeline.ClaudeClient") as MockClaude,
        ):
            vision_instance = MockVision.return_value

            claude_instance = MockClaude.return_value
            claude_instance.reason = AsyncMock(
                return_value=ReasoningResult(
                    status="ok", content="cached result",
                    tokens_used=50, latency_ms=200.0,
                ),
            )

            report = await run(source, config, settings, cache=mock_cache)

        # Vision should NOT have been called
        vision_instance.annotate.assert_not_called()
        assert report.reasoning.status == "ok"

    @pytest.mark.asyncio
    async def test_no_image_bytes_in_claude_messages(self, tmp_path: Path) -> None:
        img = tmp_path / "test.jpg"
        img.write_bytes(b"fake-image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)
        source = ImageSource(path=img)

        with (
            patch("iris.pipeline.VisionClient") as MockVision,
            patch("iris.pipeline.ClaudeClient") as MockClaude,
        ):
            vision_instance = MockVision.return_value
            vision_instance.annotate = AsyncMock(
                return_value=(_make_mock_vision_response(), "abc", b"data"),
            )

            claude_instance = MockClaude.return_value
            claude_instance.reason = AsyncMock(
                return_value=ReasoningResult(
                    status="ok", content="result",
                    tokens_used=100, latency_ms=300.0,
                ),
            )

            await run(source, config, settings)

            call_kwargs = claude_instance.reason.call_args[1]
            full_prompt = call_kwargs["system"] + call_kwargs["user"]
            assert "fake-image-data" not in full_prompt
            assert "base64" not in full_prompt.lower()


class TestPipelineBatch:
    @pytest.mark.asyncio
    async def test_batch_processes_multiple_images(self, tmp_path: Path) -> None:
        for name in ["a.jpg", "b.png", "c.txt"]:
            (tmp_path / name).write_bytes(b"image-data")

        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)

        with (
            patch("iris.pipeline.VisionClient") as MockVision,
            patch("iris.pipeline.ClaudeClient") as MockClaude,
        ):
            vision_instance = MockVision.return_value
            vision_instance.annotate = AsyncMock(
                return_value=(_make_mock_vision_response(), "abc", b"data"),
            )

            claude_instance = MockClaude.return_value
            claude_instance.reason = AsyncMock(
                return_value=ReasoningResult(
                    status="ok", content="result",
                    tokens_used=100, latency_ms=300.0,
                ),
            )

            reports = await run_batch(tmp_path, config, settings)

        # Only .jpg and .png should be processed (not .txt)
        assert len(reports) == 2

    @pytest.mark.asyncio
    async def test_batch_empty_directory(self, tmp_path: Path) -> None:
        settings = _make_mock_settings()
        config = PipelineConfig(mode=OperationMode.SCENE)

        reports = await run_batch(tmp_path, config, settings)
        assert reports == []
