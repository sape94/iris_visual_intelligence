"""Tests for prompt builders in iris.prompts."""

from __future__ import annotations

import pytest

from iris.models import OperationMode, PerceptionPayload
from iris.prompts import build_prompt


class TestBuildPrompt:
    """Test the dispatcher routes to the correct builder."""

    @pytest.mark.parametrize("mode", list(OperationMode))
    def test_all_modes_produce_non_empty_strings(
        self,
        mode: OperationMode,
        sample_perception_payload: PerceptionPayload,
    ) -> None:
        system, user = build_prompt(mode, sample_perception_payload)
        assert isinstance(system, str) and len(system) > 0
        assert isinstance(user, str) and len(user) > 0

    @pytest.mark.parametrize("mode", list(OperationMode))
    def test_no_image_bytes_in_prompts(
        self,
        mode: OperationMode,
        sample_perception_payload: PerceptionPayload,
    ) -> None:
        system, user = build_prompt(mode, sample_perception_payload)
        combined = system + user
        assert "base64" not in combined.lower() or "base64:<hash>" not in combined
        assert b"\\x" not in combined.encode("ascii", errors="ignore")


class TestDocumentPrompt:
    def test_contains_ocr_text(self, sample_perception_payload: PerceptionPayload) -> None:
        _, user = build_prompt(OperationMode.DOCUMENT, sample_perception_payload)
        assert "Invoice #12345" in user

    def test_system_mentions_document(self, sample_perception_payload: PerceptionPayload) -> None:
        system, _ = build_prompt(OperationMode.DOCUMENT, sample_perception_payload)
        assert "document" in system.lower()


class TestScenePrompt:
    def test_contains_objects(self, sample_perception_payload: PerceptionPayload) -> None:
        _, user = build_prompt(OperationMode.SCENE, sample_perception_payload)
        assert "Table" in user

    def test_contains_labels(self, sample_perception_payload: PerceptionPayload) -> None:
        _, user = build_prompt(OperationMode.SCENE, sample_perception_payload)
        assert "Document" in user

    def test_system_mentions_scene(self, sample_perception_payload: PerceptionPayload) -> None:
        system, _ = build_prompt(OperationMode.SCENE, sample_perception_payload)
        assert "scene" in system.lower()


class TestAccessibilityPrompt:
    def test_contains_colors(self, sample_perception_payload: PerceptionPayload) -> None:
        _, user = build_prompt(OperationMode.ACCESSIBILITY, sample_perception_payload)
        assert "255" in user

    def test_system_mentions_wcag(self, sample_perception_payload: PerceptionPayload) -> None:
        system, _ = build_prompt(OperationMode.ACCESSIBILITY, sample_perception_payload)
        assert "WCAG" in system


class TestProductPrompt:
    def test_contains_labels(self, sample_perception_payload: PerceptionPayload) -> None:
        _, user = build_prompt(OperationMode.PRODUCT, sample_perception_payload)
        assert "Document" in user or "Paper" in user

    def test_system_mentions_product(self, sample_perception_payload: PerceptionPayload) -> None:
        system, _ = build_prompt(OperationMode.PRODUCT, sample_perception_payload)
        assert "product" in system.lower()


class TestInspectionPrompt:
    def test_contains_safe_search(self, sample_perception_payload: PerceptionPayload) -> None:
        _, user = build_prompt(OperationMode.INSPECTION, sample_perception_payload)
        assert "VERY_UNLIKELY" in user

    def test_system_mentions_risk(self, sample_perception_payload: PerceptionPayload) -> None:
        system, _ = build_prompt(OperationMode.INSPECTION, sample_perception_payload)
        assert "risk" in system.lower()


class TestMinimalPayload:
    """Test that prompt builders handle a payload with no optional fields."""

    @pytest.mark.parametrize("mode", list(OperationMode))
    def test_minimal_payload_no_crash(self, mode: OperationMode) -> None:
        from datetime import datetime, timezone

        payload = PerceptionPayload(
            image_hash="empty",
            annotated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        system, user = build_prompt(mode, payload)
        assert len(system) > 0
        assert len(user) > 0
