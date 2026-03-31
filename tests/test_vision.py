"""Tests for VisionClient and build_perception_payload."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from iris.models import ImageSource
from iris.vision import VisionClient, build_perception_payload


# ---------------------------------------------------------------------------
# Helpers to build mock Vision API response objects
# ---------------------------------------------------------------------------


def _make_symbol(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text)


def _make_word(text: str) -> SimpleNamespace:
    return SimpleNamespace(symbols=[_make_symbol(ch) for ch in text])


def _make_paragraph(words: list[str]) -> SimpleNamespace:
    return SimpleNamespace(words=[_make_word(w) for w in words])


def _make_block(paragraphs: list[list[str]]) -> SimpleNamespace:
    return SimpleNamespace(paragraphs=[_make_paragraph(words) for words in paragraphs])


def _make_page(blocks: list[list[list[str]]], langs: list[str] | None = None) -> SimpleNamespace:
    detected_languages = [SimpleNamespace(language_code=lc) for lc in (langs or [])]
    prop = SimpleNamespace(detected_languages=detected_languages)
    return SimpleNamespace(
        blocks=[_make_block(paragraphs) for paragraphs in blocks],
        property=prop,
    )


def _make_vertex(x: float, y: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y)


def _make_full_response(
    *,
    full_text: str | None = None,
    pages: list[SimpleNamespace] | None = None,
    text_annotations: list[SimpleNamespace] | None = None,
    objects: list[SimpleNamespace] | None = None,
    labels: list[SimpleNamespace] | None = None,
    colors: list[SimpleNamespace] | None = None,
    safe_search: SimpleNamespace | None = None,
    landmarks: list[SimpleNamespace] | None = None,
) -> SimpleNamespace:
    """Build a mock AnnotateImageResponse-like object."""
    full_text_annotation = None
    if full_text is not None:
        full_text_annotation = SimpleNamespace(
            text=full_text,
            pages=pages or [],
        )

    image_properties_annotation = None
    if colors is not None:
        dominant_colors_obj = SimpleNamespace(colors=colors)
        image_properties_annotation = SimpleNamespace(dominant_colors=dominant_colors_obj)

    return SimpleNamespace(
        full_text_annotation=full_text_annotation,
        text_annotations=text_annotations or [],
        localized_object_annotations=objects or [],
        label_annotations=labels or [],
        image_properties_annotation=image_properties_annotation,
        safe_search_annotation=safe_search,
        landmark_annotations=landmarks or [],
    )


# ---------------------------------------------------------------------------
# build_perception_payload tests
# ---------------------------------------------------------------------------


class TestBuildPerceptionPayload:
    def test_empty_response_produces_minimal_payload(self) -> None:
        response = _make_full_response()
        payload = build_perception_payload(response, image_hash="abc123")

        assert payload.image_hash == "abc123"
        assert payload.ocr is None
        assert payload.objects == []
        assert payload.labels == []
        assert payload.dominant_colors == []
        assert payload.safe_search is None
        assert payload.landmark is None

    def test_ocr_full_text_annotation(self) -> None:
        page = _make_page(
            blocks=[[["Invoice", "#12345"]]],
            langs=["en"],
        )
        response = _make_full_response(
            full_text="Invoice #12345",
            pages=[page],
        )
        payload = build_perception_payload(response, image_hash="hash1")

        assert payload.ocr is not None
        assert payload.ocr.full_text == "Invoice #12345"
        assert len(payload.ocr.blocks) == 1
        assert "Invoice" in payload.ocr.blocks[0]
        assert payload.ocr.language_hints == ["en"]

    def test_ocr_fallback_to_text_annotations(self) -> None:
        text_ann = SimpleNamespace(description="Hello World")
        response = _make_full_response(text_annotations=[text_ann])
        payload = build_perception_payload(response, image_hash="hash2")

        assert payload.ocr is not None
        assert payload.ocr.full_text == "Hello World"
        assert payload.ocr.blocks == ["Hello World"]

    def test_object_detection(self) -> None:
        obj = SimpleNamespace(
            name="Car",
            score=0.95,
            bounding_poly=SimpleNamespace(
                normalized_vertices=[
                    _make_vertex(0.1, 0.2),
                    _make_vertex(0.9, 0.2),
                    _make_vertex(0.9, 0.8),
                    _make_vertex(0.1, 0.8),
                ],
            ),
        )
        response = _make_full_response(objects=[obj])
        payload = build_perception_payload(response, image_hash="hash3")

        assert len(payload.objects) == 1
        assert payload.objects[0].name == "Car"
        assert payload.objects[0].confidence == 0.95
        assert payload.objects[0].bounding_box.x_min == pytest.approx(0.1)
        assert payload.objects[0].bounding_box.y_max == pytest.approx(0.8)

    def test_label_detection(self) -> None:
        labels = [
            SimpleNamespace(description="Dog", score=0.95, topicality=0.9),
            SimpleNamespace(description="Animal", score=0.85, topicality=0.7),
        ]
        response = _make_full_response(labels=labels)
        payload = build_perception_payload(response, image_hash="hash4")

        assert len(payload.labels) == 2
        assert payload.labels[0].description == "Dog"
        assert payload.labels[0].score == 0.95

    def test_dominant_colors(self) -> None:
        colors = [
            SimpleNamespace(
                color=SimpleNamespace(red=255, green=0, blue=0),
                score=0.8,
                pixel_fraction=0.5,
            ),
        ]
        response = _make_full_response(colors=colors)
        payload = build_perception_payload(response, image_hash="hash5")

        assert len(payload.dominant_colors) == 1
        assert payload.dominant_colors[0].red == 255
        assert payload.dominant_colors[0].score == 0.8

    def test_safe_search(self) -> None:
        ss = SimpleNamespace(adult=1, violence=3, racy=5)
        response = _make_full_response(safe_search=ss)
        payload = build_perception_payload(response, image_hash="hash6")

        assert payload.safe_search is not None
        assert payload.safe_search.adult == "VERY_UNLIKELY"
        assert payload.safe_search.violence == "POSSIBLE"
        assert payload.safe_search.racy == "VERY_LIKELY"

    def test_landmark_detection(self) -> None:
        landmark = SimpleNamespace(description="Eiffel Tower")
        response = _make_full_response(landmarks=[landmark])
        payload = build_perception_payload(response, image_hash="hash7")

        assert payload.landmark == "Eiffel Tower"

    def test_image_dimensions_with_bytes(self, tmp_path: Path) -> None:
        from PIL import Image

        img = Image.new("RGB", (640, 480), color="red")
        buf = tmp_path / "test.png"
        img.save(buf)
        image_bytes = buf.read_bytes()

        response = _make_full_response()
        payload = build_perception_payload(response, image_hash="hash8", image_bytes=image_bytes)

        assert payload.width_px == 640
        assert payload.height_px == 480


# ---------------------------------------------------------------------------
# VisionClient tests
# ---------------------------------------------------------------------------


class TestVisionClient:
    @pytest.mark.asyncio
    async def test_annotate_happy_path(self, tmp_path: Path) -> None:
        img_file = tmp_path / "test.jpg"
        img_file.write_bytes(b"fake-image-data")

        mock_response = _make_full_response()

        with patch("iris.vision.vision.ImageAnnotatorClient") as MockClient:
            instance = MockClient.return_value
            instance.annotate_image = MagicMock(return_value=mock_response)

            client = VisionClient()
            source = ImageSource(path=img_file)
            response, image_hash, image_bytes = await client.annotate(
                source, ["LABEL_DETECTION"],
            )

        assert response is mock_response
        assert len(image_hash) == 64  # SHA-256 hex digest
        assert image_bytes == b"fake-image-data"
        instance.annotate_image.assert_called_once()

    @pytest.mark.asyncio
    async def test_annotate_retries_on_resource_exhausted(self, tmp_path: Path) -> None:
        from google.api_core.exceptions import ResourceExhausted

        img_file = tmp_path / "test.jpg"
        img_file.write_bytes(b"fake-image-data")

        mock_response = _make_full_response()

        with patch("iris.vision.vision.ImageAnnotatorClient") as MockClient:
            instance = MockClient.return_value
            instance.annotate_image = MagicMock(
                side_effect=[
                    ResourceExhausted("quota exceeded"),
                    ResourceExhausted("quota exceeded"),
                    mock_response,
                ],
            )

            with patch("iris.vision.asyncio.sleep", new_callable=AsyncMock):
                client = VisionClient()
                source = ImageSource(path=img_file)
                response, _, _ = await client.annotate(source, ["LABEL_DETECTION"])

        assert response is mock_response
        assert instance.annotate_image.call_count == 3

    @pytest.mark.asyncio
    async def test_annotate_url_source(self) -> None:
        mock_response = _make_full_response()

        with (
            patch("iris.vision.vision.ImageAnnotatorClient") as MockClient,
            patch("iris.vision.httpx.AsyncClient") as MockHttpx,
        ):
            instance = MockClient.return_value
            instance.annotate_image = MagicMock(return_value=mock_response)

            mock_http_instance = AsyncMock()
            mock_http_response = MagicMock()
            mock_http_response.content = b"url-image-data"
            mock_http_response.raise_for_status = MagicMock()
            mock_http_instance.get = AsyncMock(return_value=mock_http_response)
            mock_http_instance.__aenter__ = AsyncMock(return_value=mock_http_instance)
            mock_http_instance.__aexit__ = AsyncMock(return_value=None)
            MockHttpx.return_value = mock_http_instance

            client = VisionClient()
            source = ImageSource(url="https://example.com/image.jpg")
            response, image_hash, image_bytes = await client.annotate(
                source, ["LABEL_DETECTION"],
            )

        assert response is mock_response
        assert image_bytes == b"url-image-data"

    @pytest.mark.asyncio
    async def test_missing_features_produce_none_fields(self, tmp_path: Path) -> None:
        img_file = tmp_path / "test.jpg"
        img_file.write_bytes(b"fake-image-data")

        mock_response = _make_full_response()

        with patch("iris.vision.vision.ImageAnnotatorClient") as MockClient:
            instance = MockClient.return_value
            instance.annotate_image = MagicMock(return_value=mock_response)

            client = VisionClient()
            source = ImageSource(path=img_file)
            response, image_hash, image_bytes = await client.annotate(
                source, ["LABEL_DETECTION"],
            )

        payload = build_perception_payload(response, image_hash)
        assert payload.ocr is None
        assert payload.objects == []
        assert payload.safe_search is None
        assert payload.landmark is None
