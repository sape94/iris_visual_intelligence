"""Google Cloud Vision API client wrapping ImageAnnotatorClient."""

from __future__ import annotations

import asyncio
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import structlog
from google.api_core.exceptions import ResourceExhausted
from google.cloud import vision

from iris.models import (
    BoundingBox,
    ColorProperty,
    DetectedLabel,
    DetectedObject,
    DetectedText,
    ImageSource,
    PerceptionPayload,
    SafeSearchResult,
)

if TYPE_CHECKING:
    from google.cloud.vision_v1.types import AnnotateImageResponse

logger = structlog.get_logger()

_RETRY_DELAYS = [1.0, 2.0, 4.0]


class VisionClient:
    """Async wrapper around the synchronous Google Cloud Vision ImageAnnotatorClient."""

    def __init__(self, max_results: int = 20, language_hints: str = "") -> None:
        self._client = vision.ImageAnnotatorClient()
        self._max_results = max_results
        self._language_hints = [h.strip() for h in language_hints.split(",") if h.strip()]

    async def annotate(
        self,
        image_source: ImageSource,
        features: list[str],
    ) -> tuple[AnnotateImageResponse, str, bytes]:
        """Run Vision API annotation and return (response, image_sha256, image_bytes).

        The image hash and raw bytes are returned so the caller can use them
        for caching without re-reading the file.
        """
        image_bytes = await self._load_image_bytes(image_source)
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        vision_image = vision.Image(content=image_bytes)

        request_features = [
            vision.Feature(
                type_=getattr(vision.Feature.Type, feat),
                max_results=self._max_results,
            )
            for feat in features
        ]

        image_context = None
        if self._language_hints:
            image_context = vision.ImageContext(language_hints=self._language_hints)

        request = vision.AnnotateImageRequest(
            image=vision_image,
            features=request_features,
            image_context=image_context,
        )

        start = time.perf_counter()
        response = await self._annotate_with_retry(request)
        elapsed_ms = (time.perf_counter() - start) * 1000

        logger.info(
            "vision_annotation_complete",
            image_hash=image_hash[:12],
            features=features,
            latency_ms=round(elapsed_ms, 1),
        )

        return response, image_hash, image_bytes

    async def _annotate_with_retry(
        self,
        request: vision.AnnotateImageRequest,
    ) -> AnnotateImageResponse:
        """Call the Vision API with exponential backoff on ResourceExhausted."""
        for attempt, delay in enumerate(_RETRY_DELAYS):
            try:
                return await asyncio.to_thread(
                    self._client.annotate_image,
                    request=request,
                )
            except ResourceExhausted:
                logger.warning(
                    "vision_rate_limited",
                    attempt=attempt + 1,
                    retry_delay_s=delay,
                )
                await asyncio.sleep(delay)

        # Final attempt — let the exception propagate if it fails.
        return await asyncio.to_thread(
            self._client.annotate_image,
            request=request,
        )

    async def _load_image_bytes(self, source: ImageSource) -> bytes:
        """Load image bytes from a local file path or URL."""
        if source.path is not None:
            return await asyncio.to_thread(Path(source.path).read_bytes)

        if source.url is not None:
            async with httpx.AsyncClient() as client:
                resp = await client.get(source.url)
                resp.raise_for_status()
                return resp.content

        raise ValueError("ImageSource must have either path or url set")


_SAFE_SEARCH_MAP = {
    0: "VERY_UNLIKELY",
    1: "VERY_UNLIKELY",
    2: "UNLIKELY",
    3: "POSSIBLE",
    4: "LIKELY",
    5: "VERY_LIKELY",
}


def build_perception_payload(
    response: AnnotateImageResponse,
    image_hash: str,
    image_bytes: bytes | None = None,
) -> PerceptionPayload:
    """Map a raw Vision API response into a typed PerceptionPayload.

    All fields are safely absent when the corresponding feature was not
    requested.  ``image_bytes`` is used only to extract width/height via
    Pillow; pass ``None`` to skip dimension detection.
    """
    width_px: int | None = None
    height_px: int | None = None
    if image_bytes:
        try:
            import io

            from PIL import Image

            img = Image.open(io.BytesIO(image_bytes))
            width_px, height_px = img.size
        except Exception:
            pass

    # OCR / text detection
    ocr: DetectedText | None = None
    if response.full_text_annotation and response.full_text_annotation.text:
        ft = response.full_text_annotation
        blocks: list[str] = []
        for page in ft.pages:
            for block in page.blocks:
                paragraphs_text: list[str] = []
                for paragraph in block.paragraphs:
                    words_text: list[str] = []
                    for word in paragraph.words:
                        symbols = "".join(s.text for s in word.symbols)
                        words_text.append(symbols)
                    paragraphs_text.append(" ".join(words_text))
                blocks.append("\n".join(paragraphs_text))

        lang_hints: list[str] = []
        if ft.pages:
            for prop in ft.pages[0].property.detected_languages:
                lang_hints.append(prop.language_code)

        ocr = DetectedText(
            full_text=ft.text,
            blocks=blocks,
            language_hints=lang_hints,
        )
    elif response.text_annotations:
        full_text = response.text_annotations[0].description
        ocr = DetectedText(
            full_text=full_text,
            blocks=[full_text],
            language_hints=[],
        )

    # Object detection
    objects: list[DetectedObject] = []
    for obj in response.localized_object_annotations:
        vertices = obj.bounding_poly.normalized_vertices
        if len(vertices) >= 4:
            xs = [v.x for v in vertices]
            ys = [v.y for v in vertices]
            bbox = BoundingBox(
                x_min=min(xs), y_min=min(ys), x_max=max(xs), y_max=max(ys),
            )
        else:
            bbox = BoundingBox(x_min=0, y_min=0, x_max=0, y_max=0)
        objects.append(
            DetectedObject(
                name=obj.name,
                confidence=round(float(obj.score), 4),
                bounding_box=bbox,
            ),
        )

    # Label detection
    labels: list[DetectedLabel] = [
        DetectedLabel(
            description=lbl.description,
            score=round(float(lbl.score), 4),
            topicality=round(float(lbl.topicality), 4),
        )
        for lbl in response.label_annotations
    ]

    # Dominant colors (image properties)
    dominant_colors: list[ColorProperty] = []
    if response.image_properties_annotation:
        for color_info in response.image_properties_annotation.dominant_colors.colors:
            dominant_colors.append(
                ColorProperty(
                    red=int(color_info.color.red),
                    green=int(color_info.color.green),
                    blue=int(color_info.color.blue),
                    score=round(float(color_info.score), 4),
                    pixel_fraction=round(float(color_info.pixel_fraction), 4),
                ),
            )

    # Safe search
    safe_search: SafeSearchResult | None = None
    ss = response.safe_search_annotation
    if ss and (ss.adult or ss.violence or ss.racy):
        safe_search = SafeSearchResult(
            adult=_SAFE_SEARCH_MAP.get(int(ss.adult), "VERY_UNLIKELY"),
            violence=_SAFE_SEARCH_MAP.get(int(ss.violence), "VERY_UNLIKELY"),
            racy=_SAFE_SEARCH_MAP.get(int(ss.racy), "VERY_UNLIKELY"),
        )

    # Landmark
    landmark: str | None = None
    if response.landmark_annotations:
        landmark = response.landmark_annotations[0].description

    return PerceptionPayload(
        image_hash=image_hash,
        width_px=width_px,
        height_px=height_px,
        ocr=ocr,
        objects=objects,
        labels=labels,
        dominant_colors=dominant_colors,
        safe_search=safe_search,
        landmark=landmark,
        annotated_at=datetime.now(timezone.utc),
    )
