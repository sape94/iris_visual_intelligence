"""Google Cloud Vision API client wrapping ImageAnnotatorClient."""

from __future__ import annotations

import asyncio
import hashlib
import time
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
import structlog
from google.api_core.exceptions import ResourceExhausted
from google.cloud import vision

from iris.models import ImageSource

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
