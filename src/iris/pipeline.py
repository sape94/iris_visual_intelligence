"""Pipeline orchestrator — runs the two-stage visual intelligence flow."""

from __future__ import annotations

import asyncio
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from iris.claude import ClaudeClient
from iris.models import (
    ImageSource,
    IrisReport,
    PipelineConfig,
    ReasoningResult,
)
from iris.prompts import build_prompt
from iris.vision import VisionClient, build_perception_payload

if TYPE_CHECKING:
    from iris.cache import PerceptionCache
    from iris.config import Settings

logger = structlog.get_logger()

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff"}


async def run(
    source: ImageSource,
    config: PipelineConfig,
    settings: Settings,
    *,
    cache: PerceptionCache | None = None,
) -> IrisReport:
    """Execute the full Iris pipeline for a single image.

    Flow: load image → hash → cache check → Vision API → build payload →
    cache store → build prompt → Claude reasoning → assemble report.
    """
    source_label = str(source.path or source.url)
    logger.info("pipeline_start", source=source_label, mode=config.mode.value)

    # --- Stage 0: Load image bytes and compute hash ---
    image_bytes = await _load_image_bytes(source)
    image_hash = hashlib.sha256(image_bytes).hexdigest()

    # --- Stage 1: Perception (Vision API with cache) ---
    vision_start = time.perf_counter()
    payload = None

    if cache and not config.no_cache:
        payload = await cache.get(image_hash)
        if payload:
            logger.info("cache_hit", image_hash=image_hash[:12])

    if payload is None:
        vision_client = VisionClient(
            max_results=settings.vision_max_results,
            language_hints=settings.vision_language_hints,
        )
        try:
            response, _, _ = await vision_client.annotate(
                source, settings.vision_feature_list,
            )
            payload = build_perception_payload(response, image_hash, image_bytes)
            if cache and not config.no_cache:
                await cache.set(image_hash, payload)
        except Exception as exc:
            logger.error("vision_failed", error=str(exc))
            # Return a partial report with failed reasoning
            from iris.models import PerceptionPayload

            payload = PerceptionPayload(
                image_hash=image_hash,
                annotated_at=datetime.now(timezone.utc),
            )
            vision_ms = (time.perf_counter() - vision_start) * 1000
            return IrisReport(
                image_source=source_label,
                mode=config.mode,
                perception=payload,
                reasoning=ReasoningResult(
                    status="failed",
                    content="",
                    tokens_used=0,
                    latency_ms=0.0,
                    error=f"Vision API failed: {exc}",
                ),
                output="",
                confidence=0.0,
                generated_at=datetime.now(timezone.utc),
                vision_latency_ms=vision_ms,
                claude_latency_ms=0.0,
            )

    vision_ms = (time.perf_counter() - vision_start) * 1000
    logger.info("perception_complete", latency_ms=round(vision_ms, 1))

    # --- Stage 2: Reasoning (Claude) ---
    system_prompt, user_message = build_prompt(config.mode, payload)

    claude_client = ClaudeClient(api_key=settings.anthropic_api_key)
    claude_start = time.perf_counter()

    reasoning = await claude_client.reason(
        system=system_prompt,
        user=user_message,
        model=settings.claude_model,
        max_tokens=settings.claude_max_tokens,
        timeout=float(settings.claude_timeout_seconds),
    )

    claude_ms = (time.perf_counter() - claude_start) * 1000
    logger.info("reasoning_complete", status=reasoning.status, latency_ms=round(claude_ms, 1))

    # --- Assemble report ---
    confidence = _compute_confidence(payload, reasoning)
    feature_count = len(settings.vision_feature_list)

    report = IrisReport(
        image_source=source_label,
        mode=config.mode,
        perception=payload,
        reasoning=reasoning,
        output=reasoning.content,
        confidence=confidence,
        generated_at=datetime.now(timezone.utc),
        vision_latency_ms=vision_ms,
        claude_latency_ms=claude_ms,
        vision_feature_count=feature_count,
    )

    logger.info(
        "pipeline_complete",
        source=source_label,
        mode=config.mode.value,
        confidence=round(confidence, 3),
        vision_feature_count=feature_count,
    )
    return report


async def run_batch(
    directory: Path,
    config: PipelineConfig,
    settings: Settings,
    *,
    cache: PerceptionCache | None = None,
) -> list[IrisReport]:
    """Process all images in *directory* concurrently.

    Respects ``settings.max_concurrent_images`` via an asyncio semaphore.
    """
    image_files = sorted(
        f for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )

    if not image_files:
        logger.warning("batch_no_images", directory=str(directory))
        return []

    logger.info("batch_start", directory=str(directory), image_count=len(image_files))

    sem = asyncio.Semaphore(settings.max_concurrent_images)

    async def _process(path: Path) -> IrisReport:
        async with sem:
            source = ImageSource(path=path)
            return await run(source, config, settings, cache=cache)

    reports = await asyncio.gather(*[_process(f) for f in image_files])
    logger.info("batch_complete", total=len(reports))
    return list(reports)


def _compute_confidence(
    payload: object,
    reasoning: ReasoningResult,
) -> float:
    """Compute a composite confidence score from perception and reasoning."""
    if reasoning.status == "failed":
        return 0.0

    from iris.models import PerceptionPayload

    if not isinstance(payload, PerceptionPayload):
        return 0.5

    scores: list[float] = []
    for label in payload.labels:
        scores.append(label.score)
    for obj in payload.objects:
        scores.append(obj.confidence)

    if not scores:
        return 0.5

    return round(sum(scores) / len(scores), 4)


async def _load_image_bytes(source: ImageSource) -> bytes:
    """Load image bytes from file path or URL."""
    if source.path is not None:
        return await asyncio.to_thread(Path(source.path).read_bytes)

    if source.url is not None:
        import httpx

        async with httpx.AsyncClient() as client:
            resp = await client.get(source.url)
            resp.raise_for_status()
            return resp.content

    raise ValueError("ImageSource must have either path or url set")
