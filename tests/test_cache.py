"""Tests for the disk-based perception cache."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from iris.cache import PerceptionCache
from iris.models import PerceptionPayload


def _make_payload(image_hash: str = "testhash") -> PerceptionPayload:
    return PerceptionPayload(
        image_hash=image_hash,
        annotated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


class TestPerceptionCache:
    @pytest.mark.asyncio
    async def test_round_trip(self, tmp_path: Path) -> None:
        cache = PerceptionCache(backend="disk", cache_dir=str(tmp_path / "cache"))
        payload = _make_payload("abc123")

        await cache.set("abc123", payload)
        result = await cache.get("abc123")

        assert result is not None
        assert result.image_hash == "abc123"
        assert result == payload

    @pytest.mark.asyncio
    async def test_cache_miss_returns_none(self, tmp_path: Path) -> None:
        cache = PerceptionCache(backend="disk", cache_dir=str(tmp_path / "cache"))
        result = await cache.get("nonexistent")
        assert result is None

    @pytest.mark.asyncio
    async def test_corrupt_file_returns_none(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "cache"
        cache_dir.mkdir()
        corrupt_file = cache_dir / "corrupt.json"
        corrupt_file.write_text("not valid json {{{", encoding="utf-8")

        cache = PerceptionCache(backend="disk", cache_dir=str(cache_dir))
        result = await cache.get("corrupt")
        assert result is None

    @pytest.mark.asyncio
    async def test_none_backend_is_noop(self, tmp_path: Path) -> None:
        cache = PerceptionCache(backend="none", cache_dir=str(tmp_path / "cache"))
        payload = _make_payload("abc123")

        await cache.set("abc123", payload)
        result = await cache.get("abc123")

        assert result is None
        # Cache dir should not have been created
        assert not (tmp_path / "cache").exists()

    @pytest.mark.asyncio
    async def test_auto_creates_cache_directory(self, tmp_path: Path) -> None:
        cache_dir = tmp_path / "new" / "nested" / "cache"
        cache = PerceptionCache(backend="disk", cache_dir=str(cache_dir))

        assert cache_dir.exists()

        payload = _make_payload("xyz")
        await cache.set("xyz", payload)
        result = await cache.get("xyz")
        assert result is not None

    @pytest.mark.asyncio
    async def test_serialization_preserves_all_fields(self, tmp_path: Path) -> None:
        cache = PerceptionCache(backend="disk", cache_dir=str(tmp_path / "cache"))

        from iris.models import DetectedLabel

        payload = PerceptionPayload(
            image_hash="full",
            width_px=1920,
            height_px=1080,
            labels=[DetectedLabel(description="Dog", score=0.95, topicality=0.9)],
            annotated_at=datetime(2026, 6, 15, 12, 0, 0, tzinfo=timezone.utc),
        )

        await cache.set("full", payload)
        result = await cache.get("full")

        assert result is not None
        assert result.width_px == 1920
        assert result.height_px == 1080
        assert len(result.labels) == 1
        assert result.labels[0].description == "Dog"
