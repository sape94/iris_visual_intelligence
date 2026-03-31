"""Disk-based perception cache keyed by image SHA-256 hash."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from iris.models import PerceptionPayload

logger = structlog.get_logger()


class PerceptionCache:
    """Cache Vision API results to disk as JSON sidecar files."""

    def __init__(self, backend: str = "disk", cache_dir: str = ".iris_cache") -> None:
        self._backend = backend
        self._cache_dir = Path(cache_dir)
        if self._backend == "disk":
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    async def get(self, key: str) -> PerceptionPayload | None:
        """Retrieve a cached payload by image hash, or None on miss."""
        if self._backend == "none":
            return None

        cache_file = self._cache_dir / f"{key}.json"
        if not cache_file.exists():
            return None

        try:
            data = cache_file.read_text(encoding="utf-8")
            return PerceptionPayload.model_validate_json(data)
        except (json.JSONDecodeError, ValueError):
            logger.warning("cache_corrupt", key=key[:12], path=str(cache_file))
            return None

    async def set(self, key: str, payload: PerceptionPayload) -> None:
        """Store a perception payload to disk."""
        if self._backend == "none":
            return

        cache_file = self._cache_dir / f"{key}.json"
        cache_file.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
        logger.debug("cache_stored", key=key[:12])
