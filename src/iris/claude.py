"""Anthropic Claude reasoning client with streaming support."""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator

import anthropic
import structlog

from iris.models import ReasoningResult

logger = structlog.get_logger()


class ClaudeClient:
    """Async wrapper around the Anthropic Claude API."""

    def __init__(self, api_key: str) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)

    async def reason(
        self,
        system: str,
        user: str,
        *,
        model: str = "claude-sonnet-4-5",
        max_tokens: int = 2048,
        timeout: float = 30.0,
    ) -> ReasoningResult:
        """Send a non-streaming request to Claude and return a ReasoningResult."""
        start = time.perf_counter()
        try:
            response = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            )
            latency_ms = (time.perf_counter() - start) * 1000
            content = ""
            for block in response.content:
                if hasattr(block, "text"):
                    content = block.text
                    break
            tokens_used = (response.usage.input_tokens + response.usage.output_tokens)

            logger.info(
                "claude_reasoning_complete",
                model=model,
                tokens_used=tokens_used,
                latency_ms=round(latency_ms, 1),
            )

            return ReasoningResult(
                status="ok",
                content=content,
                tokens_used=tokens_used,
                latency_ms=latency_ms,
            )
        except anthropic.APIError as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            logger.error(
                "claude_reasoning_failed",
                error=str(exc),
                latency_ms=round(latency_ms, 1),
            )
            return ReasoningResult(
                status="failed",
                content="",
                tokens_used=0,
                latency_ms=latency_ms,
                error=str(exc),
            )

    async def reason_stream(
        self,
        system: str,
        user: str,
        *,
        model: str = "claude-sonnet-4-5",
        max_tokens: int = 2048,
        timeout: float = 30.0,
    ) -> AsyncGenerator[str, None]:
        """Stream Claude's token output. Yields text deltas as they arrive.

        After the generator is exhausted, the full ``ReasoningResult`` is
        available via the ``last_result`` attribute on this instance.
        """
        start = time.perf_counter()
        full_content: list[str] = []
        tokens_used = 0

        try:
            async with self._client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
                timeout=timeout,
            ) as stream:
                async for text in stream.text_stream:
                    full_content.append(text)
                    yield text

                response = await stream.get_final_message()
                tokens_used = (
                    response.usage.input_tokens + response.usage.output_tokens
                )

            latency_ms = (time.perf_counter() - start) * 1000
            self.last_result = ReasoningResult(
                status="ok",
                content="".join(full_content),
                tokens_used=tokens_used,
                latency_ms=latency_ms,
            )
            logger.info(
                "claude_stream_complete",
                model=model,
                tokens_used=tokens_used,
                latency_ms=round(latency_ms, 1),
            )
        except anthropic.APIError as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            self.last_result = ReasoningResult(
                status="failed",
                content="".join(full_content),
                tokens_used=0,
                latency_ms=latency_ms,
                error=str(exc),
            )
            logger.error(
                "claude_stream_failed",
                error=str(exc),
                latency_ms=round(latency_ms, 1),
            )
