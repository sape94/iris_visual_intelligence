"""Tests for ClaudeClient reasoning methods."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import anthropic
import pytest

from iris.claude import ClaudeClient


def _make_text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(text=text)


def _make_usage(input_tokens: int, output_tokens: int) -> SimpleNamespace:
    return SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)


def _make_message_response(
    text: str = "Test response",
    input_tokens: int = 50,
    output_tokens: int = 100,
) -> SimpleNamespace:
    return SimpleNamespace(
        content=[_make_text_block(text)],
        usage=_make_usage(input_tokens, output_tokens),
    )


class TestClaudeClientReason:
    @pytest.mark.asyncio
    async def test_happy_path(self) -> None:
        mock_response = _make_message_response(
            text="This is a document about invoices.",
            input_tokens=80,
            output_tokens=120,
        )

        with patch.object(
            anthropic.AsyncAnthropic, "__init__", return_value=None,
        ):
            client = ClaudeClient(api_key="test-key")
            client._client = AsyncMock()
            client._client.messages.create = AsyncMock(return_value=mock_response)

            result = await client.reason(
                system="You are a document analyst.",
                user="Analyze this document.",
                model="claude-sonnet-4-5",
                max_tokens=1024,
            )

        assert result.status == "ok"
        assert result.content == "This is a document about invoices."
        assert result.tokens_used == 200
        assert result.latency_ms > 0
        assert result.error is None

    @pytest.mark.asyncio
    async def test_api_error_returns_failed(self) -> None:
        with patch.object(
            anthropic.AsyncAnthropic, "__init__", return_value=None,
        ):
            client = ClaudeClient(api_key="test-key")
            client._client = AsyncMock()
            client._client.messages.create = AsyncMock(
                side_effect=anthropic.APIStatusError(
                    "rate limit exceeded",
                    response=MagicMock(status_code=429),
                    body=None,
                ),
            )

            result = await client.reason(
                system="System prompt",
                user="User message",
            )

        assert result.status == "failed"
        assert result.content == ""
        assert result.tokens_used == 0
        assert result.error is not None
        assert "rate limit" in result.error.lower()

    @pytest.mark.asyncio
    async def test_no_image_data_in_messages(self) -> None:
        mock_response = _make_message_response()

        with patch.object(
            anthropic.AsyncAnthropic, "__init__", return_value=None,
        ):
            client = ClaudeClient(api_key="test-key")
            client._client = AsyncMock()
            client._client.messages.create = AsyncMock(return_value=mock_response)

            await client.reason(
                system="Analyze perception data",
                user='{"labels": [{"description": "Dog"}]}',
            )

            call_kwargs = client._client.messages.create.call_args[1]
            messages_str = str(call_kwargs["messages"])
            system_str = str(call_kwargs["system"])

            assert "base64" not in messages_str.lower()
            assert "image/jpeg" not in messages_str.lower()
            assert "base64" not in system_str.lower()

    @pytest.mark.asyncio
    async def test_token_budget_passed_to_api(self) -> None:
        mock_response = _make_message_response()

        with patch.object(
            anthropic.AsyncAnthropic, "__init__", return_value=None,
        ):
            client = ClaudeClient(api_key="test-key")
            client._client = AsyncMock()
            client._client.messages.create = AsyncMock(return_value=mock_response)

            await client.reason(
                system="System",
                user="User",
                max_tokens=512,
            )

            call_kwargs = client._client.messages.create.call_args[1]
            assert call_kwargs["max_tokens"] == 512

    @pytest.mark.asyncio
    async def test_empty_content_blocks(self) -> None:
        response = SimpleNamespace(
            content=[],
            usage=_make_usage(10, 0),
        )

        with patch.object(
            anthropic.AsyncAnthropic, "__init__", return_value=None,
        ):
            client = ClaudeClient(api_key="test-key")
            client._client = AsyncMock()
            client._client.messages.create = AsyncMock(return_value=response)

            result = await client.reason(system="S", user="U")

        assert result.status == "ok"
        assert result.content == ""
