"""Anthropic provider adapter."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from pygate.providers.base import ProviderAdapter
from pygate.providers.registry import register_provider
from pygate.providers.anthropic.transformer import (
    to_provider_request,
    from_provider_response,
    from_provider_stream_chunk,
)


# ---------------------------------------------------------------------------
# Error hierarchy (mirrors openai.adapter for consistency)
# ---------------------------------------------------------------------------

class ProviderError(Exception):
    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class InvalidRequestError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class AuthenticationError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=401)


class RateLimitError(ProviderError):
    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


_STATUS_ERROR_MAP: dict[int, type[ProviderError]] = {
    400: InvalidRequestError,
    401: AuthenticationError,
    429: RateLimitError,
}


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        body = response.json()
        message = body.get("error", {}).get("message", response.text)
    except Exception:
        message = response.text
    exc_cls = _STATUS_ERROR_MAP.get(response.status_code, ProviderError)
    raise exc_cls(message)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"

MODEL_INFO: dict[str, dict[str, Any]] = {
    "claude-sonnet-4-20250514": {
        "context_window": 200_000,
        "max_output": 8_192,
        "modalities": ["text", "image"],
    },
    "claude-3-5-sonnet-20241022": {
        "context_window": 200_000,
        "max_output": 8_192,
        "modalities": ["text", "image"],
    },
    "claude-3-5-haiku-20241022": {
        "context_window": 200_000,
        "max_output": 8_192,
        "modalities": ["text"],
    },
    "claude-3-opus-20240229": {
        "context_window": 200_000,
        "max_output": 4_096,
        "modalities": ["text", "image"],
    },
}


@register_provider("anthropic")
class AnthropicAdapter(ProviderAdapter):
    """Adapter for the Anthropic Messages API."""

    provider_name: str = "anthropic"
    supported_models: list[str] = list(MODEL_INFO.keys())

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            base_url=BASE_URL,
            http2=True,
            timeout=httpx.Timeout(120.0, connect=10.0),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def chat_completion(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> dict:
        provider_request = to_provider_request(request)
        provider_request.pop("stream", None)

        response = await self._client.post(
            "/messages",
            headers=self._headers(api_key),
            json=provider_request,
        )
        _raise_for_status(response)
        return from_provider_response(response.json())

    async def chat_completion_stream(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> AsyncIterator[str]:
        provider_request = to_provider_request(request)
        provider_request["stream"] = True

        async with self._client.stream(
            "POST",
            "/messages",
            headers=self._headers(api_key),
            json=provider_request,
        ) as response:
            if not response.is_success:
                await response.aread()
                _raise_for_status(response)

            current_event: str | None = None
            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue

                if line.startswith("event:"):
                    current_event = line[len("event:"):].strip()
                    continue

                if line.startswith("data:"):
                    raw_data = line[len("data:"):].strip()
                    if not raw_data:
                        continue
                    try:
                        data = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue

                    if current_event is None:
                        continue

                    sse_line = from_provider_stream_chunk(current_event, data)
                    if sse_line is not None:
                        yield sse_line

    # ------------------------------------------------------------------
    # Embeddings (Anthropic does not offer embeddings; raise clearly)
    # ------------------------------------------------------------------

    async def embedding(self, request: dict, api_key: str) -> dict:
        raise InvalidRequestError(
            "Anthropic does not support the embeddings endpoint."
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def estimate_tokens(self, messages: list[dict]) -> int:
        total_chars = sum(
            len(json.dumps(m.get("content", ""))) for m in messages
        )
        return max(1, total_chars // 4)

    def get_model_info(self, model: str) -> dict:
        # Strip optional prefix.
        clean = model.removeprefix("anthropic/")
        return MODEL_INFO.get(clean, {
            "context_window": 200_000,
            "max_output": 4_096,
            "modalities": ["text"],
        })
