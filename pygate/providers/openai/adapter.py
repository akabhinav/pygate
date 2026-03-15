"""OpenAI provider adapter."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from pygate.providers.base import ProviderAdapter
from pygate.providers.registry import register_provider
from pygate.providers.openai.transformer import (
    to_provider_request,
    from_provider_response,
    from_provider_stream_chunk,
)


# ---------------------------------------------------------------------------
# Error hierarchy
# ---------------------------------------------------------------------------

class ProviderError(Exception):
    """Base error for provider-level failures."""

    def __init__(self, message: str, status_code: int = 500) -> None:
        super().__init__(message)
        self.status_code = status_code


class InvalidRequestError(ProviderError):
    """400-class error from the upstream provider."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class AuthenticationError(ProviderError):
    """401 authentication failure."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=401)


class RateLimitError(ProviderError):
    """429 rate-limit exceeded."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


# ---------------------------------------------------------------------------
# Status-code -> exception mapping
# ---------------------------------------------------------------------------

_STATUS_ERROR_MAP: dict[int, type[ProviderError]] = {
    400: InvalidRequestError,
    401: AuthenticationError,
    429: RateLimitError,
}


def _raise_for_status(response: httpx.Response) -> None:
    """Inspect *response* and raise a typed error when appropriate."""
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

BASE_URL = "https://api.openai.com/v1"

MODEL_INFO: dict[str, dict[str, Any]] = {
    "gpt-4o": {
        "context_window": 128_000,
        "max_output": 16_384,
        "modalities": ["text", "image"],
    },
    "gpt-4o-mini": {
        "context_window": 128_000,
        "max_output": 16_384,
        "modalities": ["text", "image"],
    },
    "gpt-4-turbo": {
        "context_window": 128_000,
        "max_output": 4_096,
        "modalities": ["text", "image"],
    },
    "gpt-4": {
        "context_window": 8_192,
        "max_output": 8_192,
        "modalities": ["text"],
    },
    "gpt-3.5-turbo": {
        "context_window": 16_385,
        "max_output": 4_096,
        "modalities": ["text"],
    },
}


@register_provider("openai")
class OpenAIAdapter(ProviderAdapter):
    """Adapter for the OpenAI Chat / Embeddings API."""

    provider_name: str = "openai"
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
            "Authorization": f"Bearer {api_key}",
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
            "/chat/completions",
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
            "/chat/completions",
            headers=self._headers(api_key),
            json=provider_request,
        ) as response:
            if not response.is_success:
                await response.aread()
                _raise_for_status(response)

            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue
                # Each line from the OpenAI API is already in SSE format.
                chunk = from_provider_stream_chunk(line)
                if chunk.startswith("data: "):
                    yield chunk if chunk.endswith("\n\n") else f"{chunk}\n\n"
                else:
                    yield f"data: {chunk}\n\n"

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embedding(self, request: dict, api_key: str) -> dict:
        response = await self._client.post(
            "/embeddings",
            headers=self._headers(api_key),
            json=request,
        )
        _raise_for_status(response)
        return response.json()

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def estimate_tokens(self, messages: list[dict]) -> int:
        total_chars = sum(
            len(json.dumps(m.get("content", ""))) for m in messages
        )
        return max(1, total_chars // 4)

    def get_model_info(self, model: str) -> dict:
        return MODEL_INFO.get(model, {
            "context_window": 128_000,
            "max_output": 4_096,
            "modalities": ["text"],
        })
