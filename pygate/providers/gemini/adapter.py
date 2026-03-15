"""Google Gemini provider adapter."""

from __future__ import annotations

import json
from typing import Any, AsyncIterator

import httpx

from pygate.providers.base import ProviderAdapter
from pygate.providers.registry import register_provider
from pygate.providers.gemini.transformer import (
    to_provider_request,
    from_provider_response,
    from_provider_stream_chunk,
)


# ---------------------------------------------------------------------------
# Errors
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
    403: AuthenticationError,
    429: RateLimitError,
}


def _raise_for_status(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        body = response.json()
        error = body.get("error", {})
        message = error.get("message", response.text)
    except Exception:
        message = response.text
    exc_cls = _STATUS_ERROR_MAP.get(response.status_code, ProviderError)
    raise exc_cls(message)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

MODEL_INFO: dict[str, dict[str, Any]] = {
    "gemini-2.0-flash": {
        "context_window": 1_048_576,
        "max_output": 8_192,
        "modalities": ["text", "image", "audio", "video"],
    },
    "gemini-2.0-pro": {
        "context_window": 1_048_576,
        "max_output": 8_192,
        "modalities": ["text", "image", "audio", "video"],
    },
    "gemini-1.5-pro": {
        "context_window": 2_097_152,
        "max_output": 8_192,
        "modalities": ["text", "image", "audio", "video"],
    },
    "gemini-1.5-flash": {
        "context_window": 1_048_576,
        "max_output": 8_192,
        "modalities": ["text", "image", "audio", "video"],
    },
}


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

@register_provider("gemini")
class GeminiAdapter(ProviderAdapter):
    """Adapter for the Google Gemini (Generative Language) API."""

    provider_name: str = "gemini"
    supported_models: list[str] = list(MODEL_INFO.keys())

    def __init__(self) -> None:
        self._client = httpx.AsyncClient(
            http2=True,
            timeout=httpx.Timeout(120.0, connect=10.0),
        )

    # ------------------------------------------------------------------
    # URL helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _model_name(model: str) -> str:
        """Strip optional 'gemini/' prefix."""
        return model.removeprefix("gemini/")

    def _generate_url(self, model: str, api_key: str) -> str:
        name = self._model_name(model)
        return (
            f"{BASE_URL}/models/{name}:generateContent"
            f"?key={api_key}"
        )

    def _stream_url(self, model: str, api_key: str) -> str:
        name = self._model_name(model)
        return (
            f"{BASE_URL}/models/{name}:streamGenerateContent"
            f"?key={api_key}&alt=sse"
        )

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def chat_completion(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> dict:
        model = request.get("model", "gemini-2.0-flash")
        provider_request = to_provider_request(request)

        url = self._generate_url(model, api_key)
        response = await self._client.post(
            url,
            headers={"Content-Type": "application/json"},
            json=provider_request,
        )
        _raise_for_status(response)
        return from_provider_response(response.json())

    async def chat_completion_stream(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> AsyncIterator[str]:
        model = request.get("model", "gemini-2.0-flash")
        provider_request = to_provider_request(request)

        url = self._stream_url(model, api_key)

        async with self._client.stream(
            "POST",
            url,
            headers={"Content-Type": "application/json"},
            json=provider_request,
        ) as response:
            if not response.is_success:
                await response.aread()
                _raise_for_status(response)

            # Gemini streams SSE with ``data:`` lines containing JSON.
            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue

                if line.startswith("data:"):
                    raw = line[len("data:"):].strip()
                    if not raw:
                        continue
                    try:
                        chunk_data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue

                    sse_line = from_provider_stream_chunk(chunk_data)
                    if sse_line is not None:
                        yield sse_line

        # Always terminate the stream.
        yield "data: [DONE]\n\n"

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embedding(self, request: dict, api_key: str) -> dict:
        """Gemini supports embeddings via ``embedContent`` endpoint."""
        model = request.get("model", "text-embedding-004")
        name = self._model_name(model)
        url = (
            f"{BASE_URL}/models/{name}:embedContent"
            f"?key={api_key}"
        )

        # Convert OpenAI embedding request to Gemini format.
        text_input = request.get("input", "")
        if isinstance(text_input, list):
            text_input = text_input[0] if text_input else ""

        gemini_request = {
            "content": {
                "parts": [{"text": text_input}]
            },
        }

        response = await self._client.post(
            url,
            headers={"Content-Type": "application/json"},
            json=gemini_request,
        )
        _raise_for_status(response)

        result = response.json()
        embedding_values = (
            result.get("embedding", {}).get("values", [])
        )

        return {
            "object": "list",
            "data": [
                {
                    "object": "embedding",
                    "index": 0,
                    "embedding": embedding_values,
                }
            ],
            "model": model,
            "usage": {
                "prompt_tokens": 0,
                "total_tokens": 0,
            },
        }

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    def estimate_tokens(self, messages: list[dict]) -> int:
        total_chars = sum(
            len(json.dumps(m.get("content", ""))) for m in messages
        )
        return max(1, total_chars // 4)

    def get_model_info(self, model: str) -> dict:
        clean = self._model_name(model)
        return MODEL_INFO.get(clean, {
            "context_window": 1_048_576,
            "max_output": 8_192,
            "modalities": ["text"],
        })
