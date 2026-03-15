"""AWS Bedrock Converse API provider adapter.

Authentication uses manual AWS SigV4 signing (no boto3 dependency).
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import json
import urllib.parse
from typing import Any, AsyncIterator

import httpx

from pygate.providers.base import ProviderAdapter
from pygate.providers.registry import register_provider
from pygate.providers.bedrock.transformer import (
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
        message = body.get("message", response.text)
    except Exception:
        message = response.text
    exc_cls = _STATUS_ERROR_MAP.get(response.status_code, ProviderError)
    raise exc_cls(message)


# ---------------------------------------------------------------------------
# AWS SigV4 signing
# ---------------------------------------------------------------------------

_ALGORITHM = "AWS4-HMAC-SHA256"
_SERVICE = "bedrock"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _hmac_sha256(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def _get_signing_key(
    secret_key: str, date_stamp: str, region: str, service: str
) -> bytes:
    k_date = _hmac_sha256(f"AWS4{secret_key}".encode(), date_stamp.encode())
    k_region = _hmac_sha256(k_date, region.encode())
    k_service = _hmac_sha256(k_region, service.encode())
    k_signing = _hmac_sha256(k_service, b"aws4_request")
    return k_signing


def _sign_request(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes,
    access_key: str,
    secret_key: str,
    region: str,
    session_token: str | None = None,
) -> dict[str, str]:
    """Add AWS SigV4 Authorization, X-Amz-Date (and optionally
    X-Amz-Security-Token) headers.  Returns a *new* headers dict.
    """
    now = datetime.datetime.now(datetime.timezone.utc)
    amz_date = now.strftime("%Y%m%dT%H%M%SZ")
    date_stamp = now.strftime("%Y%m%d")

    parsed = urllib.parse.urlparse(url)
    host = parsed.hostname or ""
    canonical_uri = urllib.parse.quote(parsed.path or "/", safe="/")
    canonical_querystring = parsed.query  # already encoded

    # Build signed-headers dict (must be sorted, lowercase).
    signed_headers_dict: dict[str, str] = {
        "content-type": headers.get("Content-Type", "application/json"),
        "host": host,
        "x-amz-date": amz_date,
    }
    if session_token:
        signed_headers_dict["x-amz-security-token"] = session_token

    signed_header_keys = ";".join(sorted(signed_headers_dict))
    canonical_headers = "".join(
        f"{k}:{v}\n" for k, v in sorted(signed_headers_dict.items())
    )

    payload_hash = _sha256(body)

    canonical_request = "\n".join([
        method.upper(),
        canonical_uri,
        canonical_querystring,
        canonical_headers,
        signed_header_keys,
        payload_hash,
    ])

    credential_scope = f"{date_stamp}/{region}/{_SERVICE}/aws4_request"
    string_to_sign = "\n".join([
        _ALGORITHM,
        amz_date,
        credential_scope,
        _sha256(canonical_request.encode()),
    ])

    signing_key = _get_signing_key(secret_key, date_stamp, region, _SERVICE)
    signature = hmac.new(
        signing_key, string_to_sign.encode(), hashlib.sha256
    ).hexdigest()

    authorization = (
        f"{_ALGORITHM} "
        f"Credential={access_key}/{credential_scope}, "
        f"SignedHeaders={signed_header_keys}, "
        f"Signature={signature}"
    )

    out_headers = dict(headers)
    out_headers["X-Amz-Date"] = amz_date
    out_headers["Authorization"] = authorization
    if session_token:
        out_headers["X-Amz-Security-Token"] = session_token

    return out_headers


# ---------------------------------------------------------------------------
# Model info
# ---------------------------------------------------------------------------

MODEL_INFO: dict[str, dict[str, Any]] = {
    "anthropic.claude-sonnet-4-20250514-v1:0": {
        "context_window": 200_000,
        "max_output": 8_192,
        "modalities": ["text", "image"],
    },
    "anthropic.claude-3-5-sonnet-20241022-v2:0": {
        "context_window": 200_000,
        "max_output": 8_192,
        "modalities": ["text", "image"],
    },
    "anthropic.claude-3-haiku-20240307-v1:0": {
        "context_window": 200_000,
        "max_output": 4_096,
        "modalities": ["text", "image"],
    },
    "amazon.titan-text-express-v1": {
        "context_window": 8_192,
        "max_output": 4_096,
        "modalities": ["text"],
    },
    "meta.llama3-70b-instruct-v1:0": {
        "context_window": 8_192,
        "max_output": 2_048,
        "modalities": ["text"],
    },
}


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------

def _parse_api_key(api_key: str) -> tuple[str, str, str, str | None]:
    """Parse a composite ``api_key`` string.

    Expected format:  ``{access_key}:{secret_key}:{region}``
    or                ``{access_key}:{secret_key}:{region}:{session_token}``
    """
    parts = api_key.split(":", 3)
    if len(parts) < 3:
        raise AuthenticationError(
            "Bedrock api_key must be 'ACCESS_KEY:SECRET_KEY:REGION' "
            "(optionally ':SESSION_TOKEN')."
        )
    access_key, secret_key, region = parts[0], parts[1], parts[2]
    session_token = parts[3] if len(parts) > 3 else None
    return access_key, secret_key, region, session_token


@register_provider("bedrock")
class BedrockAdapter(ProviderAdapter):
    """Adapter for the AWS Bedrock Converse API."""

    provider_name: str = "bedrock"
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
    def _converse_url(region: str, model_id: str) -> str:
        return (
            f"https://bedrock-runtime.{region}.amazonaws.com"
            f"/model/{urllib.parse.quote(model_id, safe='')}/converse"
        )

    @staticmethod
    def _converse_stream_url(region: str, model_id: str) -> str:
        return (
            f"https://bedrock-runtime.{region}.amazonaws.com"
            f"/model/{urllib.parse.quote(model_id, safe='')}/converse-stream"
        )

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    async def chat_completion(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> dict:
        access_key, secret_key, region, session_token = _parse_api_key(api_key)
        model_id = request.get("model", "")
        if model_id.startswith("bedrock/"):
            model_id = model_id[len("bedrock/"):]

        provider_request = to_provider_request(request)
        body = json.dumps(provider_request).encode()

        url = self._converse_url(region, model_id)
        base_headers = {"Content-Type": "application/json"}
        signed_headers = _sign_request(
            "POST", url, base_headers, body,
            access_key, secret_key, region, session_token,
        )

        response = await self._client.post(
            url, headers=signed_headers, content=body
        )
        _raise_for_status(response)
        return from_provider_response(response.json())

    async def chat_completion_stream(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> AsyncIterator[str]:
        access_key, secret_key, region, session_token = _parse_api_key(api_key)
        model_id = request.get("model", "")
        if model_id.startswith("bedrock/"):
            model_id = model_id[len("bedrock/"):]

        provider_request = to_provider_request(request)
        body = json.dumps(provider_request).encode()

        url = self._converse_stream_url(region, model_id)
        base_headers = {"Content-Type": "application/json"}
        signed_headers = _sign_request(
            "POST", url, base_headers, body,
            access_key, secret_key, region, session_token,
        )

        async with self._client.stream(
            "POST", url, headers=signed_headers, content=body
        ) as response:
            if not response.is_success:
                await response.aread()
                _raise_for_status(response)

            # Bedrock streams JSON event objects; each chunk is prefixed
            # with event metadata in a binary event-stream encoding.
            # For the HTTP/JSON streaming path we parse line-delimited JSON.
            buffer = ""
            async for line in response.aiter_lines():
                line = line.strip()
                if not line:
                    continue

                # Try to parse as JSON event.
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    buffer += line
                    try:
                        event = json.loads(buffer)
                        buffer = ""
                    except json.JSONDecodeError:
                        continue

                # Determine event type from the top-level key.
                event_type = _detect_event_type(event)
                event_data = event.get(event_type, event)
                sse_line = from_provider_stream_chunk(event_type, event_data)
                if sse_line is not None:
                    yield sse_line

            # Ensure we always send [DONE].
            yield "data: [DONE]\n\n"

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    async def embedding(self, request: dict, api_key: str) -> dict:
        raise InvalidRequestError(
            "Bedrock Converse API does not support embeddings directly. "
            "Use InvokeModel with a Titan Embeddings model instead."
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
        clean = model.removeprefix("bedrock/")
        return MODEL_INFO.get(clean, {
            "context_window": 200_000,
            "max_output": 4_096,
            "modalities": ["text"],
        })


def _detect_event_type(event: dict) -> str:
    """Infer the Bedrock streaming event type from its top-level keys."""
    for key in (
        "messageStart", "contentBlockStart", "contentBlockDelta",
        "contentBlockStop", "messageStop", "metadata",
    ):
        if key in event:
            return key
    return "unknown"
