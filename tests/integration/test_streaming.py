"""Integration tests for SSE streaming proxy."""
import json
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import httpx

from pygate.core.auth import KeyContext, get_key_context
from pygate.router.model_registry import ModelDeployment, ModelRegistry


@pytest.fixture
def mock_key_context():
    return KeyContext(
        key_id="test-key-hash",
        is_master_key=True,
        allowed_models=[],
        spend=Decimal("0"),
    )


@pytest.fixture
def mock_app(mock_key_context):
    """Build a minimal FastAPI app for streaming tests."""
    from fastapi import FastAPI

    from pygate.api.v1.chat import router as chat_router

    app = FastAPI()
    app.include_router(chat_router, prefix="/v1")

    registry = ModelRegistry()
    deployment = ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        api_key_env="sk-fake",
        api_base="https://api.openai.com/v1",
    )
    registry.register(deployment)

    app.state.model_registry = registry
    app.state.load_balancer = MagicMock()
    app.state.redis = AsyncMock()
    app.state.db_session = AsyncMock()
    app.state.gateway_guardrail_names = []
    app.state.guardrail_configs = {}

    app.dependency_overrides[get_key_context] = lambda: mock_key_context
    return app


def _make_sse_chunks():
    """Generate sample SSE chunks mimicking an OpenAI streaming response."""
    chunks = [
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{"content":"!"},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    return chunks


class TestSSEStreaming:
    @pytest.mark.asyncio
    async def test_streaming_returns_sse_format(self, mock_app):
        sse_chunks = _make_sse_chunks()

        async def mock_stream(*args, **kwargs):
            for chunk in sse_chunks:
                yield chunk

        with patch("pygate.api.v1.chat.check_rate_limit", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.check_budget", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.estimate_tokens", return_value=20), \
             patch("pygate.api.v1.chat.calculate_spend", return_value=Decimal("0.001")), \
             patch("pygate.api.v1.chat.log_spend_event", new_callable=AsyncMock), \
             patch("pygate.providers.registry.get_provider") as mock_get_provider:

            mock_adapter = AsyncMock()
            mock_adapter.chat_completion_stream = mock_stream
            mock_get_provider.return_value = mock_adapter

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": True,
                    },
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )

            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")

            # Parse the streamed response body
            body = resp.text
            lines = [l for l in body.split("\n") if l.startswith("data: ")]
            assert len(lines) >= 2  # At least one content chunk + [DONE]

    @pytest.mark.asyncio
    async def test_streaming_ends_with_done(self, mock_app):
        sse_chunks = _make_sse_chunks()

        async def mock_stream(*args, **kwargs):
            for chunk in sse_chunks:
                yield chunk

        with patch("pygate.api.v1.chat.check_rate_limit", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.check_budget", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.estimate_tokens", return_value=20), \
             patch("pygate.api.v1.chat.calculate_spend", return_value=Decimal("0.001")), \
             patch("pygate.api.v1.chat.log_spend_event", new_callable=AsyncMock), \
             patch("pygate.providers.registry.get_provider") as mock_get_provider:

            mock_adapter = AsyncMock()
            mock_adapter.chat_completion_stream = mock_stream
            mock_get_provider.return_value = mock_adapter

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": True,
                    },
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )

            body = resp.text
            # The final data line should be [DONE]
            data_lines = [l.strip() for l in body.split("\n") if l.strip().startswith("data: ")]
            assert data_lines[-1] == "data: [DONE]"

    @pytest.mark.asyncio
    async def test_streaming_content_is_parseable_json(self, mock_app):
        sse_chunks = _make_sse_chunks()

        async def mock_stream(*args, **kwargs):
            for chunk in sse_chunks:
                yield chunk

        with patch("pygate.api.v1.chat.check_rate_limit", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.check_budget", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.estimate_tokens", return_value=20), \
             patch("pygate.api.v1.chat.calculate_spend", return_value=Decimal("0.001")), \
             patch("pygate.api.v1.chat.log_spend_event", new_callable=AsyncMock), \
             patch("pygate.providers.registry.get_provider") as mock_get_provider:

            mock_adapter = AsyncMock()
            mock_adapter.chat_completion_stream = mock_stream
            mock_get_provider.return_value = mock_adapter

            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mock_app), base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gpt-4o",
                        "messages": [{"role": "user", "content": "Hello"}],
                        "stream": True,
                    },
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )

            body = resp.text
            data_lines = [l.strip() for l in body.split("\n") if l.strip().startswith("data: ")]
            # All non-[DONE] lines should be valid JSON
            for line in data_lines:
                payload = line[6:]  # strip "data: "
                if payload == "[DONE]":
                    continue
                parsed = json.loads(payload)
                assert "choices" in parsed
                assert parsed["object"] == "chat.completion.chunk"
