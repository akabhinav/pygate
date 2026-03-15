"""Integration tests for the /v1/chat/completions endpoint."""
import json
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import httpx
import respx

from pygate.core.auth import KeyContext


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
    """Build a minimal FastAPI app with mocked dependencies for integration testing."""
    from fastapi import FastAPI

    from pygate.api.v1.chat import router as chat_router

    app = FastAPI()
    app.include_router(chat_router, prefix="/v1")

    # Mock app state
    from pygate.router.model_registry import ModelDeployment, ModelRegistry

    registry = ModelRegistry()
    deployment = ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        api_key_env="sk-fake-openai-key",
        api_base="https://api.openai.com/v1",
    )
    registry.register(deployment)

    app.state.model_registry = registry
    app.state.load_balancer = MagicMock()
    app.state.redis = AsyncMock()
    app.state.db_session = AsyncMock()
    app.state.gateway_guardrail_names = []
    app.state.guardrail_configs = {}

    return app


@pytest.fixture
def override_auth(mock_app, mock_key_context):
    """Override the auth dependency to return our mock context."""
    from pygate.core.auth import get_key_context

    mock_app.dependency_overrides[get_key_context] = lambda: mock_key_context
    return mock_app


class TestChatCompletions:
    @pytest.mark.asyncio
    async def test_full_request_lifecycle(self, override_auth, sample_chat_request):
        app = override_auth
        mock_response = {
            "id": "chatcmpl-test123",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "gpt-4o",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "Hello!"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

        with patch("pygate.api.v1.chat.check_rate_limit", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.check_budget", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.estimate_tokens", return_value=20), \
             patch("pygate.api.v1.chat.calculate_spend", return_value=Decimal("0.001")), \
             patch("pygate.api.v1.chat.log_spend_event", new_callable=AsyncMock), \
             patch("pygate.providers.registry.get_provider") as mock_get_provider:

            mock_adapter = AsyncMock()
            mock_adapter.chat_completion = AsyncMock(return_value=mock_response)
            mock_get_provider.return_value = mock_adapter

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json=sample_chat_request,
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )

            assert resp.status_code == 200
            data = resp.json()
            assert data["id"] == "chatcmpl-test123"
            assert data["choices"][0]["message"]["content"] == "Hello!"

    @pytest.mark.asyncio
    async def test_model_not_found_returns_404(self, override_auth):
        app = override_auth

        with patch("pygate.api.v1.chat.check_rate_limit", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.check_budget", new_callable=AsyncMock), \
             patch("pygate.api.v1.chat.estimate_tokens", return_value=20):

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "nonexistent-model",
                        "messages": [{"role": "user", "content": "Hello"}],
                    },
                    headers={"Authorization": "Bearer sk-test-master-key"},
                )

            assert resp.status_code == 404
            body = resp.json()
            # FastAPI wraps HTTPException detail in {"detail": ...}
            detail = body.get("detail", body)
            error = detail.get("error", detail)
            message = error.get("message", str(error))
            assert "not found" in message.lower()

    @pytest.mark.asyncio
    async def test_unauthorized_returns_401(self):
        """Test that missing auth returns 401 via the auth dependency."""
        from fastapi import FastAPI

        from pygate.api.v1.chat import router as chat_router

        app = FastAPI()
        app.include_router(chat_router, prefix="/v1")

        # No dependency override -- the real get_key_context will raise
        # because request.state.db / request.state.redis are not set.
        # We patch it to raise 401 explicitly.
        from pygate.core.auth import get_key_context
        from fastapi import HTTPException

        async def _raise_401():
            raise HTTPException(status_code=401, detail="Invalid API key")

        app.dependency_overrides[get_key_context] = _raise_401

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [{"role": "user", "content": "Hi"}],
                },
            )
        assert resp.status_code == 401
