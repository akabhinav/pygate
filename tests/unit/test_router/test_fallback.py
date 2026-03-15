"""Tests for fallback handler."""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from pygate.router.fallback import execute_with_fallback, AllProvidersFailedError
from pygate.router.model_registry import ModelDeployment, ModelRegistry


@pytest.fixture
def primary():
    return ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        api_key_env="test-key",
    )


@pytest.fixture
def registry():
    r = ModelRegistry()
    fallback = ModelDeployment(
        model_name="claude-sonnet",
        provider="anthropic",
        provider_model="claude-sonnet-4",
        api_key_env="test-key",
    )
    r.register(fallback)
    return r


class TestExecuteWithFallback:
    @pytest.mark.asyncio
    async def test_successful_primary(self, primary, registry):
        mock_adapter = AsyncMock()
        mock_adapter.chat_completion = AsyncMock(return_value={"choices": [{"message": {"content": "Hi"}}]})

        mock_factory = MagicMock(return_value=mock_adapter)

        result = await execute_with_fallback(
            request_dict={"model": "gpt-4o", "messages": []},
            primary=primary,
            fallback_model_names=[],
            registry=registry,
            provider_factory=mock_factory,
        )
        assert result["choices"][0]["message"]["content"] == "Hi"

    @pytest.mark.asyncio
    async def test_all_providers_fail(self, primary, registry):
        mock_adapter = AsyncMock()
        mock_adapter.chat_completion = AsyncMock(side_effect=Exception("fail"))

        mock_factory = MagicMock(return_value=mock_adapter)

        with pytest.raises(AllProvidersFailedError):
            await execute_with_fallback(
                request_dict={"model": "gpt-4o", "messages": []},
                primary=primary,
                fallback_model_names=[],
                registry=registry,
                provider_factory=mock_factory,
                max_retries=1,
            )
