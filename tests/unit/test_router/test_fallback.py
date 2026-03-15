"""Tests for fallback execution with retries."""
from unittest.mock import AsyncMock, MagicMock

import pytest

from pygate.router.fallback import (
    AllProvidersFailedError,
    RateLimitError,
    execute_with_fallback,
)
from pygate.router.model_registry import ModelDeployment, ModelRegistry


@pytest.fixture
def primary_deployment():
    return ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        is_healthy=True,
    )


@pytest.fixture
def fallback_deployment():
    return ModelDeployment(
        model_name="gpt-4o-mini",
        provider="openai",
        provider_model="gpt-4o-mini",
        is_healthy=True,
    )


@pytest.fixture
def registry(fallback_deployment):
    reg = ModelRegistry()
    reg.register(fallback_deployment)
    return reg


def _make_provider_factory(responses):
    """Create a provider factory that returns mock providers with sequenced responses.

    ``responses`` is a list. Each call to ``chat_completion`` uses the next item:
    - If it's a dict, the call succeeds with that value.
    - If it's an Exception instance or subclass, the call raises it.
    """
    call_idx = {"n": 0}

    def factory(deployment):
        provider = AsyncMock()

        async def chat_completion(request):
            idx = min(call_idx["n"], len(responses) - 1)
            call_idx["n"] += 1
            resp = responses[idx]
            if isinstance(resp, type) and issubclass(resp, Exception):
                raise resp()
            if isinstance(resp, Exception):
                raise resp
            return resp

        provider.chat_completion = chat_completion
        return provider

    return factory


class TestExecuteWithFallback:
    @pytest.mark.asyncio
    async def test_successful_primary_returns_immediately(
        self, primary_deployment, registry
    ):
        expected = {"choices": [{"message": {"content": "Hello"}}]}
        factory = _make_provider_factory([expected])
        result = await execute_with_fallback(
            request_dict={"model": "gpt-4o", "messages": []},
            primary=primary_deployment,
            fallback_model_names=[],
            registry=registry,
            provider_factory=factory,
        )
        assert result == expected

    @pytest.mark.asyncio
    async def test_fallback_on_primary_failure(
        self, primary_deployment, fallback_deployment, registry
    ):
        expected = {"choices": [{"message": {"content": "Fallback response"}}]}
        factory = _make_provider_factory(
            [ValueError("Primary failed"), expected]
        )
        result = await execute_with_fallback(
            request_dict={"model": "gpt-4o", "messages": []},
            primary=primary_deployment,
            fallback_model_names=["gpt-4o-mini"],
            registry=registry,
            provider_factory=factory,
        )
        assert result == expected

    @pytest.mark.asyncio
    async def test_retry_on_timeout(self, primary_deployment, registry):
        expected = {"choices": [{"message": {"content": "Success after retry"}}]}
        factory = _make_provider_factory([TimeoutError(), expected])
        result = await execute_with_fallback(
            request_dict={"model": "gpt-4o", "messages": []},
            primary=primary_deployment,
            fallback_model_names=[],
            registry=registry,
            provider_factory=factory,
            max_retries=3,
        )
        assert result == expected

    @pytest.mark.asyncio
    async def test_rate_limit_skips_to_fallback(
        self, primary_deployment, fallback_deployment, registry
    ):
        expected = {"choices": [{"message": {"content": "Fallback"}}]}
        factory = _make_provider_factory([RateLimitError(), expected])
        result = await execute_with_fallback(
            request_dict={"model": "gpt-4o", "messages": []},
            primary=primary_deployment,
            fallback_model_names=["gpt-4o-mini"],
            registry=registry,
            provider_factory=factory,
        )
        assert result == expected
        # Primary should be marked unhealthy after rate limit
        assert primary_deployment.is_healthy is False

    @pytest.mark.asyncio
    async def test_all_providers_failed_error(self, primary_deployment, registry):
        factory = _make_provider_factory(
            [ValueError("fail1"), ValueError("fail2"), ValueError("fail3")]
        )
        with pytest.raises(AllProvidersFailedError) as exc_info:
            await execute_with_fallback(
                request_dict={"model": "gpt-4o", "messages": []},
                primary=primary_deployment,
                fallback_model_names=[],
                registry=registry,
                provider_factory=factory,
            )
        assert len(exc_info.value.errors) > 0


class TestAllProvidersFailedError:
    def test_error_message_contains_models(self):
        err = AllProvidersFailedError(
            errors=[
                {"model_name": "gpt-4o", "error": "timeout"},
                {"model_name": "gpt-4o-mini", "error": "rate_limited"},
            ]
        )
        assert "gpt-4o" in str(err)
        assert "gpt-4o-mini" in str(err)

    def test_empty_errors(self):
        err = AllProvidersFailedError()
        assert err.errors == []
