from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from typing import Any, Callable

from pygate.router.model_registry import ModelDeployment, ModelRegistry

logger = logging.getLogger(__name__)


class AllProvidersFailedError(Exception):
    """Raised when all primary and fallback providers have failed."""

    def __init__(self, errors: list[dict[str, Any]] | None = None) -> None:
        self.errors = errors or []
        model_names = [e.get("model_name", "unknown") for e in self.errors]
        super().__init__(
            f"All providers failed. Attempted models: {', '.join(model_names)}"
        )


async def execute_with_fallback(
    request_dict: dict[str, Any],
    primary: ModelDeployment,
    fallback_model_names: list[str],
    registry: ModelRegistry,
    provider_factory: Callable,
    max_retries: int = 3,
) -> dict[str, Any] | AsyncIterator:
    """Execute a request with fallback through multiple deployments.

    Tries the *primary* deployment first, then iterates through
    *fallback_model_names* picking the first healthy deployment for each.
    Each deployment is retried up to *max_retries* times with exponential
    backoff on timeouts.

    Args:
        request_dict: The raw request payload.
        primary: The initially selected deployment.
        fallback_model_names: Ordered list of model names to try on failure.
        registry: The model registry to look up fallback deployments.
        provider_factory: Callable that accepts a ``ModelDeployment`` and
            returns a provider instance with a ``.chat_completion(request)``
            coroutine.
        max_retries: Maximum retry attempts per deployment.

    Returns:
        The provider response (dict or async iterator for streaming).

    Raises:
        AllProvidersFailedError: When every deployment has been exhausted.
    """
    errors: list[dict[str, Any]] = []

    # Build ordered list of deployments to attempt
    deployments_to_try: list[ModelDeployment] = [primary]
    for fallback_name in fallback_model_names:
        fb_deployments = registry.get_deployments(fallback_name)
        for dep in fb_deployments:
            if dep.is_healthy:
                deployments_to_try.append(dep)
                break  # one healthy deployment per fallback model

    for deployment in deployments_to_try:
        if not deployment.is_healthy:
            continue

        result = await _try_deployment(
            request_dict, deployment, provider_factory, max_retries, errors
        )
        if result is not None:
            return result

    raise AllProvidersFailedError(errors)


async def _try_deployment(
    request_dict: dict[str, Any],
    deployment: ModelDeployment,
    provider_factory: Callable,
    max_retries: int,
    errors: list[dict[str, Any]],
) -> dict[str, Any] | AsyncIterator | None:
    """Attempt a single deployment with retries.

    Returns the response on success or ``None`` to signal the caller should
    move on to the next deployment.
    """
    provider = provider_factory(deployment)

    for attempt in range(1, max_retries + 1):
        t0 = time.monotonic()
        try:
            response = await provider.chat_completion(request_dict)
            latency = time.monotonic() - t0
            deployment.latency_ema = 0.3 * latency + 0.7 * deployment.latency_ema
            return response

        except RateLimitError:
            logger.warning(
                "Rate limited on %s/%s – marking unhealthy",
                deployment.model_name,
                deployment.provider_model,
            )
            deployment.is_healthy = False
            errors.append(
                {
                    "model_name": deployment.model_name,
                    "provider_model": deployment.provider_model,
                    "error": "rate_limited",
                    "attempt": attempt,
                }
            )
            # Don't retry the same deployment on rate-limit
            return None

        except TimeoutError:
            latency = time.monotonic() - t0
            logger.warning(
                "Timeout on %s/%s (attempt %d/%d, %.1fs)",
                deployment.model_name,
                deployment.provider_model,
                attempt,
                max_retries,
                latency,
            )
            errors.append(
                {
                    "model_name": deployment.model_name,
                    "provider_model": deployment.provider_model,
                    "error": "timeout",
                    "attempt": attempt,
                }
            )
            if attempt < max_retries:
                backoff = min(2 ** (attempt - 1), 8)
                await asyncio.sleep(backoff)
            continue

        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Error on %s/%s (attempt %d): %s",
                deployment.model_name,
                deployment.provider_model,
                attempt,
                exc,
            )
            errors.append(
                {
                    "model_name": deployment.model_name,
                    "provider_model": deployment.provider_model,
                    "error": str(exc),
                    "attempt": attempt,
                }
            )
            # Break to next deployment on non-retryable errors
            return None

    # All retries exhausted for this deployment
    return None


# ---------------------------------------------------------------------------
# Lightweight exception wrappers so we don't depend on provider-specific
# exceptions at the router layer.  Provider adapters should raise (or be
# wrapped into) these where appropriate.
# ---------------------------------------------------------------------------


class RateLimitError(Exception):
    """Raised when the upstream provider returns HTTP 429."""
