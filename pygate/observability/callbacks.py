"""Post-request async callback hooks."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import structlog

from pygate.observability import metrics

logger = structlog.get_logger("pygate.callbacks")


async def log_spend_event(
    key_id: str,
    user_id: str | None,
    team_id: str | None,
    model: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
    spend: Decimal,
    status: str,
    error_message: str | None,
    latency_ms: float,
    request_id: str,
    db_session,
    redis,
) -> None:
    """Async callback to log spend and update budgets after a request completes."""
    try:
        from pygate.core.cost_calculator import calculate_spend
        from pygate.db.repositories import spend_repo

        if spend == Decimal("0") and input_tokens > 0:
            spend = calculate_spend(model, provider, input_tokens, output_tokens)

        # Log to database
        await spend_repo.log_spend(
            {
                "api_key": key_id[:8] + "..." if len(key_id) > 8 else key_id,
                "user_id": user_id,
                "team_id": team_id,
                "model": model,
                "provider": provider,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "spend": spend,
                "status": status,
                "error_message": error_message,
                "response_time_ms": latency_ms,
                "request_id": request_id,
            },
            db_session,
        )

        # Update metrics
        metrics.record_request(model, provider, status)
        metrics.record_latency(model, provider, latency_ms / 1000)
        if input_tokens > 0:
            metrics.record_tokens(model, provider, input_tokens, output_tokens)
        if spend > 0:
            metrics.record_spend(model, provider, team_id or "", float(spend))

        # Update spend in Redis for real-time budget enforcement
        if redis and key_id != "master":
            await redis.incrbyfloat(f"spend:key:{key_id}", float(spend))

        logger.info(
            "spend_logged",
            model=model,
            provider=provider,
            tokens=input_tokens + output_tokens,
            spend=str(spend),
            status=status,
        )

    except Exception:
        logger.exception("failed_to_log_spend")
