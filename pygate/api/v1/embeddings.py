"""POST /v1/embeddings endpoint."""

from __future__ import annotations

import asyncio
import time
import uuid
from decimal import Decimal
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from pygate.core.auth import KeyContext, get_key_context
from pygate.core.cost_calculator import calculate_spend
from pygate.core.rate_limiter import check_rate_limit
from pygate.observability.callbacks import log_spend_event

logger = structlog.get_logger("pygate.embeddings")

router = APIRouter(tags=["embeddings"])


class EmbeddingRequest(BaseModel):
    model: str
    input: str | list[str]
    encoding_format: str | None = None
    dimensions: int | None = None
    user: str | None = None


@router.post("/embeddings")
async def create_embedding(
    request: Request,
    body: EmbeddingRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    start_time = time.monotonic()
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    app_state = request.app.state

    # Model access check
    if key_ctx.allowed_models and body.model not in key_ctx.allowed_models:
        raise HTTPException(403, f"Model '{body.model}' not allowed for this key")

    # Resolve deployment
    deployment = app_state.model_registry.get_first(body.model)
    if not deployment:
        raise HTTPException(404, f"Model '{body.model}' not found")

    # Rate limit check
    input_text = body.input if isinstance(body.input, str) else " ".join(body.input)
    estimated_tokens = max(len(input_text) // 4, 1)
    await check_rate_limit(key_ctx, estimated_tokens, app_state.redis)

    # Execute
    from pygate.providers.registry import get_provider

    adapter = get_provider(deployment.provider)
    request_dict = body.model_dump(exclude_none=True)

    try:
        response = await adapter.embedding(request_dict, deployment.api_key_env)
    except Exception as e:
        raise HTTPException(502, f"Provider error: {e}")

    # Async cost tracking
    usage = response.get("usage", {})
    input_tokens = usage.get("prompt_tokens", estimated_tokens)
    spend = calculate_spend(deployment.provider_model, deployment.provider, input_tokens, 0)
    elapsed_ms = (time.monotonic() - start_time) * 1000

    asyncio.create_task(
        log_spend_event(
            key_id=key_ctx.key_id,
            user_id=key_ctx.user_id,
            team_id=key_ctx.team_id,
            model=body.model,
            provider=deployment.provider,
            input_tokens=input_tokens,
            output_tokens=0,
            spend=spend,
            status="success",
            error_message=None,
            latency_ms=elapsed_ms,
            request_id=request_id,
            db_session=app_state.db_session,
            redis=app_state.redis,
        )
    )

    return response
