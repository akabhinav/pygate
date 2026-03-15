"""POST /v1/chat/completions — the hot path."""

from __future__ import annotations

import asyncio
import time
import uuid
from decimal import Decimal
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from pygate.core.auth import KeyContext, get_key_context
from pygate.core.budget_manager import check_budget
from pygate.core.cost_calculator import calculate_spend
from pygate.core.rate_limiter import check_rate_limit
from pygate.core.token_counter import estimate_tokens
from pygate.guardrails.pipeline import run_input_guardrails, run_output_guardrails
from pygate.observability.callbacks import log_spend_event

logger = structlog.get_logger("pygate.chat")

router = APIRouter(tags=["chat"])


class MessageContent(BaseModel):
    role: str
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    temperature: float | None = None
    top_p: float | None = None
    n: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    max_tokens: int | None = None
    presence_penalty: float | None = None
    frequency_penalty: float | None = None
    logit_bias: dict[str, float] | None = None
    user: str | None = None
    response_format: dict[str, Any] | None = None
    seed: int | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = None

    class Config:
        extra = "allow"


def _get_app_state(request: Request):
    """Get shared application state."""
    return request.app.state


@router.post("/chat/completions")
async def chat_completions(
    request: Request,
    body: ChatCompletionRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    start_time = time.monotonic()
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))
    app_state = _get_app_state(request)

    # 1. Model access check
    if key_ctx.allowed_models and body.model not in key_ctx.allowed_models:
        raise HTTPException(
            status_code=403,
            detail={
                "error": {
                    "message": f"Model '{body.model}' not allowed for this key",
                    "type": "permission_error",
                    "code": "403",
                }
            },
        )

    # 2. Resolve deployment
    model_registry = app_state.model_registry
    load_balancer = app_state.load_balancer
    deployment = model_registry.get_first(body.model)
    if not deployment:
        raise HTTPException(
            status_code=404,
            detail={
                "error": {
                    "message": f"Model '{body.model}' not found",
                    "type": "not_found_error",
                    "code": "404",
                }
            },
        )

    # 3. Token estimation & rate limit check
    estimated_tokens = estimate_tokens(body.messages, body.model)
    redis = app_state.redis
    await check_rate_limit(key_ctx, estimated_tokens, redis)

    # 4. Budget check (pre-call)
    db = app_state.db_session
    estimated_cost = calculate_spend(
        deployment.provider_model, deployment.provider, estimated_tokens, 0
    )
    await check_budget(key_ctx, estimated_cost, db)

    # 5. Input guardrails
    guardrail_names = _merge_guardrails(
        key_ctx.guardrails,
        deployment.guardrails,
        getattr(app_state, "gateway_guardrail_names", []),
    )
    modified_messages = body.messages
    if guardrail_names:
        guardrail_configs = getattr(app_state, "guardrail_configs", None)
        modified_messages, _ = await run_input_guardrails(
            guardrail_names, body.messages, guardrail_configs
        )

    # 6. Get provider adapter
    from pygate.providers.registry import get_provider

    adapter = get_provider(deployment.provider)

    # Build request dict
    request_dict = body.model_dump(exclude_none=True)
    request_dict["messages"] = modified_messages

    # 7. Route & execute
    try:
        if body.stream:
            return StreamingResponse(
                _stream_response(
                    adapter,
                    request_dict,
                    deployment,
                    guardrail_names,
                    key_ctx,
                    start_time,
                    request_id,
                    app_state,
                ),
                media_type="text/event-stream",
                headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"},
            )
        else:
            response = await adapter.chat_completion(
                request_dict,
                deployment.api_key_env,
                api_base=deployment.api_base,
                timeout=deployment.timeout,
            )
    except HTTPException:
        raise
    except Exception as e:
        elapsed_ms = (time.monotonic() - start_time) * 1000
        asyncio.create_task(
            log_spend_event(
                key_id=key_ctx.key_id,
                user_id=key_ctx.user_id,
                team_id=key_ctx.team_id,
                model=body.model,
                provider=deployment.provider,
                input_tokens=estimated_tokens,
                output_tokens=0,
                spend=Decimal("0"),
                status="failure",
                error_message=str(e),
                latency_ms=elapsed_ms,
                request_id=request_id,
                db_session=db,
                redis=redis,
            )
        )
        raise HTTPException(
            status_code=502,
            detail={
                "error": {
                    "message": f"Provider error: {e}",
                    "type": "provider_error",
                    "code": "502",
                }
            },
        )

    # 8. Output guardrails (non-streaming)
    if guardrail_names:
        response_text = _extract_response_text(response)
        if response_text:
            guardrail_configs = getattr(app_state, "guardrail_configs", None)
            checked_text, _ = await run_output_guardrails(
                guardrail_names, response_text, body.messages, guardrail_configs
            )
            if checked_text != response_text:
                response["choices"][0]["message"]["content"] = checked_text

    # 9. Async cost tracking
    usage = response.get("usage", {})
    input_tokens = usage.get("prompt_tokens", 0)
    output_tokens = usage.get("completion_tokens", 0)
    spend = calculate_spend(
        deployment.provider_model, deployment.provider, input_tokens, output_tokens
    )
    elapsed_ms = (time.monotonic() - start_time) * 1000

    asyncio.create_task(
        log_spend_event(
            key_id=key_ctx.key_id,
            user_id=key_ctx.user_id,
            team_id=key_ctx.team_id,
            model=body.model,
            provider=deployment.provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            spend=spend,
            status="success",
            error_message=None,
            latency_ms=elapsed_ms,
            request_id=request_id,
            db_session=db,
            redis=redis,
        )
    )

    return response


async def _stream_response(
    adapter,
    request_dict: dict,
    deployment,
    guardrail_names: list[str],
    key_ctx: KeyContext,
    start_time: float,
    request_id: str,
    app_state,
):
    """Stream response chunks and track spend after completion."""
    full_text_parts: list[str] = []

    try:
        async for chunk in adapter.chat_completion_stream(
            request_dict,
            deployment.api_key_env,
            api_base=deployment.api_base,
            timeout=deployment.timeout,
        ):
            # Collect text for post-stream guardrail check
            text_part = _extract_text_from_sse(chunk)
            if text_part:
                full_text_parts.append(text_part)
            yield chunk

    except Exception as e:
        error_chunk = f'data: {{"error": {{"message": "{e}", "type": "provider_error"}}}}\n\n'
        yield error_chunk
        yield "data: [DONE]\n\n"
        return

    # Post-stream: guardrail check & spend logging (async, non-blocking)
    elapsed_ms = (time.monotonic() - start_time) * 1000
    final_text = "".join(full_text_parts)

    if guardrail_names and final_text:
        asyncio.create_task(
            _post_stream_guardrail_check(guardrail_names, final_text, request_dict.get("messages", []))
        )

    # Estimate tokens for streaming (no usage object available)
    input_tokens = estimate_tokens(request_dict.get("messages", []), deployment.provider_model)
    output_tokens = max(len(final_text) // 4, 1) if final_text else 0
    spend = calculate_spend(
        deployment.provider_model, deployment.provider, input_tokens, output_tokens
    )

    asyncio.create_task(
        log_spend_event(
            key_id=key_ctx.key_id,
            user_id=key_ctx.user_id,
            team_id=key_ctx.team_id,
            model=request_dict.get("model", ""),
            provider=deployment.provider,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            spend=spend,
            status="success",
            error_message=None,
            latency_ms=elapsed_ms,
            request_id=request_id,
            db_session=app_state.db_session,
            redis=app_state.redis,
        )
    )


async def _post_stream_guardrail_check(guardrail_names: list[str], text: str, messages: list[dict]):
    """Run output guardrails on the full streamed response (async, logging only)."""
    try:
        checked_text, results = await run_output_guardrails(guardrail_names, text, messages)
        for result in results:
            if result.action.value != "pass":
                logger.warning(
                    "post_stream_guardrail_triggered",
                    guardrail=result.reason,
                    action=result.action.value,
                )
    except Exception:
        logger.exception("post_stream_guardrail_check_failed")


def _merge_guardrails(*guardrail_lists: list[str]) -> list[str]:
    """Merge guardrail lists, deduplicating while preserving order."""
    seen: set[str] = set()
    result: list[str] = []
    for gl in guardrail_lists:
        for name in gl:
            if name not in seen:
                seen.add(name)
                result.append(name)
    return result


def _extract_response_text(response: dict) -> str | None:
    """Extract text content from OpenAI-format response."""
    try:
        return response["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        return None


def _extract_text_from_sse(sse_line: str) -> str | None:
    """Extract text delta from an SSE line."""
    if not sse_line.startswith("data: ") or sse_line.strip() == "data: [DONE]":
        return None
    try:
        import json
        data = json.loads(sse_line[6:])
        delta = data.get("choices", [{}])[0].get("delta", {})
        return delta.get("content")
    except (json.JSONDecodeError, IndexError, KeyError):
        return None
