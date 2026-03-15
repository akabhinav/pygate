from __future__ import annotations

import asyncio
import copy
import logging
import time
from typing import Any

from fastapi import HTTPException

from pygate.guardrails.base import GuardrailAction, GuardrailResult
from pygate.guardrails.registry import get_guardrail

logger = logging.getLogger(__name__)


async def run_input_guardrails(
    guardrail_names: list[str],
    messages: list[dict[str, Any]],
    configs: dict[str, dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[GuardrailResult]]:
    """Run all configured input guardrails in parallel.

    Args:
        guardrail_names: Ordered list of guardrail names to execute.
        messages: The conversation messages (may be mutated on MASK).
        configs: Optional per-guardrail configuration overrides keyed by name.

    Returns:
        A tuple of (possibly modified messages, list of GuardrailResults).

    Raises:
        HTTPException: 400 if any guardrail returns a BLOCK action.
    """
    if not guardrail_names:
        return messages, []

    configs = configs or {}

    async def _run_one(name: str) -> GuardrailResult:
        guardrail = get_guardrail(name)
        cfg = configs.get(name)
        t0 = time.monotonic()
        result = await guardrail.check_input(messages, config=cfg)
        result.latency_ms = (time.monotonic() - t0) * 1000
        return result

    results: list[GuardrailResult] = await asyncio.gather(
        *[_run_one(name) for name in guardrail_names]
    )

    # Process results – check for blocks first, then apply masks
    for idx, result in enumerate(results):
        if result.action == GuardrailAction.BLOCK:
            logger.warning(
                "Guardrail '%s' blocked input: %s",
                guardrail_names[idx],
                result.reason,
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "guardrail_error",
                    "guardrail": guardrail_names[idx],
                    "action": "block",
                    "reason": result.reason,
                },
            )

    # Apply MASK modifications to the last user message
    messages = copy.deepcopy(messages)
    for result in results:
        if result.action == GuardrailAction.MASK and result.modified_content is not None:
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    msg["content"] = result.modified_content
                    break

    return messages, results


async def run_output_guardrails(
    guardrail_names: list[str],
    response_text: str,
    messages: list[dict[str, Any]],
    configs: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, list[GuardrailResult]]:
    """Run all configured output guardrails in parallel.

    Args:
        guardrail_names: Ordered list of guardrail names to execute.
        response_text: The model's response text.
        messages: The original conversation messages (for context).
        configs: Optional per-guardrail configuration overrides keyed by name.

    Returns:
        A tuple of (possibly modified response_text, list of GuardrailResults).

    Raises:
        HTTPException: 400 if any guardrail returns a BLOCK action.
    """
    if not guardrail_names:
        return response_text, []

    configs = configs or {}

    async def _run_one(name: str) -> GuardrailResult:
        guardrail = get_guardrail(name)
        cfg = configs.get(name)
        t0 = time.monotonic()
        result = await guardrail.check_output(response_text, messages, config=cfg)
        result.latency_ms = (time.monotonic() - t0) * 1000
        return result

    results: list[GuardrailResult] = await asyncio.gather(
        *[_run_one(name) for name in guardrail_names]
    )

    for idx, result in enumerate(results):
        if result.action == GuardrailAction.BLOCK:
            logger.warning(
                "Guardrail '%s' blocked output: %s",
                guardrail_names[idx],
                result.reason,
            )
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "guardrail_error",
                    "guardrail": guardrail_names[idx],
                    "action": "block",
                    "reason": result.reason,
                },
            )

    # Apply MASK / MODIFY modifications to the response text
    for result in results:
        if result.action in (GuardrailAction.MASK, GuardrailAction.MODIFY):
            if result.modified_content is not None:
                response_text = result.modified_content

    return response_text, results
