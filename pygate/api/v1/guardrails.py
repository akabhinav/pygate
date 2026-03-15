"""Guardrails API endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from pygate.core.auth import KeyContext, get_key_context

router = APIRouter(tags=["guardrails"])


@router.get("/guardrails/list")
async def list_guardrails(
    key_ctx: KeyContext = Depends(get_key_context),
):
    from pygate.guardrails.registry import list_guardrails as _list

    return {
        "data": [{"guardrail_name": name} for name in _list()],
        "total": len(_list()),
    }


class ApplyGuardrailRequest(BaseModel):
    guardrail_name: str
    text: str
    mode: str = "pre_call"


@router.post("/guardrails/apply_guardrail")
async def apply_guardrail(
    body: ApplyGuardrailRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    from pygate.guardrails.registry import get_guardrail, has_guardrail

    if not has_guardrail(body.guardrail_name):
        raise HTTPException(404, f"Guardrail '{body.guardrail_name}' not found")

    guardrail = get_guardrail(body.guardrail_name)
    messages = [{"role": "user", "content": body.text}]

    if body.mode == "pre_call":
        result = await guardrail.check_input(messages)
    else:
        result = await guardrail.check_output(body.text, messages)

    return {
        "action": result.action.value,
        "modified_content": result.modified_content,
        "reason": result.reason,
        "metadata": result.metadata,
        "latency_ms": result.latency_ms,
    }
