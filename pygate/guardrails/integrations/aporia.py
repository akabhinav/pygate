"""Aporia guardrail integration."""
from __future__ import annotations

import time

import httpx
import structlog

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = structlog.get_logger("pygate.guardrails.aporia")


@register_guardrail("aporia")
class AporiaGuardrail(Guardrail):
    guardrail_name = "aporia"
    supported_modes = ["pre_call", "post_call"]

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.api_key = config.get("api_key", "")
        self.api_base = config.get("api_base", "https://guardrails.aporia.com/v1")
        self.project_id = config.get("project_id", "")

    async def check_input(self, messages, config=None):
        start = time.monotonic()
        if not self.api_key:
            return GuardrailResult(action=GuardrailAction.PASS, reason="Aporia not configured")

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self.api_base}/validate",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={"messages": messages, "project_id": self.project_id},
                    timeout=5.0,
                )
                data = resp.json()
                latency = (time.monotonic() - start) * 1000

                if data.get("action") == "block":
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=data.get("reason", "Blocked by Aporia"),
                        latency_ms=latency,
                    )
                return GuardrailResult(action=GuardrailAction.PASS, latency_ms=latency)
        except Exception as e:
            logger.warning("aporia_check_failed", error=str(e))
            return GuardrailResult(action=GuardrailAction.PASS, reason=f"Aporia error: {e}")

    async def check_output(self, response_text, messages, config=None):
        start = time.monotonic()
        if not self.api_key:
            return GuardrailResult(action=GuardrailAction.PASS, reason="Aporia not configured")

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self.api_base}/validate",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "messages": messages,
                        "response": response_text,
                        "project_id": self.project_id,
                    },
                    timeout=5.0,
                )
                data = resp.json()
                latency = (time.monotonic() - start) * 1000

                if data.get("action") == "block":
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=data.get("reason", "Blocked by Aporia"),
                        latency_ms=latency,
                    )
                return GuardrailResult(action=GuardrailAction.PASS, latency_ms=latency)
        except Exception as e:
            logger.warning("aporia_output_check_failed", error=str(e))
            return GuardrailResult(action=GuardrailAction.PASS, reason=f"Aporia error: {e}")
