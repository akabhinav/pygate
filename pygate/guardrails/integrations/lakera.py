"""Lakera Guard guardrail integration."""
from __future__ import annotations

import time

import httpx
import structlog

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = structlog.get_logger("pygate.guardrails.lakera")


@register_guardrail("lakera")
class LakeraGuardrail(Guardrail):
    guardrail_name = "lakera"
    supported_modes = ["pre_call", "post_call"]

    # Categories that Lakera Guard can detect.
    CATEGORIES = ("prompt_injection", "pii", "toxicity")

    def __init__(self, config: dict | None = None):
        config = config or {}
        self.api_key = config.get("api_key", "")
        self.api_base = config.get("api_base", "https://api.lakera.ai/v1")
        self.categories = config.get("categories", list(self.CATEGORIES))

    async def check_input(self, messages, config=None):
        start = time.monotonic()
        if not self.api_key:
            return GuardrailResult(action=GuardrailAction.PASS, reason="Lakera not configured")

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self.api_base}/guard",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "messages": messages,
                        "categories": self.categories,
                    },
                    timeout=5.0,
                )
                data = resp.json()
                latency = (time.monotonic() - start) * 1000

                flagged = data.get("flagged", False)
                if flagged:
                    categories_triggered = [
                        cat
                        for cat in self.CATEGORIES
                        if data.get("categories", {}).get(cat, False)
                    ]
                    reason = (
                        f"Lakera flagged: {', '.join(categories_triggered)}"
                        if categories_triggered
                        else "Lakera flagged content"
                    )
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=reason,
                        metadata={"categories": categories_triggered},
                        latency_ms=latency,
                    )
                return GuardrailResult(action=GuardrailAction.PASS, latency_ms=latency)
        except Exception as e:
            logger.warning("lakera_check_failed", error=str(e))
            return GuardrailResult(action=GuardrailAction.PASS, reason=f"Lakera error: {e}")

    async def check_output(self, response_text, messages, config=None):
        start = time.monotonic()
        if not self.api_key:
            return GuardrailResult(action=GuardrailAction.PASS, reason="Lakera not configured")

        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    f"{self.api_base}/guard",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "messages": messages,
                        "response": response_text,
                        "categories": self.categories,
                    },
                    timeout=5.0,
                )
                data = resp.json()
                latency = (time.monotonic() - start) * 1000

                flagged = data.get("flagged", False)
                if flagged:
                    categories_triggered = [
                        cat
                        for cat in self.CATEGORIES
                        if data.get("categories", {}).get(cat, False)
                    ]
                    reason = (
                        f"Lakera flagged output: {', '.join(categories_triggered)}"
                        if categories_triggered
                        else "Lakera flagged output content"
                    )
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=reason,
                        metadata={"categories": categories_triggered},
                        latency_ms=latency,
                    )
                return GuardrailResult(action=GuardrailAction.PASS, latency_ms=latency)
        except Exception as e:
            logger.warning("lakera_output_check_failed", error=str(e))
            return GuardrailResult(action=GuardrailAction.PASS, reason=f"Lakera error: {e}")
