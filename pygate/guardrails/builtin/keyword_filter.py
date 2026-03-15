from __future__ import annotations

import logging
from typing import Any

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = logging.getLogger(__name__)


@register_guardrail("keyword_filter")
class KeywordFilterGuardrail(Guardrail):
    """Blocks or flags messages containing specific keywords.

    Configuration (via *config* dict):
        blocked_keywords: list of keywords to check for (case-insensitive).
        output_action: action to take when a keyword is found in output
            – ``"block"`` or ``"flag"`` (default ``"flag"``).
    """

    guardrail_name = "keyword_filter"
    supported_modes = ["pre_call", "post_call"]

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        raw_keywords: list[str] = config.get("blocked_keywords", [])
        self._keywords: list[str] = [kw.lower() for kw in raw_keywords]
        self._output_action: str = config.get("output_action", "flag").lower()

    async def check_input(
        self,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        if not self._keywords:
            return GuardrailResult(action=GuardrailAction.PASS)

        for msg in messages:
            if msg.get("role") != "user":
                continue

            text = _extract_text(msg)
            if not text:
                continue

            text_lower = text.lower()
            for kw in self._keywords:
                if kw in text_lower:
                    logger.warning("Blocked keyword '%s' found in input", kw)
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=f"Blocked keyword detected: '{kw}'",
                        metadata={"keyword": kw},
                    )

        return GuardrailResult(action=GuardrailAction.PASS)

    async def check_output(
        self,
        response_text: str,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        if not self._keywords or not response_text:
            return GuardrailResult(action=GuardrailAction.PASS)

        text_lower = response_text.lower()
        for kw in self._keywords:
            if kw in text_lower:
                action = (
                    GuardrailAction.BLOCK
                    if self._output_action == "block"
                    else GuardrailAction.FLAG
                )
                logger.warning(
                    "Blocked keyword '%s' found in output (action=%s)", kw, action.value
                )
                return GuardrailResult(
                    action=action,
                    reason=f"Blocked keyword detected in output: '{kw}'",
                    metadata={"keyword": kw},
                )

        return GuardrailResult(action=GuardrailAction.PASS)


def _extract_text(msg: dict[str, Any]) -> str | None:
    """Extract text content from a message dict."""
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        ]
        return " ".join(parts) if parts else None
    return None
