from __future__ import annotations

import logging
from typing import Any

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = logging.getLogger(__name__)


@register_guardrail("topic_blocker")
class TopicBlockerGuardrail(Guardrail):
    """Blocks messages that mention specific topics.

    Uses simple keyword-based matching for sub-millisecond latency.

    Configuration (via *config* dict):
        blocked_topics: list of topic keywords / phrases to block
            (case-insensitive).
    """

    guardrail_name = "topic_blocker"
    supported_modes = ["pre_call"]

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        raw_topics: list[str] = config.get("blocked_topics", [])
        self._topics: list[str] = [t.lower() for t in raw_topics]

    async def check_input(
        self,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        if not self._topics:
            return GuardrailResult(action=GuardrailAction.PASS)

        for msg in messages:
            if msg.get("role") != "user":
                continue

            text = _extract_text(msg)
            if not text:
                continue

            text_lower = text.lower()
            for topic in self._topics:
                if topic in text_lower:
                    logger.warning("Blocked topic '%s' detected in input", topic)
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=f"Blocked topic detected: '{topic}'",
                        metadata={"topic": topic},
                    )

        return GuardrailResult(action=GuardrailAction.PASS)

    async def check_output(
        self,
        response_text: str,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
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
