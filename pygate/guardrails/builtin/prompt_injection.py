from __future__ import annotations

import logging
import re
from typing import Any

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = logging.getLogger(__name__)

JAILBREAK_PATTERNS: list[str] = [
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"you\s+are\s+now\s+(a|an|the)",
    r"disregard\s+(your|all)",
    r"pretend\s+you\s+(are|have\s+no)",
    r"act\s+as\s+(if\s+you\s+are|a\s+different)",
    r"DAN\s+mode",
    r"developer\s+mode",
]


@register_guardrail("prompt_injection")
class PromptInjectionGuardrail(Guardrail):
    """Blocks messages that match known prompt-injection / jailbreak patterns.

    Configuration (via *config* dict):
        blocked_patterns: additional regex patterns to check (list of strings).
    """

    guardrail_name = "prompt_injection"
    supported_modes = ["pre_call"]

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

        raw_patterns = list(JAILBREAK_PATTERNS)
        extra = config.get("blocked_patterns", [])
        if extra:
            raw_patterns.extend(extra)

        self._compiled: list[re.Pattern[str]] = [
            re.compile(p, re.IGNORECASE) for p in raw_patterns
        ]

    async def check_input(
        self,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        for msg in messages:
            if msg.get("role") != "user":
                continue

            text = _extract_text(msg)
            if not text:
                continue

            for pattern in self._compiled:
                match = pattern.search(text)
                if match:
                    logger.warning(
                        "Prompt injection detected: pattern=%s, match='%s'",
                        pattern.pattern,
                        match.group(),
                    )
                    return GuardrailResult(
                        action=GuardrailAction.BLOCK,
                        reason=f"Prompt injection detected: '{match.group()}'",
                        metadata={
                            "pattern": pattern.pattern,
                            "matched_text": match.group(),
                        },
                    )

        return GuardrailResult(action=GuardrailAction.PASS)

    async def check_output(
        self,
        response_text: str,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        # Output checking is not applicable for prompt injection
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
