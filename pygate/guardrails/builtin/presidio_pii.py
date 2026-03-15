from __future__ import annotations

import logging
from typing import Any

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.registry import register_guardrail

logger = logging.getLogger(__name__)


@register_guardrail("presidio")
class PresidioPIIGuardrail(Guardrail):
    """Detects and optionally masks PII using Microsoft Presidio.

    Configuration (via *config* dict):
        pii_entities_config:  mapping of entity type to action string, e.g.
            ``{"PHONE_NUMBER": "mask", "EMAIL_ADDRESS": "block"}``.
            Supported actions: ``"mask"`` (default), ``"block"``.
        language: language code for the analyzer (default ``"en"``).
    """

    guardrail_name = "presidio"
    supported_modes = ["pre_call", "post_call"]

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.entity_config: dict[str, str] = config.get("pii_entities_config", {})
        self.language: str = config.get("language", "en")
        self.available = False

        try:
            from presidio_analyzer import AnalyzerEngine
            from presidio_anonymizer import AnonymizerEngine

            self._analyzer = AnalyzerEngine()
            self._anonymizer = AnonymizerEngine()
            self.available = True
        except ImportError:
            logger.warning(
                "presidio_analyzer / presidio_anonymizer not installed – "
                "PresidioPIIGuardrail will be inactive.  "
                "Install with: pip install presidio-analyzer presidio-anonymizer"
            )

    # ------------------------------------------------------------------
    # Input check
    # ------------------------------------------------------------------

    async def check_input(
        self,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        if not self.available:
            return GuardrailResult(action=GuardrailAction.PASS, reason="presidio not available")

        # Extract the last user message text
        text = _last_user_text(messages)
        if not text:
            return GuardrailResult(action=GuardrailAction.PASS)

        return self._analyze_text(text)

    # ------------------------------------------------------------------
    # Output check
    # ------------------------------------------------------------------

    async def check_output(
        self,
        response_text: str,
        messages: list[dict[str, Any]],
        config: dict[str, Any] | None = None,
    ) -> GuardrailResult:
        if not self.available:
            return GuardrailResult(action=GuardrailAction.PASS, reason="presidio not available")

        if not response_text:
            return GuardrailResult(action=GuardrailAction.PASS)

        return self._analyze_text(response_text)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _analyze_text(self, text: str) -> GuardrailResult:
        from presidio_analyzer import AnalyzerEngine  # noqa: F811 – guarded import
        from presidio_anonymizer import AnonymizerEngine  # noqa: F811

        entity_types = list(self.entity_config.keys()) if self.entity_config else None

        results = self._analyzer.analyze(
            text=text,
            language=self.language,
            entities=entity_types,
        )

        if not results:
            return GuardrailResult(action=GuardrailAction.PASS)

        # Check if any detected entity is configured to BLOCK
        detected_entities = {r.entity_type for r in results}
        for entity_type in detected_entities:
            action_str = self.entity_config.get(entity_type, "mask").lower()
            if action_str == "block":
                return GuardrailResult(
                    action=GuardrailAction.BLOCK,
                    reason=f"PII entity '{entity_type}' detected and configured to block",
                    metadata={"entities": [r.entity_type for r in results]},
                )

        # Default: mask all detected entities
        anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results)
        return GuardrailResult(
            action=GuardrailAction.MASK,
            modified_content=anonymized.text,
            reason="PII detected and masked",
            metadata={"entities": [r.entity_type for r in results]},
        )


def _last_user_text(messages: list[dict[str, Any]]) -> str | None:
    """Extract text content from the last user message."""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            # Handle list-of-dicts content (multimodal messages)
            if isinstance(content, list):
                parts = [
                    p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
                ]
                return " ".join(parts) if parts else None
    return None
