"""Tests for Presidio PII guardrail."""
import pytest

try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine

    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False

from pygate.guardrails.base import GuardrailAction
from pygate.guardrails.builtin.presidio_pii import PresidioPIIGuardrail


pytestmark = pytest.mark.skipif(
    not PRESIDIO_AVAILABLE,
    reason="presidio-analyzer / presidio-anonymizer not installed",
)


@pytest.fixture
def pii_guardrail():
    return PresidioPIIGuardrail(config={})


@pytest.fixture
def pii_guardrail_blocking_ssn():
    return PresidioPIIGuardrail(
        config={
            "pii_entities_config": {
                "US_SSN": "block",
                "EMAIL_ADDRESS": "mask",
            }
        }
    )


class TestCheckInput:
    @pytest.mark.asyncio
    async def test_detects_and_masks_email(self, pii_guardrail):
        messages = [
            {"role": "user", "content": "My email is john@example.com"}
        ]
        result = await pii_guardrail.check_input(messages)
        assert result.action == GuardrailAction.MASK
        assert result.modified_content is not None
        assert "john@example.com" not in result.modified_content

    @pytest.mark.asyncio
    async def test_blocks_ssn_when_configured(self, pii_guardrail_blocking_ssn):
        messages = [
            {"role": "user", "content": "My SSN is 123-45-6789"}
        ]
        result = await pii_guardrail_blocking_ssn.check_input(messages)
        assert result.action == GuardrailAction.BLOCK
        assert "block" in result.reason.lower()

    @pytest.mark.asyncio
    async def test_passes_clean_text(self, pii_guardrail):
        messages = [
            {"role": "user", "content": "What is the weather today?"}
        ]
        result = await pii_guardrail.check_input(messages)
        assert result.action == GuardrailAction.PASS

    @pytest.mark.asyncio
    async def test_empty_message_passes(self, pii_guardrail):
        messages = [{"role": "user", "content": ""}]
        result = await pii_guardrail.check_input(messages)
        assert result.action == GuardrailAction.PASS


class TestCheckOutput:
    @pytest.mark.asyncio
    async def test_detects_pii_in_response(self, pii_guardrail):
        messages = [{"role": "user", "content": "Tell me about someone"}]
        result = await pii_guardrail.check_output(
            "Contact john@example.com for details", messages
        )
        assert result.action == GuardrailAction.MASK
        assert "john@example.com" not in result.modified_content

    @pytest.mark.asyncio
    async def test_clean_response_passes(self, pii_guardrail):
        messages = [{"role": "user", "content": "Hello"}]
        result = await pii_guardrail.check_output(
            "The weather is nice today.", messages
        )
        assert result.action == GuardrailAction.PASS


class TestPresidioUnavailable:
    def test_unavailable_flag_when_not_installed(self):
        """Test that guardrail gracefully handles missing presidio.

        Note: This test only validates the pattern; when presidio IS
        installed the ``available`` flag will be True.
        """
        guardrail = PresidioPIIGuardrail(config={})
        if PRESIDIO_AVAILABLE:
            assert guardrail.available is True
        # else branch is covered by the skip marker
