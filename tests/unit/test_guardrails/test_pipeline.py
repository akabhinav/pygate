"""Tests for guardrails pipeline execution."""
from unittest.mock import AsyncMock, patch

import pytest

from pygate.guardrails.base import Guardrail, GuardrailAction, GuardrailResult
from pygate.guardrails.pipeline import run_input_guardrails, run_output_guardrails


class FakePassGuardrail(Guardrail):
    guardrail_name = "fake_pass"
    supported_modes = ["pre_call", "post_call"]

    async def check_input(self, messages, config=None):
        return GuardrailResult(action=GuardrailAction.PASS)

    async def check_output(self, response_text, messages, config=None):
        return GuardrailResult(action=GuardrailAction.PASS)


class FakeBlockGuardrail(Guardrail):
    guardrail_name = "fake_block"
    supported_modes = ["pre_call"]

    async def check_input(self, messages, config=None):
        return GuardrailResult(
            action=GuardrailAction.BLOCK,
            reason="Blocked by test",
        )

    async def check_output(self, response_text, messages, config=None):
        return GuardrailResult(
            action=GuardrailAction.BLOCK,
            reason="Blocked by test",
        )


class FakeMaskGuardrail(Guardrail):
    guardrail_name = "fake_mask"
    supported_modes = ["pre_call", "post_call"]

    async def check_input(self, messages, config=None):
        return GuardrailResult(
            action=GuardrailAction.MASK,
            modified_content="[REDACTED]",
        )

    async def check_output(self, response_text, messages, config=None):
        return GuardrailResult(
            action=GuardrailAction.MASK,
            modified_content="[REDACTED OUTPUT]",
        )


def _mock_get_guardrail(name):
    mapping = {
        "fake_pass": FakePassGuardrail(),
        "fake_block": FakeBlockGuardrail(),
        "fake_mask": FakeMaskGuardrail(),
    }
    return mapping[name]


class TestRunInputGuardrails:
    @pytest.mark.asyncio
    async def test_no_guardrails_returns_unchanged(self):
        messages = [{"role": "user", "content": "Hello"}]
        result_msgs, results = await run_input_guardrails([], messages)
        assert result_msgs == messages
        assert results == []

    @pytest.mark.asyncio
    async def test_block_raises_http_exception(self):
        from fastapi import HTTPException

        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await run_input_guardrails(["fake_block"], messages)
            assert exc_info.value.status_code == 400
            assert exc_info.value.detail["action"] == "block"

    @pytest.mark.asyncio
    async def test_mask_modifies_content(self):
        messages = [{"role": "user", "content": "My email is test@test.com"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            result_msgs, results = await run_input_guardrails(
                ["fake_mask"], messages
            )
            assert results[0].action == GuardrailAction.MASK
            # Last user message should be modified
            assert result_msgs[-1]["content"] == "[REDACTED]"

    @pytest.mark.asyncio
    async def test_pass_guardrail_no_changes(self):
        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            result_msgs, results = await run_input_guardrails(
                ["fake_pass"], messages
            )
            assert results[0].action == GuardrailAction.PASS
            assert result_msgs[-1]["content"] == "Hello"

    @pytest.mark.asyncio
    async def test_parallel_execution_multiple_guardrails(self):
        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            result_msgs, results = await run_input_guardrails(
                ["fake_pass", "fake_mask"], messages
            )
            assert len(results) == 2
            # One pass + one mask; mask should modify the content
            assert any(r.action == GuardrailAction.MASK for r in results)
            assert result_msgs[-1]["content"] == "[REDACTED]"


class TestRunOutputGuardrails:
    @pytest.mark.asyncio
    async def test_no_guardrails_returns_unchanged(self):
        messages = [{"role": "user", "content": "Hello"}]
        text, results = await run_output_guardrails(
            [], "Response text", messages
        )
        assert text == "Response text"
        assert results == []

    @pytest.mark.asyncio
    async def test_block_raises_http_exception(self):
        from fastapi import HTTPException

        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            with pytest.raises(HTTPException) as exc_info:
                await run_output_guardrails(
                    ["fake_block"], "Bad output", messages
                )
            assert exc_info.value.status_code == 400

    @pytest.mark.asyncio
    async def test_mask_modifies_output(self):
        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            text, results = await run_output_guardrails(
                ["fake_mask"], "Sensitive output", messages
            )
            assert text == "[REDACTED OUTPUT]"

    @pytest.mark.asyncio
    async def test_pass_leaves_output_unchanged(self):
        messages = [{"role": "user", "content": "Hello"}]
        with patch(
            "pygate.guardrails.pipeline.get_guardrail",
            side_effect=_mock_get_guardrail,
        ):
            text, results = await run_output_guardrails(
                ["fake_pass"], "Clean output", messages
            )
            assert text == "Clean output"
