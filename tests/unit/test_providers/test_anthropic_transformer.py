"""Tests for Anthropic <-> OpenAI format transformer."""
import json

import pytest

from pygate.providers.anthropic.transformer import (
    from_provider_response,
    from_provider_stream_chunk,
    to_provider_request,
)


class TestToProviderRequest:
    def test_extracts_system_messages(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello"},
            ],
        }
        result = to_provider_request(request)
        assert result["system"] == "You are helpful."
        assert len(result["messages"]) == 1
        assert result["messages"][0]["role"] == "user"

    def test_multiple_system_messages_joined(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [
                {"role": "system", "content": "Rule 1."},
                {"role": "system", "content": "Rule 2."},
                {"role": "user", "content": "Hi"},
            ],
        }
        result = to_provider_request(request)
        assert result["system"] == "Rule 1.\n\nRule 2."

    def test_converts_messages_format(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ],
        }
        result = to_provider_request(request)
        assert result["messages"] == [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]

    def test_max_tokens_default(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        result = to_provider_request(request)
        assert result["max_tokens"] == 4096

    def test_max_tokens_from_request(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 200,
        }
        result = to_provider_request(request)
        assert result["max_tokens"] == 200

    def test_strips_anthropic_prefix(self):
        request = {
            "model": "anthropic/claude-3-opus-20240229",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        result = to_provider_request(request)
        assert result["model"] == "claude-3-opus-20240229"

    def test_optional_params_forwarded(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [{"role": "user", "content": "Hello"}],
            "temperature": 0.5,
            "top_p": 0.9,
            "stop": ["\n"],
            "stream": True,
        }
        result = to_provider_request(request)
        assert result["temperature"] == 0.5
        assert result["top_p"] == 0.9
        assert result["stop_sequences"] == ["\n"]
        assert result["stream"] is True

    def test_content_array_system_message(self):
        request = {
            "model": "claude-3-opus-20240229",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "Be nice."}]},
                {"role": "user", "content": "Hello"},
            ],
        }
        result = to_provider_request(request)
        assert result["system"] == "Be nice."


class TestFromProviderResponse:
    def test_converts_to_openai_format(self):
        anthropic_response = {
            "id": "msg_123",
            "model": "claude-3-opus-20240229",
            "content": [{"type": "text", "text": "Hello there!"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        result = from_provider_response(anthropic_response)
        assert result["object"] == "chat.completion"
        assert result["id"] == "msg_123"
        assert result["model"] == "claude-3-opus-20240229"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["choices"][0]["message"]["content"] == "Hello there!"
        assert result["choices"][0]["finish_reason"] == "stop"

    def test_maps_usage_correctly(self):
        anthropic_response = {
            "id": "msg_456",
            "model": "claude-3-opus-20240229",
            "content": [{"type": "text", "text": "Reply"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 25, "output_tokens": 15},
        }
        result = from_provider_response(anthropic_response)
        assert result["usage"]["prompt_tokens"] == 25
        assert result["usage"]["completion_tokens"] == 15
        assert result["usage"]["total_tokens"] == 40

    @pytest.mark.parametrize(
        "stop_reason,expected",
        [
            ("end_turn", "stop"),
            ("stop_sequence", "stop"),
            ("max_tokens", "length"),
            (None, "stop"),
        ],
    )
    def test_stop_reason_mapping(self, stop_reason, expected):
        anthropic_response = {
            "id": "msg_789",
            "model": "claude-3-opus-20240229",
            "content": [{"type": "text", "text": "Reply"}],
            "stop_reason": stop_reason,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
        result = from_provider_response(anthropic_response)
        assert result["choices"][0]["finish_reason"] == expected


class TestFromProviderStreamChunk:
    def test_content_block_delta(self):
        result = from_provider_stream_chunk(
            "content_block_delta",
            {"delta": {"type": "text_delta", "text": "Hello"}},
        )
        assert result is not None
        assert result.startswith("data: ")
        parsed = json.loads(result[6:].strip())
        assert parsed["object"] == "chat.completion.chunk"
        assert parsed["choices"][0]["delta"]["content"] == "Hello"

    def test_message_start(self):
        result = from_provider_stream_chunk(
            "message_start",
            {"message": {"id": "msg_abc", "model": "claude-3-opus-20240229"}},
        )
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["id"] == "msg_abc"
        assert parsed["choices"][0]["delta"]["role"] == "assistant"

    def test_message_stop_returns_done(self):
        result = from_provider_stream_chunk("message_stop", {})
        assert result == "data: [DONE]\n\n"

    def test_unknown_event_returns_none(self):
        result = from_provider_stream_chunk("ping", {})
        assert result is None

    def test_message_delta_with_stop_reason(self):
        result = from_provider_stream_chunk(
            "message_delta",
            {"delta": {"stop_reason": "end_turn"}},
        )
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["choices"][0]["finish_reason"] == "stop"
