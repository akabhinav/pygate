"""Tests for OpenAI transformer (pass-through)."""
import pytest

from pygate.providers.openai.transformer import (
    from_provider_response,
    from_provider_stream_chunk,
    to_provider_request,
)


class TestToProviderRequest:
    def test_passthrough(self, sample_chat_request):
        result = to_provider_request(sample_chat_request)
        assert result is sample_chat_request

    def test_request_with_tools_preserved(self):
        request = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
            "tool_choice": "auto",
        }
        result = to_provider_request(request)
        assert result["tools"] == request["tools"]
        assert result["tool_choice"] == "auto"

    def test_request_with_response_format_preserved(self):
        request = {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "List items as JSON"}],
            "response_format": {"type": "json_object"},
        }
        result = to_provider_request(request)
        assert result["response_format"] == {"type": "json_object"}


class TestFromProviderResponse:
    def test_passthrough(self, sample_openai_response):
        result = from_provider_response(sample_openai_response)
        assert result is sample_openai_response

    def test_preserves_all_fields(self, sample_openai_response):
        result = from_provider_response(sample_openai_response)
        assert result["id"] == "chatcmpl-abc123"
        assert result["usage"]["total_tokens"] == 18


class TestFromProviderStreamChunk:
    def test_passthrough(self):
        chunk = 'data: {"choices": [{"delta": {"content": "Hi"}}]}\n\n'
        result = from_provider_stream_chunk(chunk)
        assert result is chunk

    def test_done_marker_passthrough(self):
        chunk = "data: [DONE]\n\n"
        result = from_provider_stream_chunk(chunk)
        assert result == "data: [DONE]\n\n"
