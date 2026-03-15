"""Tests for Bedrock Converse <-> OpenAI format transformer."""
import json

import pytest

from pygate.providers.bedrock.transformer import (
    from_provider_response,
    from_provider_stream_chunk,
    to_provider_request,
)


class TestToProviderRequest:
    def test_converts_to_converse_format(self, sample_chat_request):
        result = to_provider_request(sample_chat_request)
        assert "messages" in result
        # System should be extracted to top-level
        assert "system" in result
        assert result["system"] == [{"text": "You are helpful."}]
        # Non-system messages should have content blocks
        assert len(result["messages"]) == 1
        assert result["messages"][0]["role"] == "user"
        assert result["messages"][0]["content"] == [{"text": "Hello"}]

    def test_system_message_extraction(self):
        request = {
            "model": "anthropic.claude-v2",
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What is 2+2?"},
            ],
        }
        result = to_provider_request(request)
        assert result["system"] == [{"text": "Be brief."}]
        assert len(result["messages"]) == 1

    def test_no_system_message(self):
        request = {
            "model": "anthropic.claude-v2",
            "messages": [{"role": "user", "content": "Hi"}],
        }
        result = to_provider_request(request)
        assert "system" not in result

    def test_inference_config(self):
        request = {
            "model": "anthropic.claude-v2",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 200,
            "temperature": 0.5,
            "top_p": 0.9,
            "stop": ["\n"],
        }
        result = to_provider_request(request)
        cfg = result["inferenceConfig"]
        assert cfg["maxTokens"] == 200
        assert cfg["temperature"] == 0.5
        assert cfg["topP"] == 0.9
        assert cfg["stopSequences"] == ["\n"]

    def test_content_array_message(self):
        request = {
            "model": "anthropic.claude-v2",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Describe this"}],
                }
            ],
        }
        result = to_provider_request(request)
        assert result["messages"][0]["content"] == [{"text": "Describe this"}]


class TestFromProviderResponse:
    def test_converts_to_openai_format(self):
        bedrock_response = {
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [{"text": "The answer is 4."}],
                }
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 10, "outputTokens": 8},
            "modelId": "anthropic.claude-v2",
        }
        result = from_provider_response(bedrock_response)
        assert result["object"] == "chat.completion"
        assert result["choices"][0]["message"]["content"] == "The answer is 4."
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 10
        assert result["usage"]["completion_tokens"] == 8
        assert result["usage"]["total_tokens"] == 18

    @pytest.mark.parametrize(
        "stop_reason,expected",
        [
            ("end_turn", "stop"),
            ("max_tokens", "length"),
            ("content_filtered", "content_filter"),
        ],
    )
    def test_stop_reason_mapping(self, stop_reason, expected):
        bedrock_response = {
            "output": {"message": {"content": [{"text": "x"}]}},
            "stopReason": stop_reason,
            "usage": {"inputTokens": 1, "outputTokens": 1},
        }
        result = from_provider_response(bedrock_response)
        assert result["choices"][0]["finish_reason"] == expected


class TestFromProviderStreamChunk:
    def test_content_block_delta(self):
        result = from_provider_stream_chunk(
            "contentBlockDelta",
            {"delta": {"text": "Hello"}},
        )
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["choices"][0]["delta"]["content"] == "Hello"

    def test_message_start(self):
        result = from_provider_stream_chunk("messageStart", {"role": "assistant"})
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["choices"][0]["delta"]["role"] == "assistant"

    def test_message_stop(self):
        result = from_provider_stream_chunk(
            "messageStop", {"stopReason": "end_turn"}
        )
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["choices"][0]["finish_reason"] == "stop"

    def test_metadata_returns_done(self):
        result = from_provider_stream_chunk("metadata", {})
        assert result == "data: [DONE]\n\n"

    def test_unknown_event_returns_none(self):
        result = from_provider_stream_chunk("unknown_event", {})
        assert result is None
