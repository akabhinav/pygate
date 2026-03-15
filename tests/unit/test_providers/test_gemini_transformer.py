"""Tests for Gemini <-> OpenAI format transformer."""
import json

import pytest

from pygate.providers.gemini.transformer import (
    from_provider_response,
    from_provider_stream_chunk,
    to_provider_request,
)


class TestToProviderRequest:
    def test_converts_to_gemini_format(self, sample_chat_request):
        result = to_provider_request(sample_chat_request)
        assert "contents" in result
        # System should be extracted to systemInstruction
        assert "systemInstruction" in result
        assert result["systemInstruction"]["parts"] == [{"text": "You are helpful."}]
        # User message uses "user" role with parts
        assert len(result["contents"]) == 1
        assert result["contents"][0]["role"] == "user"
        assert result["contents"][0]["parts"] == [{"text": "Hello"}]

    def test_system_instruction_extraction(self):
        request = {
            "model": "gemini-pro",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Explain gravity"},
            ],
        }
        result = to_provider_request(request)
        assert result["systemInstruction"]["parts"] == [{"text": "Be concise."}]
        assert len(result["contents"]) == 1

    def test_no_system_instruction(self):
        request = {
            "model": "gemini-pro",
            "messages": [{"role": "user", "content": "Hello"}],
        }
        result = to_provider_request(request)
        assert "systemInstruction" not in result

    def test_assistant_role_mapped_to_model(self):
        request = {
            "model": "gemini-pro",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
                {"role": "user", "content": "How are you?"},
            ],
        }
        result = to_provider_request(request)
        assert result["contents"][0]["role"] == "user"
        assert result["contents"][1]["role"] == "model"
        assert result["contents"][2]["role"] == "user"

    def test_generation_config(self):
        request = {
            "model": "gemini-pro",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 500,
            "temperature": 0.8,
            "top_p": 0.95,
            "stop": ["END"],
        }
        result = to_provider_request(request)
        cfg = result["generationConfig"]
        assert cfg["maxOutputTokens"] == 500
        assert cfg["temperature"] == 0.8
        assert cfg["topP"] == 0.95
        assert cfg["stopSequences"] == ["END"]

    def test_content_array_parts(self):
        request = {
            "model": "gemini-pro",
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "Describe this image"}],
                }
            ],
        }
        result = to_provider_request(request)
        assert result["contents"][0]["parts"] == [{"text": "Describe this image"}]


class TestFromProviderResponse:
    def test_converts_candidates_to_openai_format(self):
        gemini_response = {
            "candidates": [
                {
                    "content": {"parts": [{"text": "The capital is Paris."}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 12,
                "candidatesTokenCount": 6,
                "totalTokenCount": 18,
            },
            "modelVersion": "gemini-pro",
        }
        result = from_provider_response(gemini_response)
        assert result["object"] == "chat.completion"
        assert result["model"] == "gemini-pro"
        assert result["choices"][0]["message"]["content"] == "The capital is Paris."
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"]["prompt_tokens"] == 12
        assert result["usage"]["completion_tokens"] == 6
        assert result["usage"]["total_tokens"] == 18

    def test_empty_candidates(self):
        gemini_response = {"candidates": [], "usageMetadata": {}}
        result = from_provider_response(gemini_response)
        assert result["choices"][0]["message"]["content"] == ""
        assert result["choices"][0]["finish_reason"] == "stop"

    @pytest.mark.parametrize(
        "finish_reason,expected",
        [
            ("STOP", "stop"),
            ("MAX_TOKENS", "length"),
            ("SAFETY", "content_filter"),
            ("RECITATION", "content_filter"),
        ],
    )
    def test_finish_reason_mapping(self, finish_reason, expected):
        gemini_response = {
            "candidates": [
                {
                    "content": {"parts": [{"text": "x"}]},
                    "finishReason": finish_reason,
                }
            ],
            "usageMetadata": {},
        }
        result = from_provider_response(gemini_response)
        assert result["choices"][0]["finish_reason"] == expected


class TestFromProviderStreamChunk:
    def test_converts_stream_chunk(self):
        chunk_data = {
            "candidates": [
                {"content": {"parts": [{"text": "Hello"}]}}
            ]
        }
        result = from_provider_stream_chunk(chunk_data)
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["object"] == "chat.completion.chunk"
        assert parsed["choices"][0]["delta"]["content"] == "Hello"

    def test_empty_candidates_returns_none(self):
        result = from_provider_stream_chunk({"candidates": []})
        assert result is None

    def test_chunk_with_finish_reason(self):
        chunk_data = {
            "candidates": [
                {
                    "content": {"parts": [{"text": ""}]},
                    "finishReason": "STOP",
                }
            ]
        }
        result = from_provider_stream_chunk(chunk_data)
        assert result is not None
        parsed = json.loads(result[6:].strip())
        assert parsed["choices"][0]["finish_reason"] == "stop"
