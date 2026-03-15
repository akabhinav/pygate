"""Google Gemini <-> OpenAI format transformers."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any


# ---------------------------------------------------------------------------
# Request: OpenAI -> Gemini
# ---------------------------------------------------------------------------

def to_provider_request(openai_request: dict) -> dict:
    """Convert an OpenAI-format request to the Gemini ``generateContent``
    format.

    Gemini expects::

        {
            "contents": [
                {"role": "user", "parts": [{"text": "Hello"}]}
            ],
            "systemInstruction": {"parts": [{"text": "..."}]},
            "generationConfig": { ... }
        }
    """
    messages = openai_request.get("messages", [])

    system_parts: list[dict] = []
    contents: list[dict] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            system_parts.append({"text": _extract_text(content)})
            continue

        # Gemini uses "user" and "model" (not "assistant").
        gemini_role = "model" if role == "assistant" else "user"
        contents.append({
            "role": gemini_role,
            "parts": _to_parts(content),
        })

    gemini_request: dict[str, Any] = {
        "contents": contents,
    }

    if system_parts:
        gemini_request["systemInstruction"] = {"parts": system_parts}

    # Generation config
    gen_config: dict[str, Any] = {}
    if "max_tokens" in openai_request:
        gen_config["maxOutputTokens"] = openai_request["max_tokens"]
    if "temperature" in openai_request:
        gen_config["temperature"] = openai_request["temperature"]
    if "top_p" in openai_request:
        gen_config["topP"] = openai_request["top_p"]
    if "stop" in openai_request:
        gen_config["stopSequences"] = openai_request["stop"]
    if gen_config:
        gemini_request["generationConfig"] = gen_config

    return gemini_request


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return str(content)


def _to_parts(content: Any) -> list[dict]:
    """Convert message content to Gemini ``parts`` list."""
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        parts: list[dict] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                parts.append({"text": part.get("text", "")})
            elif part.get("type") == "image_url":
                parts.append({"text": "[image]"})
            else:
                parts.append({"text": str(part)})
        return parts or [{"text": ""}]
    return [{"text": str(content)}]


# ---------------------------------------------------------------------------
# Response: Gemini -> OpenAI
# ---------------------------------------------------------------------------

def from_provider_response(provider_response: dict) -> dict:
    """Convert a Gemini ``generateContent`` response to OpenAI format."""
    candidates = provider_response.get("candidates", [])
    text = ""
    finish_reason = "stop"

    if candidates:
        candidate = candidates[0]
        content = candidate.get("content", {})
        parts = content.get("parts", [])
        if parts:
            text = parts[0].get("text", "")
        finish_reason = _map_finish_reason(
            candidate.get("finishReason", "STOP")
        )

    usage_meta = provider_response.get("usageMetadata", {})

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": provider_response.get("modelVersion", ""),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": usage_meta.get("promptTokenCount", 0),
            "completion_tokens": usage_meta.get("candidatesTokenCount", 0),
            "total_tokens": usage_meta.get("totalTokenCount", 0),
        },
    }


def _map_finish_reason(reason: str | None) -> str:
    mapping = {
        "STOP": "stop",
        "MAX_TOKENS": "length",
        "SAFETY": "content_filter",
        "RECITATION": "content_filter",
    }
    return mapping.get(reason or "STOP", "stop")


# ---------------------------------------------------------------------------
# Streaming: Gemini stream chunks -> OpenAI SSE
# ---------------------------------------------------------------------------

def from_provider_stream_chunk(chunk_data: dict) -> str | None:
    """Convert a Gemini streaming response chunk to an OpenAI-format SSE line.

    Gemini streams JSON objects (one per line when using
    ``alt=sse``), each containing ``candidates`` with partial content.
    """
    candidates = chunk_data.get("candidates", [])
    if not candidates:
        return None

    candidate = candidates[0]
    content = candidate.get("content", {})
    parts = content.get("parts", [])
    text = parts[0].get("text", "") if parts else ""

    finish_reason_raw = candidate.get("finishReason")
    finish_reason = (
        _map_finish_reason(finish_reason_raw) if finish_reason_raw else None
    )

    chunk = {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "",
        "choices": [
            {
                "index": 0,
                "delta": {"content": text} if text else {},
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk)}\n\n"
