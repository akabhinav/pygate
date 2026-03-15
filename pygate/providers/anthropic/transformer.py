"""Anthropic <-> OpenAI format transformers."""

from __future__ import annotations

import time
import uuid
from typing import Any


# ---------------------------------------------------------------------------
# Request: OpenAI -> Anthropic
# ---------------------------------------------------------------------------

def to_provider_request(openai_request: dict) -> dict:
    """Convert an OpenAI-format chat completion request to the Anthropic
    Messages API format.

    Key transformations:
    * ``system`` messages are extracted and joined into a top-level string.
    * ``model`` is stripped of an optional ``anthropic/`` prefix.
    * ``max_tokens`` defaults to 4096 when absent.
    """
    messages = openai_request.get("messages", [])

    # Extract system messages and join them.
    system_parts: list[str] = []
    non_system_messages: list[dict] = []
    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, list):
                # Handle content-array format (text blocks).
                content = " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
            system_parts.append(content)
        else:
            non_system_messages.append(_convert_message(msg))

    model = openai_request.get("model", "")
    if model.startswith("anthropic/"):
        model = model[len("anthropic/"):]

    anthropic_request: dict[str, Any] = {
        "model": model,
        "messages": non_system_messages,
        "max_tokens": openai_request.get("max_tokens", 4096),
    }

    if system_parts:
        anthropic_request["system"] = "\n\n".join(system_parts)

    # Optional parameters.
    if "temperature" in openai_request:
        anthropic_request["temperature"] = openai_request["temperature"]
    if "top_p" in openai_request:
        anthropic_request["top_p"] = openai_request["top_p"]
    if "stop" in openai_request:
        anthropic_request["stop_sequences"] = openai_request["stop"]
    if openai_request.get("stream"):
        anthropic_request["stream"] = True

    return anthropic_request


def _convert_message(msg: dict) -> dict:
    """Convert a single OpenAI message dict to Anthropic format."""
    role = msg.get("role", "user")
    content = msg.get("content", "")

    # Anthropic accepts both plain strings and content-block lists.
    if isinstance(content, list):
        anthropic_content: list[dict] = []
        for part in content:
            if part.get("type") == "text":
                anthropic_content.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_url":
                # Pass image blocks through as-is; Anthropic uses a similar
                # structure but with ``source`` instead of ``image_url``.
                anthropic_content.append(part)
            else:
                anthropic_content.append(part)
        return {"role": role, "content": anthropic_content}

    return {"role": role, "content": content}


# ---------------------------------------------------------------------------
# Response: Anthropic -> OpenAI
# ---------------------------------------------------------------------------

def from_provider_response(provider_response: dict) -> dict:
    """Convert an Anthropic Messages API response to OpenAI ChatCompletion
    format.
    """
    content_blocks = provider_response.get("content", [])
    text = content_blocks[0].get("text", "") if content_blocks else ""

    usage_in = provider_response.get("usage", {})

    return {
        "id": provider_response.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": provider_response.get("model", ""),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": _map_stop_reason(
                    provider_response.get("stop_reason")
                ),
            }
        ],
        "usage": {
            "prompt_tokens": usage_in.get("input_tokens", 0),
            "completion_tokens": usage_in.get("output_tokens", 0),
            "total_tokens": (
                usage_in.get("input_tokens", 0)
                + usage_in.get("output_tokens", 0)
            ),
        },
    }


def _map_stop_reason(stop_reason: str | None) -> str:
    """Map Anthropic stop reasons to OpenAI finish reasons."""
    mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
    }
    return mapping.get(stop_reason or "", "stop")


# ---------------------------------------------------------------------------
# Streaming: Anthropic events -> OpenAI SSE data lines
# ---------------------------------------------------------------------------

_stream_state: dict[str, Any] = {}


def from_provider_stream_chunk(event_type: str, data: dict) -> str | None:
    """Convert a single Anthropic streaming event to an OpenAI-format SSE
    ``data:`` line.  Returns ``None`` when the event should be skipped.
    """
    import json

    if event_type == "message_start":
        message = data.get("message", {})
        chunk = {
            "id": message.get("id", f"chatcmpl-{uuid.uuid4().hex[:12]}"),
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": message.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        return f"data: {json.dumps(chunk)}\n\n"

    if event_type == "content_block_delta":
        delta = data.get("delta", {})
        if delta.get("type") == "text_delta":
            chunk = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": delta.get("text", "")},
                        "finish_reason": None,
                    }
                ],
            }
            return f"data: {json.dumps(chunk)}\n\n"

    if event_type == "message_delta":
        stop_reason = data.get("delta", {}).get("stop_reason")
        chunk = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "",
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": _map_stop_reason(stop_reason),
                }
            ],
        }
        return f"data: {json.dumps(chunk)}\n\n"

    if event_type == "message_stop":
        return "data: [DONE]\n\n"

    return None
