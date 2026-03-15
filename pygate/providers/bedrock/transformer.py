"""AWS Bedrock Converse API <-> OpenAI format transformers."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any


# ---------------------------------------------------------------------------
# Request: OpenAI -> Bedrock Converse
# ---------------------------------------------------------------------------

def to_provider_request(openai_request: dict) -> dict:
    """Convert an OpenAI-format request to the Bedrock Converse API format.

    The Converse API expects::

        {
            "messages": [
                {"role": "user", "content": [{"text": "Hello"}]}
            ],
            "system": [{"text": "You are helpful."}],
            "inferenceConfig": { ... }
        }
    """
    messages = openai_request.get("messages", [])

    system_parts: list[dict] = []
    bedrock_messages: list[dict] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if role == "system":
            text = _extract_text(content)
            if text:
                system_parts.append({"text": text})
            continue

        bedrock_messages.append({
            "role": role,
            "content": _to_content_blocks(content),
        })

    bedrock_request: dict[str, Any] = {
        "messages": bedrock_messages,
    }

    if system_parts:
        bedrock_request["system"] = system_parts

    # Inference configuration
    inference_config: dict[str, Any] = {}
    if "max_tokens" in openai_request:
        inference_config["maxTokens"] = openai_request["max_tokens"]
    if "temperature" in openai_request:
        inference_config["temperature"] = openai_request["temperature"]
    if "top_p" in openai_request:
        inference_config["topP"] = openai_request["top_p"]
    if "stop" in openai_request:
        inference_config["stopSequences"] = openai_request["stop"]
    if inference_config:
        bedrock_request["inferenceConfig"] = inference_config

    return bedrock_request


def _extract_text(content: Any) -> str:
    """Extract plain text from either a string or a content-block list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return str(content)


def _to_content_blocks(content: Any) -> list[dict]:
    """Convert message content to Bedrock content-block list."""
    if isinstance(content, str):
        return [{"text": content}]
    if isinstance(content, list):
        blocks: list[dict] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                blocks.append({"text": part.get("text", "")})
            elif part.get("type") == "image_url":
                # Pass through; real implementation would convert to
                # Bedrock's image format with bytes/source.
                blocks.append({"text": "[image]"})
            else:
                blocks.append({"text": str(part)})
        return blocks or [{"text": ""}]
    return [{"text": str(content)}]


# ---------------------------------------------------------------------------
# Response: Bedrock Converse -> OpenAI
# ---------------------------------------------------------------------------

def from_provider_response(provider_response: dict) -> dict:
    """Convert a Bedrock Converse response to OpenAI ChatCompletion format."""
    output = provider_response.get("output", {})
    message = output.get("message", {})
    content_blocks = message.get("content", [])
    text = content_blocks[0].get("text", "") if content_blocks else ""

    usage_in = provider_response.get("usage", {})
    stop_reason = provider_response.get("stopReason", "end_turn")

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": provider_response.get("modelId", ""),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": _map_stop_reason(stop_reason),
            }
        ],
        "usage": {
            "prompt_tokens": usage_in.get("inputTokens", 0),
            "completion_tokens": usage_in.get("outputTokens", 0),
            "total_tokens": (
                usage_in.get("inputTokens", 0)
                + usage_in.get("outputTokens", 0)
            ),
        },
    }


def _map_stop_reason(stop_reason: str | None) -> str:
    mapping = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "content_filtered": "content_filter",
    }
    return mapping.get(stop_reason or "", "stop")


# ---------------------------------------------------------------------------
# Streaming: Bedrock Converse stream events -> OpenAI SSE
# ---------------------------------------------------------------------------

def from_provider_stream_chunk(event_type: str, data: dict) -> str | None:
    """Convert a single Bedrock Converse streaming event to an OpenAI-format
    SSE ``data:`` line.
    """
    if event_type == "messageStart":
        chunk = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": data.get("role", "assistant"), "content": ""},
                    "finish_reason": None,
                }
            ],
        }
        return f"data: {json.dumps(chunk)}\n\n"

    if event_type == "contentBlockDelta":
        delta = data.get("delta", {})
        text = delta.get("text", "")
        chunk = {
            "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": "",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": text},
                    "finish_reason": None,
                }
            ],
        }
        return f"data: {json.dumps(chunk)}\n\n"

    if event_type == "messageStop":
        stop_reason = data.get("stopReason", "end_turn")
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

    if event_type == "metadata":
        # Final metadata event – signal [DONE].
        return "data: [DONE]\n\n"

    return None
