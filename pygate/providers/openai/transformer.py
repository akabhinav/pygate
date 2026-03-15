"""OpenAI request/response transformers.

Since the gateway's canonical format *is* the OpenAI format, all transformers
here are simple pass-throughs.
"""

from __future__ import annotations


def to_provider_request(openai_request: dict) -> dict:
    """Convert an OpenAI-format request to the provider's native format.

    For OpenAI this is a no-op pass-through.
    """
    return openai_request


def from_provider_response(provider_response: dict) -> dict:
    """Convert the provider's response to OpenAI-format.

    For OpenAI this is a no-op pass-through.
    """
    return provider_response


def from_provider_stream_chunk(chunk: str) -> str:
    """Convert a single SSE chunk from the provider to OpenAI SSE format.

    For OpenAI this is a no-op pass-through.
    """
    return chunk
