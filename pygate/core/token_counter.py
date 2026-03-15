"""
Fast token estimation for pre-request rate limiting and budget checks.

Uses a simple heuristic (~4 characters per token) that is good enough for
sliding-window counters.  Exact token counts from provider responses should
be used for billing.
"""

from __future__ import annotations

# Average characters per token across common models (GPT, Claude, etc.)
_CHARS_PER_TOKEN = 4

# Overhead tokens per message (role, delimiters, etc.)
_MESSAGE_OVERHEAD = 4

# Fixed overhead per request (priming, special tokens)
_REQUEST_OVERHEAD = 3


def estimate_tokens(messages: list[dict[str, str]], model: str | None = None) -> int:
    """Estimate the total token count for a list of chat messages.

    Each message is expected to have at least a ``"role"`` and ``"content"``
    key.  The estimate accounts for per-message overhead (role, formatting
    tokens) and a small per-request overhead.

    Parameters
    ----------
    messages:
        List of chat messages in the OpenAI-style format.
    model:
        Model name (reserved for future model-specific adjustments).

    Returns
    -------
    int
        Estimated token count (always >= 1).
    """
    total = _REQUEST_OVERHEAD

    for message in messages:
        # Per-message overhead (role name, delimiters)
        total += _MESSAGE_OVERHEAD

        # Role token (typically 1 token)
        role = message.get("role", "")
        total += max(len(role) // _CHARS_PER_TOKEN, 1)

        # Content tokens
        content = message.get("content")
        if content is None:
            continue

        if isinstance(content, str):
            total += len(content) // _CHARS_PER_TOKEN + 1
        elif isinstance(content, list):
            # Multi-part content (e.g. text + image_url)
            for part in content:
                if isinstance(part, dict):
                    text = part.get("text", "")
                    if text:
                        total += len(text) // _CHARS_PER_TOKEN + 1
                    # Image parts contribute a fixed estimate
                    if part.get("type") == "image_url":
                        total += 85  # ~typical low-detail image token count
                elif isinstance(part, str):
                    total += len(part) // _CHARS_PER_TOKEN + 1

    return max(total, 1)
