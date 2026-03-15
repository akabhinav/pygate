"""
Cost calculation for LLM API requests.

Prices are loaded from a JSON file keyed by ``"{provider}/{model}"`` with
``input_cost_per_token`` and ``output_cost_per_token`` values.
"""

from __future__ import annotations

import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Module-level price map: "{provider}/{model}" -> {"input_cost_per_token": ..., "output_cost_per_token": ...}
_price_map: dict[str, dict[str, Any]] = {}


def load_price_map(path: str | Path) -> dict[str, dict[str, Any]]:
    """Load model prices from a JSON file and populate the module-level cache.

    The JSON file should map ``"{provider}/{model}"`` keys to objects with
    ``input_cost_per_token`` and ``output_cost_per_token`` fields.

    Example JSON::

        {
            "openai/gpt-4o": {
                "input_cost_per_token": 0.0000025,
                "output_cost_per_token": 0.00001
            }
        }

    Returns the loaded price map.
    """
    global _price_map  # noqa: PLW0603

    file_path = Path(path)
    if not file_path.exists():
        logger.warning("Price map file not found: %s — cost tracking disabled", file_path)
        _price_map = {}
        return _price_map

    with file_path.open() as f:
        raw: dict[str, Any] = json.load(f)

    _price_map = raw
    logger.info("Loaded price map with %d model entries", len(_price_map))
    return _price_map


def get_price_map() -> dict[str, dict[str, Any]]:
    """Return the current in-memory price map."""
    return _price_map


def calculate_spend(
    model: str,
    provider: str,
    input_tokens: int,
    output_tokens: int,
) -> Decimal:
    """Calculate the cost of a request based on token usage.

    Looks up the price entry for ``"{provider}/{model}"`` in the loaded price
    map.  Returns ``Decimal("0")`` if the model is not found (with a warning).
    """
    lookup_key = f"{provider}/{model}"
    entry = _price_map.get(lookup_key)

    if entry is None:
        logger.warning(
            "No pricing data for %s — returning zero cost",
            lookup_key,
        )
        return Decimal("0")

    input_cost_per_token = Decimal(str(entry["input_cost_per_token"]))
    output_cost_per_token = Decimal(str(entry["output_cost_per_token"]))

    total = (input_cost_per_token * input_tokens) + (output_cost_per_token * output_tokens)
    return total
