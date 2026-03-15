"""Price map loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger("pygate.prices")

_price_map: dict[str, dict[str, float]] = {}


def load_price_map(path: str | Path = "model_prices.json") -> dict[str, dict[str, float]]:
    """Load model prices from JSON file."""
    global _price_map
    p = Path(path)
    if not p.exists():
        logger.warning("price_map_not_found", path=str(p))
        return _price_map

    with open(p) as f:
        _price_map = json.load(f)

    logger.info("price_map_loaded", models=len(_price_map))
    return _price_map


def get_price_map() -> dict[str, dict[str, float]]:
    """Get the loaded price map."""
    return _price_map


def get_model_price(provider: str, model: str) -> dict[str, float] | None:
    """Get pricing for a specific provider/model combination."""
    key = f"{provider}/{model}"
    return _price_map.get(key)
