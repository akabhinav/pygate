"""Tests for cost calculator."""
import json
import tempfile
from decimal import Decimal
from pathlib import Path

import pytest

from pygate.core.cost_calculator import (
    calculate_spend,
    get_price_map,
    load_price_map,
)


@pytest.fixture
def price_map_file(tmp_path):
    data = {
        "openai/gpt-4o": {
            "input_cost_per_token": 0.0000025,
            "output_cost_per_token": 0.00001,
        },
        "anthropic/claude-3-opus": {
            "input_cost_per_token": 0.000015,
            "output_cost_per_token": 0.000075,
        },
    }
    file_path = tmp_path / "prices.json"
    file_path.write_text(json.dumps(data))
    return file_path


@pytest.fixture(autouse=True)
def _load_prices(price_map_file):
    """Load the test price map before each test in this module."""
    load_price_map(price_map_file)
    yield
    # Reset the module-level price map
    import pygate.core.cost_calculator as cc
    cc._price_map = {}


class TestLoadPriceMap:
    def test_loads_correctly(self, price_map_file):
        result = load_price_map(price_map_file)
        assert len(result) == 2
        assert "openai/gpt-4o" in result
        assert "anthropic/claude-3-opus" in result

    def test_missing_file_returns_empty(self, tmp_path):
        result = load_price_map(tmp_path / "nonexistent.json")
        assert result == {}


class TestCalculateSpend:
    def test_known_model_returns_correct_cost(self):
        # gpt-4o: input=0.0000025, output=0.00001
        # 100 input tokens + 50 output tokens
        # = 100 * 0.0000025 + 50 * 0.00001 = 0.00025 + 0.0005 = 0.00075
        cost = calculate_spend("gpt-4o", "openai", 100, 50)
        assert cost == Decimal("0.00075")

    def test_unknown_model_returns_zero(self):
        cost = calculate_spend("unknown-model", "unknown-provider", 100, 50)
        assert cost == Decimal("0")

    def test_zero_tokens(self):
        cost = calculate_spend("gpt-4o", "openai", 0, 0)
        assert cost == Decimal("0")

    def test_cost_precision(self):
        # Single token costs should maintain precision
        cost = calculate_spend("gpt-4o", "openai", 1, 0)
        assert cost == Decimal("0.0000025")
        # Verify we keep enough decimal places
        assert len(str(cost).split(".")[1]) >= 7

    def test_anthropic_pricing(self):
        cost = calculate_spend("claude-3-opus", "anthropic", 1000, 500)
        expected = Decimal("0.000015") * 1000 + Decimal("0.000075") * 500
        assert cost == expected
