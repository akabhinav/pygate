"""Tests for budget management."""
from decimal import Decimal
from unittest.mock import AsyncMock, patch

import pytest

from pygate.core.auth import KeyContext
from pygate.core.budget_manager import check_budget, increment_spend


class TestCheckBudget:
    @pytest.mark.asyncio
    async def test_passes_when_under_budget(self):
        ctx = KeyContext(
            key_id="k1",
            max_budget=Decimal("10.00"),
            spend=Decimal("5.00"),
        )
        db = AsyncMock()
        # Should not raise
        await check_budget(ctx, Decimal("2.00"), db)

    @pytest.mark.asyncio
    async def test_raises_429_when_spend_equals_budget(self):
        ctx = KeyContext(
            key_id="k2",
            max_budget=Decimal("10.00"),
            spend=Decimal("10.00"),
        )
        db = AsyncMock()
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            await check_budget(ctx, Decimal("1.00"), db)
        assert exc_info.value.status_code == 429
        assert exc_info.value.detail["error"] == "budget_exceeded"

    @pytest.mark.asyncio
    async def test_raises_429_when_would_exceed_budget(self):
        ctx = KeyContext(
            key_id="k3",
            max_budget=Decimal("10.00"),
            spend=Decimal("9.50"),
        )
        db = AsyncMock()
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            await check_budget(ctx, Decimal("1.00"), db)
        assert exc_info.value.status_code == 429

    @pytest.mark.asyncio
    async def test_passes_when_no_budget_set(self):
        ctx = KeyContext(key_id="k4", max_budget=None, spend=Decimal("999999"))
        db = AsyncMock()
        # Should not raise even with huge spend
        await check_budget(ctx, Decimal("100.00"), db)


class TestIncrementSpend:
    @pytest.mark.asyncio
    async def test_increments_redis_and_postgres(self):
        ctx = KeyContext(key_id="k5", user_id="u1", team_id="t1")
        redis = AsyncMock()
        db = AsyncMock()

        with patch("pygate.db.repositories.key_repo.increment_key_spend", new_callable=AsyncMock) as mock_key, \
             patch("pygate.db.repositories.user_repo.increment_user_spend", new_callable=AsyncMock) as mock_user, \
             patch("pygate.db.repositories.team_repo.increment_team_spend", new_callable=AsyncMock) as mock_team:
            await increment_spend(ctx, Decimal("0.05"), db, redis)

            redis.incrbyfloat.assert_called_once_with("spend:k5", 0.05)
            mock_key.assert_called_once_with("k5", Decimal("0.05"), db)
            mock_user.assert_called_once_with("u1", Decimal("0.05"), db)
            mock_team.assert_called_once_with("t1", Decimal("0.05"), db)
            db.commit.assert_called_once()
            redis.delete.assert_called_once_with("key:k5")

    @pytest.mark.asyncio
    async def test_zero_spend_skipped(self):
        ctx = KeyContext(key_id="k6")
        redis = AsyncMock()
        db = AsyncMock()

        await increment_spend(ctx, Decimal("0"), db, redis)
        redis.incrbyfloat.assert_not_called()

    @pytest.mark.asyncio
    async def test_negative_spend_skipped(self):
        ctx = KeyContext(key_id="k7")
        redis = AsyncMock()
        db = AsyncMock()

        await increment_spend(ctx, Decimal("-1"), db, redis)
        redis.incrbyfloat.assert_not_called()
