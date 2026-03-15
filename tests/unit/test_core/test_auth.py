"""Tests for core authentication module."""
import hashlib
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio

from pygate.core.auth import KeyContext, validate_key


class TestKeyContext:
    def test_default_values(self):
        ctx = KeyContext(key_id="test")
        assert ctx.key_id == "test"
        assert ctx.user_id is None
        assert ctx.team_id is None
        assert ctx.rpm_limit is None
        assert ctx.tpm_limit is None
        assert ctx.max_budget is None
        assert ctx.spend == Decimal("0")
        assert ctx.allowed_models == []
        assert ctx.guardrails == []
        assert ctx.is_master_key is False

    def test_full_context(self):
        ctx = KeyContext(
            key_id="abc",
            user_id="user1",
            team_id="team1",
            org_id="org1",
            rpm_limit=100,
            tpm_limit=50000,
            max_budget=Decimal("10.00"),
            spend=Decimal("3.50"),
            allowed_models=["gpt-4o", "claude-3-opus"],
            guardrails=["prompt_injection"],
            is_master_key=False,
        )
        assert ctx.rpm_limit == 100
        assert ctx.max_budget == Decimal("10.00")
        assert len(ctx.allowed_models) == 2

    def test_serialization_roundtrip(self):
        ctx = KeyContext(
            key_id="test",
            spend=Decimal("1.23"),
            max_budget=Decimal("100"),
        )
        dumped = ctx.model_dump_json()
        restored = KeyContext(**json.loads(dumped))
        assert restored.key_id == "test"
        assert restored.spend == Decimal("1.23")


class TestValidateKey:
    @pytest.mark.asyncio
    async def test_master_key_returns_admin_context(self, master_key):
        db = AsyncMock()
        redis = AsyncMock()

        ctx = await validate_key(master_key, db, redis)
        assert ctx.is_master_key is True
        assert ctx.key_id == "master"

    @pytest.mark.asyncio
    async def test_invalid_key_raises_401(self):
        db = AsyncMock()
        redis = AsyncMock()
        redis.get = AsyncMock(return_value=None)

        with patch(
            "pygate.db.repositories.key_repo.get_by_hash", new_callable=AsyncMock, return_value=None
        ):
            from fastapi import HTTPException

            with pytest.raises(HTTPException) as exc_info:
                await validate_key("sk-invalid-key", db, redis)
            assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_blocked_key_raises_403(self):
        db = AsyncMock()
        redis = AsyncMock()
        redis.get = AsyncMock(return_value=None)

        blocked_row = SimpleNamespace(blocked=True)

        with patch(
            "pygate.db.repositories.key_repo.get_by_hash",
            new_callable=AsyncMock,
            return_value=blocked_row,
        ):
            from fastapi import HTTPException

            with pytest.raises(HTTPException) as exc_info:
                await validate_key("sk-blocked-key", db, redis)
            assert exc_info.value.status_code == 403
            assert "blocked" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_expired_key_raises_403(self):
        db = AsyncMock()
        redis = AsyncMock()
        redis.get = AsyncMock(return_value=None)

        expired_row = SimpleNamespace(
            blocked=False,
            expires=datetime.now(timezone.utc) - timedelta(hours=1),
        )

        with patch(
            "pygate.db.repositories.key_repo.get_by_hash",
            new_callable=AsyncMock,
            return_value=expired_row,
        ):
            from fastapi import HTTPException

            with pytest.raises(HTTPException) as exc_info:
                await validate_key("sk-expired-key", db, redis)
            assert exc_info.value.status_code == 403
            assert "expired" in str(exc_info.value.detail)

    @pytest.mark.asyncio
    async def test_redis_cache_hit(self):
        db = AsyncMock()
        redis = AsyncMock()

        cached_data = KeyContext(
            key_id="cached-hash",
            user_id="user1",
            rpm_limit=50,
            allowed_models=["gpt-4o"],
        )
        redis.get = AsyncMock(return_value=cached_data.model_dump_json())

        ctx = await validate_key("sk-cached-key", db, redis)
        assert ctx.key_id == "cached-hash"
        assert ctx.user_id == "user1"
        assert ctx.rpm_limit == 50
        # DB should NOT be queried when cache hits
        db.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_valid_key_from_db_cached_in_redis(self):
        db = AsyncMock()
        redis = AsyncMock()
        redis.get = AsyncMock(return_value=None)
        redis.setex = AsyncMock()

        valid_row = SimpleNamespace(
            blocked=False,
            expires=None,
            user_id="u1",
            team_id="t1",
            org_id="o1",
            rpm_limit=100,
            tpm_limit=50000,
            max_budget=Decimal("50"),
            spend=Decimal("10"),
            models=["gpt-4o"],
            guardrails=["prompt_injection"],
        )

        with patch(
            "pygate.db.repositories.key_repo.get_by_hash",
            new_callable=AsyncMock,
            return_value=valid_row,
        ):
            ctx = await validate_key("sk-valid-key", db, redis)
            assert ctx.user_id == "u1"
            assert ctx.rpm_limit == 100
            # Should cache in Redis with 60s TTL
            redis.setex.assert_called_once()
            call_args = redis.setex.call_args
            assert call_args[0][1] == 60  # TTL
