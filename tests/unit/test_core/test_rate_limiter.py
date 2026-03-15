"""Tests for Redis-based sliding window rate limiter."""
from decimal import Decimal

import pytest
import pytest_asyncio

from pygate.core.auth import KeyContext
from pygate.core.rate_limiter import check_rate_limit


@pytest.fixture
def key_ctx_with_limits():
    return KeyContext(
        key_id="test-key-hash",
        rpm_limit=5,
        tpm_limit=1000,
    )


@pytest.fixture
def key_ctx_unlimited():
    return KeyContext(
        key_id="unlimited-key",
        rpm_limit=None,
        tpm_limit=None,
    )


class TestCheckRateLimit:
    @pytest.mark.asyncio
    async def test_allows_requests_under_limit(self, fake_redis, key_ctx_with_limits):
        # First request should pass
        await check_rate_limit(key_ctx_with_limits, 100, fake_redis)

    @pytest.mark.asyncio
    async def test_blocks_when_rpm_exceeded(self, fake_redis, key_ctx_with_limits):
        from fastapi import HTTPException

        # Exhaust RPM limit
        for _ in range(5):
            await check_rate_limit(key_ctx_with_limits, 10, fake_redis)

        # 6th request should be blocked
        with pytest.raises(HTTPException) as exc_info:
            await check_rate_limit(key_ctx_with_limits, 10, fake_redis)
        assert exc_info.value.status_code == 429
        assert exc_info.value.detail["type"] == "rpm"

    @pytest.mark.asyncio
    async def test_blocks_when_tpm_exceeded(self, fake_redis):
        ctx = KeyContext(
            key_id="tpm-test-key",
            rpm_limit=1000,  # high RPM so we hit TPM first
            tpm_limit=500,
        )
        # First request uses 400 tokens
        await check_rate_limit(ctx, 400, fake_redis)

        # Second request would push over 500 TPM limit
        from fastapi import HTTPException

        with pytest.raises(HTTPException) as exc_info:
            await check_rate_limit(ctx, 200, fake_redis)
        assert exc_info.value.status_code == 429
        assert exc_info.value.detail["type"] == "tpm"

    @pytest.mark.asyncio
    async def test_unlimited_passes(self, fake_redis, key_ctx_unlimited):
        # Should never raise with no limits
        for _ in range(100):
            await check_rate_limit(key_ctx_unlimited, 10000, fake_redis)

    @pytest.mark.asyncio
    async def test_zero_limits_treated_as_unlimited(self, fake_redis):
        ctx = KeyContext(
            key_id="zero-limits",
            rpm_limit=0,
            tpm_limit=0,
        )
        # Should pass even with large values
        await check_rate_limit(ctx, 999999, fake_redis)
