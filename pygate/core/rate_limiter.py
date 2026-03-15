"""
Redis-based sliding window rate limiter using Lua scripts for atomicity.

Two sorted sets per key:
- RPM: score=timestamp, member=unique_id. ZCARD gives request count.
- TPM: score=timestamp, member="{tokens}:{unique_id}". Token counts are
  parsed from member names and summed.

Both sets are cleaned of expired entries (older than 60s window) on each check.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from fastapi import HTTPException

if TYPE_CHECKING:
    from redis.asyncio import Redis

    from pygate.core.auth import KeyContext

# Lua script for atomic sliding-window rate-limit check + add.
#
# KEYS[1] = rpm sorted set key
# KEYS[2] = tpm sorted set key
# ARGV[1] = now (milliseconds)
# ARGV[2] = window (milliseconds, typically 60000)
# ARGV[3] = rpm_limit (0 means unlimited)
# ARGV[4] = tpm_limit (0 means unlimited)
# ARGV[5] = estimated_tokens for this request
#
# Returns: {allowed(0|1), rpm_count, tpm_count [, exceeded_type]}
_SLIDING_WINDOW_LUA = """
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local rpm_limit = tonumber(ARGV[3])
local tpm_limit = tonumber(ARGV[4])
local tokens = tonumber(ARGV[5])
local cutoff = now - window

-- Clean old entries
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', cutoff)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', cutoff)

-- Check RPM
local rpm_count = redis.call('ZCARD', KEYS[1])
if rpm_limit > 0 and rpm_count >= rpm_limit then
  return {0, rpm_count, 0, 'rpm'}
end

-- Check TPM by summing token counts from member names
local tpm_members = redis.call('ZRANGE', KEYS[2], 0, -1)
local tpm_count = 0
for i, member in ipairs(tpm_members) do
  local t = tonumber(string.match(member, '^(%d+):'))
  if t then tpm_count = tpm_count + t end
end

if tpm_limit > 0 and tpm_count + tokens > tpm_limit then
  return {0, rpm_count, tpm_count, 'tpm'}
end

-- Add entries
local member_id = now .. '-' .. math.random(1000000)
redis.call('ZADD', KEYS[1], now, member_id)
redis.call('ZADD', KEYS[2], now, tokens .. ':' .. member_id)
redis.call('EXPIRE', KEYS[1], 120)
redis.call('EXPIRE', KEYS[2], 120)
return {1, rpm_count + 1, tpm_count + tokens}
"""

_WINDOW_MS = 60_000  # 1-minute sliding window


async def check_rate_limit(
    ctx: KeyContext,
    estimated_tokens: int,
    redis: Redis,
) -> None:
    """Check and enforce RPM / TPM rate limits for the given key.

    Uses an atomic Redis Lua script to perform a sliding-window check.
    Raises :class:`~fastapi.HTTPException` with status 429 if the limit is
    exceeded.
    """
    rpm_limit = ctx.rpm_limit or 0
    tpm_limit = ctx.tpm_limit or 0

    # No limits configured – nothing to enforce
    if rpm_limit <= 0 and tpm_limit <= 0:
        return

    now_ms = int(time.time() * 1000)
    rpm_key = f"rl:rpm:{ctx.key_id}"
    tpm_key = f"rl:tpm:{ctx.key_id}"

    result = await redis.eval(
        _SLIDING_WINDOW_LUA,
        2,
        rpm_key,
        tpm_key,
        now_ms,
        _WINDOW_MS,
        rpm_limit,
        tpm_limit,
        estimated_tokens,
    )

    allowed = int(result[0])
    if allowed:
        return

    # Rate limit exceeded
    current_rpm = int(result[1])
    current_tpm = int(result[2])
    exceeded_type = result[3].decode() if isinstance(result[3], bytes) else result[3]

    if exceeded_type == "rpm":
        raise HTTPException(
            status_code=429,
            detail={
                "error": "rate_limit_error",
                "message": f"RPM limit exceeded: {current_rpm}/{rpm_limit} requests per minute",
                "type": "rpm",
                "limit": rpm_limit,
                "current": current_rpm,
            },
        )

    raise HTTPException(
        status_code=429,
        detail={
            "error": "rate_limit_error",
            "message": f"TPM limit exceeded: {current_tpm + estimated_tokens}/{tpm_limit} tokens per minute",
            "type": "tpm",
            "limit": tpm_limit,
            "current": current_tpm,
            "requested": estimated_tokens,
        },
    )
