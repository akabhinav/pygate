"""
Budget management for API keys, users, and teams.

Real-time spend tracking uses Redis ``INCRBYFLOAT`` for low-latency updates
and asynchronous Postgres writes for durable persistence.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

from fastapi import HTTPException

if TYPE_CHECKING:
    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncSession

    from pygate.core.auth import KeyContext


async def check_budget(
    key_ctx: KeyContext,
    estimated_cost: Decimal,
    db: AsyncSession,
) -> None:
    """Raise 429 if the key's spend has reached or would exceed ``max_budget``.

    If ``max_budget`` is *None* no limit is enforced.
    """
    if key_ctx.max_budget is None:
        return

    if key_ctx.spend >= key_ctx.max_budget:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "budget_exceeded",
                "message": (
                    f"Budget exhausted: spent ${key_ctx.spend} of "
                    f"${key_ctx.max_budget} allowed"
                ),
                "spend": str(key_ctx.spend),
                "max_budget": str(key_ctx.max_budget),
            },
        )

    if key_ctx.spend + estimated_cost > key_ctx.max_budget:
        raise HTTPException(
            status_code=429,
            detail={
                "error": "budget_exceeded",
                "message": (
                    f"Request would exceed budget: current spend ${key_ctx.spend}, "
                    f"estimated cost ${estimated_cost}, "
                    f"budget ${key_ctx.max_budget}"
                ),
                "spend": str(key_ctx.spend),
                "estimated_cost": str(estimated_cost),
                "max_budget": str(key_ctx.max_budget),
            },
        )


async def increment_spend(
    key_ctx: KeyContext,
    spend: Decimal,
    db: AsyncSession,
    redis: Redis,
) -> None:
    """Record spend for a completed request.

    1. Atomically increment the real-time counter in Redis.
    2. Persist the updated spend to Postgres (key, user, team rows).
    3. Invalidate the cached key context so the next request fetches fresh data.
    """
    if spend <= 0:
        return

    spend_float = float(spend)

    # --- Redis: real-time spend counter ---
    await redis.incrbyfloat(f"spend:{key_ctx.key_id}", spend_float)

    # --- Postgres: durable writes ---
    from pygate.db.repositories.key_repo import increment_key_spend

    await increment_key_spend(key_ctx.key_id, spend, db)

    if key_ctx.user_id:
        from pygate.db.repositories.user_repo import increment_user_spend

        await increment_user_spend(key_ctx.user_id, spend, db)

    if key_ctx.team_id:
        from pygate.db.repositories.team_repo import increment_team_spend

        await increment_team_spend(key_ctx.team_id, spend, db)

    await db.commit()

    # --- Invalidate key cache so the next request picks up the new spend ---
    await redis.delete(f"key:{key_ctx.key_id}")
