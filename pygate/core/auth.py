"""
Auth flow per request:
1. Extract Bearer token from Authorization header
2. If token == PYGATE_MASTER_KEY -> proxy admin, all permissions
3. Else: SHA-256 hash the token -> lookup in Redis cache (TTL=60s) -> fallback to Postgres
4. Validate: not expired, not blocked, model in allowed list
5. Attach KeyContext to request.state for downstream use
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from decimal import Decimal
from typing import TYPE_CHECKING

from fastapi import Depends, HTTPException, Request
from pydantic import BaseModel

if TYPE_CHECKING:
    from redis.asyncio import Redis
    from sqlalchemy.ext.asyncio import AsyncSession


class KeyContext(BaseModel):
    key_id: str
    user_id: str | None = None
    team_id: str | None = None
    org_id: str | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    max_budget: Decimal | None = None
    spend: Decimal = Decimal("0")
    allowed_models: list[str] = []
    guardrails: list[str] = []
    is_master_key: bool = False


async def validate_key(
    raw_key: str,
    db: AsyncSession,
    redis: Redis,
) -> KeyContext:
    """Validate an API key and return the associated context.

    Checks the master key first, then Redis cache, then Postgres.
    Raises HTTPException on invalid / blocked / expired keys.
    """
    from pygate.config.settings import get_settings

    settings = get_settings()

    # Master key bypass
    if raw_key == settings.PYGATE_MASTER_KEY.get_secret_value():
        return KeyContext(
            key_id="master",
            is_master_key=True,
            allowed_models=[],
            spend=Decimal("0"),
        )

    key_hash = hashlib.sha256(raw_key.encode()).hexdigest()

    # Redis cache check (TTL=60s)
    cached = await redis.get(f"key:{key_hash}")
    if cached:
        data = json.loads(cached)
        return KeyContext(**data)

    # Postgres fallback
    from pygate.db.repositories.key_repo import get_by_hash

    key_row = await get_by_hash(key_hash, db)
    if not key_row:
        raise HTTPException(status_code=401, detail="Invalid API key")
    if key_row.blocked:
        raise HTTPException(status_code=403, detail="API key is blocked")
    if key_row.expires and key_row.expires < datetime.now(timezone.utc):
        raise HTTPException(status_code=403, detail="API key has expired")

    ctx = KeyContext(
        key_id=key_hash,
        user_id=key_row.user_id,
        team_id=key_row.team_id,
        org_id=key_row.org_id,
        rpm_limit=key_row.rpm_limit,
        tpm_limit=key_row.tpm_limit,
        max_budget=key_row.max_budget,
        spend=key_row.spend or Decimal("0"),
        allowed_models=key_row.models or [],
        guardrails=key_row.guardrails or [],
    )

    # Cache in Redis with 60s TTL
    await redis.setex(f"key:{key_hash}", 60, ctx.model_dump_json())
    return ctx


def _extract_bearer_token(request: Request) -> str:
    """Extract the Bearer token from the Authorization header."""
    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(
            status_code=401,
            detail="Missing Authorization header",
        )

    parts = auth_header.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail="Authorization header must be 'Bearer <token>'",
        )

    return parts[1]


async def get_key_context(request: Request) -> KeyContext:
    """FastAPI dependency that authenticates the request and returns a KeyContext.

    Usage::

        @app.get("/v1/models")
        async def list_models(ctx: KeyContext = Depends(get_key_context)):
            ...
    """
    token = _extract_bearer_token(request)

    # Retrieve db session and redis client from app state
    db = request.app.state.db_session
    redis = request.app.state.redis

    ctx = await validate_key(token, db, redis)
    request.state.key_context = ctx
    return ctx
