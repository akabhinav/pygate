"""Key management endpoints."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from pygate.core.auth import KeyContext, get_key_context
from pygate.utils.crypto import generate_api_key, hash_key

logger = structlog.get_logger("pygate.keys")

router = APIRouter(tags=["key management"])


class KeyGenerateRequest(BaseModel):
    key_name: str | None = None
    key_alias: str | None = None
    user_id: str | None = None
    team_id: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    max_parallel_requests: int | None = None
    models: list[str] = []
    guardrails: list[str] = []
    expires: str | None = None  # ISO format datetime
    metadata: dict[str, Any] = {}


class KeyUpdateRequest(BaseModel):
    key: str
    key_name: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    models: list[str] | None = None
    guardrails: list[str] | None = None
    metadata: dict[str, Any] | None = None


class KeyDeleteRequest(BaseModel):
    key: str


def _require_admin(key_ctx: KeyContext) -> None:
    if not key_ctx.is_master_key:
        raise HTTPException(403, "Admin access required")


@router.post("/key/generate")
async def generate_key(
    request: Request,
    body: KeyGenerateRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import key_repo
    from pygate.db.session import get_db

    raw_key = generate_api_key()
    key_hash = hash_key(raw_key)

    expires_dt = None
    if body.expires:
        expires_dt = datetime.fromisoformat(body.expires)

    db = request.app.state.db_session
    await key_repo.create_key(
        {
            "token": key_hash,
            "key_name": body.key_name,
            "key_alias": body.key_alias,
            "user_id": body.user_id,
            "team_id": body.team_id,
            "max_budget": Decimal(str(body.max_budget)) if body.max_budget else None,
            "budget_duration": body.budget_duration,
            "rpm_limit": body.rpm_limit,
            "tpm_limit": body.tpm_limit,
            "max_parallel_requests": body.max_parallel_requests,
            "models": body.models,
            "guardrails": body.guardrails,
            "metadata_": body.metadata,
            "expires": expires_dt,
        },
        db,
    )

    logger.info("key_generated", key_name=body.key_name, key_hash=key_hash[:8])

    return {
        "key": raw_key,
        "key_name": body.key_name,
        "models": body.models,
        "max_budget": body.max_budget,
        "rpm_limit": body.rpm_limit,
        "tpm_limit": body.tpm_limit,
        "expires": body.expires,
    }


@router.get("/key/info")
async def key_info(
    request: Request,
    key: str | None = None,
    key_ctx: KeyContext = Depends(get_key_context),
):
    from pygate.db.repositories import key_repo

    if key:
        _require_admin(key_ctx)
        key_hash = hash_key(key)
    else:
        key_hash = key_ctx.key_id

    db = request.app.state.db_session
    row = await key_repo.get_by_hash(key_hash, db)
    if not row:
        raise HTTPException(404, "Key not found")

    return {
        "key_name": row.key_name,
        "key_alias": row.key_alias,
        "user_id": row.user_id,
        "team_id": row.team_id,
        "spend": float(row.spend or 0),
        "max_budget": float(row.max_budget) if row.max_budget else None,
        "rpm_limit": row.rpm_limit,
        "tpm_limit": row.tpm_limit,
        "models": row.models,
        "guardrails": row.guardrails,
        "blocked": row.blocked,
        "expires": row.expires.isoformat() if row.expires else None,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.post("/key/update")
async def update_key(
    request: Request,
    body: KeyUpdateRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import key_repo

    key_hash = hash_key(body.key)
    update_data = body.model_dump(exclude={"key"}, exclude_none=True)

    db = request.app.state.db_session
    updated = await key_repo.update_key(key_hash, update_data, db)
    if not updated:
        raise HTTPException(404, "Key not found")

    # Invalidate Redis cache
    redis = request.app.state.redis
    if redis:
        await redis.delete(f"key:{key_hash}")

    return {"status": "updated"}


@router.post("/key/delete")
async def delete_key(
    request: Request,
    body: KeyDeleteRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import key_repo

    key_hash = hash_key(body.key)
    db = request.app.state.db_session
    deleted = await key_repo.delete_key(key_hash, db)
    if not deleted:
        raise HTTPException(404, "Key not found")

    # Invalidate Redis cache
    redis = request.app.state.redis
    if redis:
        await redis.delete(f"key:{key_hash}")

    logger.info("key_deleted", key_hash=key_hash[:8])
    return {"status": "deleted"}


@router.get("/key/list")
async def list_keys(
    request: Request,
    offset: int = 0,
    limit: int = 50,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import key_repo

    db = request.app.state.db_session
    keys = await key_repo.list_keys(db, offset=offset, limit=limit)

    return {
        "data": [
            {
                "key_name": k.key_name,
                "key_alias": k.key_alias,
                "spend": float(k.spend or 0),
                "max_budget": float(k.max_budget) if k.max_budget else None,
                "models": k.models,
                "blocked": k.blocked,
                "created_at": k.created_at.isoformat() if k.created_at else None,
            }
            for k in keys
        ],
        "total": len(keys),
        "offset": offset,
        "limit": limit,
    }
