"""Spend tracking endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from pygate.core.auth import KeyContext, get_key_context

router = APIRouter(tags=["spend"])


def _require_admin(key_ctx: KeyContext) -> None:
    if not key_ctx.is_master_key:
        raise HTTPException(403, "Admin access required")


@router.get("/spend/logs")
async def spend_logs(
    request: Request,
    user_id: str | None = None,
    team_id: str | None = None,
    model: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    offset: int = 0,
    limit: int = 100,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import spend_repo

    db = request.app.state.db_session
    filters = {}
    if user_id:
        filters["user_id"] = user_id
    if team_id:
        filters["team_id"] = team_id
    if model:
        filters["model"] = model
    if start_date:
        filters["start_date"] = start_date
    if end_date:
        filters["end_date"] = end_date

    logs = await spend_repo.get_spend_logs(filters, db, offset=offset, limit=limit)

    return {
        "data": [
            {
                "request_id": log.request_id,
                "model": log.model,
                "provider": log.provider,
                "input_tokens": log.input_tokens,
                "output_tokens": log.output_tokens,
                "spend": float(log.spend or 0),
                "status": log.status,
                "start_time": log.start_time.isoformat() if log.start_time else None,
                "response_time_ms": log.response_time_ms,
            }
            for log in logs
        ],
        "total": len(logs),
    }


@router.get("/spend/report")
async def spend_report(
    request: Request,
    group_by: str = "model",
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import spend_repo

    db = request.app.state.db_session
    report = await spend_repo.get_spend_report(group_by, db)

    return {"data": report, "group_by": group_by}


class SpendResetRequest(BaseModel):
    user_id: str | None = None
    team_id: str | None = None
    key: str | None = None


@router.post("/spend/reset")
async def reset_spend(
    request: Request,
    body: SpendResetRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import key_repo, team_repo, user_repo
    from pygate.utils.crypto import hash_key

    db = request.app.state.db_session

    if body.key:
        key_hash = hash_key(body.key)
        await key_repo.update_key(key_hash, {"spend": 0}, db)
    if body.user_id:
        await user_repo.update_user(body.user_id, {"spend": 0}, db)
    if body.team_id:
        await team_repo.update_team(body.team_id, {"spend": 0}, db)

    return {"status": "spend reset"}
