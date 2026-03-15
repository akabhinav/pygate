"""Team management endpoints."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from pygate.core.auth import KeyContext, get_key_context

router = APIRouter(tags=["team management"])


class TeamCreateRequest(BaseModel):
    team_alias: str | None = None
    org_id: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    models: list[str] = []
    guardrails: list[str] = []
    metadata: dict[str, Any] = {}


class TeamUpdateRequest(BaseModel):
    team_id: str
    team_alias: str | None = None
    max_budget: float | None = None
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    models: list[str] | None = None
    guardrails: list[str] | None = None
    metadata: dict[str, Any] | None = None


class TeamDeleteRequest(BaseModel):
    team_id: str


def _require_admin(key_ctx: KeyContext) -> None:
    if not key_ctx.is_master_key:
        raise HTTPException(403, "Admin access required")


@router.post("/team/new")
async def create_team(
    request: Request,
    body: TeamCreateRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import team_repo

    team_id = str(uuid.uuid4())
    db = request.app.state.db_session
    team = await team_repo.create_team(
        {
            "team_id": team_id,
            "team_alias": body.team_alias,
            "org_id": body.org_id,
            "max_budget": Decimal(str(body.max_budget)) if body.max_budget else None,
            "budget_duration": body.budget_duration,
            "rpm_limit": body.rpm_limit,
            "tpm_limit": body.tpm_limit,
            "models": body.models,
            "guardrails": body.guardrails,
            "metadata_": body.metadata,
        },
        db,
    )
    return {"team_id": team.team_id, "status": "created"}


@router.get("/team/info")
async def get_team_info(
    request: Request,
    team_id: str,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import team_repo

    db = request.app.state.db_session
    team = await team_repo.get_team(team_id, db)
    if not team:
        raise HTTPException(404, "Team not found")

    return {
        "team_id": team.team_id,
        "team_alias": team.team_alias,
        "spend": float(team.spend or 0),
        "max_budget": float(team.max_budget) if team.max_budget else None,
        "rpm_limit": team.rpm_limit,
        "tpm_limit": team.tpm_limit,
        "models": team.models,
        "guardrails": team.guardrails,
    }


@router.post("/team/update")
async def update_team(
    request: Request,
    body: TeamUpdateRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import team_repo

    db = request.app.state.db_session
    update_data = body.model_dump(exclude={"team_id"}, exclude_none=True)
    updated = await team_repo.update_team(body.team_id, update_data, db)
    if not updated:
        raise HTTPException(404, "Team not found")

    return {"status": "updated"}


@router.post("/team/delete")
async def delete_team(
    request: Request,
    body: TeamDeleteRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import team_repo

    db = request.app.state.db_session
    deleted = await team_repo.delete_team(body.team_id, db)
    if not deleted:
        raise HTTPException(404, "Team not found")

    return {"status": "deleted"}


@router.get("/team/list")
async def list_teams(
    request: Request,
    offset: int = 0,
    limit: int = 50,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import team_repo

    db = request.app.state.db_session
    teams = await team_repo.list_teams(db, offset=offset, limit=limit)

    return {
        "data": [
            {
                "team_id": t.team_id,
                "team_alias": t.team_alias,
                "spend": float(t.spend or 0),
                "max_budget": float(t.max_budget) if t.max_budget else None,
                "models": t.models,
            }
            for t in teams
        ],
        "total": len(teams),
    }
