"""User management endpoints."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from pygate.core.auth import KeyContext, get_key_context

router = APIRouter(tags=["user management"])


class UserCreateRequest(BaseModel):
    user_id: str
    user_alias: str | None = None
    team_id: str | None = None
    org_id: str | None = None
    max_budget: float | None = None
    budget_duration: str | None = None
    models: list[str] = []
    user_role: str = "app_user"
    metadata: dict[str, Any] = {}


class UserUpdateRequest(BaseModel):
    user_id: str
    user_alias: str | None = None
    max_budget: float | None = None
    models: list[str] | None = None
    user_role: str | None = None
    metadata: dict[str, Any] | None = None


class UserDeleteRequest(BaseModel):
    user_id: str


def _require_admin(key_ctx: KeyContext) -> None:
    if not key_ctx.is_master_key:
        raise HTTPException(403, "Admin access required")


@router.post("/user/new")
async def create_user(
    request: Request,
    body: UserCreateRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import user_repo

    db = request.app.state.db_session
    user = await user_repo.create_user(
        {
            "user_id": body.user_id,
            "user_alias": body.user_alias,
            "team_id": body.team_id,
            "org_id": body.org_id,
            "max_budget": Decimal(str(body.max_budget)) if body.max_budget else None,
            "budget_duration": body.budget_duration,
            "models": body.models,
            "user_role": body.user_role,
            "metadata_": body.metadata,
        },
        db,
    )
    return {"user_id": user.user_id, "status": "created"}


@router.get("/user/info")
async def get_user_info(
    request: Request,
    user_id: str,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import user_repo

    db = request.app.state.db_session
    user = await user_repo.get_user(user_id, db)
    if not user:
        raise HTTPException(404, "User not found")

    return {
        "user_id": user.user_id,
        "user_alias": user.user_alias,
        "team_id": user.team_id,
        "spend": float(user.spend or 0),
        "max_budget": float(user.max_budget) if user.max_budget else None,
        "models": user.models,
        "user_role": user.user_role,
    }


@router.post("/user/update")
async def update_user(
    request: Request,
    body: UserUpdateRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import user_repo

    db = request.app.state.db_session
    update_data = body.model_dump(exclude={"user_id"}, exclude_none=True)
    updated = await user_repo.update_user(body.user_id, update_data, db)
    if not updated:
        raise HTTPException(404, "User not found")

    return {"status": "updated"}


@router.post("/user/delete")
async def delete_user(
    request: Request,
    body: UserDeleteRequest,
    key_ctx: KeyContext = Depends(get_key_context),
):
    _require_admin(key_ctx)

    from pygate.db.repositories import user_repo

    db = request.app.state.db_session
    deleted = await user_repo.delete_user(body.user_id, db)
    if not deleted:
        raise HTTPException(404, "User not found")

    return {"status": "deleted"}
