"""Repository for LiteLLM team-table CRUD operations."""

from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from pygate.db.models import LiteLLMTeamTable


async def create_team(data: dict, db: AsyncSession) -> LiteLLMTeamTable:
    """Insert a new team row and return the ORM instance."""
    team = LiteLLMTeamTable(**data)
    db.add(team)
    await db.flush()
    await db.refresh(team)
    return team


async def get_team(team_id: str, db: AsyncSession) -> LiteLLMTeamTable | None:
    """Fetch a team by primary key."""
    result = await db.execute(
        select(LiteLLMTeamTable).where(LiteLLMTeamTable.team_id == team_id)
    )
    return result.scalars().first()


async def update_team(
    team_id: str, data: dict, db: AsyncSession
) -> LiteLLMTeamTable | None:
    """Update fields on an existing team.  Returns ``None`` if not found."""
    if not data:
        return await get_team(team_id, db)

    await db.execute(
        update(LiteLLMTeamTable)
        .where(LiteLLMTeamTable.team_id == team_id)
        .values(**data)
    )
    await db.flush()
    return await get_team(team_id, db)


async def delete_team(team_id: str, db: AsyncSession) -> bool:
    """Delete a team row.  Returns ``True`` if the row existed."""
    team = await get_team(team_id, db)
    if team is None:
        return False
    await db.delete(team)
    await db.flush()
    return True


async def increment_team_spend(
    team_id: str, spend: "Decimal", db: AsyncSession
) -> None:
    """Atomically increment the spend column for a team."""
    await db.execute(
        update(LiteLLMTeamTable)
        .where(LiteLLMTeamTable.team_id == team_id)
        .values(spend=LiteLLMTeamTable.spend + spend)
    )
    await db.flush()


async def list_teams(
    db: AsyncSession,
    offset: int = 0,
    limit: int = 50,
) -> list[LiteLLMTeamTable]:
    """Return a paginated list of teams ordered by creation time."""
    result = await db.execute(
        select(LiteLLMTeamTable)
        .order_by(LiteLLMTeamTable.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(result.scalars().all())
