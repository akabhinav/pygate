"""Repository for LiteLLM user-table CRUD operations."""

from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from pygate.db.models import LiteLLMUserTable


async def create_user(data: dict, db: AsyncSession) -> LiteLLMUserTable:
    """Insert a new user row and return the ORM instance."""
    user = LiteLLMUserTable(**data)
    db.add(user)
    await db.flush()
    await db.refresh(user)
    return user


async def get_user(user_id: str, db: AsyncSession) -> LiteLLMUserTable | None:
    """Fetch a user by primary key."""
    result = await db.execute(
        select(LiteLLMUserTable).where(LiteLLMUserTable.user_id == user_id)
    )
    return result.scalars().first()


async def update_user(
    user_id: str, data: dict, db: AsyncSession
) -> LiteLLMUserTable | None:
    """Update fields on an existing user.  Returns ``None`` if not found."""
    if not data:
        return await get_user(user_id, db)

    await db.execute(
        update(LiteLLMUserTable)
        .where(LiteLLMUserTable.user_id == user_id)
        .values(**data)
    )
    await db.flush()
    return await get_user(user_id, db)


async def delete_user(user_id: str, db: AsyncSession) -> bool:
    """Delete a user row.  Returns ``True`` if the row existed."""
    user = await get_user(user_id, db)
    if user is None:
        return False
    await db.delete(user)
    await db.flush()
    return True


async def increment_user_spend(
    user_id: str, spend: "Decimal", db: AsyncSession
) -> None:
    """Atomically increment the spend column for a user."""
    await db.execute(
        update(LiteLLMUserTable)
        .where(LiteLLMUserTable.user_id == user_id)
        .values(spend=LiteLLMUserTable.spend + spend)
    )
    await db.flush()


async def list_users(
    db: AsyncSession,
    offset: int = 0,
    limit: int = 50,
) -> list[LiteLLMUserTable]:
    """Return a paginated list of users ordered by creation time."""
    result = await db.execute(
        select(LiteLLMUserTable)
        .order_by(LiteLLMUserTable.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(result.scalars().all())
