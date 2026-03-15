"""Repository for LiteLLM virtual-key CRUD operations."""

from __future__ import annotations

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from pygate.db.models import LiteLLMVirtualKey


async def get_by_hash(key_hash: str, db: AsyncSession) -> LiteLLMVirtualKey | None:
    """Fetch a virtual key by its hashed token value."""
    result = await db.execute(
        select(LiteLLMVirtualKey).where(LiteLLMVirtualKey.token == key_hash)
    )
    return result.scalars().first()


async def create_key(data: dict, db: AsyncSession) -> LiteLLMVirtualKey:
    """Insert a new virtual key row and return the ORM instance."""
    key = LiteLLMVirtualKey(**data)
    db.add(key)
    await db.flush()
    await db.refresh(key)
    return key


async def update_key(
    key_hash: str, data: dict, db: AsyncSession
) -> LiteLLMVirtualKey | None:
    """Update fields on an existing key.  Returns ``None`` if the key does not exist."""
    if not data:
        return await get_by_hash(key_hash, db)

    await db.execute(
        update(LiteLLMVirtualKey)
        .where(LiteLLMVirtualKey.token == key_hash)
        .values(**data)
    )
    await db.flush()
    return await get_by_hash(key_hash, db)


async def delete_key(key_hash: str, db: AsyncSession) -> bool:
    """Soft-delete a key by setting ``blocked = True``.

    Returns ``True`` if the key existed, ``False`` otherwise.
    """
    result = await db.execute(
        update(LiteLLMVirtualKey)
        .where(LiteLLMVirtualKey.token == key_hash)
        .values(blocked=True)
    )
    await db.flush()
    return result.rowcount > 0  # type: ignore[union-attr]


async def increment_key_spend(
    key_hash: str, spend: "Decimal", db: AsyncSession
) -> None:
    """Atomically increment the spend column for a key."""
    from decimal import Decimal as _Decimal
    await db.execute(
        update(LiteLLMVirtualKey)
        .where(LiteLLMVirtualKey.token == key_hash)
        .values(spend=LiteLLMVirtualKey.spend + spend)
    )
    await db.flush()


async def list_keys(
    db: AsyncSession,
    offset: int = 0,
    limit: int = 50,
) -> list[LiteLLMVirtualKey]:
    """Return a paginated list of virtual keys ordered by creation time."""
    result = await db.execute(
        select(LiteLLMVirtualKey)
        .order_by(LiteLLMVirtualKey.created_at.desc())
        .offset(offset)
        .limit(limit)
    )
    return list(result.scalars().all())
