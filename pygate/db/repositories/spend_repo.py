"""Repository for spend-log recording and reporting."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from pygate.db.models import LiteLLMSpendLog

# Columns that may be used in ``get_spend_logs`` filters.
_FILTERABLE_COLUMNS = {
    "api_key": LiteLLMSpendLog.api_key,
    "user_id": LiteLLMSpendLog.user_id,
    "team_id": LiteLLMSpendLog.team_id,
    "org_id": LiteLLMSpendLog.org_id,
    "model": LiteLLMSpendLog.model,
    "provider": LiteLLMSpendLog.provider,
    "status": LiteLLMSpendLog.status,
    "cache_hit": LiteLLMSpendLog.cache_hit,
    "call_type": LiteLLMSpendLog.call_type,
}

# Columns that support ``group_by`` in spend reports.
_GROUPABLE_COLUMNS = {
    "model": LiteLLMSpendLog.model,
    "provider": LiteLLMSpendLog.provider,
    "team": LiteLLMSpendLog.team_id,
    "team_id": LiteLLMSpendLog.team_id,
    "user": LiteLLMSpendLog.user_id,
    "user_id": LiteLLMSpendLog.user_id,
}


async def log_spend(data: dict, db: AsyncSession) -> LiteLLMSpendLog:
    """Persist a single spend-log entry."""
    log = LiteLLMSpendLog(**data)
    db.add(log)
    await db.flush()
    await db.refresh(log)
    return log


async def get_spend_logs(
    filters: dict,
    db: AsyncSession,
    offset: int = 0,
    limit: int = 100,
) -> list[LiteLLMSpendLog]:
    """Return spend logs matching the given equality filters.

    ``filters`` is a mapping of column-name -> value.  Only keys present in
    ``_FILTERABLE_COLUMNS`` are applied; unknown keys are silently ignored.

    Optional date-range keys:

    * ``start_time_gte`` -- include logs with ``start_time >= value``
    * ``end_time_lte``   -- include logs with ``end_time <= value``
    """
    stmt = select(LiteLLMSpendLog)

    for col_name, column in _FILTERABLE_COLUMNS.items():
        if col_name in filters:
            stmt = stmt.where(column == filters[col_name])

    if "start_time_gte" in filters:
        stmt = stmt.where(LiteLLMSpendLog.start_time >= filters["start_time_gte"])
    if "end_time_lte" in filters:
        stmt = stmt.where(LiteLLMSpendLog.end_time <= filters["end_time_lte"])

    stmt = stmt.order_by(LiteLLMSpendLog.start_time.desc()).offset(offset).limit(limit)

    result = await db.execute(stmt)
    return list(result.scalars().all())


async def get_spend_report(group_by: str, db: AsyncSession) -> list[dict]:
    """Aggregate total spend grouped by *group_by* dimension.

    Supported dimensions: ``model``, ``provider``, ``team`` / ``team_id``,
    ``user`` / ``user_id``.

    Returns a list of dicts with keys ``group``, ``total_spend``,
    ``total_tokens``, and ``request_count``.

    Raises ``ValueError`` if *group_by* is not a recognised dimension.
    """
    column = _GROUPABLE_COLUMNS.get(group_by)
    if column is None:
        raise ValueError(
            f"Unsupported group_by dimension '{group_by}'. "
            f"Supported: {sorted(_GROUPABLE_COLUMNS)}"
        )

    stmt = (
        select(
            column.label("group"),
            func.coalesce(func.sum(LiteLLMSpendLog.spend), 0).label("total_spend"),
            func.coalesce(func.sum(LiteLLMSpendLog.total_tokens), 0).label(
                "total_tokens"
            ),
            func.count(LiteLLMSpendLog.request_id).label("request_count"),
        )
        .group_by(column)
        .order_by(func.sum(LiteLLMSpendLog.spend).desc())
    )

    result = await db.execute(stmt)
    return [row._asdict() for row in result.all()]
