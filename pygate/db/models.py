"""SQLAlchemy 2.0 ORM models for the PyGate AI Gateway."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Shared declarative base for all models."""


# ---------------------------------------------------------------------------
# Virtual API Keys
# ---------------------------------------------------------------------------


class LiteLLMVirtualKey(Base):
    __tablename__ = "litellm_verificationtoken"

    token: Mapped[str] = mapped_column(String, primary_key=True)
    key_name: Mapped[str | None] = mapped_column(String, nullable=True)
    key_alias: Mapped[str | None] = mapped_column(String, nullable=True)

    # Ownership
    user_id: Mapped[str | None] = mapped_column(
        String,
        ForeignKey("litellm_usertable.user_id", ondelete="SET NULL"),
        nullable=True,
    )
    team_id: Mapped[str | None] = mapped_column(
        String,
        ForeignKey("litellm_teamtable.team_id", ondelete="SET NULL"),
        nullable=True,
    )
    org_id: Mapped[str | None] = mapped_column(String, nullable=True)

    # Budget & rate limits
    spend: Mapped[float] = mapped_column(Numeric, default=0, server_default="0")
    max_budget: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    budget_duration: Mapped[str | None] = mapped_column(String, nullable=True)
    budget_reset_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    rpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_parallel_requests: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Allowed models / aliases / permissions
    models: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    aliases: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    allowed_cache_controls: Mapped[list] = mapped_column(
        JSON, default=list, server_default="[]"
    )
    permissions: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSON, default=dict, server_default="{}"
    )
    guardrails: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")

    # Timestamps & flags
    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime, onupdate=func.now(), nullable=True
    )
    expires: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    blocked: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    soft_budget_cooldown: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )

    def __repr__(self) -> str:
        return f"<VirtualKey token={self.token[:8]}…>"


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------


class LiteLLMUserTable(Base):
    __tablename__ = "litellm_usertable"

    user_id: Mapped[str] = mapped_column(String, primary_key=True)
    user_alias: Mapped[str | None] = mapped_column(String, nullable=True)
    team_id: Mapped[str | None] = mapped_column(String, nullable=True)
    org_id: Mapped[str | None] = mapped_column(String, nullable=True)

    spend: Mapped[float] = mapped_column(Numeric, default=0, server_default="0")
    max_budget: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    budget_duration: Mapped[str | None] = mapped_column(String, nullable=True)

    models: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    user_role: Mapped[str] = mapped_column(
        String, default="app_user", server_default="app_user"
    )
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSON, default=dict, server_default="{}"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime, onupdate=func.now(), nullable=True
    )

    def __repr__(self) -> str:
        return f"<User {self.user_id}>"


# ---------------------------------------------------------------------------
# Teams
# ---------------------------------------------------------------------------


class LiteLLMTeamTable(Base):
    __tablename__ = "litellm_teamtable"

    team_id: Mapped[str] = mapped_column(String, primary_key=True)
    team_alias: Mapped[str | None] = mapped_column(String, nullable=True)
    org_id: Mapped[str | None] = mapped_column(String, nullable=True)

    spend: Mapped[float] = mapped_column(Numeric, default=0, server_default="0")
    max_budget: Mapped[float | None] = mapped_column(Numeric, nullable=True)
    budget_duration: Mapped[str | None] = mapped_column(String, nullable=True)

    rpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tpm_limit: Mapped[int | None] = mapped_column(Integer, nullable=True)

    models: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    guardrails: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSON, default=dict, server_default="{}"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime, onupdate=func.now(), nullable=True
    )

    def __repr__(self) -> str:
        return f"<Team {self.team_id}>"


# ---------------------------------------------------------------------------
# Spend Logs
# ---------------------------------------------------------------------------


class LiteLLMSpendLog(Base):
    __tablename__ = "litellm_spendlogs"

    request_id: Mapped[str] = mapped_column(String, primary_key=True)
    call_type: Mapped[str | None] = mapped_column(String, nullable=True)
    api_key: Mapped[str | None] = mapped_column(String, nullable=True)
    user_id: Mapped[str | None] = mapped_column(String, nullable=True)
    team_id: Mapped[str | None] = mapped_column(String, nullable=True)
    org_id: Mapped[str | None] = mapped_column(String, nullable=True)

    model: Mapped[str | None] = mapped_column(String, nullable=True)
    model_id: Mapped[str | None] = mapped_column(String, nullable=True)
    provider: Mapped[str | None] = mapped_column(String, nullable=True)

    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spend: Mapped[float | None] = mapped_column(Numeric, nullable=True)

    cache_hit: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    cache_key: Mapped[str | None] = mapped_column(String, nullable=True)

    request_tags: Mapped[list] = mapped_column(JSON, default=list, server_default="[]")
    metadata_: Mapped[dict] = mapped_column(
        "metadata", JSON, default=dict, server_default="{}"
    )

    start_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    end_time: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    response_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

    status: Mapped[str | None] = mapped_column(String, nullable=True)
    error_message: Mapped[str | None] = mapped_column(String, nullable=True)

    def __repr__(self) -> str:
        return f"<SpendLog {self.request_id}>"


# ---------------------------------------------------------------------------
# Model Deployments
# ---------------------------------------------------------------------------


class LiteLLMModelDeployment(Base):
    __tablename__ = "litellm_modeldeployments"

    model_id: Mapped[str] = mapped_column(String, primary_key=True)
    model_name: Mapped[str | None] = mapped_column(String, nullable=True)

    litellm_params: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    model_info: Mapped[dict] = mapped_column(JSON, default=dict, server_default="{}")

    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true"
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime | None] = mapped_column(
        DateTime, onupdate=func.now(), nullable=True
    )

    def __repr__(self) -> str:
        return f"<ModelDeployment {self.model_id}>"


# ---------------------------------------------------------------------------
# Audit Log
# ---------------------------------------------------------------------------


class LiteLLMAuditLog(Base):
    __tablename__ = "litellm_auditlog"

    audit_id: Mapped[str] = mapped_column(String, primary_key=True)
    action: Mapped[str] = mapped_column(String, nullable=False)
    actor_key_id: Mapped[str | None] = mapped_column(String, nullable=True)
    resource_type: Mapped[str | None] = mapped_column(String, nullable=True)
    resource_id: Mapped[str | None] = mapped_column(String, nullable=True)
    before_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    after_value: Mapped[str | None] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime, server_default=func.now(), nullable=False
    )
    ip_address: Mapped[str | None] = mapped_column(String, nullable=True)

    def __repr__(self) -> str:
        return f"<AuditLog {self.audit_id} action={self.action}>"
