"""Pydantic BaseSettings — all environment variables."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Core
    PYGATE_MASTER_KEY: SecretStr
    PYGATE_SALT_KEY: SecretStr
    PYGATE_ENV: Literal["dev", "staging", "prod"] = "dev"

    # Database
    DATABASE_URL: SecretStr = SecretStr("postgresql+asyncpg://pygate:pygate@localhost:5432/pygate")
    DATABASE_POOL_SIZE: int = 20
    DATABASE_MAX_OVERFLOW: int = 10

    # Redis
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_POOL_SIZE: int = 50

    # Gateway
    GATEWAY_CONFIG_PATH: str = "config/gateway_config.yaml"
    DEFAULT_MODEL_TIMEOUT_SECONDS: int = 600
    MAX_RETRIES: int = 3
    FALLBACK_ENABLED: bool = True

    # Rate limiting defaults
    DEFAULT_RPM_LIMIT: int = 100
    DEFAULT_TPM_LIMIT: int = 1_000_000

    # Security
    JWT_SECRET_KEY: SecretStr | None = None
    ALLOWED_ORIGINS: list[str] = ["*"]
    API_KEY_HASH_ROUNDS: int = 1

    # Observability
    OTEL_EXPORTER_OTLP_ENDPOINT: str | None = None
    PROMETHEUS_ENABLED: bool = True
    LOG_LEVEL: str = "INFO"

    # Provider credentials
    OPENAI_API_KEY: SecretStr | None = None
    ANTHROPIC_API_KEY: SecretStr | None = None
    AWS_ACCESS_KEY_ID: SecretStr | None = None
    AWS_SECRET_ACCESS_KEY: SecretStr | None = None
    AWS_REGION: str = "us-east-1"
    GOOGLE_API_KEY: SecretStr | None = None

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
