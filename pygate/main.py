"""FastAPI app factory, lifespan, middleware registration."""

from __future__ import annotations

from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from pygate import __version__
from pygate.config.gateway_config import load_gateway_config
from pygate.config.settings import get_settings
from pygate.middleware.auth_middleware import AuthMiddleware
from pygate.middleware.logging_middleware import LoggingMiddleware
from pygate.middleware.rate_limit_middleware import RateLimitMiddleware
from pygate.middleware.security_headers import SecurityHeadersMiddleware
from pygate.observability.logging import setup_logging

logger = structlog.get_logger("pygate.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown."""
    settings = get_settings()

    # Setup structured logging
    setup_logging(settings.LOG_LEVEL)

    # Load gateway config
    gateway_config = load_gateway_config(settings.GATEWAY_CONFIG_PATH)
    app.state.gateway_config = gateway_config

    # Initialize database pool
    from pygate.db.session import init_pool, close_pool

    db_session = await init_pool(
        settings.DATABASE_URL.get_secret_value(),
        pool_size=settings.DATABASE_POOL_SIZE,
        max_overflow=settings.DATABASE_MAX_OVERFLOW,
    )
    app.state.db_session = db_session

    # Initialize Redis
    redis = None
    try:
        import redis.asyncio as aioredis

        redis = aioredis.from_url(
            settings.REDIS_URL,
            max_connections=settings.REDIS_POOL_SIZE,
            decode_responses=True,
        )
        await redis.ping()
        logger.info("redis_connected", url=settings.REDIS_URL)
    except Exception as e:
        logger.warning("redis_connection_failed", error=str(e))
        redis = None
    app.state.redis = redis

    # Load model registry
    from pygate.router.model_registry import ModelRegistry

    model_registry = ModelRegistry()
    model_registry.load_from_config(gateway_config)
    app.state.model_registry = model_registry

    # Initialize load balancer
    from pygate.router.load_balancer import LoadBalancer

    load_balancer = LoadBalancer(model_registry, redis)
    app.state.load_balancer = load_balancer

    # Initialize guardrails
    guardrail_names = []
    guardrail_configs = {}
    for gc in gateway_config.guardrails:
        try:
            from pygate.guardrails.registry import init_guardrail

            config = {}
            if gc.litellm_params.pii_entities_config:
                config["pii_entities_config"] = gc.litellm_params.pii_entities_config
            if gc.litellm_params.blocked_patterns:
                config["blocked_patterns"] = gc.litellm_params.blocked_patterns

            init_guardrail(gc.litellm_params.guardrail, config)
            guardrail_names.append(gc.guardrail_name)
            guardrail_configs[gc.guardrail_name] = config
            logger.info("guardrail_loaded", name=gc.guardrail_name)
        except Exception as e:
            logger.warning("guardrail_load_failed", name=gc.guardrail_name, error=str(e))

    app.state.gateway_guardrail_names = guardrail_names
    app.state.guardrail_configs = guardrail_configs

    # Load price map
    from pygate.utils.model_prices import load_price_map

    load_price_map("model_prices.json")

    # Initialize tracing
    from pygate.observability.tracing import init_tracing

    init_tracing(endpoint=settings.OTEL_EXPORTER_OTLP_ENDPOINT)

    # Initialize Prometheus
    if settings.PROMETHEUS_ENABLED:
        try:
            from prometheus_fastapi_instrumentator import Instrumentator

            Instrumentator().instrument(app).expose(app)
            logger.info("prometheus_enabled")
        except ImportError:
            logger.warning("prometheus_fastapi_instrumentator not installed")

    # Register providers
    _import_providers()

    from pygate.providers.registry import list_providers

    logger.info(
        "pygate_started",
        version=__version__,
        providers=list_providers(),
        models=model_registry.list_models(),
        guardrails=guardrail_names,
    )

    yield

    # Shutdown
    if redis:
        await redis.close()
    await close_pool()
    logger.info("pygate_shutdown")


def _import_providers():
    """Import all provider modules to trigger registration."""
    import pygate.providers.openai.adapter  # noqa: F401
    import pygate.providers.anthropic.adapter  # noqa: F401
    import pygate.providers.bedrock.adapter  # noqa: F401
    import pygate.providers.gemini.adapter  # noqa: F401


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()

    app = FastAPI(
        title="PyGate AI Gateway",
        version=__version__,
        docs_url="/ui",
        redoc_url="/docs",
        lifespan=lifespan,
    )

    # Middleware (order matters — outermost runs first)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(LoggingMiddleware)
    app.add_middleware(RateLimitMiddleware)
    app.add_middleware(AuthMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Routers
    from pygate.api.health import router as health_router
    from pygate.api.v1.chat import router as chat_router
    from pygate.api.v1.embeddings import router as embeddings_router
    from pygate.api.v1.guardrails import router as guardrails_router
    from pygate.api.v1.keys import router as keys_router
    from pygate.api.v1.models import router as models_router
    from pygate.api.v1.spend import router as spend_router
    from pygate.api.v1.teams import router as teams_router
    from pygate.api.v1.users import router as users_router

    app.include_router(health_router)
    app.include_router(chat_router, prefix="/v1")
    app.include_router(embeddings_router, prefix="/v1")
    app.include_router(models_router, prefix="/v1")
    app.include_router(keys_router)
    app.include_router(users_router)
    app.include_router(teams_router)
    app.include_router(spend_router)
    app.include_router(guardrails_router)

    return app


app = create_app()
