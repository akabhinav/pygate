"""OpenTelemetry tracing setup."""

from __future__ import annotations

import structlog

logger = structlog.get_logger("pygate.tracing")

_tracer = None


def init_tracing(service_name: str = "pygate", endpoint: str | None = None) -> None:
    """Initialize OpenTelemetry tracing."""
    global _tracer

    if not endpoint:
        logger.info("OTEL endpoint not configured, tracing disabled")
        return

    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        resource = Resource.create({"service.name": service_name})
        provider = TracerProvider(resource=resource)
        exporter = OTLPSpanExporter(endpoint=endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        _tracer = trace.get_tracer("pygate")
        logger.info("OpenTelemetry tracing initialized", endpoint=endpoint)

    except ImportError:
        logger.warning("opentelemetry packages not installed, tracing disabled")


def get_tracer():
    """Get the configured tracer, or a no-op tracer."""
    global _tracer
    if _tracer is None:
        try:
            from opentelemetry import trace
            _tracer = trace.get_tracer("pygate")
        except ImportError:
            return None
    return _tracer


def trace_llm_call(model: str, provider: str, input_tokens: int, output_tokens: int, latency_ms: float):
    """Record an LLM call as an OpenTelemetry span."""
    tracer = get_tracer()
    if tracer is None:
        return

    with tracer.start_as_current_span("llm.call") as span:
        span.set_attribute("llm.model", model)
        span.set_attribute("llm.provider", provider)
        span.set_attribute("llm.input_tokens", input_tokens)
        span.set_attribute("llm.output_tokens", output_tokens)
        span.set_attribute("llm.latency_ms", latency_ms)
