"""Prometheus counters and histograms."""

from __future__ import annotations

try:
    from prometheus_client import Counter, Histogram

    REQUESTS_TOTAL = Counter(
        "pygate_requests_total",
        "Total requests",
        ["model", "provider", "status"],
    )
    REQUEST_LATENCY = Histogram(
        "pygate_request_duration_seconds",
        "Request latency",
        ["model", "provider"],
        buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0),
    )
    TOKENS_USED = Counter(
        "pygate_tokens_total",
        "Total tokens",
        ["model", "provider", "type"],
    )
    SPEND_TOTAL = Counter(
        "pygate_spend_dollars_total",
        "Total spend in dollars",
        ["model", "provider", "team"],
    )
    GUARDRAIL_TRIGGERS = Counter(
        "pygate_guardrail_triggers_total",
        "Guardrail triggers",
        ["guardrail", "action"],
    )
    RATE_LIMIT_HITS = Counter(
        "pygate_rate_limit_hits_total",
        "Rate limit hits",
        ["key_id"],
    )
    PROVIDER_ERRORS = Counter(
        "pygate_provider_errors_total",
        "Provider errors",
        ["provider", "error_type"],
    )
    ACTIVE_REQUESTS = Counter(
        "pygate_active_requests",
        "Currently active requests",
        ["model"],
    )

    _prometheus_available = True
except ImportError:
    _prometheus_available = False


def record_request(model: str, provider: str, status: str) -> None:
    if _prometheus_available:
        REQUESTS_TOTAL.labels(model=model, provider=provider, status=status).inc()


def record_latency(model: str, provider: str, latency_s: float) -> None:
    if _prometheus_available:
        REQUEST_LATENCY.labels(model=model, provider=provider).observe(latency_s)


def record_tokens(model: str, provider: str, input_tokens: int, output_tokens: int) -> None:
    if _prometheus_available:
        TOKENS_USED.labels(model=model, provider=provider, type="input").inc(input_tokens)
        TOKENS_USED.labels(model=model, provider=provider, type="output").inc(output_tokens)


def record_spend(model: str, provider: str, team: str, spend: float) -> None:
    if _prometheus_available:
        SPEND_TOTAL.labels(model=model, provider=provider, team=team or "none").inc(spend)


def record_guardrail_trigger(guardrail: str, action: str) -> None:
    if _prometheus_available:
        GUARDRAIL_TRIGGERS.labels(guardrail=guardrail, action=action).inc()


def record_rate_limit_hit(key_id: str) -> None:
    if _prometheus_available:
        RATE_LIMIT_HITS.labels(key_id=key_id[:8]).inc()
