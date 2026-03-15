"""Tests for load balancer."""
import pytest

from pygate.router.load_balancer import (
    LoadBalancer,
    NoHealthyDeploymentError,
    RoutingStrategy,
)
from pygate.router.model_registry import ModelDeployment, ModelRegistry


@pytest.fixture
def registry_with_deployments():
    registry = ModelRegistry()
    d1 = ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        latency_ema=0.5,
        is_healthy=True,
    )
    d2 = ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        latency_ema=1.5,
        is_healthy=True,
    )
    d3 = ModelDeployment(
        model_name="gpt-4o",
        provider="openai",
        provider_model="gpt-4o",
        latency_ema=2.0,
        is_healthy=False,  # unhealthy
    )
    registry.register(d1)
    registry.register(d2)
    registry.register(d3)
    return registry, d1, d2, d3


class TestSelectDeployment:
    @pytest.mark.asyncio
    async def test_least_latency_selects_lowest(self, registry_with_deployments):
        registry, d1, d2, d3 = registry_with_deployments
        lb = LoadBalancer(registry)
        selected = await lb.select_deployment("gpt-4o", RoutingStrategy.LEAST_LATENCY)
        assert selected is d1  # lowest latency_ema=0.5

    @pytest.mark.asyncio
    async def test_round_robin_alternates(self, registry_with_deployments):
        registry, d1, d2, d3 = registry_with_deployments
        lb = LoadBalancer(registry)
        first = await lb.select_deployment("gpt-4o", RoutingStrategy.ROUND_ROBIN)
        second = await lb.select_deployment("gpt-4o", RoutingStrategy.ROUND_ROBIN)
        # Should alternate between d1 and d2 (d3 is unhealthy)
        healthy = [d1, d2]
        assert first in healthy
        assert second in healthy
        assert first is not second

    @pytest.mark.asyncio
    async def test_random_selects_only_healthy(self, registry_with_deployments):
        registry, d1, d2, d3 = registry_with_deployments
        lb = LoadBalancer(registry)
        selections = []
        for _ in range(20):
            selected = await lb.select_deployment("gpt-4o", RoutingStrategy.RANDOM)
            selections.append(selected)
        # Should never select d3 (unhealthy)
        for s in selections:
            assert s is not d3
            assert s is d1 or s is d2

    @pytest.mark.asyncio
    async def test_weighted_returns_healthy(self, registry_with_deployments):
        registry, d1, d2, d3 = registry_with_deployments
        lb = LoadBalancer(registry)
        selected = await lb.select_deployment("gpt-4o", RoutingStrategy.WEIGHTED)
        assert selected is d1 or selected is d2

    @pytest.mark.asyncio
    async def test_no_healthy_deployment_raises(self):
        registry = ModelRegistry()
        d = ModelDeployment(
            model_name="dead-model",
            provider="openai",
            provider_model="gpt-4o",
            is_healthy=False,
        )
        registry.register(d)
        lb = LoadBalancer(registry)
        with pytest.raises(NoHealthyDeploymentError) as exc_info:
            await lb.select_deployment("dead-model")
        assert "dead-model" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_no_deployments_raises(self):
        registry = ModelRegistry()
        lb = LoadBalancer(registry)
        with pytest.raises(NoHealthyDeploymentError):
            await lb.select_deployment("nonexistent-model")


class TestRecordLatency:
    def test_updates_ema(self, registry_with_deployments):
        registry, d1, _, _ = registry_with_deployments
        lb = LoadBalancer(registry)
        initial_ema = d1.latency_ema  # 0.5
        lb.record_latency(d1, 2.0)
        # EMA formula: alpha=0.3 -> 0.3*2.0 + 0.7*0.5 = 0.95
        expected = 0.3 * 2.0 + 0.7 * initial_ema
        assert abs(d1.latency_ema - expected) < 1e-9

    def test_multiple_updates_converge(self, registry_with_deployments):
        registry, d1, _, _ = registry_with_deployments
        lb = LoadBalancer(registry)
        for _ in range(50):
            lb.record_latency(d1, 1.0)
        # After many updates with constant latency=1.0, EMA should converge near 1.0
        assert abs(d1.latency_ema - 1.0) < 0.05


class TestMarkUnhealthy:
    def test_marks_deployment_unhealthy(self, registry_with_deployments):
        registry, d1, _, _ = registry_with_deployments
        lb = LoadBalancer(registry)
        assert d1.is_healthy is True
        lb.mark_unhealthy(d1)
        assert d1.is_healthy is False
        assert d1.error_count == 1

    def test_error_count_increments(self, registry_with_deployments):
        registry, d1, _, _ = registry_with_deployments
        lb = LoadBalancer(registry)
        lb.mark_unhealthy(d1)
        lb.mark_unhealthy(d1)
        assert d1.error_count == 2
