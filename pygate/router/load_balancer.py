from __future__ import annotations

import asyncio
import random
from enum import Enum
from typing import Any

from pygate.router.model_registry import ModelDeployment, ModelRegistry


class RoutingStrategy(str, Enum):
    ROUND_ROBIN = "round-robin"
    LEAST_LATENCY = "least-latency"
    WEIGHTED = "weighted"
    RANDOM = "random"


class NoHealthyDeploymentError(Exception):
    """Raised when no healthy deployment is available for a model."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        super().__init__(f"No healthy deployment available for model '{model_name}'")


class LoadBalancer:
    """Selects a deployment for a given model based on the routing strategy."""

    def __init__(self, registry: ModelRegistry, redis: Any | None = None) -> None:
        self._registry = registry
        self._redis = redis
        self._rr_counters: dict[str, int] = {}
        self._lock = asyncio.Lock()

    async def select_deployment(
        self,
        model_name: str,
        strategy: RoutingStrategy = RoutingStrategy.LEAST_LATENCY,
    ) -> ModelDeployment:
        candidates = [
            d for d in self._registry.get_deployments(model_name) if d.is_healthy
        ]

        if not candidates:
            raise NoHealthyDeploymentError(model_name)

        if strategy == RoutingStrategy.LEAST_LATENCY:
            return self._select_least_latency(candidates)
        elif strategy == RoutingStrategy.WEIGHTED:
            return self._select_weighted(candidates)
        elif strategy == RoutingStrategy.ROUND_ROBIN:
            return await self._select_round_robin(model_name, candidates)
        elif strategy == RoutingStrategy.RANDOM:
            return self._select_random(candidates)
        else:
            return self._select_least_latency(candidates)

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _select_least_latency(candidates: list[ModelDeployment]) -> ModelDeployment:
        return min(candidates, key=lambda d: d.latency_ema)

    @staticmethod
    def _select_weighted(candidates: list[ModelDeployment]) -> ModelDeployment:
        weights = [d.weight for d in candidates]
        return random.choices(candidates, weights=weights, k=1)[0]

    async def _select_round_robin(
        self, model_name: str, candidates: list[ModelDeployment]
    ) -> ModelDeployment:
        if self._redis is not None:
            return await self._select_round_robin_redis(model_name, candidates)
        return await self._select_round_robin_local(model_name, candidates)

    async def _select_round_robin_redis(
        self, model_name: str, candidates: list[ModelDeployment]
    ) -> ModelDeployment:
        key = f"pygate:rr:{model_name}"
        idx = await self._redis.incr(key)
        return candidates[idx % len(candidates)]

    async def _select_round_robin_local(
        self, model_name: str, candidates: list[ModelDeployment]
    ) -> ModelDeployment:
        async with self._lock:
            counter = self._rr_counters.get(model_name, 0)
            selected = candidates[counter % len(candidates)]
            self._rr_counters[model_name] = counter + 1
            return selected

    @staticmethod
    def _select_random(candidates: list[ModelDeployment]) -> ModelDeployment:
        return random.choice(candidates)

    # ------------------------------------------------------------------
    # Health & latency tracking
    # ------------------------------------------------------------------

    def record_latency(self, deployment: ModelDeployment, latency_s: float) -> None:
        alpha = 0.3
        deployment.latency_ema = alpha * latency_s + (1 - alpha) * deployment.latency_ema

    def mark_unhealthy(
        self, deployment: ModelDeployment, cooldown_s: int = 5
    ) -> None:
        deployment.is_healthy = False
        deployment.error_count += 1
        asyncio.get_event_loop().call_later(
            cooldown_s, self._schedule_recover, deployment, cooldown_s
        )

    def _schedule_recover(
        self, deployment: ModelDeployment, cooldown_s: int
    ) -> None:
        asyncio.ensure_future(self._recover(deployment, cooldown_s))

    @staticmethod
    async def _recover(deployment: ModelDeployment, cooldown_s: int) -> None:
        await asyncio.sleep(cooldown_s)
        deployment.is_healthy = True
