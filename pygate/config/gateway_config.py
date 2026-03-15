"""YAML config loader for model_list, guardrails, routing."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LiteLLMParams:
    model: str
    api_key: str | None = None
    api_base: str | None = None
    timeout: int = 600
    aws_region_name: str | None = None

    def resolve_api_key(self) -> str | None:
        if self.api_key and self.api_key.startswith("os.environ/"):
            env_var = self.api_key.split("/", 1)[1]
            return os.environ.get(env_var)
        return self.api_key


@dataclass
class ModelConfig:
    model_name: str
    litellm_params: LiteLLMParams
    guardrails: list[str] = field(default_factory=list)


@dataclass
class RouterSettings:
    routing_strategy: str = "least-latency"
    num_retries: int = 3
    retry_after: int = 5
    fallback_models: dict[str, list[str]] = field(default_factory=dict)
    timeout: int = 600
    cooldown_time: int = 5


@dataclass
class GuardrailLiteLLMParams:
    guardrail: str
    mode: str = "pre_call"
    pii_entities_config: dict[str, str] | None = None
    blocked_patterns: list[str] | None = None


@dataclass
class GuardrailConfig:
    guardrail_name: str
    litellm_params: GuardrailLiteLLMParams


@dataclass
class GeneralSettings:
    master_key: str | None = None
    database_url: str | None = None
    store_model_in_db: bool = False
    max_parallel_requests: int = 1000
    infer_model_from_requests: bool = True


@dataclass
class GatewayConfig:
    model_list: list[ModelConfig] = field(default_factory=list)
    router_settings: RouterSettings = field(default_factory=RouterSettings)
    guardrails: list[GuardrailConfig] = field(default_factory=list)
    general_settings: GeneralSettings = field(default_factory=GeneralSettings)


def _resolve_env_value(value: str) -> str | None:
    if isinstance(value, str) and value.startswith("os.environ/"):
        env_var = value.split("/", 1)[1]
        return os.environ.get(env_var)
    return value


def _parse_litellm_params(data: dict[str, Any]) -> LiteLLMParams:
    return LiteLLMParams(
        model=data["model"],
        api_key=data.get("api_key"),
        api_base=data.get("api_base"),
        timeout=data.get("timeout", 600),
        aws_region_name=data.get("aws_region_name"),
    )


def _parse_guardrail_params(data: dict[str, Any]) -> GuardrailLiteLLMParams:
    return GuardrailLiteLLMParams(
        guardrail=data["guardrail"],
        mode=data.get("mode", "pre_call"),
        pii_entities_config=data.get("pii_entities_config"),
        blocked_patterns=data.get("blocked_patterns"),
    )


def load_gateway_config(config_path: str | Path) -> GatewayConfig:
    path = Path(config_path)
    if not path.exists():
        return GatewayConfig()

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    model_list = []
    for entry in raw.get("model_list", []):
        model_list.append(
            ModelConfig(
                model_name=entry["model_name"],
                litellm_params=_parse_litellm_params(entry["litellm_params"]),
                guardrails=entry.get("guardrails", []),
            )
        )

    router_raw = raw.get("router_settings", {})
    router_settings = RouterSettings(
        routing_strategy=router_raw.get("routing_strategy", "least-latency"),
        num_retries=router_raw.get("num_retries", 3),
        retry_after=router_raw.get("retry_after", 5),
        fallback_models=router_raw.get("fallback_models", {}),
        timeout=router_raw.get("timeout", 600),
        cooldown_time=router_raw.get("cooldown_time", 5),
    )

    guardrails = []
    for entry in raw.get("guardrails", []):
        guardrails.append(
            GuardrailConfig(
                guardrail_name=entry["guardrail_name"],
                litellm_params=_parse_guardrail_params(entry["litellm_params"]),
            )
        )

    general_raw = raw.get("general_settings", {})
    general_settings = GeneralSettings(
        master_key=_resolve_env_value(general_raw.get("master_key", "")),
        database_url=_resolve_env_value(general_raw.get("database_url", "")),
        store_model_in_db=general_raw.get("store_model_in_db", False),
        max_parallel_requests=general_raw.get("max_parallel_requests", 1000),
        infer_model_from_requests=general_raw.get("infer_model_from_requests", True),
    )

    return GatewayConfig(
        model_list=model_list,
        router_settings=router_settings,
        guardrails=guardrails,
        general_settings=general_settings,
    )
