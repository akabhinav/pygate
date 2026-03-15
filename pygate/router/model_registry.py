from __future__ import annotations
import uuid
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class ModelDeployment:
    model_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    model_name: str = ""          # alias clients use
    provider: str = ""            # "openai", "anthropic", "bedrock", "gemini"
    provider_model: str = ""      # e.g. "gpt-4o"
    api_key_env: str = ""         # env var name or resolved key
    api_base: str | None = None
    weight: int = 1
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    timeout: int = 600
    is_healthy: bool = True
    latency_ema: float = 1.0
    error_count: int = 0
    last_error_at: datetime | None = None
    guardrails: list[str] = field(default_factory=list)
    aws_region: str = "us-east-1"

class ModelRegistry:
    def __init__(self):
        self._deployments: dict[str, list[ModelDeployment]] = {}

    def register(self, deployment: ModelDeployment):
        if deployment.model_name not in self._deployments:
            self._deployments[deployment.model_name] = []
        self._deployments[deployment.model_name].append(deployment)

    def get_deployments(self, model_name: str) -> list[ModelDeployment]:
        return self._deployments.get(model_name, [])

    def get_first(self, model_name: str) -> ModelDeployment | None:
        deployments = self.get_deployments(model_name)
        return deployments[0] if deployments else None

    def list_models(self) -> list[str]:
        return list(self._deployments.keys())

    def load_from_config(self, gateway_config):
        """Load from GatewayConfig dataclass."""
        import os
        for model_cfg in gateway_config.model_list:
            params = model_cfg.litellm_params
            # Parse provider/model from the model string like "openai/gpt-4o"
            parts = params.model.split("/", 1)
            provider = parts[0] if len(parts) > 1 else "openai"
            provider_model = parts[1] if len(parts) > 1 else parts[0]

            api_key = params.resolve_api_key() or ""

            deployment = ModelDeployment(
                model_name=model_cfg.model_name,
                provider=provider,
                provider_model=provider_model,
                api_key_env=api_key,
                timeout=params.timeout,
                guardrails=model_cfg.guardrails,
                aws_region=params.aws_region_name or "us-east-1",
            )
            self.register(deployment)
