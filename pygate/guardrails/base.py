from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

class GuardrailAction(str, Enum):
    PASS = "pass"
    BLOCK = "block"
    MASK = "mask"
    FLAG = "flag"
    MODIFY = "modify"

@dataclass
class GuardrailResult:
    action: GuardrailAction
    modified_content: str | None = None
    reason: str | None = None
    metadata: dict = field(default_factory=dict)
    latency_ms: float = 0.0

class Guardrail(ABC):
    guardrail_name: str
    supported_modes: list[Literal["pre_call", "during_call", "post_call"]]

    @abstractmethod
    async def check_input(self, messages: list[dict], config: dict | None = None) -> GuardrailResult:
        ...

    @abstractmethod
    async def check_output(self, response_text: str, messages: list[dict], config: dict | None = None) -> GuardrailResult:
        ...
