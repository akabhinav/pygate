from __future__ import annotations

import logging
from typing import Any, Callable, Type

from pygate.guardrails.base import Guardrail

logger = logging.getLogger(__name__)

_registry: dict[str, type[Guardrail]] = {}
_instances: dict[str, Guardrail] = {}


def register_guardrail(name: str) -> Callable[[type[Guardrail]], type[Guardrail]]:
    """Class decorator that registers a guardrail implementation under *name*.

    Usage::

        @register_guardrail("my_guardrail")
        class MyGuardrail(Guardrail):
            ...
    """

    def decorator(cls: type[Guardrail]) -> type[Guardrail]:
        _registry[name] = cls
        cls.guardrail_name = name
        logger.debug("Registered guardrail: %s -> %s", name, cls.__qualname__)
        return cls

    return decorator


def get_guardrail(name: str) -> Guardrail:
    """Return a cached guardrail instance, or create one with default config.

    Raises ``KeyError`` if the guardrail has not been registered.
    """
    if name in _instances:
        return _instances[name]

    if name not in _registry:
        raise KeyError(f"Guardrail '{name}' is not registered")

    instance = _registry[name](config={})
    _instances[name] = instance
    return instance


def has_guardrail(name: str) -> bool:
    """Return whether a guardrail with *name* has been registered."""
    return name in _registry


def list_guardrails() -> list[str]:
    """Return sorted list of all registered guardrail names."""
    return sorted(_registry.keys())


def init_guardrail(name: str, config: dict[str, Any]) -> Guardrail:
    """Instantiate a guardrail with *config*, cache it, and return the instance.

    If an instance for *name* already exists it is replaced with a freshly
    constructed one using the supplied *config*.

    Raises ``KeyError`` if the guardrail has not been registered.
    """
    if name not in _registry:
        raise KeyError(f"Guardrail '{name}' is not registered")

    instance = _registry[name](config=config)
    _instances[name] = instance
    return instance
