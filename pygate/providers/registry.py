from __future__ import annotations

from typing import Type

from pygate.providers.base import ProviderAdapter


class ProviderNotFoundError(Exception):
    """Raised when a requested provider is not in the registry."""

    def __init__(self, name: str) -> None:
        registered = ", ".join(sorted(_registry)) or "(none)"
        super().__init__(
            f"Provider '{name}' is not registered. "
            f"Available providers: {registered}"
        )
        self.provider_name = name


# ---------------------------------------------------------------------------
# Internal registry
# ---------------------------------------------------------------------------

_registry: dict[str, Type[ProviderAdapter]] = {}


def register_provider(name: str):
    """Class decorator that registers a :class:`ProviderAdapter` subclass.

    Usage::

        @register_provider("openai")
        class OpenAIAdapter(ProviderAdapter):
            ...
    """

    def decorator(cls: Type[ProviderAdapter]) -> Type[ProviderAdapter]:
        if not issubclass(cls, ProviderAdapter):
            raise TypeError(
                f"{cls.__name__} must be a subclass of ProviderAdapter"
            )
        _registry[name] = cls
        return cls

    return decorator


def get_provider(name: str) -> ProviderAdapter:
    """Look up *name* in the registry and return a new adapter instance.

    Raises :class:`ProviderNotFoundError` if the name is unknown.
    """
    cls = _registry.get(name)
    if cls is None:
        raise ProviderNotFoundError(name)
    return cls()


def list_providers() -> list[str]:
    """Return the sorted list of registered provider names."""
    return sorted(_registry)
