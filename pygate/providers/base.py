from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncIterator, Any


class ProviderAdapter(ABC):
    """Abstract base class for all LLM provider adapters.

    Every provider (OpenAI, Anthropic, Bedrock, Gemini, etc.) must subclass
    this adapter and implement all abstract methods.  The gateway normalises
    every request to the OpenAI chat-completion format; adapters are
    responsible for translating to/from their provider's native API.
    """

    provider_name: str
    supported_models: list[str]

    # ------------------------------------------------------------------
    # Chat completions
    # ------------------------------------------------------------------

    @abstractmethod
    async def chat_completion(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> dict:
        """Non-streaming chat completion.

        Parameters
        ----------
        request:
            OpenAI-format request body (messages, model, temperature, ...).
        api_key:
            Provider-specific API key / credential.

        Returns
        -------
        dict
            OpenAI-format ChatCompletion response.
        """

    @abstractmethod
    async def chat_completion_stream(
        self, request: dict, api_key: str, **kwargs: Any
    ) -> AsyncIterator[str]:
        """Streaming chat completion.

        Yields raw SSE lines in the form ``data: {...}\\n\\n``.
        The final yielded value must be ``data: [DONE]\\n\\n``.
        """
        # Make the method an async generator so subclasses can ``yield``.
        yield ""  # pragma: no cover
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Embeddings
    # ------------------------------------------------------------------

    @abstractmethod
    async def embedding(self, request: dict, api_key: str) -> dict:
        """Create text embeddings.

        Parameters
        ----------
        request:
            OpenAI-format embedding request.
        api_key:
            Provider-specific API key / credential.

        Returns
        -------
        dict
            OpenAI-format embedding response.
        """

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------

    @abstractmethod
    def estimate_tokens(self, messages: list[dict]) -> int:
        """Return a rough pre-call token estimate for *messages*.

        A simple heuristic (~4 chars per token) is acceptable.
        """

    @abstractmethod
    def get_model_info(self, model: str) -> dict:
        """Return metadata for *model*.

        Expected keys: ``context_window``, ``max_output``, ``modalities``.
        """
