"""Inference provider interface.

Two implementations: Ollama (default, local) and vLLM (OpenAI-compatible, for
when you have a GPU). Everything above this file is written against the
protocol, so switching is an env change -- LLM_BACKEND=vllm -- not a rewrite.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class ChatTurn:
    role: str      # system | user | assistant
    content: str


class LLMError(RuntimeError):
    """Inference backend unreachable or returned something unusable."""


@runtime_checkable
class LLMProvider(Protocol):
    name: str

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch. Must return one vector per input, in order."""
        ...

    async def chat(self, turns: list[ChatTurn], *, temperature: float = 0.2) -> str:
        """Single-shot completion."""
        ...

    def stream_chat(
        self, turns: list[ChatTurn], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        """Token stream, for the UI to render as it arrives."""
        ...


def get_provider(settings=None) -> LLMProvider:
    """Factory chosen by LLM_BACKEND."""
    from app.core.config import get_settings

    settings = settings or get_settings()

    if settings.llm_backend == "ollama":
        from app.llm.ollama import OllamaProvider

        return OllamaProvider(settings)

    if settings.llm_backend == "vllm":
        from app.llm.vllm import VLLMProvider

        return VLLMProvider(settings)

    raise LLMError(f"unknown LLM_BACKEND: {settings.llm_backend}")
