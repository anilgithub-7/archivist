"""Ollama provider -- the default, and what runs on a laptop with no GPU."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from app.core.config import Settings
from app.core.logging import get_logger
from app.llm.base import ChatTurn, LLMError

log = get_logger("llm.ollama")


class OllamaProvider:
    name = "ollama"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base = settings.ollama_base_url.rstrip("/")

    def _client(self, timeout: float | None = None) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout or self.settings.llm_timeout_s)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch.

        Ollama's /api/embed takes a list and returns them in order. Falls back to
        the older single-prompt /api/embeddings endpoint if the daemon predates
        batch support, so this works across versions.
        """
        if not texts:
            return []

        async with self._client() as client:
            try:
                resp = await client.post(
                    f"{self.base}/api/embed",
                    json={"model": self.settings.embed_model, "input": texts},
                )
                if resp.status_code == 404:
                    return await self._embed_one_by_one(client, texts)
                resp.raise_for_status()
                vectors = resp.json().get("embeddings")
            except httpx.HTTPError as exc:
                raise LLMError(f"ollama embed failed: {exc}") from exc

        if not vectors or len(vectors) != len(texts):
            raise LLMError(
                f"expected {len(texts)} embeddings, got {len(vectors) if vectors else 0}"
            )
        self._check_dim(len(vectors[0]))
        return vectors

    async def _embed_one_by_one(
        self, client: httpx.AsyncClient, texts: list[str]
    ) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            resp = await client.post(
                f"{self.base}/api/embeddings",
                json={"model": self.settings.embed_model, "prompt": text},
            )
            resp.raise_for_status()
            vec = resp.json().get("embedding")
            if not vec:
                raise LLMError("ollama returned an empty embedding")
            out.append(vec)
        self._check_dim(len(out[0]))
        return out

    def _check_dim(self, got: int) -> None:
        want = self.settings.embed_dim
        if got != want:
            raise LLMError(
                f"embedding dimension mismatch: model returned {got}, EMBED_DIM={want}. "
                f"Set EMBED_DIM={got} and rebuild the index -- a vector store "
                f"cannot mix dimensions."
            )

    async def chat(self, turns: list[ChatTurn], *, temperature: float = 0.2) -> str:
        payload = {
            "model": self.settings.chat_model,
            "messages": [{"role": t.role, "content": t.content} for t in turns],
            "stream": False,
            "options": {"temperature": temperature},
        }
        async with self._client() as client:
            try:
                resp = await client.post(f"{self.base}/api/chat", json=payload)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMError(f"ollama chat failed: {exc}") from exc
        return (resp.json().get("message") or {}).get("content", "")

    async def stream_chat(
        self, turns: list[ChatTurn], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.settings.chat_model,
            "messages": [{"role": t.role, "content": t.content} for t in turns],
            "stream": True,
            "options": {"temperature": temperature},
        }
        async with (
            self._client() as client,
            client.stream("POST", f"{self.base}/api/chat", json=payload) as resp,
        ):
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                piece = (chunk.get("message") or {}).get("content")
                if piece:
                    yield piece
                if chunk.get("done"):
                    break
