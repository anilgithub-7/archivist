"""vLLM provider -- the GPU path, speaking the OpenAI-compatible API.

Not the default: vLLM needs CUDA, so on a CPU-only machine Ollama is the only
one that runs. The code is here and complete so the switch is a config change.

    # start a server (on a CUDA box):
    #   pip install vllm
    #   vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000
    # then in .env:
    #   LLM_BACKEND=vllm
    #   VLLM_BASE_URL=http://localhost:8000/v1

Note on embeddings: vLLM serves one model per process, so a chat server will
not also embed. Either run a second vLLM process with an embedding model, or
leave EMBED via Ollama. `embed()` below raises a clear error rather than
silently returning nonsense.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx

from app.core.config import Settings
from app.llm.base import ChatTurn, LLMError


class VLLMProvider:
    name = "vllm"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base = settings.vllm_base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {settings.vllm_api_key}"}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.settings.llm_timeout_s, headers=self.headers)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """vLLM's /embeddings works only if the served model is an embedder."""
        if not texts:
            return []
        async with self._client() as client:
            try:
                resp = await client.post(
                    f"{self.base}/embeddings",
                    json={"model": self.settings.embed_model, "input": texts},
                )
                resp.raise_for_status()
            except httpx.HTTPStatusError as exc:
                raise LLMError(
                    "vLLM rejected the embedding request. A vLLM process serves one "
                    "model: if it is serving a chat model it cannot embed. Run a "
                    "second vLLM for the embedder, or keep embeddings on Ollama."
                ) from exc
            except httpx.HTTPError as exc:
                raise LLMError(f"vllm embed failed: {exc}") from exc

        data = sorted(resp.json()["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in data]

    async def chat(self, turns: list[ChatTurn], *, temperature: float = 0.2) -> str:
        async with self._client() as client:
            try:
                resp = await client.post(
                    f"{self.base}/chat/completions",
                    json={
                        "model": self.settings.vllm_chat_model,
                        "messages": [{"role": t.role, "content": t.content} for t in turns],
                        "temperature": temperature,
                        "stream": False,
                    },
                )
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                raise LLMError(f"vllm chat failed: {exc}") from exc
        return resp.json()["choices"][0]["message"]["content"]

    async def stream_chat(
        self, turns: list[ChatTurn], *, temperature: float = 0.2
    ) -> AsyncIterator[str]:
        payload = {
            "model": self.settings.vllm_chat_model,
            "messages": [{"role": t.role, "content": t.content} for t in turns],
            "temperature": temperature,
            "stream": True,
        }
        async with self._client() as client, client.stream(
            "POST", f"{self.base}/chat/completions", json=payload
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                body = line.removeprefix("data: ").strip()
                if body == "[DONE]":
                    break
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    continue
                delta = chunk["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta
