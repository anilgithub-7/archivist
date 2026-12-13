"""Dependency providers for the retrieval stack.

Cached per process: a vector store holds file handles or an HTTP pool, and a
cross-encoder reranker costs seconds to load. Building them per request would
dominate latency.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from app.core.config import Settings, get_settings
from app.llm.base import LLMProvider, get_provider
from app.retrieval.base import VectorStore, get_vector_store
from app.retrieval.rerank import Reranker, get_reranker


@lru_cache
def _provider(_key: str) -> LLMProvider:
    return get_provider(get_settings())


@lru_cache
def _store(_key: str) -> VectorStore:
    return get_vector_store(get_settings())


@lru_cache
def _reranker(_key: str) -> Reranker:
    return get_reranker(get_settings())


def llm_provider(settings: Annotated[Settings, Depends(get_settings)]) -> LLMProvider:
    return _provider(settings.llm_backend)


def vector_store(settings: Annotated[Settings, Depends(get_settings)]) -> VectorStore:
    return _store(f"{settings.vector_backend}:{settings.embed_dim}")


def reranker(settings: Annotated[Settings, Depends(get_settings)]) -> Reranker:
    return _reranker(settings.reranker)


LLMDep = Annotated[LLMProvider, Depends(llm_provider)]
StoreDep = Annotated[VectorStore, Depends(vector_store)]
RerankerDep = Annotated[Reranker, Depends(reranker)]
