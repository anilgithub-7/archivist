"""Application settings.

Everything the app needs at runtime arrives through the environment, so the same
image runs in dev and prod with no code change. `.env.example` documents every
key; `.env` holds the real values and is never committed.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import computed_field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- app ---
    app_name: str = "archivist"
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173"

    # --- auth ---
    paseto_key: str = ""
    paseto_issuer: str = "archivist"
    paseto_key_id: str = "k1"
    access_token_ttl_minutes: int = 15
    refresh_token_ttl_days: int = 14

    # --- storage ---
    database_url: str = "sqlite:///./storage/archivist.db"
    upload_dir: str = "./storage/uploads"
    max_upload_mb: int = 50

    # --- async ---
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/1"
    celery_result_backend: str = "redis://localhost:6379/2"
    celery_task_always_eager: bool = False

    # --- vector store ---
    vector_backend: Literal["faiss", "qdrant"] = "faiss"
    faiss_index_dir: str = "./storage/faiss"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "archivist_chunks"

    # --- inference ---
    llm_backend: Literal["ollama", "vllm"] = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    chat_model: str = "qwen2.5vl:3b"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768
    llm_timeout_s: int = 180

    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_api_key: str = "not-needed-locally"
    vllm_chat_model: str = "Qwen/Qwen2.5-7B-Instruct"

    # --- retrieval ---
    chunk_tokens: int = 512
    chunk_overlap: int = 64
    retrieve_top_k: int = 40
    fusion_top_k: int = 12
    final_top_k: int = 6
    reranker: Literal["none", "lexical", "cross_encoder"] = "lexical"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    weight_dense: float = 1.0
    weight_bm25: float = 1.0
    weight_tfidf: float = 0.5

    # --- rate limits ---
    rate_limit_auth: str = "10/minute"
    rate_limit_chat: str = "30/minute"

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_fits(cls, v: int, info) -> int:
        tokens = info.data.get("chunk_tokens", 512)
        if v >= tokens:
            raise ValueError("chunk_overlap must be smaller than chunk_tokens")
        return v

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @computed_field  # type: ignore[prop-decorator]
    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def resolve(self, relative: str) -> Path:
        """Turn a config path into an absolute one, rooted at the backend dir."""
        p = Path(relative)
        return p if p.is_absolute() else (BACKEND_ROOT / p).resolve()


@lru_cache
def get_settings() -> Settings:
    return Settings()
