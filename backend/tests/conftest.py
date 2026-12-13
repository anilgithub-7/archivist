"""Shared fixtures.

Tests run against SQLite in a temp directory with a fake embedding provider, so
the suite needs no Postgres, no Redis and no Ollama. Anything that genuinely
requires a model is marked `llm` and skipped unless `ARCHIVIST_TEST_LLM=1`.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from pathlib import Path

import pytest

# Must be set before app.core.config is imported anywhere: Settings reads the
# environment at construction and get_settings() caches the result.
os.environ.setdefault("PASETO_KEY", "")
os.environ.setdefault("ENV", "test")
os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")


@pytest.fixture(scope="session", autouse=True)
def _test_env(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Point storage and the database at a throwaway directory."""
    import base64

    root = tmp_path_factory.mktemp("archivist")

    os.environ["PASETO_KEY"] = base64.urlsafe_b64encode(os.urandom(32)).decode()
    os.environ["PASETO_KEY_ID"] = "test-key"
    os.environ["DATABASE_URL"] = f"sqlite:///{(root / 'test.db').as_posix()}"
    os.environ["UPLOAD_DIR"] = str(root / "uploads")
    os.environ["VECTOR_BACKEND"] = "faiss"
    os.environ["FAISS_INDEX_DIR"] = str(root / "faiss")
    # 64 instead of 768: FakeProvider's vectors are cheap to build and the
    # index dim has to agree with them or upsert refuses the batch.
    os.environ["EMBED_DIM"] = str(FakeProvider.dim)

    from app.core.config import get_settings

    get_settings.cache_clear()


@pytest.fixture
def settings():
    from app.core.config import get_settings

    return get_settings()


@pytest.fixture
def db() -> Iterator:
    """A session on a schema created fresh for this test, then dropped."""
    # Importing the models is what populates Base.metadata. Without this,
    # create_all() silently creates nothing and the first test in a module
    # fails with "no such table" while later ones pass, because by then some
    # other fixture has imported the app.
    import app.models  # noqa: F401
    from app.db.base import Base
    from app.db.session import SessionLocal, engine

    Base.metadata.create_all(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()
        Base.metadata.drop_all(bind=engine)


class FakeProvider:
    """Deterministic embeddings: no model, but still a real geometry.

    Vectors are built from a hash of the text so identical text embeds
    identically and different text does not collide. That is enough to test
    indexing, filtering, deletion and idempotency -- it is not enough to test
    whether retrieval is *good*, which is what the `llm` tests are for.
    """

    dim = 64

    def __init__(self) -> None:
        self.embed_calls = 0
        self.prompts: list = []
        self.reply = "A fake answer [1]."

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.embed_calls += 1
        out = []
        for t in texts:
            h = hashlib.sha256(t.lower().encode()).digest()
            vec = [(h[i % len(h)] - 128) / 128.0 for i in range(self.dim)]
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out

    async def chat(self, turns, **_: object) -> str:
        self.prompts.append(turns)
        return self.reply

    async def generate(self, prompt: str, **_: object) -> str:
        return self.reply


@pytest.fixture
def provider() -> FakeProvider:
    return FakeProvider()


@pytest.fixture
def store(tmp_path: Path):
    """A FAISS store writing its per-notebook index files under tmp_path."""
    from app.core.config import Settings
    from app.retrieval.faiss_store import FaissStore

    return FaissStore(
        Settings(faiss_index_dir=str(tmp_path / "faiss"), embed_dim=FakeProvider.dim)
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "llm: needs a live Ollama; set ARCHIVIST_TEST_LLM=1")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("ARCHIVIST_TEST_LLM") == "1":
        return
    skip = pytest.mark.skip(reason="needs Ollama; set ARCHIVIST_TEST_LLM=1")
    for item in items:
        if "llm" in item.keywords:
            item.add_marker(skip)
