"""ASGI entrypoint.

Run it:  uvicorn app.main:app --reload
Docs:    http://localhost:8000/docs   (OpenAPI at /openapi.json)
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.responses import Response

from app.api.v1.router import api_router
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger, new_request_id

settings = get_settings()
configure_logging(settings.log_level)
log = get_logger()

REQUESTS = Counter(
    "archivist_http_requests_total", "HTTP requests", ["method", "path", "status"]
)
LATENCY = Histogram(
    "archivist_http_request_seconds",
    "Request latency",
    ["method", "path"],
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 30),
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Dev convenience: create tables if they are absent so a fresh clone runs
    # immediately. Production uses `alembic upgrade head` instead.
    if settings.env == "dev":
        import app.models  # noqa: F401  -- registers every table
        from app.db.base import Base
        from app.db.session import engine

        Base.metadata.create_all(bind=engine)

    settings.resolve(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    log.info("startup", env=settings.env, llm=settings.llm_backend,
             vectors=settings.vector_backend)
    yield
    log.info("shutdown")


app = FastAPI(
    title="archivist",
    version="0.1.0",
    summary="Local-first document intelligence with hybrid retrieval",
    description=(
        "Upload documents into a notebook, then ask questions and get answers "
        "with citations back to the exact passages. Everything -- parsing, "
        "embedding, retrieval and generation -- runs on your own machine.\n\n"
        "**Auth:** `Authorization: Bearer <paseto>` for users, "
        "`X-API-Key: ark_...` for automation."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def observe(request: Request, call_next):
    rid = new_request_id()
    started = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        log.exception("unhandled", method=request.method, path=request.url.path)
        REQUESTS.labels(request.method, request.url.path, "500").inc()
        return JSONResponse({"detail": "Internal server error."}, status_code=500,
                            headers={"X-Request-ID": rid})
    elapsed = time.perf_counter() - started
    # Use the matched route template, not the raw path, so metric cardinality
    # stays bounded (/notebooks/{id} rather than one label per uuid).
    route = request.scope.get("route")
    label = getattr(route, "path", request.url.path)
    REQUESTS.labels(request.method, label, str(response.status_code)).inc()
    LATENCY.labels(request.method, label).observe(elapsed)
    response.headers["X-Request-ID"] = rid
    log.info("request", method=request.method, path=request.url.path,
             status=response.status_code, ms=round(elapsed * 1000, 1))
    return response


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"app": "archivist", "docs": "/docs", "api": settings.api_v1_prefix}


app.include_router(api_router, prefix=settings.api_v1_prefix)
