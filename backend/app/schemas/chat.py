"""Chat shapes: the contract the React client renders against."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(
        default=None, description="Continue a conversation; omit to start one."
    )


class CitationOut(BaseModel):
    marker: int
    chunk_id: str
    document_id: str
    document_name: str
    page_from: int
    page_to: int
    snippet: str
    score: float
    retrievers: dict[str, int] = {}


class AskResponse(BaseModel):
    session_id: str
    message_id: str
    question: str
    answer: str
    citations: list[CitationOut]
    #: Per-stage retrieval timings and counts, so the UI can show how an answer
    #: was produced rather than only what it said.
    trace: dict[str, Any]
    telemetry: dict[str, Any]


class MessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    ordinal: int
    role: str
    content: str
    citations: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    created_at: datetime


class SessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    notebook_id: str
    title: str
    created_at: datetime


class SessionDetail(SessionOut):
    messages: list[MessageOut] = []


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    top_k: int | None = Field(default=None, ge=1, le=50)


class SearchResultOut(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_from: int
    page_to: int
    text: str
    score: float
    retrievers: dict[str, int] = {}


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResultOut]
    trace: dict[str, Any]
