"""Search and grounded chat over a notebook."""

from __future__ import annotations

from fastapi import APIRouter, status
from sqlalchemy import func, select

from app.api.v1.notebooks import _owned
from app.core.deps import CurrentUser, DbDep, SettingsDep
from app.core.errors import not_found
from app.core.providers import LLMDep, RerankerDep, StoreDep
from app.llm.base import ChatTurn
from app.models.chat import ChatMessage, ChatSession
from app.schemas.chat import (
    AskRequest,
    AskResponse,
    CitationOut,
    MessageOut,
    SearchRequest,
    SearchResponse,
    SearchResultOut,
    SessionDetail,
    SessionOut,
)
from app.services.chat import answer_question
from app.services.search import hybrid_search

router = APIRouter(prefix="/notebooks/{notebook_id}", tags=["chat"])


@router.post("/search", response_model=SearchResponse,
             summary="Hybrid retrieval without generation")
async def search(
    notebook_id: str,
    payload: SearchRequest,
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    provider: LLMDep,
    store: StoreDep,
    reranker: RerankerDep,
) -> SearchResponse:
    """Retrieval only -- useful for evaluating the retriever on its own, and for
    seeing what the model would have been given."""
    nb = _owned(db, user, notebook_id)

    effective = settings
    if payload.top_k:
        effective = settings.model_copy(update={"final_top_k": payload.top_k})

    chunks, trace = await hybrid_search(
        db,
        notebook_id=nb.id,
        query=payload.query,
        settings=effective,
        provider=provider,
        store=store,
        reranker=reranker,
    )
    return SearchResponse(
        query=payload.query,
        results=[
            SearchResultOut(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                document_name=c.document_name,
                page_from=c.page_from,
                page_to=c.page_to,
                text=c.text,
                score=c.score,
                retrievers=c.contributions,
            )
            for c in chunks
        ],
        trace=trace.as_dict(),
    )


@router.post("/ask", response_model=AskResponse, summary="Ask a grounded question")
async def ask(
    notebook_id: str,
    payload: AskRequest,
    user: CurrentUser,
    db: DbDep,
    settings: SettingsDep,
    provider: LLMDep,
    store: StoreDep,
    reranker: RerankerDep,
) -> AskResponse:
    nb = _owned(db, user, notebook_id)

    session = _resolve_session(db, nb.id, user.id, payload.session_id, payload.question)
    history = _history_turns(db, session.id)

    chunks, trace = await hybrid_search(
        db,
        notebook_id=nb.id,
        query=payload.question,
        settings=settings,
        provider=provider,
        store=store,
        reranker=reranker,
    )

    answer, citations, telemetry = await answer_question(
        question=payload.question,
        chunks=chunks,
        provider=provider,
        settings=settings,
        history=history,
    )

    next_ordinal = db.scalar(
        select(func.count()).select_from(ChatMessage)
        .where(ChatMessage.session_id == session.id)
    ) or 0

    db.add(
        ChatMessage(
            session_id=session.id,
            ordinal=next_ordinal,
            role="user",
            content=payload.question,
            citations=[],
            meta={},
        )
    )
    assistant = ChatMessage(
        session_id=session.id,
        ordinal=next_ordinal + 1,
        role="assistant",
        content=answer,
        citations=[c.as_dict() for c in citations],
        meta={"trace": trace.as_dict(), "telemetry": telemetry},
    )
    db.add(assistant)
    db.flush()

    return AskResponse(
        session_id=session.id,
        message_id=assistant.id,
        question=payload.question,
        answer=answer,
        citations=[CitationOut(**c.as_dict()) for c in citations],
        trace=trace.as_dict(),
        telemetry=telemetry,
    )


@router.get("/sessions", response_model=list[SessionOut], summary="List conversations")
def list_sessions(
    notebook_id: str, user: CurrentUser, db: DbDep
) -> list[SessionOut]:
    nb = _owned(db, user, notebook_id)
    rows = db.scalars(
        select(ChatSession)
        .where(ChatSession.notebook_id == nb.id, ChatSession.user_id == user.id)
        .order_by(ChatSession.updated_at.desc())
    ).all()
    return [SessionOut.model_validate(r) for r in rows]


@router.get("/sessions/{session_id}", response_model=SessionDetail,
            summary="One conversation with its messages and citations")
def get_session(
    notebook_id: str, session_id: str, user: CurrentUser, db: DbDep
) -> SessionDetail:
    nb = _owned(db, user, notebook_id)
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.notebook_id == nb.id,
            ChatSession.user_id == user.id,
        )
    )
    if session is None:
        raise not_found("Session")
    return SessionDetail(
        **SessionOut.model_validate(session).model_dump(),
        messages=[MessageOut.model_validate(m) for m in session.messages],
    )


@router.delete("/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT,
               summary="Delete a conversation")
def delete_session(notebook_id: str, session_id: str, user: CurrentUser, db: DbDep):
    from fastapi import Response

    nb = _owned(db, user, notebook_id)
    session = db.scalar(
        select(ChatSession).where(
            ChatSession.id == session_id,
            ChatSession.notebook_id == nb.id,
            ChatSession.user_id == user.id,
        )
    )
    if session is None:
        raise not_found("Session")
    db.delete(session)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------


def _resolve_session(
    db, notebook_id: str, user_id: str, session_id: str | None, question: str
) -> ChatSession:
    if session_id:
        session = db.scalar(
            select(ChatSession).where(
                ChatSession.id == session_id,
                ChatSession.notebook_id == notebook_id,
                ChatSession.user_id == user_id,
            )
        )
        if session is None:
            raise not_found("Session")
        return session

    # Title the conversation from its opening question, the way a person would.
    title = " ".join(question.split())[:80]
    session = ChatSession(notebook_id=notebook_id, user_id=user_id,
                          title=title or "New conversation")
    db.add(session)
    db.flush()
    return session


def _history_turns(db, session_id: str, limit: int = 6) -> list[ChatTurn]:
    rows = db.scalars(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.ordinal.desc())
        .limit(limit)
    ).all()
    return [ChatTurn(m.role, m.content) for m in reversed(rows)]
