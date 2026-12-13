"""End-to-end over HTTP, with a fake embedding provider in place of Ollama.

These exercise the wiring the unit tests cannot: dependency overrides, auth on
every route, ownership checks, and the upload path. No model, no Redis, no
Postgres.
"""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(db, provider, store, monkeypatch):
    """The real app, with inference and the vector store swapped out."""
    from app.core.providers import llm_provider, vector_store
    from app.db.session import get_db
    from app.main import app

    def override_db():
        # Mirror the real dependency: endpoints rely on commit-on-success, so
        # a plain `lambda: db` makes writes look lost and deletes look ignored.
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise

    app.dependency_overrides[get_db] = override_db
    app.dependency_overrides[llm_provider] = lambda: provider
    app.dependency_overrides[vector_store] = lambda: store

    # Ingestion runs as a FastAPI background task and resolves its provider and
    # store directly rather than through DI, so the overrides above do not
    # reach it. Patch where the task module looked them up.
    import app.workers.tasks as tasks

    monkeypatch.setattr(tasks, "get_provider", lambda *_a, **_k: provider)
    monkeypatch.setattr(tasks, "get_vector_store", lambda *_a, **_k: store)

    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def auth(client) -> dict[str, str]:
    r = client.post("/api/v1/auth/signup", json={
        "email": "tester@example.com",
        "password": "a-long-enough-password",
        "display_name": "Tester",
    })
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['tokens']['access_token']}"}


@pytest.fixture
def notebook(client, auth) -> str:
    r = client.post("/api/v1/notebooks", json={"title": "Test notebook"}, headers=auth)
    assert r.status_code == 201, r.text
    return r.json()["id"]


# ---- health -------------------------------------------------------------


def test_health_needs_no_credentials(client):
    assert client.get("/api/v1/health").json()["status"] == "ok"


# ---- auth ---------------------------------------------------------------


def test_signup_returns_a_usable_token(client):
    r = client.post("/api/v1/auth/signup", json={
        "email": "new@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    })
    assert r.status_code == 201
    token = r.json()["tokens"]["access_token"]
    me = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["email"] == "new@example.com"


def test_signup_rejects_a_short_password(client):
    r = client.post("/api/v1/auth/signup", json={
        "email": "x@example.com", "password": "short"})
    assert r.status_code in (400, 422)


def test_duplicate_email_is_refused(client, auth):
    r = client.post("/api/v1/auth/signup", json={
        "email": "tester@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    })
    assert r.status_code == 409


def test_login_works_and_wrong_password_does_not(client, auth):
    ok = client.post("/api/v1/auth/login", json={
        "email": "tester@example.com", "password": "a-long-enough-password", "display_name": "T"})
    assert ok.status_code == 200
    bad = client.post("/api/v1/auth/login", json={
        "email": "tester@example.com", "password": "wrong-password-here"})
    assert bad.status_code == 401


def test_login_does_not_leak_which_emails_exist(client, auth):
    """Identical response for a wrong password and an unknown account."""
    wrong = client.post("/api/v1/auth/login", json={
        "email": "tester@example.com", "password": "wrong-password-here"})
    unknown = client.post("/api/v1/auth/login", json={
        "email": "nobody@example.com", "password": "wrong-password-here"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()


def test_protected_routes_require_a_token(client):
    for method, path in [
        ("get", "/api/v1/auth/me"),
        ("get", "/api/v1/notebooks"),
        ("post", "/api/v1/notebooks"),
    ]:
        assert getattr(client, method)(path).status_code == 401, path


def test_a_garbage_token_is_refused(client):
    r = client.get("/api/v1/auth/me", headers={"Authorization": "Bearer nonsense"})
    assert r.status_code == 401


def test_refresh_rotates_and_replay_kills_the_family(client):
    """The reuse cascade, end to end over HTTP."""
    signup = client.post("/api/v1/auth/signup", json={
        "email": "rot@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    }).json()
    a = signup["tokens"]["refresh_token"]

    first = client.post("/api/v1/auth/refresh", json={"refresh_token": a})
    assert first.status_code == 200
    b = first.json()["refresh_token"]
    assert b != a

    second = client.post("/api/v1/auth/refresh", json={"refresh_token": b})
    assert second.status_code == 200
    c = second.json()["refresh_token"]

    replay = client.post("/api/v1/auth/refresh", json={"refresh_token": a})
    assert replay.status_code == 401

    # C must be dead too, or the cascade spared the token a thief would hold.
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": c}).status_code == 401


def test_logout_revokes_the_refresh_token(client):
    signup = client.post("/api/v1/auth/signup", json={
        "email": "out@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    }).json()
    rt = signup["tokens"]["refresh_token"]
    assert client.post("/api/v1/auth/logout", json={"refresh_token": rt}).status_code == 204
    assert client.post("/api/v1/auth/refresh", json={"refresh_token": rt}).status_code == 401


def test_api_key_authenticates_and_is_shown_once(client, auth):
    created = client.post("/api/v1/auth/api-keys", json={"name": "n8n"}, headers=auth)
    assert created.status_code == 201
    key = created.json()["api_key"]

    me = client.get("/api/v1/auth/me", headers={"X-API-Key": key})
    assert me.status_code == 200

    listed = client.get("/api/v1/auth/api-keys", headers=auth).json()
    assert all("api_key" not in k for k in listed)


def test_a_bogus_api_key_is_refused(client):
    assert client.get("/api/v1/auth/me", headers={"X-API-Key": "ark_nope"}).status_code == 401


def test_a_revoked_api_key_stops_working(client, auth):
    created = client.post("/api/v1/auth/api-keys", json={"name": "temp"},
                          headers=auth).json()
    client.delete(f"/api/v1/auth/api-keys/{created['id']}", headers=auth)
    assert client.get("/api/v1/auth/me",
                      headers={"X-API-Key": created["api_key"]}).status_code == 401


# ---- notebooks ----------------------------------------------------------


def test_notebook_crud(client, auth, notebook):
    assert client.get(f"/api/v1/notebooks/{notebook}", headers=auth).status_code == 200
    renamed = client.patch(f"/api/v1/notebooks/{notebook}",
                           json={"title": "Renamed"}, headers=auth)
    assert renamed.json()["title"] == "Renamed"
    assert client.delete(f"/api/v1/notebooks/{notebook}", headers=auth).status_code == 204
    assert client.get(f"/api/v1/notebooks/{notebook}", headers=auth).status_code == 404


def test_another_users_notebook_is_not_found(client, auth, notebook):
    """404 rather than 403: existence is itself information."""
    other = client.post("/api/v1/auth/signup", json={
        "email": "other@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    }).json()
    headers = {"Authorization": f"Bearer {other['tokens']['access_token']}"}
    assert client.get(f"/api/v1/notebooks/{notebook}", headers=headers).status_code == 404
    assert client.delete(f"/api/v1/notebooks/{notebook}", headers=headers).status_code == 404


def test_listing_shows_only_your_own(client, auth, notebook):
    other = client.post("/api/v1/auth/signup", json={
        "email": "solo@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    }).json()
    headers = {"Authorization": f"Bearer {other['tokens']['access_token']}"}
    assert client.get("/api/v1/notebooks", headers=headers).json() == []
    assert len(client.get("/api/v1/notebooks", headers=auth).json()) == 1


def test_an_unknown_notebook_id_is_404(client, auth):
    r = client.get("/api/v1/notebooks/00000000-0000-0000-0000-000000000000", headers=auth)
    assert r.status_code == 404


# ---- documents ----------------------------------------------------------


def upload(client, auth, notebook, name="note.txt", body=b"Argon2id is memory-hard.",
           ctype="text/plain"):
    return client.post(
        f"/api/v1/notebooks/{notebook}/documents",
        files={"file": (name, io.BytesIO(body), ctype)},
        headers=auth,
    )


def test_upload_returns_immediately_then_becomes_ready(client, auth, notebook):
    r = upload(client, auth, notebook)
    assert r.status_code == 201, r.text
    doc = r.json()
    assert doc["status"] in ("pending", "parsing", "embedding", "ready")

    final = client.get(f"/api/v1/notebooks/{notebook}/documents/{doc['id']}",
                       headers=auth).json()
    assert final["status"] == "ready", final.get("error")
    assert final["chunk_count"] >= 1


def test_identical_bytes_do_not_duplicate(client, auth, notebook):
    """What makes the n8n folder watcher safe to retry."""
    first = upload(client, auth, notebook).json()
    second = upload(client, auth, notebook).json()
    assert first["id"] == second["id"]
    assert len(client.get(f"/api/v1/notebooks/{notebook}/documents",
                          headers=auth).json()) == 1


def test_an_unsupported_extension_is_refused(client, auth, notebook):
    r = upload(client, auth, notebook, name="virus.exe", ctype="application/octet-stream")
    assert r.status_code == 415


def test_an_empty_file_is_refused(client, auth, notebook):
    assert upload(client, auth, notebook, body=b"").status_code == 422


def test_an_oversized_file_is_refused(client, auth, notebook, settings):
    big = b"x" * (settings.max_upload_bytes + 1024)
    assert upload(client, auth, notebook, body=big).status_code == 413


def test_chunks_are_inspectable(client, auth, notebook):
    doc = upload(client, auth, notebook, body=b"Argon2id. " * 200).json()
    chunks = client.get(
        f"/api/v1/notebooks/{notebook}/documents/{doc['id']}/chunks", headers=auth).json()
    assert chunks
    assert all(c["token_count"] > 0 for c in chunks)
    assert [c["ordinal"] for c in chunks] == list(range(len(chunks)))


def test_deleting_a_document_removes_its_chunks(client, auth, notebook):
    doc = upload(client, auth, notebook).json()
    assert client.delete(f"/api/v1/notebooks/{notebook}/documents/{doc['id']}",
                         headers=auth).status_code == 204
    assert client.get(f"/api/v1/notebooks/{notebook}/documents/{doc['id']}",
                      headers=auth).status_code == 404


def test_documents_of_another_users_notebook_are_invisible(client, auth, notebook):
    upload(client, auth, notebook)
    other = client.post("/api/v1/auth/signup", json={
        "email": "nosy@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    }).json()
    headers = {"Authorization": f"Bearer {other['tokens']['access_token']}"}
    assert client.get(f"/api/v1/notebooks/{notebook}/documents",
                      headers=headers).status_code == 404


# ---- retrieval and chat -------------------------------------------------


def test_search_returns_hits_and_a_trace(client, auth, notebook):
    upload(client, auth, notebook, body=b"Passwords are hashed with Argon2id.")
    r = client.post(f"/api/v1/notebooks/{notebook}/search",
                    json={"query": "Argon2id", "top_k": 5}, headers=auth)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["results"]
    assert body["trace"]["total_ms"] >= 0
    assert set(body["trace"]["counts"]) >= {"bm25", "fused", "final"}


def test_search_on_an_empty_notebook_returns_nothing(client, auth, notebook):
    r = client.post(f"/api/v1/notebooks/{notebook}/search",
                    json={"query": "anything"}, headers=auth)
    assert r.status_code == 200
    assert r.json()["results"] == []


def test_ask_returns_an_answer_with_telemetry(client, auth, notebook, provider):
    upload(client, auth, notebook, body=b"Passwords are hashed with Argon2id.")
    r = client.post(f"/api/v1/notebooks/{notebook}/ask",
                    json={"question": "How are passwords hashed?"}, headers=auth)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == provider.reply
    assert body["session_id"]
    assert body["telemetry"]["model"]
    assert body["citations"]


def test_ask_persists_a_session(client, auth, notebook):
    upload(client, auth, notebook, body=b"Passwords are hashed with Argon2id.")
    sid = client.post(f"/api/v1/notebooks/{notebook}/ask",
                      json={"question": "How?"}, headers=auth).json()["session_id"]

    listed = client.get(f"/api/v1/notebooks/{notebook}/sessions", headers=auth).json()
    assert any(s["id"] == sid for s in listed)

    detail = client.get(f"/api/v1/notebooks/{notebook}/sessions/{sid}",
                        headers=auth).json()
    assert len(detail["messages"]) == 2
    assert detail["messages"][0]["role"] == "user"


def test_a_session_can_be_continued(client, auth, notebook):
    upload(client, auth, notebook, body=b"Passwords are hashed with Argon2id.")
    sid = client.post(f"/api/v1/notebooks/{notebook}/ask",
                      json={"question": "First?"}, headers=auth).json()["session_id"]
    again = client.post(f"/api/v1/notebooks/{notebook}/ask",
                        json={"question": "Second?", "session_id": sid}, headers=auth)
    assert again.json()["session_id"] == sid
    detail = client.get(f"/api/v1/notebooks/{notebook}/sessions/{sid}",
                        headers=auth).json()
    assert len(detail["messages"]) == 4


def test_invented_markers_never_reach_the_client(client, auth, notebook, provider):
    """The model cites a source that does not exist; it must be dropped and
    counted, not rendered as a reference."""
    provider.reply = "Everything is fine [1] and also [9]."
    upload(client, auth, notebook, body=b"Passwords are hashed with Argon2id.")
    body = client.post(f"/api/v1/notebooks/{notebook}/ask",
                       json={"question": "How?"}, headers=auth).json()
    assert [c["marker"] for c in body["citations"]] == [1]
    assert body["telemetry"]["invented_markers"] == 1


def test_prompt_leakage_is_stripped_before_the_client_sees_it(client, auth, notebook,
                                                              provider):
    provider.reply = "Question: How?\n\nAnswer: Passwords use Argon2id [1]."
    upload(client, auth, notebook, body=b"Passwords are hashed with Argon2id.")
    body = client.post(f"/api/v1/notebooks/{notebook}/ask",
                       json={"question": "How?"}, headers=auth).json()
    assert body["answer"] == "Passwords use Argon2id [1]."
    assert body["telemetry"]["prompt_leaked"] is True


def test_asking_an_empty_notebook_says_so_without_calling_the_model(
    client, auth, notebook, provider
):
    """No sources means nothing to ground an answer in, so the chat model is
    never called -- 50-80 seconds saved to say something already known."""
    r = client.post(f"/api/v1/notebooks/{notebook}/ask",
                    json={"question": "Anything?"}, headers=auth)
    assert r.status_code == 200
    body = r.json()
    assert body["citations"] == []
    assert body["telemetry"]["grounded"] is False
    assert provider.prompts == []


def test_chat_requires_ownership(client, auth, notebook):
    other = client.post("/api/v1/auth/signup", json={
        "email": "ask@example.com",
        "password": "a-long-enough-password",
        "display_name": "T",
    }).json()
    headers = {"Authorization": f"Bearer {other['tokens']['access_token']}"}
    assert client.post(f"/api/v1/notebooks/{notebook}/ask",
                       json={"question": "?"}, headers=headers).status_code == 404


def test_every_response_carries_a_request_id(client):
    assert client.get("/api/v1/health").headers.get("X-Request-ID")
