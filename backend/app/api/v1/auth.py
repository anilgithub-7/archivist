"""Authentication routes: signup, login, refresh, logout, API keys."""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status
from sqlalchemy import select

from app.core.deps import CurrentUser, DbDep, SettingsDep
from app.core.errors import not_found
from app.core.security import new_api_key
from app.db.base import utcnow
from app.models.user import ApiKey
from app.schemas.auth import (
    ApiKeyCreate,
    ApiKeyCreated,
    ApiKeyOut,
    AuthResponse,
    LoginRequest,
    RefreshRequest,
    SignupRequest,
    TokenPair,
    UserOut,
)
from app.services import auth as auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/signup",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create an account and return a token pair",
)
def signup(
    payload: SignupRequest, request: Request, db: DbDep, settings: SettingsDep
) -> AuthResponse:
    user = auth_service.register_user(
        db,
        email=payload.email,
        password=payload.password,
        display_name=payload.display_name,
    )
    tokens = auth_service.issue_tokens(
        db, user, settings, user_agent=request.headers.get("user-agent")
    )
    return AuthResponse(user=UserOut.model_validate(user), tokens=tokens)


@router.post("/login", response_model=AuthResponse, summary="Exchange credentials for tokens")
def login(
    payload: LoginRequest, request: Request, db: DbDep, settings: SettingsDep
) -> AuthResponse:
    user = auth_service.authenticate(db, email=payload.email, password=payload.password)
    tokens = auth_service.issue_tokens(
        db, user, settings, user_agent=request.headers.get("user-agent")
    )
    return AuthResponse(user=UserOut.model_validate(user), tokens=tokens)


@router.post(
    "/refresh",
    response_model=TokenPair,
    summary="Rotate a refresh token for a new pair",
    description=(
        "Single-use. The presented token is revoked and replaced. Presenting an "
        "already-used token revokes every live token for that user, on the "
        "assumption it leaked."
    ),
)
def refresh(
    payload: RefreshRequest, request: Request, db: DbDep, settings: SettingsDep
) -> TokenPair:
    return auth_service.rotate_refresh_token(
        db,
        raw_token=payload.refresh_token,
        settings=settings,
        user_agent=request.headers.get("user-agent"),
    )


@router.post(
    "/logout",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke a refresh token",
)
def logout(payload: RefreshRequest, db: DbDep) -> Response:
    auth_service.revoke_refresh_token(db, raw_token=payload.refresh_token)
    # 204 regardless: a caller learns nothing about whether the token existed.
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/me", response_model=UserOut, summary="The authenticated user")
def me(user: CurrentUser) -> UserOut:
    return UserOut.model_validate(user)


@router.post(
    "/api-keys",
    response_model=ApiKeyCreated,
    status_code=status.HTTP_201_CREATED,
    summary="Mint an API key for automation (n8n)",
    description="The secret is shown once and stored only as a SHA-256 hash.",
)
def create_api_key(payload: ApiKeyCreate, user: CurrentUser, db: DbDep) -> ApiKeyCreated:
    full, prefix, key_hash = new_api_key()
    record = ApiKey(user_id=user.id, name=payload.name, prefix=prefix, key_hash=key_hash)
    db.add(record)
    db.flush()
    return ApiKeyCreated(
        id=record.id,
        name=record.name,
        prefix=record.prefix,
        created_at=record.created_at or utcnow(),
        last_used_at=None,
        api_key=full,
    )


@router.get("/api-keys", response_model=list[ApiKeyOut], summary="List active API keys")
def list_api_keys(user: CurrentUser, db: DbDep) -> list[ApiKeyOut]:
    rows = db.scalars(
        select(ApiKey)
        .where(ApiKey.user_id == user.id, ApiKey.revoked_at.is_(None))
        .order_by(ApiKey.created_at.desc())
    ).all()
    return [ApiKeyOut.model_validate(r) for r in rows]


@router.delete(
    "/api-keys/{key_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Revoke an API key",
)
def revoke_api_key(key_id: str, user: CurrentUser, db: DbDep) -> Response:
    record = db.scalar(
        select(ApiKey).where(ApiKey.id == key_id, ApiKey.user_id == user.id)
    )
    if record is None:
        raise not_found("API key")
    record.revoked_at = utcnow()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
