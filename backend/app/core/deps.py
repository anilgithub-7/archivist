"""Shared FastAPI dependencies: who is calling, and with what.

Two credential types are accepted:
  * `Authorization: Bearer <paseto>` -- a human session (short-lived)
  * `X-API-Key: ark_...`             -- a machine client such as n8n
Both resolve to the same `User`, so route code never cares which was used.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.errors import INACTIVE_USER, NOT_AUTHENTICATED
from app.core.security import TokenError, decode_access_token, hash_api_key
from app.db.base import utcnow
from app.db.session import get_db
from app.models.user import ApiKey, User

SettingsDep = Annotated[Settings, Depends(get_settings)]
DbDep = Annotated[Session, Depends(get_db)]


def _bearer_token(request: Request) -> str | None:
    header = request.headers.get("Authorization")
    if not header:
        return None
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def get_current_user(
    request: Request,
    db: DbDep,
    settings: SettingsDep,
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
) -> User:
    user: User | None = None

    token = _bearer_token(request)
    if token:
        try:
            claims = decode_access_token(token, settings=settings)
        except TokenError as exc:
            raise NOT_AUTHENTICATED from exc
        user = db.get(User, claims["sub"])

    elif x_api_key:
        record = db.scalar(
            select(ApiKey).where(ApiKey.key_hash == hash_api_key(x_api_key))
        )
        if record is None or not record.is_active:
            raise NOT_AUTHENTICATED
        record.last_used_at = utcnow()
        user = db.get(User, record.user_id)

    if user is None:
        raise NOT_AUTHENTICATED
    if not user.is_active:
        raise INACTIVE_USER
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
