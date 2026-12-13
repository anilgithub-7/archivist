"""Authentication use-cases, kept out of the HTTP layer so they stay testable."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import INVALID_CREDENTIALS, INVALID_REFRESH, email_taken
from app.core.security import (
    PasswordPolicyError,
    create_access_token,
    hash_password,
    hash_refresh_token,
    needs_rehash,
    new_refresh_token,
    verify_password,
)
from app.db.base import utcnow
from app.models.user import RefreshToken, User
from app.schemas.auth import TokenPair


def register_user(
    db: Session, *, email: str, password: str, display_name: str
) -> User:
    email = email.strip().lower()
    if db.scalar(select(User).where(User.email == email)) is not None:
        raise email_taken()
    try:
        pw_hash = hash_password(password)
    except PasswordPolicyError as exc:
        from fastapi import HTTPException, status

        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    user = User(email=email, password_hash=pw_hash, display_name=display_name.strip())
    db.add(user)
    db.flush()
    return user


def authenticate(db: Session, *, email: str, password: str) -> User:
    user = db.scalar(select(User).where(User.email == email.strip().lower()))
    if user is None or not verify_password(password, user.password_hash):
        # Same error either way: never reveal whether the account exists.
        raise INVALID_CREDENTIALS
    # Opportunistically upgrade the hash if our Argon2 parameters have hardened.
    if needs_rehash(user.password_hash):
        user.password_hash = hash_password(password)
    return user


def issue_tokens(
    db: Session, user: User, settings: Settings, *, user_agent: str | None = None
) -> TokenPair:
    access, expires_at = create_access_token(user.id, settings=settings)
    raw, token_hash = new_refresh_token()
    db.add(
        RefreshToken(
            user_id=user.id,
            token_hash=token_hash,
            expires_at=utcnow() + timedelta(days=settings.refresh_token_ttl_days),
            user_agent=(user_agent or "")[:255] or None,
        )
    )
    db.flush()
    return TokenPair(access_token=access, refresh_token=raw, expires_at=expires_at)


def rotate_refresh_token(
    db: Session, *, raw_token: str, settings: Settings, user_agent: str | None = None
) -> TokenPair:
    """Exchange a refresh token for a new pair, with reuse detection.

    Presenting an already-revoked token means it leaked: the safe response is to
    revoke every live token for that user and force a fresh login.
    """
    record = db.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token))
    )
    if record is None:
        raise INVALID_REFRESH

    if record.is_revoked:
        # Replay of a token we already rotated: assume it leaked and kill the
        # whole family. Commit explicitly -- the request-scoped session rolls
        # back on any raised exception, which would otherwise silently undo
        # this revocation and leave the stolen family live.
        _revoke_all_for_user(db, record.user_id)
        db.commit()
        raise INVALID_REFRESH

    if record.expires_at <= utcnow():
        raise INVALID_REFRESH

    user = db.get(User, record.user_id)
    if user is None or not user.is_active:
        raise INVALID_REFRESH

    pair = issue_tokens(db, user, settings, user_agent=user_agent)

    record.revoked_at = utcnow()
    replacement = db.scalar(
        select(RefreshToken).where(
            RefreshToken.token_hash == hash_refresh_token(pair.refresh_token)
        )
    )
    if replacement is not None:
        record.replaced_by_id = replacement.id
    return pair


def revoke_refresh_token(db: Session, *, raw_token: str) -> bool:
    record = db.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(raw_token))
    )
    if record is None or record.is_revoked:
        return False
    record.revoked_at = utcnow()
    return True


def _revoke_all_for_user(db: Session, user_id: str) -> int:
    live = db.scalars(
        select(RefreshToken).where(
            RefreshToken.user_id == user_id, RefreshToken.revoked_at.is_(None)
        )
    ).all()
    now = utcnow()
    for row in live:
        row.revoked_at = now
    return len(live)
