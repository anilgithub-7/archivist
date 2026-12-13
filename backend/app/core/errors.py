"""Uniform error payloads.

Auth failures deliberately say the same thing whether the email is unknown or
the password is wrong -- distinguishing them hands an attacker a user
enumeration oracle.
"""

from __future__ import annotations

from fastapi import HTTPException, status

INVALID_CREDENTIALS = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Incorrect email or password.",
    headers={"WWW-Authenticate": "Bearer"},
)

NOT_AUTHENTICATED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Not authenticated.",
    headers={"WWW-Authenticate": "Bearer"},
)

INACTIVE_USER = HTTPException(
    status_code=status.HTTP_403_FORBIDDEN,
    detail="This account is disabled.",
)

INVALID_REFRESH = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Refresh token is invalid, expired, or already used.",
)


def email_taken() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail="An account with that email already exists.",
    )


def not_found(what: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"{what} not found.")
