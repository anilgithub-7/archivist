"""Request/response shapes for authentication.

These are the contract the frontend codes against, and FastAPI turns them into
the OpenAPI schema that docs/API.md points at.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class SignupRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=10, max_length=256, examples=["correct-horse-battery"])
    display_name: str = Field(min_length=1, max_length=120, examples=["Anil Thapa"])


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=256)


class RefreshRequest(BaseModel):
    refresh_token: str


class TokenPair(BaseModel):
    """What the client stores. The access token is a PASETO v4.local string;
    the refresh token is opaque and only meaningful to this server."""

    access_token: str
    refresh_token: str
    token_type: str = "Bearer"  # noqa: S105 - a scheme name, not a credential
    expires_at: datetime


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    email: EmailStr
    display_name: str
    is_active: bool
    created_at: datetime


class AuthResponse(BaseModel):
    user: UserOut
    tokens: TokenPair


class ApiKeyCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120, examples=["n8n-ingest"])


class ApiKeyOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    prefix: str
    created_at: datetime
    last_used_at: datetime | None = None


class ApiKeyCreated(ApiKeyOut):
    """Includes the secret. Returned exactly once, at creation."""

    api_key: str
