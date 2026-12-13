"""Password hashing and PASETO v4.local token handling.

Why PASETO over JWT
-------------------
JWT's weaknesses are structural, not accidental: the token names its own
algorithm, so a server that trusts that field can be tricked (`alg: none`,
RS256 -> HS256 confusion), and the payload is only base64 -- readable by anyone
holding the token. PASETO removes the choice. "v4.local" means exactly one
thing: XChaCha20-Poly1305 authenticated encryption. The claims are encrypted,
so a leaked access token reveals nothing, and there is no algorithm field to
attack.

Design
------
* Access tokens are PASETO v4.local, short-lived (default 15 min), stateless.
* Refresh tokens are NOT PASETO. They are opaque random strings, stored as
  Argon2 hashes, rotated on every use with reuse detection. Revocation needs
  server state, which a stateless token cannot give you.
* The key id travels in the PASETO *footer* and is also bound as an implicit
  assertion, so a token minted under a retired key fails to decrypt rather than
  merely failing a check.

Generate a key:   python -m app.core.security keygen
"""

from __future__ import annotations

import base64
import hashlib
import json
import secrets
import sys
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import pyseto
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from pyseto import Key

from app.core.config import Settings, get_settings

# --------------------------------------------------------------------------
# passwords
# --------------------------------------------------------------------------

#: Argon2id with parameters above the RFC 9106 low-memory profile. Tuned so a
#: single verification costs ~50-100ms on a laptop CPU -- slow enough to make
#: offline cracking expensive, fast enough for an interactive login.
_hasher = PasswordHasher(
    time_cost=3,
    memory_cost=65536,   # 64 MiB
    parallelism=4,
    hash_len=32,
    salt_len=16,
)

MIN_PASSWORD_LENGTH = 10


class PasswordPolicyError(ValueError):
    """Raised when a password fails the minimum policy."""


def validate_password(password: str) -> None:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"password must be at least {MIN_PASSWORD_LENGTH} characters"
        )
    if password.lower() in {"password12", "passw0rd12", "1234567890"}:
        raise PasswordPolicyError("password is too common")


def hash_password(password: str) -> str:
    validate_password(password)
    return _hasher.hash(password)


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify, failing closed on anything unexpected.

    `VerificationError` is the parent of `VerifyMismatchError`, so catching it
    covers both a wrong password and a stored hash argon2 cannot decode at all
    -- a truncated or corrupted column. Letting that second case raise would
    turn a bad row into a 500 rather than a 401, which tells an attacker the
    account exists and takes the service down for its owner.
    """
    try:
        return _hasher.verify(stored_hash, password)
    except (VerificationError, InvalidHashError, ValueError, TypeError):
        return False


def needs_rehash(stored_hash: str) -> bool:
    """True when the hash was made with weaker parameters than we now use."""
    try:
        return _hasher.check_needs_rehash(stored_hash)
    except (InvalidHashError, ValueError, TypeError):
        return False


# --------------------------------------------------------------------------
# opaque refresh tokens
# --------------------------------------------------------------------------

REFRESH_TOKEN_BYTES = 32


def new_refresh_token() -> tuple[str, str]:
    """Return (token_to_send_to_client, sha256_hex_for_lookup).

    SHA-256 rather than Argon2 here: the token is 256 bits of entropy, so there
    is nothing to brute-force, and lookups must be a fast indexed equality
    match. Argon2 is for low-entropy human passwords.
    """
    raw = secrets.token_urlsafe(REFRESH_TOKEN_BYTES)
    return raw, hash_refresh_token(raw)


def hash_refresh_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# PASETO access tokens
# --------------------------------------------------------------------------

TokenType = Literal["access"]

PASETO_KEY_BYTES = 32

#: Tolerance for clock drift between the issuing and verifying process.
CLOCK_SKEW_TOLERANCE = timedelta(seconds=5)


class TokenError(Exception):
    """Token is missing, malformed, expired, or was minted under another key."""


def generate_paseto_key() -> str:
    """A fresh base64url-encoded 32-byte key, ready to paste into .env."""
    return base64.urlsafe_b64encode(secrets.token_bytes(PASETO_KEY_BYTES)).decode()


def _load_key(settings: Settings) -> Key:
    if not settings.paseto_key:
        raise TokenError(
            "PASETO_KEY is not set. Generate one with: "
            "python -m app.core.security keygen"
        )
    try:
        raw = base64.urlsafe_b64decode(settings.paseto_key)
    except Exception as exc:  # noqa: BLE001 - surfaced as a config error
        raise TokenError("PASETO_KEY is not valid base64url") from exc
    if len(raw) != PASETO_KEY_BYTES:
        raise TokenError(
            f"PASETO_KEY must decode to exactly {PASETO_KEY_BYTES} bytes, got {len(raw)}"
        )
    return Key.new(version=4, purpose="local", key=raw)


def _implicit(settings: Settings) -> bytes:
    """Context bound to the ciphertext but never carried inside the token."""
    return f"{settings.paseto_issuer}:{settings.paseto_key_id}".encode()


def create_access_token(
    subject: str,
    *,
    settings: Settings | None = None,
    extra_claims: dict[str, Any] | None = None,
) -> tuple[str, datetime]:
    """Mint an access token for a user id. Returns (token, expires_at)."""
    settings = settings or get_settings()
    key = _load_key(settings)
    # Whole seconds only: PASETO timestamps are second-granularity and pyseto
    # compares against a microsecond-truncated clock with no leeway, so a
    # sub-second nbf would read as "not yet valid" on the very next call.
    now = datetime.now(UTC).replace(microsecond=0)
    exp = now + timedelta(minutes=settings.access_token_ttl_minutes)
    # Backdate nbf slightly to absorb clock skew between processes.
    nbf = now - CLOCK_SKEW_TOLERANCE

    claims: dict[str, Any] = {
        "sub": str(subject),
        "iss": settings.paseto_issuer,
        "typ": "access",
        "jti": secrets.token_urlsafe(12),
        "iat": now.isoformat(),
        "nbf": nbf.isoformat(),
        "exp": exp.isoformat(),
    }
    if extra_claims:
        reserved = claims.keys() & extra_claims.keys()
        if reserved:
            raise ValueError(f"cannot override reserved claims: {sorted(reserved)}")
        claims.update(extra_claims)

    token = pyseto.encode(
        key,
        payload=claims,
        footer={"kid": settings.paseto_key_id},
        implicit_assertion=_implicit(settings),
        serializer=json,
    )
    return token.decode() if isinstance(token, bytes) else token, exp


def decode_access_token(token: str, *, settings: Settings | None = None) -> dict[str, Any]:
    """Decrypt and validate an access token, or raise TokenError."""
    settings = settings or get_settings()
    key = _load_key(settings)

    try:
        decoded = pyseto.decode(
            key,
            token,
            implicit_assertion=_implicit(settings),
            deserializer=json,
        )
    except Exception as exc:  # noqa: BLE001 - every failure is the same to a caller
        raise TokenError("token could not be decrypted or verified") from exc

    claims = decoded.payload
    if not isinstance(claims, dict):
        raise TokenError("token payload is not an object")

    if claims.get("typ") != "access":
        raise TokenError("wrong token type")
    if claims.get("iss") != settings.paseto_issuer:
        raise TokenError("unexpected issuer")

    now = datetime.now(UTC).replace(microsecond=0)
    exp = _parse_ts(claims.get("exp"), "exp")
    if now > exp + CLOCK_SKEW_TOLERANCE:
        raise TokenError("token has expired")
    nbf = _parse_ts(claims.get("nbf"), "nbf")
    if now < nbf - CLOCK_SKEW_TOLERANCE:
        raise TokenError("token is not valid yet")
    if not claims.get("sub"):
        raise TokenError("token has no subject")

    return claims


def _parse_ts(value: Any, field: str) -> datetime:
    if not isinstance(value, str):
        raise TokenError(f"token is missing the {field} claim")
    try:
        dt = datetime.fromisoformat(value)
    except ValueError as exc:
        raise TokenError(f"token has a malformed {field} claim") from exc
    return dt if dt.tzinfo else dt.replace(tzinfo=UTC)


# --------------------------------------------------------------------------
# machine API keys (for n8n and other automation)
# --------------------------------------------------------------------------

API_KEY_PREFIX = "ark"


def new_api_key() -> tuple[str, str, str]:
    """Return (full_key_shown_once, lookup_prefix, sha256_hash).

    The prefix is stored in clear so a key can be identified in a list and
    revoked without the secret ever being recoverable.
    """
    body = secrets.token_urlsafe(32)
    full = f"{API_KEY_PREFIX}_{body}"
    return full, full[:12], hashlib.sha256(full.encode()).hexdigest()


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


# --------------------------------------------------------------------------
# CLI: python -m app.core.security keygen
# --------------------------------------------------------------------------

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "keygen":
        print(generate_paseto_key())
    else:
        print("usage: python -m app.core.security keygen", file=sys.stderr)
        raise SystemExit(2)
