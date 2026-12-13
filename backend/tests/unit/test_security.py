"""PASETO issuance/verification and password hashing.

These assert the properties the format was chosen for, not that the library
works. The two that matter most: claims are unreadable in the token, and a
token the server did not issue is never accepted.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta

import pyseto
import pytest
from pyseto import Key

from app.core import security
from app.core.security import TokenError


def test_round_trip(settings):
    token, exp = security.create_access_token("user-abc", extra_claims={"email": "a@b.c"})
    claims = security.decode_access_token(token)
    assert claims["sub"] == "user-abc"
    assert claims["email"] == "a@b.c"
    assert claims["typ"] == "access"


def test_claims_are_encrypted_not_merely_encoded(settings):
    """The whole reason for v4.local over a JWT: base64 is not encryption."""
    token, _ = security.create_access_token(
        "user-abc", extra_claims={"email": "secret@example.com"}
    )
    assert "user-abc" not in token
    assert "secret@example.com" not in token
    assert "example.com" not in token


def test_only_the_key_id_is_public(settings):
    """The footer is deliberately unencrypted -- the verifier needs the kid
    before it can choose a key. Nothing else may be readable."""
    token, _ = security.create_access_token("user-abc")
    assert token.startswith("v4.local.")
    assert token.count(".") == 3  # version.purpose.payload.footer


def test_token_from_a_foreign_key_is_rejected(settings):
    foreign = Key.new(version=4, purpose="local", key=os.urandom(32))
    now = datetime.now(security.UTC).replace(microsecond=0)
    forged = pyseto.encode(
        foreign,
        payload={
            "sub": "attacker",
            "iss": settings.paseto_issuer,
            "typ": "access",
            "iat": now.isoformat(),
            "nbf": now.isoformat(),
            "exp": (now + timedelta(hours=1)).isoformat(),
        },
        footer={"kid": settings.paseto_key_id},
        serializer=json,
    )
    with pytest.raises(TokenError):
        security.decode_access_token(forged.decode())


def test_tampered_payload_is_rejected(settings):
    token, _ = security.create_access_token("user-abc")
    version, purpose, body, footer = token.split(".")
    flipped = body[:-6] + ("AAAAAA" if not body.endswith("AAAAAA") else "BBBBBB")
    with pytest.raises(TokenError):
        security.decode_access_token(".".join([version, purpose, flipped, footer]))


def test_edited_footer_is_rejected(settings):
    """The kid also travels as an implicit assertion, so renaming it in the
    footer breaks authentication even though the footer is plaintext."""
    import base64

    token, _ = security.create_access_token("user-abc")
    version, purpose, body, _ = token.split(".")
    fake = base64.urlsafe_b64encode(b'{"kid":"someone-elses-key"}').decode().rstrip("=")
    with pytest.raises(TokenError):
        security.decode_access_token(".".join([version, purpose, body, fake]))


def test_token_from_a_rotated_key_is_rejected(settings):
    """After PASETO_KEY is replaced, existing sessions must stop verifying."""
    token, _ = security.create_access_token("user-abc")
    rotated = settings.model_copy(update={"paseto_key": security.generate_paseto_key()})
    with pytest.raises(TokenError):
        security.decode_access_token(token, settings=rotated)


def test_forged_issuer_is_rejected(settings):
    """Same key, wrong iss: a token minted by another service of ours."""
    key = security._load_key(settings)
    now = datetime.now(security.UTC).replace(microsecond=0)
    token = pyseto.encode(
        key,
        payload={
            "sub": "user-abc",
            "iss": "some-other-service",
            "typ": "access",
            "iat": now.isoformat(),
            "nbf": now.isoformat(),
            "exp": (now + timedelta(hours=1)).isoformat(),
        },
        footer={"kid": settings.paseto_key_id},
        implicit_assertion=security._implicit(settings),
        serializer=json,
    )
    with pytest.raises(TokenError, match="issuer"):
        security.decode_access_token(token.decode())


def test_wrong_typ_is_rejected(settings):
    """A refresh-typ token must not authenticate an API call: different
    lifetime, different blast radius."""
    key = security._load_key(settings)
    now = datetime.now(security.UTC).replace(microsecond=0)
    token = pyseto.encode(
        key,
        payload={
            "sub": "user-abc",
            "iss": settings.paseto_issuer,
            "typ": "refresh",
            "iat": now.isoformat(),
            "nbf": now.isoformat(),
            "exp": (now + timedelta(hours=1)).isoformat(),
        },
        footer={"kid": settings.paseto_key_id},
        implicit_assertion=security._implicit(settings),
        serializer=json,
    )
    with pytest.raises(TokenError, match="type"):
        security.decode_access_token(token.decode())


def test_reserved_claims_cannot_be_overridden(settings):
    with pytest.raises(ValueError, match="reserved"):
        security.create_access_token("user-abc", extra_claims={"sub": "someone-else"})
    with pytest.raises(ValueError, match="reserved"):
        security.create_access_token("user-abc", extra_claims={"exp": "2099-01-01T00:00:00"})


def test_expired_token_is_rejected(settings):
    past = settings.model_copy(update={"access_token_ttl_minutes": -10})
    token, _ = security.create_access_token("user-abc", settings=past)
    # pyseto validates `exp` during decode, so this is refused before our own
    # expiry branch runs. Both reject it; only the message differs, and the
    # message is deliberately uniform so it leaks nothing about *why*.
    with pytest.raises(TokenError):
        security.decode_access_token(token)


def test_subjectless_token_is_rejected(settings):
    key = security._load_key(settings)
    now = datetime.now(security.UTC).replace(microsecond=0)
    token = pyseto.encode(
        key,
        payload={
            "sub": "",
            "iss": settings.paseto_issuer,
            "typ": "access",
            "iat": now.isoformat(),
            "nbf": now.isoformat(),
            "exp": (now + timedelta(hours=1)).isoformat(),
        },
        footer={"kid": settings.paseto_key_id},
        implicit_assertion=security._implicit(settings),
        serializer=json,
    )
    with pytest.raises(TokenError, match="subject"):
        security.decode_access_token(token.decode())


def test_fresh_tokens_verify_immediately(settings):
    """Regression: pyseto compares nbf against a microsecond-truncated clock
    with no leeway, so a sub-second nbf read as 'not yet valid' and every
    freshly issued token was rejected."""
    for _ in range(10):
        token, _ = security.create_access_token("user-abc")
        security.decode_access_token(token)


def test_timestamps_are_whole_seconds(settings):
    token, _ = security.create_access_token("u")
    claims = security.decode_access_token(token)
    for field in ("iat", "nbf", "exp"):
        assert datetime.fromisoformat(claims[field]).microsecond == 0, field


def test_nbf_is_backdated_by_the_skew_tolerance(settings):
    token, _ = security.create_access_token("u")
    claims = security.decode_access_token(token)
    iat = datetime.fromisoformat(claims["iat"])
    nbf = datetime.fromisoformat(claims["nbf"])
    assert iat - nbf == security.CLOCK_SKEW_TOLERANCE


def test_exp_matches_configured_ttl(settings):
    token, exp = security.create_access_token("u")
    claims = security.decode_access_token(token)
    iat = datetime.fromisoformat(claims["iat"])
    assert datetime.fromisoformat(claims["exp"]) - iat == timedelta(
        minutes=settings.access_token_ttl_minutes
    )
    assert datetime.fromisoformat(claims["exp"]) == exp


def test_jti_is_unique_per_token(settings):
    jtis = {security.decode_access_token(security.create_access_token("u")[0])["jti"]
            for _ in range(20)}
    assert len(jtis) == 20


def test_garbage_is_not_a_token(settings):
    for junk in ("", "not-a-token", "v4.local.", "v2.local.abc", "Bearer x"):
        with pytest.raises(TokenError):
            security.decode_access_token(junk)


# ---- passwords ---------------------------------------------------------


def test_password_round_trip():
    h = security.hash_password("correct-horse-battery")
    assert security.verify_password("correct-horse-battery", h)
    assert not security.verify_password("wrong-horse-battery", h)


def test_hash_is_salted():
    """Two users with the same password must not share a hash."""
    assert security.hash_password("same-password-x") != security.hash_password("same-password-x")


def test_hash_does_not_contain_the_password():
    assert "hunter2hunter2" not in security.hash_password("hunter2hunter2")


def test_short_passwords_are_refused():
    with pytest.raises(security.PasswordPolicyError):
        security.hash_password("short")


def test_minimum_length_is_inclusive():
    security.hash_password("x" * security.MIN_PASSWORD_LENGTH)  # must not raise
    with pytest.raises(security.PasswordPolicyError):
        security.hash_password("x" * (security.MIN_PASSWORD_LENGTH - 1))


def test_verify_fails_closed_on_a_garbage_hash():
    """A corrupt column must deny access, not raise into a 500."""
    for bad in ("not-a-hash", "", "$argon2id$v=19$truncated"):
        assert not security.verify_password("anything-at-all", bad)


def test_argon2id_is_the_variant_used():
    assert security.hash_password("a-real-password").startswith("$argon2id$")


# ---- opaque tokens -----------------------------------------------------


def test_refresh_token_is_stored_as_a_hash():
    raw, hashed = security.new_refresh_token()
    assert raw not in hashed
    assert security.hash_refresh_token(raw) == hashed
    assert len(hashed) == 64  # sha256 hex


def test_refresh_tokens_are_unique():
    assert len({security.new_refresh_token()[0] for _ in range(100)}) == 100


def test_api_key_prefix_is_identifiable_but_not_usable():
    full, prefix, hashed = security.new_api_key()
    assert full.startswith(f"{security.API_KEY_PREFIX}_")
    assert full.startswith(prefix)
    assert len(prefix) == 12
    assert full not in hashed
    assert security.hash_api_key(full) == hashed
    # The stored prefix must not be enough to reconstruct the key.
    assert security.hash_api_key(prefix) != hashed


def test_api_keys_are_unique():
    assert len({security.new_api_key()[0] for _ in range(100)}) == 100


def test_generated_paseto_key_is_a_usable_paserk(settings):
    fresh = settings.model_copy(update={"paseto_key": security.generate_paseto_key()})
    token, _ = security.create_access_token("u", settings=fresh)
    assert security.decode_access_token(token, settings=fresh)["sub"] == "u"
