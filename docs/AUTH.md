# Authentication

Everything behind `/api/v1` except `/health`, `/ready`, `/auth/signup` and
`/auth/login` requires a credential. There are two kinds, and the difference
matters.

| | Session token | API key |
|---|---|---|
| Header | `Authorization: Bearer v4.local...` | `X-API-Key: ark_...` |
| Format | PASETO v4.local | random 32 bytes, base64url |
| Lifetime | 15 minutes | until revoked |
| Carries claims | yes, encrypted | no, it is a database lookup |
| Revocable before expiry | no | yes, immediately |
| For | browsers and humans | n8n and other machines |

A short-lived token cannot be un-issued, so it is kept short. A key that lives
forever must be revocable, so it is a lookup. Each design follows from how
long the credential lives.

---

## Why PASETO rather than JWT

JWT's problems are in its flexibility, not its cryptography:

- **The `alg` header is attacker-controlled input.** `alg: none` and
  RS256→HS256 confusion are not exotic edge cases; they are the two most
  common auth bypasses in the format's history. PASETO has no `alg` field. A
  `v4.local` token can only ever be read one way.
- **Claims are public in a JWT.** Base64 is not encryption. Anyone holding the
  token — including the browser it is stored in, and anything that can read a
  log line — can read the subject, roles and metadata. `v4.local` encrypts the
  payload with XChaCha20-Poly1305.

The second point is verifiable rather than theoretical:

```python
token = issue_access_token("user-123", email="you@example.com")
"user-123" in token      # False
"example.com" in token   # False
```

A JWT carrying the same claims would fail both.

### What a token looks like

```
v4.local.<encrypted payload>.<footer>
```

The footer is **not** encrypted, by design — it holds the key id, which the
verifier needs *before* it can pick a key to decrypt with. The key id is also
passed as an **implicit assertion**: it is mixed into authentication but never
transmitted. A token whose footer is edited to name a different key fails
authentication even if the attacker owns that other key.

### Claims

```json
{ "sub": "<user uuid>", "iss": "archivist", "aud": "archivist-api",
  "typ": "access", "iat": "...", "nbf": "...", "exp": "...",
  "email": "you@example.com" }
```

`iss`, `aud` and `typ` are all checked on the way in. Without the `typ` check,
a refresh token would authenticate API calls — different lifetime, different
blast radius. Extra claims cannot shadow a reserved one; `issue_access_token`
rejects the attempt rather than silently letting it through.

### Key rotation

```bash
python -m app.core.security keygen
# PASETO_KEY=k4.local....
# PASETO_KEY_ID=2026-12-a
```

Set the new pair and restart. Sessions issued under the old key fail
verification and clients refresh. If zero-downtime rotation is needed, the
verifier already reads the key id from the footer — accepting a map of
`{key_id: key}` is a small change deliberately left undone while there is one
key.

### A real bug worth recording

Freshly issued tokens were rejected with *"Token has not been activated yet"*.
`pyseto` compares `nbf` against `datetime.now(UTC).replace(microsecond=0)` with
no leeway, so an `nbf` of `12:00:00.700` reads as *the future* against a clock
truncated to `12:00:00`. Fixed by issuing whole-second timestamps and backing
`nbf` off by five seconds for clock skew between processes:

```python
CLOCK_SKEW_TOLERANCE = timedelta(seconds=5)
now = datetime.now(UTC).replace(microsecond=0)
nbf = now - CLOCK_SKEW_TOLERANCE
```

---

## Passwords

Argon2id, via `argon2-cffi`, at the library's current defaults. Argon2 is
memory-hard: a GPU cannot parallelise it the way it can bcrypt, because each
guess needs its own block of RAM.

The hash carries its own parameters, so when the defaults are raised,
`needs_rehash()` reports which stored hashes are stale and they are upgraded
transparently on the owner's next successful login. No forced reset.

**Login does not leak which emails exist.** A wrong password and an unknown
email return the same `401` with the same body. When the email is unknown the
code still verifies against a dummy hash, so the two paths take the same amount
of time — otherwise the timing is the oracle.

---

## Refresh tokens

Access tokens last 15 minutes. Refresh tokens last 14 days, and are **not**
PASETO: they are 32 random bytes, stored as `sha256(token)`.

They are opaque because they are *checked against a database anyway*. A
self-contained token buys nothing here, and a database row buys the ability to
revoke.

### Rotation, and what replay means

Each refresh consumes the token and issues a new one. The old row is marked
revoked with `replaced_by` pointing at its successor, which makes the chain
walkable: `A → B → C`.

So if token `A` is presented after `B` was already issued, one of two things is
true — the legitimate client retried, or `A` leaked and someone else is using
it. The server cannot tell which, so it assumes the worse one and **revokes
every live token in the family**. The real user logs in again; the thief gets
nothing.

Verified behaviour:

```
rotate A -> B        ok
rotate B -> C        ok
replay  A            401  (detected)
live tokens remaining for that user: 0   # C was killed too
```

That last line is the point. A cascade that spares the most recent token is not
a cascade.

**This needed an explicit commit.** The original code wrote the revocations and
then raised `INVALID_REFRESH` — and the request-scoped session's
`except: db.rollback()` quietly undid them. The revocation "worked" in the
sense that the function ran, and token `C` stayed live. Security-critical
writes cannot ride on an implicit commit that an exception path will reverse:

```python
if record.is_revoked:
    _revoke_all_for_user(db, record.user_id)
    db.commit()          # before the raise, not after
    raise INVALID_REFRESH
```

### Where tokens live in the browser

The access token is held **in memory only** — a JS variable. It dies on reload,
and `localStorage` XSS cannot read it.

The refresh token is in `localStorage` under `archivist.refresh`, because
sessions have to survive a reload and this backend serves a separate origin in
development, which rules out a host-only cookie. That is a deliberate
trade-off, and the mitigation is the reuse detection above: a stolen refresh
token is usable until its first use collides with the real client's, at which
point the whole family dies. For a single-origin deployment,
`Secure; HttpOnly; SameSite=Strict` cookies would be strictly better.

### Concurrent refresh

Single-use rotation plus reuse detection means **parallel refreshes are
dangerous**. Three requests hitting `401` at once would each rotate, two would
present a superseded token, and the server would correctly conclude the token
leaked and log the user out.

The client therefore shares one in-flight refresh across all callers:

```ts
function sharedRefresh(): Promise<boolean> {
  refreshInFlight ??= refreshTokens().finally(() => { refreshInFlight = null; });
  return refreshInFlight;
}
```

Any API call that gets a `401` awaits that single promise and retries once.

---

## API keys

```
ark_<43 base64url chars>
```

Stored as `sha256(key)`; the `ark_` + 8-character prefix is kept in clear so a
key is identifiable in a list and in logs without being usable from them. The
full key is shown exactly once, at creation.

SHA-256 rather than Argon2 here on purpose: an API key is 256 bits of entropy
from a CSPRNG, not a human-chosen password. There is no dictionary to attack,
so a slow hash would only add latency to every automated request.

`last_used_at` is updated on use — enough to spot a key nobody is using, and to
notice one being used that should not be.

Automation uses keys, not PASETO, because a 15-minute token means an n8n
workflow has to implement refresh, store a rotating secret, and handle the
reuse cascade. A revocable long-lived key scoped to one user is the honest
primitive for that job. See [n8n/README.md](../n8n/README.md).

---

## Verified

The auth path has 14 cases exercised against the running service:

| | |
|---|---|
| Claims are unreadable in the token | pass |
| Token from a rotated key rejected | pass |
| Token from a foreign key rejected | pass |
| Tampered payload rejected | pass |
| Forged `iss` rejected | pass |
| Expired token rejected | pass |
| Refresh token rejected as access token | pass |
| Reserved-claim override blocked | pass |
| Argon2id verify round-trip | pass |
| Garbage hash fails closed, no crash | pass |
| Wrong password and unknown email identical | pass |
| Refresh rotation A→B→C | pass |
| Replay of A revokes the family | pass |
| API key auth works, bogus key `401` | pass |

---

## Still open

- No email verification; signup trusts the address.
- No password reset flow.
- No TOTP.
- Rate limiting is per-IP in-process (`slowapi`); behind more than one worker
  it needs the Redis backend to be shared.
- API keys grant everything their owner can do. There are no scopes.

These are listed because they are absent, not because they are unimportant.
