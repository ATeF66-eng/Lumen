"""Cryptographic token signing, verification, and hashing helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime

_SESSION_TOKEN_PREFIX = "lmn1"
_API_KEY_PREFIX = "lmn_k_"
_MAX_SESSION_TOKEN_LENGTH = 4096
_EXPECTED_TOKEN_CLAIMS = frozenset({"sid", "uid", "ver", "iat", "exp", "typ"})


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64u_decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode((text + padding).encode("ascii"))


def hash_token(raw_token: str) -> str:
    """Return SHA-256 hex digest of a session token or API key for database storage."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class SignedTokenPayload:
    """Verified claims extracted from a signed Lumen session token."""

    session_id: str
    user_id: str
    token_version: int
    issued_at: datetime
    expires_at: datetime
    token_type: str


def sign_session_token(
    *,
    session_id: str,
    user_id: str,
    token_version: int,
    issued_at: datetime,
    expires_at: datetime,
    secret: str,
) -> str:
    """Create an HMAC-SHA256 signed bearer/session token."""
    normalized_secret = secret.strip() if isinstance(secret, str) else ""
    if len(normalized_secret) < 32:
        raise ValueError("signing secret must be at least 32 characters")
    payload = {
        "sid": session_id,
        "uid": user_id,
        "ver": int(token_version),
        "iat": int(issued_at.astimezone(UTC).timestamp()),
        "exp": int(expires_at.astimezone(UTC).timestamp()),
        "typ": "session",
    }
    encoded_payload = _b64u_encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signing_input = f"{_SESSION_TOKEN_PREFIX}.{encoded_payload}".encode("ascii")
    signature = hmac.new(normalized_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{_SESSION_TOKEN_PREFIX}.{encoded_payload}.{_b64u_encode(signature)}"


def verify_session_token(
    token: str,
    *,
    secret: str,
    now: datetime | None = None,
) -> SignedTokenPayload | None:
    """Verify signature, structure, and expiration of a signed session token."""
    normalized_secret = secret.strip() if isinstance(secret, str) else ""
    if (
        not isinstance(token, str)
        or not token
        or len(token) > _MAX_SESSION_TOKEN_LENGTH
        or len(normalized_secret) < 32
    ):
        return None
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != _SESSION_TOKEN_PREFIX:
        return None
    _, encoded_payload, encoded_sig = parts
    if not encoded_payload or not encoded_sig:
        return None
    signing_input = f"{_SESSION_TOKEN_PREFIX}.{encoded_payload}".encode("ascii")
    expected_sig = hmac.new(
        normalized_secret.encode("utf-8"), signing_input, hashlib.sha256
    ).digest()
    try:
        provided_sig = _b64u_decode(encoded_sig)
    except Exception:
        return None
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    try:
        raw_payload = json.loads(_b64u_decode(encoded_payload).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(raw_payload, dict) or set(raw_payload.keys()) != _EXPECTED_TOKEN_CLAIMS:
        return None
    if raw_payload.get("typ") != "session":
        return None
    sid = raw_payload.get("sid")
    uid = raw_payload.get("uid")
    ver = raw_payload.get("ver")
    iat = raw_payload.get("iat")
    exp = raw_payload.get("exp")
    if (
        not isinstance(sid, str)
        or not sid
        or len(sid) > 64
        or not isinstance(uid, str)
        or not uid
        or len(uid) > 36
        or isinstance(ver, bool)
        or not isinstance(ver, int)
        or ver < 1
        or isinstance(iat, bool)
        or not isinstance(iat, int)
        or iat < 0
        or isinstance(exp, bool)
        or not isinstance(exp, int)
        or exp <= iat
    ):
        return None
    current = (now or datetime.now(UTC)).astimezone(UTC)
    if exp <= int(current.timestamp()):
        return None
    return SignedTokenPayload(
        session_id=sid,
        user_id=uid,
        token_version=ver,
        issued_at=datetime.fromtimestamp(iat, tz=UTC),
        expires_at=datetime.fromtimestamp(exp, tz=UTC),
        token_type="session",
    )


def generate_api_key() -> tuple[str, str, str]:
    """Generate a high-entropy API key returning ``(raw_key, key_prefix, key_hash)``."""
    identifier = secrets.token_hex(4)
    secret_part = secrets.token_urlsafe(32)
    raw_key = f"{_API_KEY_PREFIX}{identifier}_{secret_part}"
    key_prefix = raw_key[:14]
    return raw_key, key_prefix, hash_token(raw_key)
