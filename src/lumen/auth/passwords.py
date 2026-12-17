"""Password hashing and policy validation using stdlib scrypt (RFC 7914)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

DEFAULT_SCRYPT_N = 16384
DEFAULT_SCRYPT_R = 8
DEFAULT_SCRYPT_P = 1
SCRYPT_DKLEN = 32
SALT_BYTES = 16
MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_LENGTH = 1024


class PasswordPolicyError(ValueError):
    """Raised when a candidate password violates complexity or safety rules."""


def validate_password_policy(password: str, *, username: str | None = None) -> None:
    """Validate that ``password`` meets minimum length and hygiene requirements."""
    if not isinstance(password, str):
        raise PasswordPolicyError("password must be a string")
    if "\x00" in password:
        raise PasswordPolicyError("password must not contain null bytes")
    if not password.strip():
        raise PasswordPolicyError("password must not be blank or whitespace-only")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"password must be at least {MIN_PASSWORD_LENGTH} characters long"
        )
    if len(password) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"password must not exceed {MAX_PASSWORD_LENGTH} characters"
        )
    if username is not None and username.strip():
        normalized_user = username.strip().lower()
        if password.strip().lower() == normalized_user:
            raise PasswordPolicyError("password must not be identical to username")


def _scrypt_maxmem(n: int, r: int) -> int:
    # OpenSSL scrypt needs slightly more than 128 * N * r bytes.
    return max(64 * 1024 * 1024, 128 * n * r * 2)


def hash_password(
    password: str,
    *,
    n: int = DEFAULT_SCRYPT_N,
    r: int = DEFAULT_SCRYPT_R,
    p: int = DEFAULT_SCRYPT_P,
) -> str:
    """Hash ``password`` with scrypt and a 128-bit cryptographic salt."""
    if n < DEFAULT_SCRYPT_N or (n & (n - 1)) != 0 or n > 1048576:
        raise ValueError("scrypt_n must be a power of 2 between 16384 and 1048576")
    if r < DEFAULT_SCRYPT_R or r > 64:
        raise ValueError("scrypt_r must be between 8 and 64")
    if p < DEFAULT_SCRYPT_P or p > 16:
        raise ValueError("scrypt_p must be between 1 and 16")
    if not password or "\x00" in password or len(password) > MAX_PASSWORD_LENGTH:
        raise PasswordPolicyError(
            f"password must be 1-{MAX_PASSWORD_LENGTH} characters and contain no null bytes"
        )

    salt = secrets.token_bytes(SALT_BYTES)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        maxmem=_scrypt_maxmem(n, r),
        dklen=SCRYPT_DKLEN,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    digest_b64 = base64.b64encode(digest).decode("ascii")
    return f"$scrypt$n={n},r={r},p={p}${salt_b64}${digest_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify ``password`` against a serialized scrypt hash in constant time."""
    if not isinstance(password, str) or not isinstance(stored_hash, str):
        return False
    if not password or "\x00" in password or len(password) > MAX_PASSWORD_LENGTH:
        return False
    parts = stored_hash.split("$")
    # Expected: ["", "scrypt", "n=...,r=...,p=...", "<salt_b64>", "<digest_b64>"]
    if len(parts) != 5 or parts[0] != "" or parts[1] != "scrypt":
        return False
    try:
        param_map: dict[str, int] = {}
        for item in parts[2].split(","):
            key, raw_val = item.split("=", 1)
            param_map[key] = int(raw_val)
        n = param_map["n"]
        r = param_map["r"]
        p = param_map["p"]
        if n < DEFAULT_SCRYPT_N or (n & (n - 1)) != 0 or n > 1048576:
            return False
        if r < DEFAULT_SCRYPT_R or r > 64 or p < DEFAULT_SCRYPT_P or p > 16:
            return False
        salt = base64.b64decode(parts[3].encode("ascii"), validate=True)
        expected = base64.b64decode(parts[4].encode("ascii"), validate=True)
        if len(salt) < SALT_BYTES or len(expected) != SCRYPT_DKLEN:
            return False
        candidate = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            maxmem=_scrypt_maxmem(n, r),
            dklen=SCRYPT_DKLEN,
        )
    except Exception:
        return False
    return hmac.compare_digest(candidate, expected)
