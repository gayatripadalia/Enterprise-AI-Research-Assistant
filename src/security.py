from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import UTC, datetime, timedelta

PASSWORD_MAX_BYTES = 128
SESSION_DAYS = 7


def hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=2**14,
        r=8,
        p=1,
        dklen=64,
    )
    return derived.hex(), salt.hex()


def verify_password(
    password: str,
    expected_hash: str,
    salt_hex: str,
) -> bool:
    candidate, _ = hash_password(password, salt_hex)
    return hmac.compare_digest(candidate, expected_hash)


def create_session_token(*, lifetime: timedelta | None = None) -> tuple[str, str, str]:
    token = secrets.token_urlsafe(32)
    token_hash = hash_session_token(token)
    expires_at = (
        datetime.now(UTC) + (lifetime or timedelta(days=SESSION_DAYS))
    ).isoformat()
    return token, token_hash, expires_at


def hash_session_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
