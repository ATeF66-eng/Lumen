"""Optional API-key authentication.

When ``LUMEN_API_KEY`` is unset the local API is open and logs a warning. When it is set, every
endpoint except ``/health`` requires the key in the ``X-API-Key`` header.
"""

from __future__ import annotations

import secrets

from fastapi import HTTPException, Request, status

from lumen.config import Settings


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def require_api_key(request: Request) -> None:
    """Reject the request when a configured API key is missing or wrong."""
    expected = _settings(request).api_key
    if expected is None:
        return
    provided = request.headers.get("X-API-Key")
    if provided is None or not secrets.compare_digest(provided, expected.get_secret_value()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )


def authenticated_actor(request: Request) -> str:
    """Return the audit actor after enforcing authentication."""
    require_api_key(request)
    return "local" if _settings(request).api_key is None else "api"
