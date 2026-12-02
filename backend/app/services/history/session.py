"""Backend-owned HMAC-signed HttpOnly session management."""

import hashlib
import hmac
import secrets
from pathlib import Path
from typing import Tuple

from fastapi import Request, Response

from app.config import get_settings

SESSION_COOKIE_NAME = "rhetoriclens_session"
_cached_secret: str | None = None


def _get_signing_secret() -> str:
    global _cached_secret
    if _cached_secret:
        return _cached_secret

    settings = get_settings()
    if settings.session_secret.strip():
        _cached_secret = settings.session_secret.strip()
        return _cached_secret

    backend_dir = Path(__file__).resolve().parent.parent.parent.parent
    secret_file = backend_dir / ".session_secret"
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if stored:
            _cached_secret = stored
            return _cached_secret

    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    _cached_secret = generated
    return _cached_secret


def _sign_session_id(session_id: str) -> str:
    secret = _get_signing_secret().encode("utf-8")
    sig = hmac.new(secret, session_id.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{session_id}.{sig}"


def _verify_cookie(raw_cookie: str) -> str | None:
    if not raw_cookie or "." not in raw_cookie:
        return None
    session_id, provided_sig = raw_cookie.rsplit(".", 1)
    if not session_id or not provided_sig:
        return None
    expected_token = _sign_session_id(session_id)
    _, expected_sig = expected_token.rsplit(".", 1)
    if hmac.compare_digest(provided_sig, expected_sig):
        return session_id
    return None


def resolve_session(request: Request) -> Tuple[str, bool]:
    """Return (verified_session_id, is_new_session). Never trusts client-supplied IDs."""
    raw_cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if raw_cookie:
        verified = _verify_cookie(raw_cookie)
        if verified:
            return verified, False
    return secrets.token_urlsafe(24), True


def attach_session_cookie(response: Response, session_id: str) -> None:
    """Set signed HttpOnly session cookie on response."""
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=_sign_session_id(session_id),
        httponly=True,
        samesite="lax",
        secure=False,
        path="/",
        max_age=60 * 60 * 24 * 30,
    )
