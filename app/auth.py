"""Authentication, user management, session cookies, and API key verification."""

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import Header, HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.config import DATA_DIR, settings

USERS_FILE: Path = DATA_DIR / "users.json"
SESSION_COOKIE_NAME = "assistly_session"
SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 7  # 7 days

_serializer = URLSafeTimedSerializer(settings.secret_key, salt="assistly-auth-v1")


def _hash_password(password: str, salt: Optional[str] = None) -> str:
    """Hash a password with PBKDF2-HMAC-SHA256."""
    actual_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        actual_salt.encode("utf-8"),
        120_000,
    ).hex()
    return f"{actual_salt}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    """Constant-time verification of a PBKDF2 password hash."""
    try:
        salt, expected_digest = stored_hash.split("$", 1)
    except ValueError:
        return False
    actual_hash = _hash_password(password, salt=salt)
    _, actual_digest = actual_hash.split("$", 1)
    return hmac.compare_digest(actual_digest, expected_digest)


def _generate_client_api_key() -> str:
    """Generate a prefixed Assistly client API key."""
    return f"ast_live_{secrets.token_urlsafe(24)}"


def _load_users() -> Dict[str, Dict[str, Any]]:
    """Load users from disk, seeding the default demo account if missing."""
    if not USERS_FILE.exists():
        demo_user = {
            "email": settings.demo_email.lower(),
            "name": "Assistly Architect",
            "role": "Pipeline Admin",
            "password_hash": _hash_password(settings.demo_password),
            "client_api_key": settings.default_api_key,
            "llm_provider": settings.llm_provider,
            "llm_api_key": settings.llm_api_key,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        users = {demo_user["email"]: demo_user}
        _save_users(users)
        return users

    with USERS_FILE.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _save_users(users: Dict[str, Dict[str, Any]]) -> None:
    """Persist users dictionary to disk."""
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with USERS_FILE.open("w", encoding="utf-8") as fh:
        json.dump(users, fh, indent=2)


def authenticate_user(email: str, password: str) -> Optional[Dict[str, Any]]:
    """Verify user credentials and return user record if valid."""
    users = _load_users()
    user = users.get(email.strip().lower())
    if not user:
        return None
    if not _verify_password(password, user["password_hash"]):
        return None
    return user


def register_user(
    name: str,
    email: str,
    password: str,
    llm_provider: str = "gemini",
    llm_api_key: str = "",
) -> Dict[str, Any]:
    """Create a new user account with its own Assistly API key."""
    normalized_email = email.strip().lower()
    if not normalized_email or "@" not in normalized_email:
        raise ValueError("Please provide a valid email address.")
    if len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")

    users = _load_users()
    if normalized_email in users:
        raise ValueError("An account with this email already exists.")

    provider = llm_provider.lower() if llm_provider.lower() in {"gemini", "openai"} else "gemini"
    record = {
        "email": normalized_email,
        "name": name.strip() or normalized_email.split("@")[0].title(),
        "role": "RAG Builder",
        "password_hash": _hash_password(password),
        "client_api_key": _generate_client_api_key(),
        "llm_provider": provider,
        "llm_api_key": llm_api_key.strip(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    users[normalized_email] = record
    _save_users(users)
    return record


def update_user_llm_settings(
    email: str,
    llm_provider: Optional[str] = None,
    llm_api_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Update a user's external LLM provider and API key."""
    users = _load_users()
    user = users.get(email.lower())
    if not user:
        return None
    if llm_provider and llm_provider.lower() in {"gemini", "openai"}:
        user["llm_provider"] = llm_provider.lower()
    if llm_api_key is not None:
        user["llm_api_key"] = llm_api_key.strip()
    _save_users(users)
    return user


def regenerate_client_api_key(email: str) -> Optional[str]:
    """Rotate the user's Assistly client API key."""
    users = _load_users()
    user = users.get(email.lower())
    if not user:
        return None
    new_key = _generate_client_api_key()
    user["client_api_key"] = new_key
    _save_users(users)
    return new_key


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Lookup user record by email."""
    users = _load_users()
    return users.get(email.strip().lower())


def get_user_by_api_key(api_key: str) -> Optional[Dict[str, Any]]:
    """Lookup user record by Assistly client API key (constant-time comparison)."""
    if not api_key:
        return None
    users = _load_users()
    for user in users.values():
        candidate = user.get("client_api_key", "")
        if candidate and hmac.compare_digest(candidate, api_key.strip()):
            return user
    return None


def create_session_token(email: str) -> str:
    """Create a signed session cookie token."""
    return _serializer.dumps({"email": email.lower()})


def read_session_token(token: str) -> Optional[str]:
    """Decode and validate a signed session cookie token."""
    if not token:
        return None
    try:
        payload = _serializer.loads(token, max_age=SESSION_MAX_AGE_SECONDS)
        return payload.get("email")
    except (BadSignature, SignatureExpired):
        return None


def get_current_session_user(request: Request) -> Optional[Dict[str, Any]]:
    """Return the authenticated user from the session cookie, or None."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    email = read_session_token(token or "")
    if not email:
        return None
    return get_user_by_email(email)


def require_authenticated_actor(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
) -> Dict[str, Any]:
    """Authenticate either via Assistly X-API-Key header or valid browser session cookie."""
    if x_api_key:
        user = get_user_by_api_key(x_api_key)
        if not user:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid Assistly API key in X-API-Key header.",
            )
        return user

    user = get_current_session_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Sign in or pass a valid X-API-Key header.",
        )
    return user


def mask_api_key(key: str) -> str:
    """Return a safely masked representation of an API key for UI display."""
    if not key:
        return ""
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"
