import hashlib
import re
import uuid
from datetime import datetime, timedelta, timezone
from functools import wraps
from pathlib import Path

import jwt
from flask import current_app, g, jsonify, request
from werkzeug.utils import secure_filename

from app.extensions import db
from app.models import User

EMAIL_REGEX = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


def validate_email_format(email: str) -> str | None:
    if not email or not isinstance(email, str) or not email.strip():
        return "Email address is required."
    cleaned = email.strip().lower()
    if len(cleaned) > 255 or not EMAIL_REGEX.match(cleaned):
        return "Please enter a valid email address."
    return None


def validate_password_strength(password: str, min_length: int = 8) -> str | None:
    if not password or not isinstance(password, str):
        return "Password is required."
    if len(password) < min_length:
        return f"Password must be at least {min_length} characters long."
    if not re.search(r"[A-Za-z]", password) or not re.search(r"[0-9]", password):
        return "Password must contain at least one letter and one number."
    return None


def hash_reset_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def generate_access_token(user: User, remember_me: bool = False) -> str:
    now = datetime.now(timezone.utc)
    ttl = (
        current_app.config["JWT_REMEMBER_EXPIRES"]
        if remember_me
        else current_app.config["JWT_ACCESS_EXPIRES"]
    )
    payload = {
        "sub": str(user.id),
        "role": user.role,
        "tv": user.token_version,
        "iat": int(now.timestamp()),
        "exp": int((now + ttl).timestamp()),
    }
    return jwt.encode(
        payload,
        current_app.config["JWT_SECRET_KEY"],
        algorithm=current_app.config.get("JWT_ALGORITHM", "HS256"),
    )


def decode_access_token(token: str) -> dict:
    return jwt.decode(
        token,
        current_app.config["JWT_SECRET_KEY"],
        algorithms=[current_app.config.get("JWT_ALGORITHM", "HS256")],
    )


def _extract_bearer_token() -> str | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ", 1)[1].strip()
    return token or None


def auth_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        token = _extract_bearer_token()
        if not token:
            return jsonify({"error": "Authentication credentials were not provided."}), 401

        try:
            payload = decode_access_token(token)
            user_id = int(payload.get("sub", 0))
            token_version = payload.get("tv")
        except jwt.ExpiredSignatureError:
            return jsonify({"error": "Session token has expired. Please sign in again."}), 401
        except (jwt.InvalidTokenError, ValueError, TypeError):
            return jsonify({"error": "Invalid authentication token."}), 401

        user = db.session.get(User, user_id)
        if not user or user.token_version != token_version:
            return jsonify({"error": "Session is no longer valid. Please sign in again."}), 401

        if user.account_status != "active":
            return (
                jsonify(
                    {
                        "error": f"Account status '{user.account_status}' is not permitted to access this resource."
                    }
                ),
                403,
            )

        g.current_user = user
        return fn(*args, **kwargs)

    return wrapper


def role_required(*allowed_roles: str):
    def decorator(fn):
        @wraps(fn)
        @auth_required
        def wrapper(*args, **kwargs):
            if g.current_user.role not in allowed_roles:
                return (
                    jsonify(
                        {
                            "error": "Forbidden: your role does not have permission for this action."
                        }
                    ),
                    403,
                )
            return fn(*args, **kwargs)

        return wrapper

    return decorator


def is_allowed_image_filename(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    ext = Path(filename).suffix.lower().lstrip(".")
    return ext in current_app.config["ALLOWED_IMAGE_EXTENSIONS"]


def safe_unique_filename(filename: str) -> str:
    cleaned = secure_filename(filename) or "upload.jpg"
    ext = Path(cleaned).suffix.lower() or ".jpg"
    stem = Path(cleaned).stem[:40]
    return f"{uuid.uuid4().hex}_{stem}{ext}"
