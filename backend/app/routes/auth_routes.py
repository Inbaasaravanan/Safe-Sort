import secrets
from datetime import datetime, timedelta, timezone

from flask import Blueprint, current_app, g, jsonify, request

from app.extensions import db
from app.models import User
from app.utils.audit import log_activity
from app.utils.security import (
    auth_required,
    generate_access_token,
    hash_reset_token,
    validate_email_format,
    validate_password_strength,
)

auth_bp = Blueprint("auth", __name__, url_prefix="/auth")

ALLOWED_SELF_REG_ROLES = {"operator", "supervisor"}


@auth_bp.post("/register")
def register():
    data = request.get_json(silent=True) or {}

    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    requested_role = (data.get("requested_role") or "operator").strip().lower()

    if len(name) < 2 or len(name) > 120:
        return jsonify({"error": "Full name must be between 2 and 120 characters."}), 400

    email_err = validate_email_format(email)
    if email_err:
        return jsonify({"error": email_err}), 400

    pwd_err = validate_password_strength(password)
    if pwd_err:
        return jsonify({"error": pwd_err}), 400

    if requested_role == "admin":
        return (
            jsonify(
                {
                    "error": "Administrator accounts cannot be created via public registration."
                }
            ),
            403,
        )

    if requested_role not in ALLOWED_SELF_REG_ROLES:
        return (
            jsonify(
                {
                    "error": "Requested role must be either 'operator' or 'supervisor'."
                }
            ),
            400,
        )

    existing_user = User.query.filter_by(email=email).first()
    if existing_user:
        return (
            jsonify({"error": "An account with this email address already exists."}),
            409,
        )

    account_status = (
        "pending_approval" if requested_role == "supervisor" else "active"
    )

    user = User(
        name=name,
        email=email,
        role=requested_role,
        account_status=account_status,
    )
    user.set_password(password)

    db.session.add(user)
    db.session.flush()
    log_activity(
        user.id,
        "USER_REGISTERED",
        f"Registered new {requested_role} account ({email}) with status '{account_status}'.",
    )
    db.session.commit()

    message = (
        "Registration submitted. Supervisor accounts require Administrator approval before sign-in."
        if account_status == "pending_approval"
        else "Operator registration complete. You can now sign in with your credentials."
    )

    return jsonify({"message": message, "user": user.to_dict()}), 201


@auth_bp.post("/login")
def login():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    remember_me = bool(data.get("remember_me", False))

    email_err = validate_email_format(email)
    if email_err or not password:
        return jsonify({"error": "Valid email address and password are required."}), 400

    user = User.query.filter_by(email=email).first()
    if not user or not user.check_password(password):
        return jsonify({"error": "Invalid email address or password."}), 401

    if user.account_status == "pending_approval":
        return (
            jsonify(
                {
                    "error": "Your Supervisor account is pending Administrator approval."
                }
            ),
            403,
        )

    if user.account_status != "active":
        return (
            jsonify(
                {
                    "error": f"This account is '{user.account_status}'. Contact an Administrator."
                }
            ),
            403,
        )

    token = generate_access_token(user, remember_me=remember_me)
    log_activity(user.id, "USER_LOGIN", f"Signed in ({user.role}).")
    db.session.commit()

    return jsonify({"token": token, "user": user.to_dict()})


@auth_bp.post("/logout")
@auth_required
def logout():
    user = g.current_user
    user.token_version += 1
    log_activity(user.id, "USER_LOGOUT", "Signed out and revoked current session token.")
    db.session.commit()
    return jsonify({"message": "Signed out successfully."})


@auth_bp.get("/me")
@auth_required
def get_me():
    return jsonify({"user": g.current_user.to_dict()})


@auth_bp.post("/forgot-password")
def forgot_password():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()

    email_err = validate_email_format(email)
    if email_err:
        return jsonify({"error": email_err}), 400

    user = User.query.filter_by(email=email).first()
    if user and user.account_status == "active":
        raw_token = secrets.token_urlsafe(32)
        user.reset_token_hash = hash_reset_token(raw_token)
        expires_mins = current_app.config.get("RESET_TOKEN_EXPIRES_MINUTES", 30)
        user.reset_token_expires_at = datetime.now(timezone.utc) + timedelta(
            minutes=expires_mins
        )
        log_activity(
            user.id,
            "PASSWORD_RESET_REQUESTED",
            "Generated password reset token.",
        )
        db.session.commit()

        # In local development without an email server, log to server console only (never expose in API response)
        current_app.logger.info(
            "Password reset token issued for user_id=%s (valid %s mins): %s",
            user.id,
            expires_mins,
            raw_token,
        )

    return jsonify(
        {
            "message": "If an active account matches that email address, password reset instructions have been issued."
        }
    )


@auth_bp.post("/reset-password")
def reset_password():
    data = request.get_json(silent=True) or {}
    raw_token = (data.get("token") or "").strip()
    new_password = data.get("password") or ""

    if not raw_token:
        return jsonify({"error": "Password reset token is required."}), 400

    pwd_err = validate_password_strength(new_password)
    if pwd_err:
        return jsonify({"error": pwd_err}), 400

    token_hash = hash_reset_token(raw_token)
    user = User.query.filter_by(reset_token_hash=token_hash).first()

    now = datetime.now(timezone.utc)
    expires_at = user.reset_token_expires_at if user else None
    if expires_at and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)

    if not user or not expires_at or expires_at < now:
        return jsonify({"error": "Invalid or expired password reset token."}), 400

    user.set_password(new_password)
    user.reset_token_hash = None
    user.reset_token_expires_at = None
    user.token_version += 1
    log_activity(user.id, "PASSWORD_RESET", "Completed password reset successfully.")
    db.session.commit()

    return jsonify({"message": "Password has been reset successfully."})
