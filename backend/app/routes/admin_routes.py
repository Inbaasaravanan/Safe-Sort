import json
from pathlib import Path

from flask import Blueprint, current_app, g, jsonify, request
from sqlalchemy import func

from app.extensions import db
from app.models import (
    ActivityLog,
    DatasetMetadata,
    ModelMetadata,
    Prediction,
    Review,
    User,
)
from app.utils.audit import log_activity
from app.utils.security import (
    role_required,
    validate_email_format,
    validate_password_strength,
)

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")

VALID_ROLES = {"admin", "operator", "supervisor"}
VALID_STATUSES = {"active", "pending_approval", "inactive", "rejected"}


@admin_bp.get("/dashboard")
@role_required("admin")
def admin_dashboard():
    total_users = User.query.count()
    active_operators = User.query.filter_by(
        role="operator", account_status="active"
    ).count()
    pending_supervisor_approvals = User.query.filter_by(
        role="supervisor", account_status="pending_approval"
    ).count()

    total_predictions = Prediction.query.count()
    accepted_predictions = Prediction.query.filter_by(final_decision="ACCEPT").count()
    rejected_predictions = Prediction.query.filter(
        Prediction.final_decision.in_(["REJECT-UNKNOWN", "REJECT-UNCERTAIN"])
    ).count()
    pending_reviews = Review.query.filter_by(review_status="pending").count()

    model_meta = ModelMetadata.query.first()
    dataset_meta = DatasetMetadata.query.first()
    recent_logs = (
        ActivityLog.query.order_by(ActivityLog.timestamp.desc()).limit(10).all()
    )

    model_dict = model_meta.to_dict() if model_meta else None
    dataset_dict = dataset_meta.to_dict() if dataset_meta else None
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    if prefer_v3 and model_dict is not None:
        from app.services.bootstrap_service import resolve_checkpoint_and_config, resolve_dataset_config_path

        resolved_ckpt, resolved_cfg = resolve_checkpoint_and_config(
            Path(current_app.config["MODEL_DIR"]), prefer_v3=True
        )
        if "v3" in resolved_ckpt.parts and resolved_ckpt.is_file() and resolved_cfg.is_file():
            try:
                mcfg = json.loads(resolved_cfg.read_text(encoding="utf-8"))
                model_dict["model_version"] = mcfg.get("model_version", model_dict.get("model_version"))
                model_dict["model_file_path"] = str(resolved_ckpt)
                model_dict["calibration_temperature"] = (mcfg.get("calibration") or {}).get(
                    "temperature", model_dict.get("calibration_temperature")
                )
                model_dict["ood_threshold"] = (mcfg.get("ood_params") or {}).get(
                    "tau_ood_familiarity", model_dict.get("ood_threshold")
                )
                model_dict["validation_metrics"] = mcfg.get(
                    "validation_metrics", model_dict.get("validation_metrics")
                )
            except (OSError, ValueError):
                pass
        if dataset_dict is not None:
            ds_cfg_path = resolve_dataset_config_path(
                Path(dataset_dict.get("dataset_path") or current_app.config["MEDBIN_DATASET_PATH"]),
                prefer_v3=True,
            )
            if ds_cfg_path.is_file():
                try:
                    dcfg = json.loads(ds_cfg_path.read_text(encoding="utf-8"))
                    dataset_dict["dataset_name"] = dcfg.get("dataset_name", dataset_dict.get("dataset_name"))
                    dataset_dict["dataset_version"] = dcfg.get("dataset_version", dataset_dict.get("dataset_version"))
                    dataset_dict["number_of_verified_classes"] = int(
                        dcfg.get("number_of_verified_classes", dataset_dict.get("number_of_verified_classes") or 0)
                    )
                except (OSError, ValueError):
                    pass

    return jsonify(
        {
            "stats": {
                "total_users": total_users,
                "active_operators": active_operators,
                "pending_supervisor_approvals": pending_supervisor_approvals,
                "total_predictions": total_predictions,
                "accepted_predictions": accepted_predictions,
                "rejected_predictions": rejected_predictions,
                "pending_reviews": pending_reviews,
            },
            "model": model_dict,
            "dataset": dataset_dict,
            "recent_logs": [entry.to_dict() for entry in recent_logs],
        }
    )


@admin_bp.get("/users")
@role_required("admin")
def list_users():
    role_filter = (request.args.get("role") or "").strip().lower()
    status_filter = (request.args.get("status") or "").strip().lower()
    search = (request.args.get("search") or "").strip().lower()

    query = User.query
    if role_filter in VALID_ROLES:
        query = query.filter_by(role=role_filter)
    if status_filter in VALID_STATUSES:
        query = query.filter_by(account_status=status_filter)
    if search:
        like_expr = f"%{search}%"
        query = query.filter(
            (User.name.ilike(like_expr)) | (User.email.ilike(like_expr))
        )

    users = query.order_by(User.created_at.desc()).all()
    return jsonify({"users": [u.to_dict() for u in users]})


@admin_bp.post("/users")
@role_required("admin")
def create_user():
    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    role = (data.get("role") or "operator").strip().lower()
    account_status = (data.get("account_status") or "active").strip().lower()

    if len(name) < 2 or len(name) > 120:
        return jsonify({"error": "Name must be between 2 and 120 characters."}), 400

    email_err = validate_email_format(email)
    if email_err:
        return jsonify({"error": email_err}), 400

    pwd_err = validate_password_strength(password)
    if pwd_err:
        return jsonify({"error": pwd_err}), 400

    if role not in VALID_ROLES:
        return jsonify({"error": "Invalid role specified."}), 400

    if account_status not in VALID_STATUSES:
        return jsonify({"error": "Invalid account status specified."}), 400

    if User.query.filter_by(email=email).first():
        return jsonify({"error": "A user with this email already exists."}), 409

    user = User(
        name=name,
        email=email,
        role=role,
        account_status=account_status,
    )
    user.set_password(password)
    db.session.add(user)
    db.session.flush()

    log_activity(
        g.current_user.id,
        "ADMIN_CREATED_USER",
        f"Created {role} user '{email}' with status '{account_status}'.",
    )
    db.session.commit()

    return jsonify({"message": "User created successfully.", "user": user.to_dict()}), 201


@admin_bp.patch("/users/<int:user_id>")
@role_required("admin")
def update_user(user_id: int):
    target = db.get_or_404(User, user_id)
    data = request.get_json(silent=True) or {}

    new_role = data.get("role")
    new_status = data.get("account_status")
    changes = []

    if new_role is not None:
        new_role = str(new_role).strip().lower()
        if new_role not in VALID_ROLES:
            return jsonify({"error": "Invalid role specified."}), 400
        if target.id == g.current_user.id and new_role != target.role:
            return (
                jsonify({"error": "You cannot modify your own administrator role."}),
                400,
            )
        if new_role != target.role:
            changes.append(f"role: {target.role} -> {new_role}")
            target.role = new_role
            target.token_version += 1

    if new_status is not None:
        new_status = str(new_status).strip().lower()
        if new_status not in VALID_STATUSES:
            return jsonify({"error": "Invalid account status specified."}), 400
        if target.id == g.current_user.id and new_status != "active":
            return (
                jsonify({"error": "You cannot deactivate your own active session."}),
                400,
            )
        if new_status != target.account_status:
            changes.append(f"status: {target.account_status} -> {new_status}")
            target.account_status = new_status
            if new_status != "active":
                target.token_version += 1

    if not changes:
        return jsonify({"message": "No changes detected.", "user": target.to_dict()})

    log_activity(
        g.current_user.id,
        "ADMIN_UPDATED_USER",
        f"Updated user #{target.id} ({target.email}): {', '.join(changes)}.",
    )
    db.session.commit()

    return jsonify({"message": "User updated successfully.", "user": target.to_dict()})


@admin_bp.get("/predictions")
@role_required("admin")
def list_all_predictions():
    predictions = Prediction.query.order_by(Prediction.created_at.desc()).limit(200).all()
    return jsonify(
        {
            "predictions": [
                p.to_dict(include_operator=True) for p in predictions
            ]
        }
    )


@admin_bp.get("/reviews")
@role_required("admin")
def list_all_reviews():
    reviews = Review.query.order_by(Review.created_at.desc()).limit(200).all()
    return jsonify(
        {"reviews": [r.to_dict(include_prediction=True) for r in reviews]}
    )


@admin_bp.get("/model-status")
@role_required("admin")
def admin_model_status():
    model_meta = ModelMetadata.query.first()
    if not model_meta:
        return jsonify({"model": None, "weights_present": False})
    model_dict = model_meta.to_dict()
    model_dir = Path(current_app.config["MODEL_DIR"])
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    from app.services.bootstrap_service import resolve_checkpoint_and_config

    resolved_ckpt, resolved_cfg = resolve_checkpoint_and_config(model_dir, prefer_v3=prefer_v3)
    if prefer_v3 and "v3" in resolved_ckpt.parts and resolved_ckpt.is_file():
        weights_present = True
        if resolved_cfg.is_file():
            try:
                cfg = json.loads(resolved_cfg.read_text(encoding="utf-8"))
                model_dict["model_version"] = cfg.get("model_version", model_dict.get("model_version"))
                model_dict["model_file_path"] = str(resolved_ckpt)
                model_dict["calibration_temperature"] = (cfg.get("calibration") or {}).get(
                    "temperature", model_dict.get("calibration_temperature")
                )
                model_dict["ood_threshold"] = (cfg.get("ood_params") or {}).get(
                    "tau_ood_familiarity", model_dict.get("ood_threshold")
                )
                model_dict["validation_metrics"] = cfg.get(
                    "validation_metrics", model_dict.get("validation_metrics")
                )
            except (OSError, ValueError):
                pass
    else:
        weights_present = Path(model_meta.model_file_path).exists()
    return jsonify({"model": model_dict, "weights_present": weights_present})


@admin_bp.get("/dataset")
@role_required("admin")
def get_dataset_metadata():
    dataset_meta = DatasetMetadata.query.first()
    if not dataset_meta:
        return jsonify({"dataset": None, "path_exists": False})
    return jsonify(
        {
            "dataset": dataset_meta.to_dict(),
            "path_exists": Path(dataset_meta.dataset_path).exists(),
        }
    )


@admin_bp.patch("/dataset")
@role_required("admin")
def update_dataset_metadata():
    dataset_meta = DatasetMetadata.query.first()
    if not dataset_meta:
        return jsonify({"error": "Dataset metadata record not initialized."}), 404

    data = request.get_json(silent=True) or {}
    if "dataset_path" in data and str(data["dataset_path"]).strip():
        candidate_path = str(data["dataset_path"]).strip()
        dataset_meta.dataset_path = candidate_path
        if dataset_meta.dataset_status in {"not_configured", "pending_inspection"}:
            dataset_meta.dataset_status = (
                "pending_inspection"
                if Path(candidate_path).exists()
                else "not_configured"
            )

    if "dataset_version" in data and str(data["dataset_version"]).strip():
        dataset_meta.dataset_version = str(data["dataset_version"]).strip()[:64]

    if "notes" in data:
        dataset_meta.notes = str(data["notes"]).strip()

    log_activity(
        g.current_user.id,
        "ADMIN_UPDATED_DATASET_METADATA",
        f"Updated dataset metadata path/notes ({dataset_meta.dataset_path}).",
    )
    db.session.commit()

    return jsonify(
        {
            "message": "Dataset metadata updated.",
            "dataset": dataset_meta.to_dict(),
            "path_exists": Path(dataset_meta.dataset_path).exists(),
        }
    )


@admin_bp.get("/logs")
@role_required("admin")
def list_activity_logs():
    logs = ActivityLog.query.order_by(ActivityLog.timestamp.desc()).limit(100).all()
    return jsonify({"logs": [entry.to_dict() for entry in logs]})


@admin_bp.get("/analytics")
@role_required("admin")
def admin_analytics():
    decision_rows = (
        db.session.query(Prediction.final_decision, func.count(Prediction.id))
        .group_by(Prediction.final_decision)
        .all()
    )
    category_rows = (
        db.session.query(Prediction.waste_category, func.count(Prediction.id))
        .filter(Prediction.waste_category.isnot(None))
        .group_by(Prediction.waste_category)
        .all()
    )
    review_rows = (
        db.session.query(Review.review_status, func.count(Review.id))
        .group_by(Review.review_status)
        .all()
    )
    role_rows = (
        db.session.query(User.role, func.count(User.id))
        .group_by(User.role)
        .all()
    )

    return jsonify(
        {
            "decision_distribution": [
                {"name": name, "count": count} for name, count in decision_rows
            ],
            "category_distribution": [
                {"name": name, "count": count} for name, count in category_rows
            ],
            "review_distribution": [
                {"name": name, "count": count} for name, count in review_rows
            ],
            "user_roles": [
                {"name": name, "count": count} for name, count in role_rows
            ],
        }
    )
