import json
from pathlib import Path

from flask import Blueprint, current_app, g, jsonify, request, send_from_directory

from app.extensions import db
from app.models import ModelMetadata, Prediction, PredictionObject, Review
from app.services.bootstrap_service import resolve_checkpoint_and_config
from app.services.image_service import validate_upload_filename
from app.services.prediction_service import PredictionService
from app.utils.audit import log_activity
from app.utils.security import auth_required, role_required

operator_bp = Blueprint("operator", __name__)


def _load_calibrated_overrides(prefer_v3: bool = False) -> dict | None:
    if prefer_v3:
        v3_thresh = Path(current_app.config["MODEL_DIR"]) / "v3" / "calibrated_thresholds_v3.json"
        if v3_thresh.is_file():
            try:
                return json.loads(v3_thresh.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    cfg_path = current_app.config.get("CALIBRATED_THRESHOLDS_PATH")
    if not cfg_path:
        return None
    path = Path(cfg_path)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _get_prediction_service() -> PredictionService:
    model_meta = ModelMetadata.query.first()
    model_dir = Path(current_app.config["MODEL_DIR"])
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    default_ckpt, _ = resolve_checkpoint_and_config(model_dir, prefer_v3=prefer_v3)

    if prefer_v3 and "v3" in default_ckpt.parts and default_ckpt.is_file():
        ckpt_path = default_ckpt
    elif model_meta and model_meta.model_file_path and Path(model_meta.model_file_path).is_file():
        ckpt_path = Path(model_meta.model_file_path)
    else:
        ckpt_path = default_ckpt

    use_robust_fg = bool(current_app.config.get("USE_ROBUST_FOREGROUND_PREPROCESSING", False))
    use_fg_quality = bool(current_app.config.get("USE_FOREGROUND_AWARE_QUALITY", False))
    use_cal_thresh = bool(current_app.config.get("USE_CALIBRATED_THRESHOLDS", False))
    use_gpu_opt = bool(current_app.config.get("USE_GPU_KNN_AND_BATCHED_MC", True))
    use_indian_bmw = bool(current_app.config.get("USE_INDIAN_BMW_RULES", False))
    use_context_bmw = bool(current_app.config.get("USE_CONTEXT_DEPENDENT_BMW_REVIEW", False))
    use_low_quality = bool(current_app.config.get("USE_LOW_QUALITY_DECISION", False))
    use_localizer = bool(current_app.config.get("USE_LOCALIZER_DETECTOR", False))
    use_v2_verifier = bool(current_app.config.get("USE_V2_SECONDARY_VERIFIER", False))
    use_multi_object = bool(current_app.config.get("USE_MULTI_OBJECT_DETECTION", False))
    hazard_c_rej = float(current_app.config.get("HAZARD_REJECTION_COST", 2.0))
    raw_cm = (current_app.config.get("HAZARD_COST_MATRIX_JSON") or "").strip()
    hazard_cost_matrix = None
    if raw_cm:
        try:
            hazard_cost_matrix = json.loads(raw_cm)
        except ValueError:
            hazard_cost_matrix = None

    service = current_app.extensions.get("safe_sort_prediction_service")
    if (
        service is None
        or service.checkpoint_path != ckpt_path
        or service.use_robust_foreground != use_robust_fg
        or service.use_foreground_aware_quality != use_fg_quality
        or service.use_calibrated_thresholds != use_cal_thresh
        or service.use_gpu_knn_and_batched_mc != use_gpu_opt
        or service.use_indian_bmw_rules != use_indian_bmw
        or service.use_context_dependent_bmw_review != use_context_bmw
        or service.use_low_quality_decision != use_low_quality
        or service.use_localizer_detector != use_localizer
        or service.use_v2_secondary_verifier != use_v2_verifier
        or service.use_multi_object_detection != use_multi_object
        or service.hazard_rejection_cost != hazard_c_rej
        or service.hazard_cost_matrix != hazard_cost_matrix
    ):
        service = PredictionService(
            ckpt_path,
            use_robust_foreground=use_robust_fg,
            use_foreground_aware_quality=use_fg_quality,
            use_calibrated_thresholds=use_cal_thresh,
            use_gpu_knn_and_batched_mc=use_gpu_opt,
            calibrated_thresholds=_load_calibrated_overrides(prefer_v3=prefer_v3) if use_cal_thresh else None,
            use_indian_bmw_rules=use_indian_bmw,
            use_context_dependent_bmw_review=use_context_bmw,
            use_low_quality_decision=use_low_quality,
            use_localizer_detector=use_localizer,
            use_v2_secondary_verifier=use_v2_verifier,
            use_multi_object_detection=use_multi_object,
            hazard_rejection_cost=hazard_c_rej,
            hazard_cost_matrix=hazard_cost_matrix,
        )
        current_app.extensions["safe_sort_prediction_service"] = service
    return service


@operator_bp.get("/operator/dashboard")
@role_required("operator")
def operator_dashboard():
    user_id = g.current_user.id

    total = Prediction.query.filter_by(user_id=user_id).count()
    accepted = Prediction.query.filter_by(
        user_id=user_id, final_decision="ACCEPT"
    ).count()
    rejected = Prediction.query.filter(
        Prediction.user_id == user_id,
        Prediction.final_decision.in_(["REJECT-UNKNOWN", "REJECT-UNCERTAIN"]),
    ).count()
    pending_reviews = (
        Review.query.join(Prediction, Review.prediction_id == Prediction.id)
        .filter(Prediction.user_id == user_id, Review.review_status == "pending")
        .count()
    )

    recent = (
        Prediction.query.filter_by(user_id=user_id)
        .order_by(Prediction.created_at.desc())
        .limit(10)
        .all()
    )

    return jsonify(
        {
            "stats": {
                "total_predictions": total,
                "accepted_predictions": accepted,
                "rejected_predictions": rejected,
                "pending_reviews": pending_reviews,
            },
            "recent_predictions": [item.to_dict() for item in recent],
        }
    )


@operator_bp.get("/operator/predictions")
@role_required("operator")
def operator_predictions():
    items = (
        Prediction.query.filter_by(user_id=g.current_user.id)
        .order_by(Prediction.created_at.desc())
        .all()
    )
    return jsonify({"predictions": [item.to_dict() for item in items]})


@operator_bp.post("/predictions")
@role_required("operator")
def create_prediction():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided under field 'image'."}), 400

    image_file = request.files["image"]
    err_msg = validate_upload_filename(image_file.filename if image_file else "")
    if err_msg:
        return jsonify({"error": err_msg}), 400

    inspection_mode = (request.form.get("inspection_mode") or "auto").strip().lower()
    if inspection_mode not in {"auto", "single", "multi"}:
        return (
            jsonify(
                {
                    "error": (
                        "Invalid inspection_mode. Expected 'auto', 'single', or 'multi'."
                    )
                }
            ),
            400,
        )

    service = _get_prediction_service()
    if not service.is_ready():
        return (
            jsonify(
                {
                    "error": (
                        "Machine learning model is not configured. Please contact the administrator."
                    ),
                    "model_ready": False,
                }
            ),
            503,
        )

    try:
        prediction = service.run_and_store_prediction(
            user_id=g.current_user.id,
            file_storage=image_file,
            upload_dir=current_app.config["UPLOAD_FOLDER"],
            gradcam_dir=current_app.config["GRADCAM_FOLDER"],
            inspection_mode=inspection_mode,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        current_app.logger.exception("Prediction inference failed")
        return jsonify({"error": f"Prediction processing failed: {exc}"}), 500

    return (
        jsonify(
            {
                "message": "Image analyzed successfully.",
                "prediction": prediction.to_dict(),
            }
        ),
        201,
    )


@operator_bp.post("/predictions/<int:prediction_id>/request-review")
@role_required("operator")
def request_human_review(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    if prediction.user_id != g.current_user.id:
        return (
            jsonify({"error": "Forbidden: you may only escalate your own predictions."}),
            403,
        )

    if prediction.review is not None:
        return jsonify(
            {
                "message": "A review record already exists for this prediction.",
                "review": prediction.review.to_dict(),
            }
        )

    review = Review(
        prediction_id=prediction.id,
        original_prediction=prediction.predicted_class,
        review_status="pending",
    )
    db.session.add(review)
    log_activity(
        g.current_user.id,
        "OPERATOR_REQUESTED_REVIEW",
        f"Escalated prediction #{prediction.id} for supervisor human verification.",
    )
    db.session.commit()

    return (
        jsonify(
            {
                "message": "Prediction escalated to the supervisor review queue.",
                "review": review.to_dict(),
            }
        ),
        201,
    )


@operator_bp.get("/predictions/<int:prediction_id>")
@auth_required
def get_prediction_detail(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)

    if (
        g.current_user.role == "operator"
        and prediction.user_id != g.current_user.id
    ):
        return (
            jsonify(
                {
                    "error": "Forbidden: operators cannot access another user's prediction record."
                }
            ),
            403,
        )

    return jsonify(
        {
            "prediction": prediction.to_dict(include_operator=True),
            "review": prediction.review.to_dict() if prediction.review else None,
        }
    )


@operator_bp.get("/predictions/<int:prediction_id>/analysis")
@auth_required
def get_prediction_uncertainty_analysis(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    if (
        g.current_user.role == "operator"
        and prediction.user_id != g.current_user.id
    ):
        return jsonify({"error": "Forbidden."}), 403

    data = prediction.to_dict()
    return jsonify(
        {
            "prediction_id": prediction.id,
            "predicted_class": data["predicted_class"],
            "waste_category": data["waste_category"],
            "top_3_predictions": data["top_3_predictions"],
            "uncertainty_signals": {
                "raw_confidence": data["raw_confidence"],
                "max_softmax_prob": data["max_softmax_prob"],
                "calibrated_confidence": data["calibrated_confidence"],
                "top2_margin": data["top2_margin"],
                "predictive_entropy": data["predictive_entropy"],
                "normalized_entropy": data["normalized_entropy"],
                "mutual_information": data["mutual_information"],
            },
            "open_set_signals": {
                "energy_score": data["energy_score"],
                "ood_score": data["ood_score"],
                "ood_status": data["ood_status"],
                "feature_similarity": data["feature_similarity"],
                "feature_distance": data["feature_distance"],
                "mahalanobis_distance": data["mahalanobis_distance"],
                "reliability_score": data["reliability_score"],
                "signal_disagreement": data["signal_disagreement"],
            },
            "image_quality_status": data["image_quality_status"],
            "quality_details": data["quality_details"],
            "expected_misrouting_cost": data["expected_misrouting_cost"],
            "final_decision": data["final_decision"],
            "decision_category": data["decision_category"],
            "rejection_reason": data["rejection_reason"],
            "detected_objects": data.get("detected_objects", []),
            "object_count": data.get("object_count", 1),
            "is_multi_object": data.get("is_multi_object", False),
            "detection_summary": data.get("detection_summary"),
        }
    )


@operator_bp.get("/predictions/<int:prediction_id>/image")
@auth_required
def get_prediction_image(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    if (
        g.current_user.role == "operator"
        and prediction.user_id != g.current_user.id
    ):
        return jsonify({"error": "Forbidden."}), 403

    filename = Path(prediction.image_path).name
    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)


@operator_bp.get("/predictions/<int:prediction_id>/gradcam")
@auth_required
def get_prediction_gradcam(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    if (
        g.current_user.role == "operator"
        and prediction.user_id != g.current_user.id
    ):
        return jsonify({"error": "Forbidden."}), 403

    if not prediction.gradcam_path:
        return jsonify({"error": "No Grad-CAM visualization stored for this prediction."}), 404

    filename = Path(prediction.gradcam_path).name
    return send_from_directory(current_app.config["GRADCAM_FOLDER"], filename)


@operator_bp.get("/predictions/<int:prediction_id>/objects/<int:object_index>/crop")
@auth_required
def get_prediction_object_crop(prediction_id: int, object_index: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    if (
        g.current_user.role == "operator"
        and prediction.user_id != g.current_user.id
    ):
        return jsonify({"error": "Forbidden."}), 403

    obj = PredictionObject.query.filter_by(
        prediction_id=prediction.id, object_index=object_index
    ).first()
    if not obj or not obj.crop_path:
        return jsonify({"error": "Object crop image not found."}), 404

    filename = Path(obj.crop_path).name
    file_path = Path(current_app.config["UPLOAD_FOLDER"]) / filename
    if not file_path.is_file():
        return jsonify({"error": "Object crop image file missing on disk."}), 404
    return send_from_directory(current_app.config["UPLOAD_FOLDER"], filename)


@operator_bp.get("/predictions/<int:prediction_id>/objects/<int:object_index>/gradcam")
@auth_required
def get_prediction_object_gradcam(prediction_id: int, object_index: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    if (
        g.current_user.role == "operator"
        and prediction.user_id != g.current_user.id
    ):
        return jsonify({"error": "Forbidden."}), 403

    obj = PredictionObject.query.filter_by(
        prediction_id=prediction.id, object_index=object_index
    ).first()
    if not obj or not obj.gradcam_path:
        return jsonify({"error": "Object Grad-CAM visualization not found."}), 404

    filename = Path(obj.gradcam_path).name
    file_path = Path(current_app.config["GRADCAM_FOLDER"]) / filename
    if not file_path.is_file():
        return jsonify({"error": "Object Grad-CAM file missing on disk."}), 404
    return send_from_directory(current_app.config["GRADCAM_FOLDER"], filename)
