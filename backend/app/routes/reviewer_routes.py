from datetime import datetime, timezone

from flask import Blueprint, g, jsonify, request

from app.extensions import db
from app.models import Prediction, Review
from app.utils.audit import log_activity
from app.utils.security import role_required

reviewer_bp = Blueprint("reviewer", __name__, url_prefix="/reviewer")

ALLOWED_REVIEW_DECISIONS = {"approved", "corrected", "rejected"}


@reviewer_bp.get("/dashboard")
@role_required("supervisor")
def reviewer_dashboard():
    pending_reviews = Review.query.filter_by(review_status="pending").count()
    approved_cases = Review.query.filter_by(review_status="approved").count()
    corrected_cases = Review.query.filter_by(review_status="corrected").count()
    rejected_cases = Review.query.filter_by(review_status="rejected").count()
    completed_reviews = approved_cases + corrected_cases + rejected_cases

    return jsonify(
        {
            "stats": {
                "pending_reviews": pending_reviews,
                "approved_cases": approved_cases,
                "corrected_cases": corrected_cases,
                "rejected_cases": rejected_cases,
                "completed_reviews": completed_reviews,
            }
        }
    )


@reviewer_bp.get("/pending")
@role_required("supervisor")
def list_pending_reviews():
    reviews = (
        Review.query.filter_by(review_status="pending")
        .order_by(Review.created_at.asc())
        .all()
    )
    return jsonify(
        {"reviews": [r.to_dict(include_prediction=True) for r in reviews]}
    )


@reviewer_bp.get("/history")
@role_required("supervisor")
def list_review_history():
    reviews = (
        Review.query.filter(Review.review_status != "pending")
        .order_by(Review.reviewed_date.desc())
        .all()
    )
    return jsonify(
        {"reviews": [r.to_dict(include_prediction=True) for r in reviews]}
    )


@reviewer_bp.post("/review/<int:prediction_id>")
@role_required("supervisor")
def submit_review(prediction_id: int):
    prediction = db.get_or_404(Prediction, prediction_id)
    data = request.get_json(silent=True) or {}

    review_status = (data.get("review_status") or "").strip().lower()
    final_verified_class = (data.get("final_verified_class") or "").strip()
    comments = (data.get("comments") or "").strip()

    if review_status not in ALLOWED_REVIEW_DECISIONS:
        return (
            jsonify(
                {
                    "error": "Review status must be 'approved', 'corrected', or 'rejected'."
                }
            ),
            400,
        )

    if review_status == "corrected" and not final_verified_class:
        return (
            jsonify(
                {
                    "error": "A verified class label is required when correcting a prediction."
                }
            ),
            400,
        )

    if review_status == "approved" and not final_verified_class:
        final_verified_class = prediction.predicted_class or "Verified"

    review = Review.query.filter_by(prediction_id=prediction.id).first()
    if review is None:
        review = Review(
            prediction_id=prediction.id,
            original_prediction=prediction.predicted_class,
        )
        db.session.add(review)

    review.reviewer_id = g.current_user.id
    review.original_prediction = prediction.predicted_class
    review.final_verified_class = final_verified_class or None
    review.review_status = review_status
    review.comments = comments or None
    review.reviewed_date = datetime.now(timezone.utc)

    log_activity(
        g.current_user.id,
        "SUPERVISOR_REVIEWED",
        f"Reviewed prediction #{prediction.id} as '{review_status}' (verified: {final_verified_class or 'N/A'}).",
    )
    db.session.commit()

    return jsonify(
        {
            "message": "Review recorded for audit and future dataset curation.",
            "review": review.to_dict(include_prediction=True),
        }
    )
