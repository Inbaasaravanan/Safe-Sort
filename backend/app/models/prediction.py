import json
from datetime import datetime, timezone
from app.extensions import db


def utcnow():
    return datetime.now(timezone.utc)


def _loads_json(raw: str | None):
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


class Prediction(db.Model):
    __tablename__ = "predictions"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(
        db.Integer, db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    image_path = db.Column(db.String(512), nullable=False)
    predicted_class = db.Column(db.String(128), nullable=True)
    waste_category = db.Column(db.String(128), nullable=True)
    raw_confidence = db.Column(db.Float, nullable=True)
    calibrated_confidence = db.Column(db.Float, nullable=True)
    max_softmax_prob = db.Column(db.Float, nullable=True)
    energy_score = db.Column(db.Float, nullable=True)
    ood_score = db.Column(db.Float, nullable=True)
    ood_status = db.Column(db.String(64), nullable=True)
    predictive_entropy = db.Column(db.Float, nullable=True)
    normalized_entropy = db.Column(db.Float, nullable=True)
    mutual_information = db.Column(db.Float, nullable=True)
    feature_similarity = db.Column(db.Float, nullable=True)
    feature_distance = db.Column(db.Float, nullable=True)
    mahalanobis_distance = db.Column(db.Float, nullable=True)
    reliability_score = db.Column(db.Float, nullable=True)
    top2_margin = db.Column(db.Float, nullable=True)
    expected_misrouting_cost = db.Column(db.Float, nullable=True)
    image_quality_status = db.Column(db.String(64), nullable=True)
    signal_disagreement = db.Column(db.Boolean, nullable=True, default=False)
    top_3_predictions = db.Column(db.Text, nullable=True)
    quality_details = db.Column(db.Text, nullable=True)
    decision_category = db.Column(db.String(64), nullable=True)
    final_decision = db.Column(db.String(64), nullable=False, index=True)
    rejection_reason = db.Column(db.Text, nullable=True)
    gradcam_path = db.Column(db.String(512), nullable=True)
    created_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=utcnow, index=True
    )

    operator = db.relationship("User", back_populates="predictions")
    review = db.relationship(
        "Review",
        back_populates="prediction",
        uselist=False,
        cascade="all, delete-orphan",
    )
    detected_objects = db.relationship(
        "PredictionObject",
        back_populates="prediction",
        order_by="PredictionObject.object_index",
        cascade="all, delete-orphan",
    )

    def to_dict(self, include_operator: bool = False) -> dict:
        quality_details = _loads_json(self.quality_details)
        qd = quality_details if isinstance(quality_details, dict) else {}
        payload = {
            "id": self.id,
            "user_id": self.user_id,
            "image_path": self.image_path,
            "predicted_class": self.predicted_class,
            "waste_category": self.waste_category,
            "raw_confidence": self.raw_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "max_softmax_prob": (
                self.max_softmax_prob
                if self.max_softmax_prob is not None
                else self.calibrated_confidence
            ),
            "energy_score": self.energy_score,
            "ood_score": self.ood_score,
            "ood_status": self.ood_status,
            "predictive_entropy": self.predictive_entropy,
            "normalized_entropy": self.normalized_entropy,
            "mutual_information": self.mutual_information,
            "feature_similarity": self.feature_similarity,
            "feature_distance": self.feature_distance,
            "mahalanobis_distance": self.mahalanobis_distance,
            "reliability_score": self.reliability_score,
            "top2_margin": self.top2_margin,
            "expected_misrouting_cost": self.expected_misrouting_cost,
            "image_quality_status": self.image_quality_status,
            "signal_disagreement": bool(self.signal_disagreement),
            "top_3_predictions": _loads_json(self.top_3_predictions) or [],
            "quality_details": quality_details,
            "bmw_bin": qd.get("bmw_bin"),
            "recommended_bin": qd.get("recommended_bin"),
            "bmw_category": qd.get("bmw_category"),
            "recommended_action": qd.get("recommended_action"),
            "context_dependent": bool(qd.get("context_dependent", False)),
            "context_warning": qd.get("context_warning"),
            "context_review_triggered": bool(qd.get("context_review_triggered", False)),
            "model_version_used": qd.get("model_version_used"),
            "v2_verifier": qd.get("v2_verifier"),
            "multi_object_detections": qd.get("multi_object_detections", []),
            "detected_objects": [obj.to_dict() for obj in self.detected_objects],
            "object_count": (
                len(self.detected_objects)
                if self.detected_objects
                else (0 if self.final_decision == "NO OBJECTS DETECTED" else 1)
            ),
            "is_multi_object": bool(
                qd.get("is_multi_object") or len(self.detected_objects) >= 2
            ),
            "detection_summary": qd.get("detection_summary"),
            "decision_category": (
                self.decision_category
                or (
                    "LOW QUALITY"
                    if self.final_decision == "LOW QUALITY"
                    else ("MANUAL REVIEW" if self.final_decision in {"HUMAN REVIEW", "REJECT-UNCERTAIN"} else self.final_decision)
                )
            ),
            "final_decision": self.final_decision,
            "rejection_reason": self.rejection_reason,
            "gradcam_path": self.gradcam_path,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "review_status": self.review.review_status if self.review else None,
        }
        if include_operator and self.operator:
            payload["operator"] = {
                "id": self.operator.id,
                "name": self.operator.name,
                "email": self.operator.email,
            }
        return payload
