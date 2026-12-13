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


class PredictionObject(db.Model):
    """Per-object detection, crop, uncertainty, OOD, and decision linked to a parent Prediction upload."""

    __tablename__ = "prediction_objects"

    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(
        db.Integer,
        db.ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    object_index = db.Column(db.Integer, nullable=False)
    bbox_json = db.Column(db.Text, nullable=False)
    detector_confidence = db.Column(db.Float, nullable=True)
    crop_path = db.Column(db.String(512), nullable=True)
    gradcam_path = db.Column(db.String(512), nullable=True)

    predicted_class = db.Column(db.String(128), nullable=True)
    waste_category = db.Column(db.String(128), nullable=True)
    raw_confidence = db.Column(db.Float, nullable=True)
    calibrated_confidence = db.Column(db.Float, nullable=True)
    energy_score = db.Column(db.Float, nullable=True)
    ood_score = db.Column(db.Float, nullable=True)
    ood_status = db.Column(db.String(64), nullable=True)
    predictive_entropy = db.Column(db.Float, nullable=True)
    normalized_entropy = db.Column(db.Float, nullable=True)
    mutual_information = db.Column(db.Float, nullable=True)
    feature_similarity = db.Column(db.Float, nullable=True)
    feature_distance = db.Column(db.Float, nullable=True)
    reliability_score = db.Column(db.Float, nullable=True)
    top2_margin = db.Column(db.Float, nullable=True)
    expected_misrouting_cost = db.Column(db.Float, nullable=True)
    image_quality_status = db.Column(db.String(64), nullable=True)
    signal_disagreement = db.Column(db.Boolean, nullable=True, default=False)
    top_3_predictions = db.Column(db.Text, nullable=True)
    quality_details = db.Column(db.Text, nullable=True)
    decision_category = db.Column(db.String(64), nullable=True)
    final_decision = db.Column(db.String(64), nullable=False)
    rejection_reason = db.Column(db.Text, nullable=True)
    created_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=utcnow
    )

    prediction = db.relationship("Prediction", back_populates="detected_objects")

    def to_dict(self) -> dict:
        quality_details = _loads_json(self.quality_details)
        qd = quality_details if isinstance(quality_details, dict) else {}
        return {
            "id": self.id,
            "prediction_id": self.prediction_id,
            "object_number": self.object_index,
            "object_index": self.object_index,
            "bbox": _loads_json(self.bbox_json) or [],
            "detector_confidence": self.detector_confidence,
            "crop_path": self.crop_path,
            "gradcam_path": self.gradcam_path,
            "predicted_class": self.predicted_class,
            "waste_category": self.waste_category,
            "raw_confidence": self.raw_confidence,
            "calibrated_confidence": self.calibrated_confidence,
            "energy_score": self.energy_score,
            "ood_score": self.ood_score,
            "ood_status": self.ood_status,
            "predictive_entropy": self.predictive_entropy,
            "normalized_entropy": self.normalized_entropy,
            "mutual_information": self.mutual_information,
            "feature_similarity": self.feature_similarity,
            "feature_distance": self.feature_distance,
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
            "v2_verifier": qd.get("v2_verifier"),
            "decision_category": self.decision_category or self.final_decision,
            "final_decision": self.final_decision,
            "rejection_reason": self.rejection_reason,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
