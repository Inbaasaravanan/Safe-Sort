from datetime import datetime, timezone
from app.extensions import db


def utcnow():
    return datetime.now(timezone.utc)


class Review(db.Model):
    __tablename__ = "reviews"

    id = db.Column(db.Integer, primary_key=True)
    prediction_id = db.Column(
        db.Integer,
        db.ForeignKey("predictions.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    reviewer_id = db.Column(
        db.Integer,
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    original_prediction = db.Column(db.String(128), nullable=True)
    final_verified_class = db.Column(db.String(128), nullable=True)
    review_status = db.Column(
        db.String(32), nullable=False, default="pending", index=True
    )
    comments = db.Column(db.Text, nullable=True)
    reviewed_date = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    prediction = db.relationship("Prediction", back_populates="review")
    reviewer = db.relationship(
        "User", back_populates="reviews", foreign_keys=[reviewer_id]
    )

    def to_dict(self, include_prediction: bool = False) -> dict:
        payload = {
            "id": self.id,
            "prediction_id": self.prediction_id,
            "reviewer_id": self.reviewer_id,
            "reviewer_name": self.reviewer.name if self.reviewer else None,
            "original_prediction": self.original_prediction,
            "final_verified_class": self.final_verified_class,
            "review_status": self.review_status,
            "comments": self.comments,
            "reviewed_date": (
                self.reviewed_date.isoformat() if self.reviewed_date else None
            ),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
        if include_prediction and self.prediction:
            payload["prediction"] = self.prediction.to_dict(include_operator=True)
        return payload
