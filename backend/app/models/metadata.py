import json
from datetime import datetime, timezone
from app.extensions import db


def utcnow():
    return datetime.now(timezone.utc)


class DatasetMetadata(db.Model):
    __tablename__ = "dataset_metadata"

    id = db.Column(db.Integer, primary_key=True)
    dataset_name = db.Column(db.String(120), nullable=False)
    dataset_path = db.Column(db.String(512), nullable=False)
    number_of_verified_classes = db.Column(db.Integer, nullable=False, default=0)
    dataset_version = db.Column(db.String(64), nullable=False, default="unverified")
    dataset_status = db.Column(
        db.String(64), nullable=False, default="not_configured"
    )
    notes = db.Column(db.Text, nullable=True)
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "dataset_name": self.dataset_name,
            "dataset_path": self.dataset_path,
            "number_of_verified_classes": self.number_of_verified_classes,
            "dataset_version": self.dataset_version,
            "dataset_status": self.dataset_status,
            "notes": self.notes,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class ModelMetadata(db.Model):
    __tablename__ = "model_metadata"

    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(120), nullable=False)
    architecture = db.Column(db.String(120), nullable=False, default="EfficientNet-B0")
    model_version = db.Column(db.String(64), nullable=False, default="none")
    training_date = db.Column(db.DateTime(timezone=True), nullable=True)
    model_file_path = db.Column(db.String(512), nullable=False)
    validation_metrics = db.Column(db.Text, nullable=True)
    calibration_temperature = db.Column(db.Float, nullable=True)
    ood_threshold = db.Column(db.Float, nullable=True)
    model_status = db.Column(db.String(64), nullable=False, default="not_ready")
    updated_at = db.Column(
        db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    def get_metrics_dict(self):
        if not self.validation_metrics:
            return None
        try:
            return json.loads(self.validation_metrics)
        except (TypeError, ValueError):
            return None

    def set_metrics_dict(self, metrics: dict | None) -> None:
        self.validation_metrics = json.dumps(metrics) if metrics is not None else None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "model_name": self.model_name,
            "architecture": self.architecture,
            "model_version": self.model_version,
            "training_date": (
                self.training_date.isoformat() if self.training_date else None
            ),
            "model_file_path": self.model_file_path,
            "validation_metrics": self.get_metrics_dict(),
            "calibration_temperature": self.calibration_temperature,
            "ood_threshold": self.ood_threshold,
            "model_status": self.model_status,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
