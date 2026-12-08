import json
from pathlib import Path

from flask import current_app
from sqlalchemy import inspect, text

from app.extensions import db
from app.models import DatasetMetadata, ModelMetadata


def resolve_checkpoint_and_config(model_dir: Path) -> tuple[Path, Path]:
    """Select active model checkpoint (preferring calibrated v2 while preserving v1)."""
    v2_ckpt = model_dir / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    cal_ckpt = model_dir / "efficientnet_b0_medbin_calibrated.pth"
    base_ckpt = model_dir / "efficientnet_b0_medbin.pth"
    if v2_ckpt.is_file():
        v2_cfg = v2_ckpt.parent / "model_config_v2.json"
        return v2_ckpt, v2_cfg if v2_cfg.is_file() else (model_dir / "model_config.json")
    if cal_ckpt.is_file():
        return cal_ckpt, model_dir / "model_config.json"
    return base_ckpt, model_dir / "model_config.json"


def _ensure_prediction_schema_columns() -> None:
    """Safely add upgraded SAFE-SORT columns to existing MySQL/SQLite tables if absent."""
    inspector = inspect(db.engine)
    if "predictions" not in inspector.get_table_names():
        return

    existing_cols = {col["name"] for col in inspector.get_columns("predictions")}
    is_mysql = db.engine.dialect.name == "mysql"
    float_t = "DOUBLE" if is_mysql else "FLOAT"
    bool_t = "TINYINT(1)" if is_mysql else "BOOLEAN"

    additions = [
        ("max_softmax_prob", f"{float_t} NULL"),
        ("ood_score", f"{float_t} NULL"),
        ("normalized_entropy", f"{float_t} NULL"),
        ("feature_similarity", f"{float_t} NULL"),
        ("feature_distance", f"{float_t} NULL"),
        ("mahalanobis_distance", f"{float_t} NULL"),
        ("reliability_score", f"{float_t} NULL"),
        ("top2_margin", f"{float_t} NULL"),
        ("expected_misrouting_cost", f"{float_t} NULL"),
        ("image_quality_status", "VARCHAR(64) NULL"),
        ("signal_disagreement", f"{bool_t} NULL DEFAULT 0"),
        ("top_3_predictions", "TEXT NULL"),
        ("quality_details", "TEXT NULL"),
        ("decision_category", "VARCHAR(64) NULL"),
    ]
    missing = [(name, ddl) for name, ddl in additions if name not in existing_cols]
    if not missing:
        return

    with db.engine.begin() as conn:
        for col_name, col_ddl in missing:
            conn.execute(text(f"ALTER TABLE predictions ADD COLUMN {col_name} {col_ddl}"))


def ensure_default_metadata() -> None:
    """Create or sync DatasetMetadata and ModelMetadata honestly from configured paths."""
    _ensure_prediction_schema_columns()

    dataset_path = str(current_app.config["MEDBIN_DATASET_PATH"])
    model_dir = Path(current_app.config["MODEL_DIR"])
    checkpoint_path, _ = resolve_checkpoint_and_config(model_dir)
    config_json_path = Path(dataset_path).parent / "dataset_config.json"

    ds = DatasetMetadata.query.first()
    dataset_exists = Path(dataset_path).exists() and (
        Path(dataset_path) / "train" / "_annotations.coco.json"
    ).exists()

    if ds is None:
        ds = DatasetMetadata(
            dataset_name="MedBin",
            dataset_path=dataset_path,
            number_of_verified_classes=0,
            dataset_version="unverified",
            dataset_status="pending_inspection" if dataset_exists else "not_configured",
            notes=(
                "MedBin dataset directory detected; awaiting inspection."
                if dataset_exists
                else "MedBin dataset directory not found yet. Configure MEDBIN_DATASET_PATH."
            ),
        )
        db.session.add(ds)
    else:
        if ds.dataset_path != dataset_path and dataset_exists:
            ds.dataset_path = dataset_path
            if ds.dataset_status == "not_configured":
                ds.dataset_status = "pending_inspection"

    if ds and config_json_path.exists():
        try:
            cfg = json.loads(config_json_path.read_text(encoding="utf-8"))
            if Path(cfg.get("dataset_root_path", "")).resolve() == Path(dataset_path).resolve():
                ds.dataset_version = cfg.get("dataset_version", ds.dataset_version)
                ds.number_of_verified_classes = int(
                    cfg.get("number_of_verified_classes", 0)
                )
                ds.dataset_status = (
                    "verified" if cfg.get("mapping_verified") else "pending_inspection"
                )
                ds.notes = (
                    f"Verified {ds.number_of_verified_classes} active MedBin classes across "
                    f"{cfg.get('number_of_images', 0)} source images and "
                    f"{cfg.get('number_of_annotations', 0)} COCO segmentation annotations."
                )
        except (OSError, ValueError):
            pass

    if ModelMetadata.query.first() is None:
        checkpoint_exists = checkpoint_path.exists()
        model_meta = ModelMetadata(
            model_name="SAFE-SORT EfficientNet-B0",
            architecture="EfficientNet-B0",
            model_version="untrained",
            model_file_path=str(checkpoint_path),
            calibration_temperature=None,
            ood_threshold=None,
            model_status="weights_present_unverified" if checkpoint_exists else "not_ready",
        )
        db.session.add(model_meta)

    db.session.commit()
