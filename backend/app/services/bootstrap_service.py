import json
from datetime import datetime
from pathlib import Path

from flask import current_app
from sqlalchemy import inspect, text

from app.extensions import db
from app.models import DatasetMetadata, ModelMetadata


def resolve_dataset_config_path(dataset_path: Path, prefer_v3: bool = False) -> Path:
    """Select active dataset config (dataset_config_v3.json when V3 enabled, else dataset_config.json)."""
    if prefer_v3:
        v3_cfg = dataset_path.parent / "dataset_config_v3.json"
        if v3_cfg.is_file():
            return v3_cfg
    return dataset_path.parent / "dataset_config.json"


def resolve_checkpoint_and_config(model_dir: Path, prefer_v3: bool = False) -> tuple[Path, Path]:
    """Select active model checkpoint (v3 when enabled & present, else v2, then v1)."""
    if prefer_v3:
        v3_ckpt = model_dir / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
        if v3_ckpt.is_file():
            v3_cfg = v3_ckpt.parent / "model_config_v3.json"
            return v3_ckpt, v3_cfg if v3_cfg.is_file() else (model_dir / "model_config.json")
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
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    checkpoint_path, model_config_path = resolve_checkpoint_and_config(model_dir, prefer_v3=prefer_v3)
    config_json_path = resolve_dataset_config_path(Path(dataset_path), prefer_v3=prefer_v3)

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
            cfg_root = cfg.get("dataset_root_path") or cfg.get("primary_dataset_root") or ""
            if cfg_root and Path(cfg_root).resolve() == Path(dataset_path).resolve():
                ds.dataset_name = cfg.get("dataset_name", ds.dataset_name)
                ds.dataset_version = cfg.get("dataset_version", ds.dataset_version)
                ds.number_of_verified_classes = int(
                    cfg.get("number_of_verified_classes", 0)
                )
                ds.dataset_status = (
                    "verified" if cfg.get("mapping_verified") else "pending_inspection"
                )
                split_totals = cfg.get("split_totals")
                if isinstance(split_totals, dict):
                    ds.notes = (
                        f"Verified {ds.number_of_verified_classes} active SAFE-SORT V3 classes across "
                        f"{split_totals.get('train', 0)} train, {split_totals.get('valid', 0)} valid, "
                        f"{split_totals.get('test_medbin', 0)} MedBin test, and "
                        f"{split_totals.get('test_external', 0)} external OAK-D test images."
                    )
                else:
                    ds.notes = (
                        f"Verified {ds.number_of_verified_classes} active MedBin classes across "
                        f"{cfg.get('number_of_images', 0)} source images and "
                        f"{cfg.get('number_of_annotations', 0)} COCO segmentation annotations."
                    )
        except (OSError, ValueError):
            pass

    model_meta = ModelMetadata.query.first()
    if model_meta is None:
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

    if (
        prefer_v3
        and "v3" in checkpoint_path.parts
        and checkpoint_path.is_file()
        and model_config_path.is_file()
    ):
        try:
            mcfg = json.loads(model_config_path.read_text(encoding="utf-8"))
            cal_cfg = mcfg.get("calibration") or {}
            ood_cfg = mcfg.get("ood_params") or {}
            model_meta.architecture = mcfg.get("architecture", "EfficientNet-B0")
            model_meta.model_version = mcfg.get("model_version", "efficientnet_b0_safesort_v3_expanded")
            model_meta.model_file_path = str(checkpoint_path)
            model_meta.calibration_temperature = cal_cfg.get("temperature")
            model_meta.ood_threshold = ood_cfg.get(
                "tau_ood_familiarity", ood_cfg.get("tau_open")
            )
            model_meta.set_metrics_dict(mcfg.get("validation_metrics"))
            model_meta.model_status = (
                "calibrated_ready"
                if cal_cfg.get("temperature") is not None and ood_cfg
                else "baseline_loaded"
            )
            if mcfg.get("trained_at"):
                try:
                    model_meta.training_date = datetime.fromisoformat(mcfg["trained_at"])
                except ValueError:
                    pass
        except (OSError, ValueError):
            pass

    db.session.commit()
