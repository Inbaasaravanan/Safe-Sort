import json
from datetime import datetime, timezone
from pathlib import Path

from flask import Blueprint, current_app, jsonify
from sqlalchemy import text

from app.extensions import db
from app.models import DatasetMetadata, ModelMetadata

system_bp = Blueprint("system", __name__)


@system_bp.get("/health")
def health_check():
    try:
        db.session.execute(text("SELECT 1"))
        db_status = "connected"
        engine_name = db.engine.dialect.name
    except Exception as exc:
        current_app.logger.error("Database health check failed: %s", exc)
        return (
            jsonify(
                {
                    "status": "degraded",
                    "database": "disconnected",
                    "error": "Database connection check failed.",
                }
            ),
            503,
        )

    return jsonify(
        {
            "status": "ok",
            "database": db_status,
            "engine": engine_name,
            "message": "SAFE-SORT Flask REST API is online.",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    )


@system_bp.get("/model/status")
def public_model_status():
    model_meta = ModelMetadata.query.first()
    dataset_meta = DatasetMetadata.query.first()

    if not model_meta:
        return jsonify(
            {
                "model_ready": False,
                "model_status": "not_ready",
                "architecture": "EfficientNet-B0",
                "dataset_status": dataset_meta.dataset_status if dataset_meta else "not_configured",
                "message": "Model metadata has not been initialized yet.",
            }
        )

    model_dir = Path(current_app.config["MODEL_DIR"])
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    from app.services.bootstrap_service import resolve_checkpoint_and_config

    resolved_ckpt, resolved_cfg = resolve_checkpoint_and_config(model_dir, prefer_v3=prefer_v3)
    active_ckpt = (
        resolved_ckpt
        if prefer_v3 and "v3" in resolved_ckpt.parts and resolved_ckpt.is_file()
        else Path(model_meta.model_file_path)
    )
    weights_exist = active_ckpt.is_file()
    model_ready = (
        model_meta.model_status in {"baseline_loaded", "calibrated_ready"}
        and weights_exist
    )

    if active_ckpt == resolved_ckpt and resolved_cfg.is_file():
        config_path = resolved_cfg
    else:
        config_path = active_ckpt.parent / (
            "model_config_v3.json"
            if "v3" in active_ckpt.parts
            else (
                "model_config_v2.json"
                if active_ckpt.name.endswith("v2_calibrated.pth")
                else "model_config.json"
            )
        )
    verified_class_names = []
    ood_version = "v1_energy_mc"
    feature_bank_samples = 0
    resolved_model_version = model_meta.model_version
    resolved_temp = model_meta.calibration_temperature
    resolved_ood_thresh = model_meta.ood_threshold
    resolved_metrics = model_meta.get_metrics_dict()
    if config_path.is_file():
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            verified_class_names = cfg.get("class_names", [])
            ood_version = (cfg.get("ood_params") or {}).get("version", ood_version)
            feature_bank_samples = int(
                cfg.get("feature_bank_samples")
                or (cfg.get("feature_bank_summary") or {}).get("num_reference_samples", 0)
            )
            if active_ckpt != Path(model_meta.model_file_path):
                resolved_model_version = cfg.get("model_version", resolved_model_version)
                resolved_temp = (cfg.get("calibration") or {}).get("temperature", resolved_temp)
                resolved_ood_thresh = (cfg.get("ood_params") or {}).get("tau_ood_familiarity", resolved_ood_thresh)
                resolved_metrics = cfg.get("validation_metrics", resolved_metrics)
        except (OSError, ValueError):
            verified_class_names = []

    import torch

    cuda_available = bool(torch.cuda.is_available())
    loaded_svc = current_app.extensions.get("safe_sort_prediction_service")

    return jsonify(
        {
            "model_ready": model_ready,
            "model_status": model_meta.model_status,
            "model_name": model_meta.model_name,
            "architecture": model_meta.architecture,
            "model_version": resolved_model_version,
            "weights_present": weights_exist,
            "calibration_temperature": resolved_temp,
            "ood_threshold": resolved_ood_thresh,
            "ood_version": ood_version,
            "feature_bank_samples": feature_bank_samples,
            "validation_metrics": resolved_metrics,
            "dataset_status": dataset_meta.dataset_status if dataset_meta else "not_configured",
            "verified_classes": (
                len(verified_class_names)
                if verified_class_names
                else (dataset_meta.number_of_verified_classes if dataset_meta else 0)
            ),
            "verified_class_names": verified_class_names,
            "compute_device": {
                "cuda_available": cuda_available,
                "active_device": (
                    str(loaded_svc._device)
                    if loaded_svc is not None
                    else ("cuda" if cuda_available else "cpu")
                ),
                "device_name": (
                    torch.cuda.get_device_name(0) if cuda_available else "CPU"
                ),
            },
            "feature_flags": {
                "USE_ROBUST_FOREGROUND_PREPROCESSING": bool(
                    current_app.config.get("USE_ROBUST_FOREGROUND_PREPROCESSING", False)
                ),
                "USE_FOREGROUND_AWARE_QUALITY": bool(
                    current_app.config.get("USE_FOREGROUND_AWARE_QUALITY", False)
                ),
                "USE_CALIBRATED_THRESHOLDS": bool(
                    current_app.config.get("USE_CALIBRATED_THRESHOLDS", False)
                ),
                "USE_GPU_KNN_AND_BATCHED_MC": bool(
                    current_app.config.get("USE_GPU_KNN_AND_BATCHED_MC", True)
                ),
                "USE_INDIAN_BMW_RULES": bool(
                    current_app.config.get("USE_INDIAN_BMW_RULES", False)
                ),
                "USE_CONTEXT_DEPENDENT_BMW_REVIEW": bool(
                    current_app.config.get("USE_CONTEXT_DEPENDENT_BMW_REVIEW", False)
                ),
                "USE_LOW_QUALITY_DECISION": bool(
                    current_app.config.get("USE_LOW_QUALITY_DECISION", False)
                ),
                "USE_LOCALIZER_DETECTOR": bool(
                    current_app.config.get("USE_LOCALIZER_DETECTOR", False)
                ),
                "USE_V3_EXPANDED_MODEL": bool(
                    current_app.config.get("USE_V3_EXPANDED_MODEL", False)
                ),
                "USE_V2_SECONDARY_VERIFIER": bool(
                    current_app.config.get("USE_V2_SECONDARY_VERIFIER", False)
                ),
                "USE_MULTI_OBJECT_DETECTION": bool(
                    current_app.config.get("USE_MULTI_OBJECT_DETECTION", False)
                ),
            },
        }
    )


@system_bp.get("/dataset/status")
def public_dataset_status():
    dataset_meta = DatasetMetadata.query.first()
    if not dataset_meta:
        return jsonify(
            {
                "dataset_ready": False,
                "dataset_status": "not_configured",
                "dataset_name": "MedBin",
                "verified_classes": 0,
            }
        )

    ds_path = Path(dataset_meta.dataset_path)
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    from app.services.bootstrap_service import resolve_dataset_config_path

    cfg_path = resolve_dataset_config_path(ds_path, prefer_v3=prefer_v3)
    ds_name = dataset_meta.dataset_name
    ds_version = dataset_meta.dataset_version
    verified_classes = dataset_meta.number_of_verified_classes
    notes = dataset_meta.notes
    extra = {}
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            processed_path = Path(cfg.get("processed_dataset_path", ""))
            ds_name = cfg.get("dataset_name", ds_name)
            ds_version = cfg.get("dataset_version", ds_version)
            verified_classes = int(cfg.get("number_of_verified_classes", verified_classes))
            is_processed_ready = (processed_path / "train").is_dir() and (processed_path / "valid").is_dir() and (
                (processed_path / "test").is_dir() or (processed_path / "test_medbin").is_dir()
            )
            split_totals = cfg.get("split_totals") or {}
            extra = {
                "number_of_images": cfg.get("number_of_images") or sum(split_totals.values()),
                "number_of_annotations": cfg.get("number_of_annotations", 0),
                "who_waste_groups": cfg.get("who_waste_groups", []),
                "processed_dataset_ready": is_processed_ready,
            }
        except (OSError, ValueError):
            extra = {}

    return jsonify(
        {
            "dataset_ready": dataset_meta.dataset_status == "verified" and ds_path.is_dir(),
            "dataset_status": dataset_meta.dataset_status,
            "dataset_name": ds_name,
            "dataset_version": ds_version,
            "verified_classes": verified_classes,
            "notes": notes,
            **extra,
        }
    )
