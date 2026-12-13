import json
from datetime import datetime, timezone
from pathlib import Path

import click
from flask import current_app
from getpass import getpass

from app.extensions import db
from app.models import DatasetMetadata, ModelMetadata, User
from app.services.bootstrap_service import resolve_checkpoint_and_config, resolve_dataset_config_path
from app.utils.audit import log_activity
from app.utils.security import validate_email_format, validate_password_strength


def provision_admin_account(name: str, email: str, password: str) -> User:
    cleaned_name = (name or "").strip()
    cleaned_email = (email or "").strip().lower()

    if len(cleaned_name) < 2:
        raise ValueError("Administrator name must be at least 2 characters.")

    email_err = validate_email_format(cleaned_email)
    if email_err:
        raise ValueError(email_err)

    pwd_err = validate_password_strength(password)
    if pwd_err:
        raise ValueError(pwd_err)

    user = User.query.filter_by(email=cleaned_email).first()
    if user:
        user.name = cleaned_name
        user.role = "admin"
        user.account_status = "active"
        user.set_password(password)
        user.token_version += 1
        action_desc = f"Updated/promoted admin account '{cleaned_email}' via CLI."
    else:
        user = User(
            name=cleaned_name,
            email=cleaned_email,
            role="admin",
            account_status="active",
        )
        user.set_password(password)
        db.session.add(user)
        db.session.flush()
        action_desc = f"Provisioned admin account '{cleaned_email}' via CLI."

    log_activity(user.id, "ADMIN_PROVISIONED", action_desc)
    db.session.commit()
    return user


def sync_ml_metadata_from_artifacts(eval_report_path: str | None = None) -> tuple[DatasetMetadata, ModelMetadata]:
    """Synchronize DatasetMetadata and ModelMetadata from verified ML output files."""
    model_dir = Path(current_app.config["MODEL_DIR"])
    prefer_v3 = bool(current_app.config.get("USE_V3_EXPANDED_MODEL", False))
    ckpt_path, config_path = resolve_checkpoint_and_config(model_dir, prefer_v3=prefer_v3)

    dataset_meta = DatasetMetadata.query.first()
    model_meta = ModelMetadata.query.first()

    if dataset_meta:
        ds_path = Path(dataset_meta.dataset_path)
        cfg_candidate = resolve_dataset_config_path(ds_path, prefer_v3=prefer_v3)
        manifest_candidate = ds_path.parent / "dataset_manifest.json"
        if cfg_candidate.exists():
            ds_cfg = json.loads(cfg_candidate.read_text(encoding="utf-8"))
            dataset_meta.dataset_name = ds_cfg.get("dataset_name", dataset_meta.dataset_name)
            dataset_meta.dataset_version = ds_cfg.get("dataset_version", dataset_meta.dataset_version)
            dataset_meta.number_of_verified_classes = int(
                ds_cfg.get("number_of_verified_classes", 0)
            )
            dataset_meta.dataset_status = (
                "verified" if ds_cfg.get("mapping_verified") else "pending_inspection"
            )
            split_totals = ds_cfg.get("split_totals")
            if isinstance(split_totals, dict):
                dataset_meta.notes = (
                    f"Verified {dataset_meta.number_of_verified_classes} active SAFE-SORT V3 classes across "
                    f"{split_totals.get('train', 0)} train, {split_totals.get('valid', 0)} valid, "
                    f"{split_totals.get('test_medbin', 0)} MedBin test, and "
                    f"{split_totals.get('test_external', 0)} external OAK-D test images."
                )
            else:
                dataset_meta.notes = (
                    f"Verified {dataset_meta.number_of_verified_classes} active MedBin classes across "
                    f"{ds_cfg.get('number_of_images', 0)} source images and "
                    f"{ds_cfg.get('number_of_annotations', 0)} COCO segmentation annotations."
                )
        elif manifest_candidate.exists():
            manifest = json.loads(manifest_candidate.read_text(encoding="utf-8"))
            dataset_meta.number_of_verified_classes = int(manifest.get("num_classes", 0))
            dataset_meta.dataset_status = (
                "verified" if dataset_meta.number_of_verified_classes > 0 else "pending_inspection"
            )
            dataset_meta.notes = f"Synced from {manifest_candidate} ({manifest.get('format')} format)."

    if model_meta:
        model_meta.model_file_path = str(ckpt_path)
        if ckpt_path.exists() and config_path.exists():
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            model_meta.architecture = cfg.get("architecture", "EfficientNet-B0")
            model_meta.model_version = cfg.get("model_version", cfg.get("mode", "improved"))
            cal_cfg = cfg.get("calibration") or {}
            ood_cfg = cfg.get("ood_params") or {}
            cal_after = cal_cfg.get("after") or {}
            model_meta.calibration_temperature = cal_cfg.get("temperature")
            model_meta.ood_threshold = ood_cfg.get("tau_open")
            model_meta.training_date = datetime.now(timezone.utc)
            model_meta.model_status = (
                "calibrated_ready"
                if cal_cfg.get("temperature") is not None and ood_cfg.get("tau_open") is not None
                else "baseline_loaded"
            )
            if eval_report_path and Path(eval_report_path).exists():
                eval_data = json.loads(Path(eval_report_path).read_text(encoding="utf-8"))
                cal_test = (
                    eval_data.get("temperature_calibrated_test")
                    or eval_data.get("closed_set_det_calibrated")
                    or {}
                )
                uncal_test = eval_data.get("uncalibrated_test") or {}
                sel_test = (
                    eval_data.get("safe_sort_selective")
                    or eval_data.get("id_test_decision_summary")
                    or {}
                )
                model_meta.set_metrics_dict(
                    {
                        "test_accuracy": cal_test.get("accuracy") or uncal_test.get("accuracy"),
                        "balanced_accuracy": cal_test.get("balanced_accuracy") or uncal_test.get("balanced_accuracy"),
                        "macro_f1": cal_test.get("macro_f1") or uncal_test.get("macro_f1"),
                        "ece_before": uncal_test.get("ece"),
                        "ece_after": cal_test.get("ece") or cal_after.get("ece"),
                        "brier_before": uncal_test.get("brier_score"),
                        "brier_after": cal_test.get("brier_score") or cal_after.get("brier"),
                        "selective_accuracy": sel_test.get("selective_accuracy"),
                        "prediction_coverage": (
                            sel_test.get("prediction_coverage") or sel_test.get("accept_coverage")
                        ),
                    }
                )
            else:
                model_meta.set_metrics_dict(cfg.get("validation_metrics"))
        else:
            model_meta.model_status = "not_ready"

    db.session.commit()
    return dataset_meta, model_meta


def register_cli_commands(app) -> None:
    @app.cli.command("create-admin")
    @click.option("--name", prompt="Administrator full name", help="Admin display name.")
    @click.option("--email", prompt="Administrator email", help="Admin email address.")
    @click.option(
        "--password",
        default=None,
        help="Optional password (omit to enter securely without echoing).",
    )
    def create_admin_cmd(name: str, email: str, password: str | None):
        """Securely create or promote a SAFE-SORT Administrator account."""
        if not password:
            password = getpass("Administrator password: ")
            confirm = getpass("Confirm password: ")
            if password != confirm:
                raise click.ClickException("Passwords do not match.")

        try:
            user = provision_admin_account(name, email, password)
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc

        click.echo(
            f"Administrator ready: id={user.id}, email={user.email}, status={user.account_status}"
        )

    @app.cli.command("sync-ml-metadata")
    @click.option("--eval-report", default=None, help="Optional path to evaluation_report.json")
    def sync_ml_metadata_cmd(eval_report: str | None):
        """Sync DatasetMetadata and ModelMetadata from verified MedBin training outputs."""
        ds, mdl = sync_ml_metadata_from_artifacts(eval_report)
        click.echo(
            f"Dataset status={ds.dataset_status if ds else None} | Model status={mdl.model_status if mdl else None}"
        )
