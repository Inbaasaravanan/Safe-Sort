"""
Evaluate a trained EfficientNet-B0 checkpoint honestly on the held-out test split
(ml_training/processed_dataset/test). Supports both Phase 4 closed-set checkpoints
and Phase 5 calibrated SAFE-SORT bundles (with optional open-set unknown samples).
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from ml_training.dataset_loader import create_dataloaders
from ml_training.evaluation.metrics import (
    compute_closed_set_metrics,
    compute_ood_metrics,
    compute_risk_coverage_curve,
    compute_selective_and_safety_metrics,
)
from ml_training.model import build_efficientnet_b0
from ml_training.ood.energy_ood import compute_energy_scores, compute_reliability_score
from ml_training.ood.mc_dropout import mc_dropout_predict
from ml_training.preprocessing.transforms import get_eval_transforms


def _save_confusion_matrix_plot(cm: np.ndarray, class_names: list[str], out_path: Path):
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("SAFE-SORT MedBin Test Confusion Matrix")
    ax.set_xlabel("Predicted Class Index")
    ax.set_ylabel("True Class Index")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_risk_coverage_plot(curve: list[dict], out_path: Path):
    cov = [p["coverage"] for p in curve]
    risk = [p["selective_risk"] for p in curve]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(cov, risk, marker="o", linewidth=2, color="#0D9488")
    ax.set_title("SAFE-SORT Risk-Coverage Curve")
    ax.set_xlabel("Prediction Coverage")
    ax.set_ylabel("Selective Risk (1 - Selective Accuracy)")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate_checkpoint(args) -> dict:
    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise SystemExit(f"[ERROR] Trained checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = bundle["class_names"]
    input_size = int(bundle.get("input_size", 224))

    model = build_efficientnet_b0(
        num_classes=len(class_names),
        dropout_p=float(bundle.get("dropout_p", 0.3)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    data = create_dataloaders(
        config_path=args.config,
        batch_size=args.batch_size,
        input_size=input_size,
    )
    test_loader = data["loaders"]["test"]

    calibration = bundle.get("calibration")
    ood_params = bundle.get("ood_params")
    temperature = float(calibration["temperature"]) if calibration else 1.0
    run_mc = bool(ood_params is not None)

    all_raw_probs, all_cal_probs, all_labels = [], [], []
    all_s_e, all_mi, all_mc_probs = [], [], []

    for images, labels in test_loader:
        images_dev = images.to(device)
        with torch.no_grad():
            logits = model(images_dev)
            raw_probs = F.softmax(logits, dim=1).cpu().numpy()
            cal_probs = F.softmax(logits / temperature, dim=1).cpu().numpy()
            _, s_e = compute_energy_scores(logits)

        all_raw_probs.append(raw_probs)
        all_cal_probs.append(cal_probs)
        all_labels.append(labels.numpy())
        all_s_e.append(s_e)

        if run_mc:
            mc_out = mc_dropout_predict(
                model,
                images_dev,
                temperature=temperature,
                n_passes=int(bundle.get("mc_passes", 20)),
            )
            all_mi.append(mc_out["mutual_information"])
            all_mc_probs.append(mc_out["mean_probs"])

    y_true = np.concatenate(all_labels, axis=0)
    raw_probs_np = np.concatenate(all_raw_probs, axis=0)
    cal_probs_np = np.concatenate(all_cal_probs, axis=0)

    uncalibrated_metrics = compute_closed_set_metrics(y_true, raw_probs_np, class_names)
    calibrated_metrics = (
        compute_closed_set_metrics(y_true, cal_probs_np, class_names)
        if calibration
        else None
    )

    selective_metrics = None
    ood_metrics = None
    rc_curve = None

    if run_mc and ood_params:
        mc_probs_np = np.concatenate(all_mc_probs, axis=0)
        s_e_np = np.concatenate(all_s_e, axis=0)
        mi_np = np.concatenate(all_mi, axis=0)
        r_known = compute_reliability_score(
            s_e_np, mi_np, ood_params["stats"], ood_params["lambda_weight"]
        )
        accepted_known = r_known >= ood_params["tau_open"]

        accepted_unknown = None
        if args.unknown_dir and Path(args.unknown_dir).is_dir():
            unk_ds = ImageFolder(
                str(Path(args.unknown_dir).resolve()),
                transform=get_eval_transforms(input_size),
            )
            unk_loader = DataLoader(unk_ds, batch_size=args.batch_size, shuffle=False)
            unk_s_e, unk_mi = [], []
            for images, _ in unk_loader:
                images_dev = images.to(device)
                with torch.no_grad():
                    logits = model(images_dev)
                    _, s_e_u = compute_energy_scores(logits)
                mc_u = mc_dropout_predict(
                    model,
                    images_dev,
                    temperature=temperature,
                    n_passes=int(bundle.get("mc_passes", 20)),
                )
                unk_s_e.append(s_e_u)
                unk_mi.append(mc_u["mutual_information"])

            r_unk = compute_reliability_score(
                np.concatenate(unk_s_e),
                np.concatenate(unk_mi),
                ood_params["stats"],
                ood_params["lambda_weight"],
            )
            accepted_unknown = r_unk >= ood_params["tau_open"]
            ood_metrics = compute_ood_metrics(r_known, r_unk)

        selective_metrics = compute_selective_and_safety_metrics(
            y_true_known=y_true,
            probs_known=mc_probs_np,
            accepted_known_mask=accepted_known,
            accepted_unknown_mask=accepted_unknown,
        )
        rc_curve = compute_risk_coverage_curve(y_true, mc_probs_np, r_known)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    target_cm = (calibrated_metrics or uncalibrated_metrics)["confusion_matrix"]
    _save_confusion_matrix_plot(
        np.array(target_cm), class_names, out_dir / "confusion_matrix.png"
    )
    if rc_curve:
        _save_risk_coverage_plot(rc_curve, out_dir / "risk_coverage.png")

    report = {
        "checkpoint": str(ckpt_path),
        "num_test_samples": int(len(y_true)),
        "num_classes": len(class_names),
        "uncalibrated_test": uncalibrated_metrics,
        "temperature_calibrated_test": calibrated_metrics,
        "safe_sort_selective": selective_metrics,
        "ood_evaluation": ood_metrics,
        "risk_coverage_curve": rc_curve,
    }
    report_path = out_dir / args.report_name
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = {
        "num_test_samples": int(len(y_true)),
        "accuracy": uncalibrated_metrics["accuracy"],
        "balanced_accuracy": uncalibrated_metrics["balanced_accuracy"],
        "macro_f1": uncalibrated_metrics["macro_f1"],
        "ece_before": uncalibrated_metrics["ece"],
        "ece_after": calibrated_metrics["ece"] if calibrated_metrics else None,
        "selective_accuracy": (
            selective_metrics["selective_accuracy"] if selective_metrics else None
        ),
        "prediction_coverage": (
            selective_metrics["prediction_coverage"] if selective_metrics else None
        ),
        "ood_auroc": ood_metrics["auroc"] if ood_metrics else None,
        "report_path": str(report_path),
    }
    print(json.dumps(summary, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate SAFE-SORT checkpoint honestly.")
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--checkpoint", default="backend/models/efficientnet_b0_medbin.pth")
    parser.add_argument("--unknown-dir", default="")
    parser.add_argument("--output-dir", default="ml_training/reports")
    parser.add_argument("--report-name", default="evaluation_report.json")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    evaluate_checkpoint(args)


if __name__ == "__main__":
    main()
