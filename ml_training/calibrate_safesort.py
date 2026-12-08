"""
Phase 5 Calibration Script:
Loads the trained Phase 4 EfficientNet-B0 checkpoint and strictly on the
VALIDATION split fits:
  1. Temperature Scaling scalar T* (minimizing NLL via L-BFGS)
  2. Energy-Based OOD familiarity scores s_E(x) = -E(x)
  3. Monte Carlo Dropout (N=20 passes) predictive entropy & mutual information
  4. Standardized reliability score statistics and open-set threshold tau_open

Updates backend/models/efficientnet_b0_medbin.pth and model_config.json,
then writes ml_training/reports/calibration_report.json.
"""

import argparse
import ctypes
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml_training.calibration.temperature_scaling import fit_temperature
from ml_training.dataset_loader import create_dataloaders
from ml_training.model import build_efficientnet_b0
from ml_training.ood.energy_ood import compute_energy_scores, fit_validation_ood_parameters
from ml_training.ood.mc_dropout import mc_dropout_predict


def _set_low_power_cpu(max_threads: int) -> None:
    torch.set_num_threads(max(1, max_threads))
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetPriorityClass(
                ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000
            )
        except Exception:
            pass


def calibrate_and_fit_thresholds(args) -> dict:
    if not torch.cuda.is_available():
        _set_low_power_cpu(args.cpu_threads)

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.is_file():
        raise SystemExit(f"[ERROR] Trained checkpoint not found: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(ckpt_path, map_location=device, weights_only=False)
    class_names = bundle["class_names"]
    input_size = int(bundle.get("input_size", 224))

    model = build_efficientnet_b0(
        num_classes=len(class_names),
        dropout_p=float(bundle.get("dropout_p", 0.35)),
        pretrained=False,
    ).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    data = create_dataloaders(
        config_path=args.config,
        batch_size=args.batch_size,
        input_size=input_size,
    )
    valid_loader = data["loaders"]["valid"]

    # 1. Collect deterministic validation logits
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for images, labels in valid_loader:
            logits = model(images.to(device))
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    val_logits = torch.cat(all_logits, dim=0)
    val_labels = torch.cat(all_labels, dim=0)

    # 2. Fit Temperature Scaling on validation logits ONLY
    cal_report = fit_temperature(val_logits, val_labels)
    temperature = float(cal_report["temperature"])

    # 3. Compute Energy-based OOD familiarity scores s_E(x) = -E(x)
    # Score direction: higher s_E(x) = more in-distribution/familiar
    val_energy, val_s_e = compute_energy_scores(val_logits, temperature_e=1.0)

    # 4. Run MC Dropout (N passes, Dropout ON, BatchNorm EVAL) on validation split
    val_mi_list = []
    val_ent_list = []
    for images, _ in valid_loader:
        mc_out = mc_dropout_predict(
            model,
            images.to(device),
            temperature=temperature,
            n_passes=args.mc_passes,
        )
        val_mi_list.append(mc_out["mutual_information"])
        val_ent_list.append(mc_out["predictive_entropy"])

    val_mi = np.concatenate(val_mi_list, axis=0)
    val_ent = np.concatenate(val_ent_list, axis=0)

    # 5. Fit validation OOD standardization and threshold tau_open
    ood_params = fit_validation_ood_parameters(
        val_s_e=val_s_e,
        val_mi=val_mi,
        rho=args.rho,
        lambda_weight=args.lambda_weight,
    )
    ood_params["score_direction"] = (
        "E(x) = -logsumexp(logits); lower E(x) and higher s_E(x) = -E(x) indicate in-distribution samples."
    )

    bundle["calibration"] = cal_report
    bundle["ood_params"] = ood_params
    bundle["mc_passes"] = args.mc_passes
    bundle["calibrated_at"] = datetime.now(timezone.utc).isoformat()
    bundle["model_version"] = f"{bundle.get('model_version', 'efficientnet_b0')}_calibrated"

    out_ckpt_path = Path(args.output_checkpoint).resolve()
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_ckpt_path)

    config_json = {k: v for k, v in bundle.items() if k != "state_dict"}
    (out_ckpt_path.parent / "model_config.json").write_text(
        json.dumps(config_json, indent=2), encoding="utf-8"
    )

    summary = {
        "source_checkpoint": str(ckpt_path),
        "calibrated_checkpoint": str(out_ckpt_path),
        "num_validation_samples": int(len(val_labels)),
        "temperature": temperature,
        "validation_calibration": cal_report,
        "validation_energy_summary": {
            "mean_energy": float(np.mean(val_energy)),
            "mean_s_e": float(np.mean(val_s_e)),
            "s_e_threshold": ood_params["s_e_threshold"],
        },
        "validation_uncertainty_summary": {
            "mc_passes": args.mc_passes,
            "mean_predictive_entropy": float(np.mean(val_ent)),
            "mean_mutual_information": float(np.mean(val_mi)),
            "p95_mutual_information": float(np.quantile(val_mi, 0.95)),
        },
        "ood_params": ood_params,
    }

    report_out = Path(args.report_out).resolve()
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate Temperature Scaling and Energy/MC-Dropout thresholds on validation split."
    )
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--checkpoint", default="backend/models/efficientnet_b0_medbin.pth")
    parser.add_argument(
        "--output-checkpoint",
        default="backend/models/efficientnet_b0_medbin_calibrated.pth",
    )
    parser.add_argument("--report-out", default="ml_training/reports/calibration_report.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mc-passes", type=int, default=20)
    parser.add_argument("--rho", type=float, default=0.95)
    parser.add_argument("--lambda-weight", type=float, default=0.5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    calibrate_and_fit_thresholds(args)


if __name__ == "__main__":
    main()
