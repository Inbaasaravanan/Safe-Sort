"""
Diagnostic OOD Stress Probe:
Evaluates the calibrated SAFE-SORT Energy OOD + MC Dropout reliability score
separating the 743 real MedBin held-out test crops (in-distribution) from 150
synthetic non-biomedical out-of-distribution patterns (uniform noise, color
gradients, checkerboard patterns) — explicitly labeled as a synthetic OOD
stress probe rather than external hospital images.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml_training.dataset_loader import create_dataloaders
from ml_training.evaluation.metrics import compute_ood_metrics
from ml_training.model import build_efficientnet_b0
from ml_training.ood.energy_ood import compute_energy_scores, compute_reliability_score
from ml_training.ood.mc_dropout import mc_dropout_predict
from ml_training.preprocessing.transforms import get_eval_transforms


def _generate_synthetic_far_ood_tensors(n_samples: int, input_size: int, seed: int = 42) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    transform = get_eval_transforms(input_size)
    tensors = []
    for i in range(n_samples):
        mode = i % 3
        if mode == 0:
            # Uniform random visual noise
            arr = rng.integers(0, 256, size=(input_size, input_size, 3), dtype=np.uint8)
        elif mode == 1:
            # Smooth color gradients (non-object texture)
            x = np.linspace(0, 255, input_size, dtype=np.uint8)
            grad = np.tile(x, (input_size, 1))
            arr = np.stack([grad, np.flipud(grad), np.full_like(grad, int(rng.integers(20, 230)))], axis=-1)
        else:
            # Coarse checkerboard pattern
            block = 16
            grid = (np.indices((input_size, input_size)).sum(axis=0) // block) % 2
            c1 = rng.integers(0, 256, size=3, dtype=np.uint8)
            c2 = rng.integers(0, 256, size=3, dtype=np.uint8)
            arr = np.where(grid[:, :, None] == 0, c1, c2).astype(np.uint8)
        tensors.append(transform(Image.fromarray(arr)))
    return torch.stack(tensors, dim=0)


def run_ood_probe(args) -> dict:
    if not torch.cuda.is_available():
        torch.set_num_threads(4)

    ckpt_path = Path(args.checkpoint).resolve()
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    temperature = float(bundle["calibration"]["temperature"])
    ood_params = bundle["ood_params"]
    input_size = int(bundle.get("input_size", 224))

    model = build_efficientnet_b0(
        num_classes=len(bundle["class_names"]),
        dropout_p=float(bundle.get("dropout_p", 0.35)),
        pretrained=False,
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()

    data = create_dataloaders(config_path=args.config, batch_size=32, input_size=input_size)
    test_loader = data["loaders"]["test"]

    in_s_e, in_mi = [], []
    for imgs, _ in test_loader:
        with torch.no_grad():
            _, s_e = compute_energy_scores(model(imgs))
        mc = mc_dropout_predict(model, imgs, temperature=temperature, n_passes=bundle.get("mc_passes", 20))
        in_s_e.append(s_e)
        in_mi.append(mc["mutual_information"])

    in_s_e_np = np.concatenate(in_s_e)
    in_mi_np = np.concatenate(in_mi)
    r_in = compute_reliability_score(in_s_e_np, in_mi_np, ood_params["stats"], ood_params["lambda_weight"])

    ood_tensors = _generate_synthetic_far_ood_tensors(args.num_ood, input_size)
    with torch.no_grad():
        _, ood_s_e_np = compute_energy_scores(model(ood_tensors))
    mc_ood = mc_dropout_predict(model, ood_tensors, temperature=temperature, n_passes=bundle.get("mc_passes", 20))
    ood_mi_np = mc_ood["mutual_information"]
    r_ood = compute_reliability_score(ood_s_e_np, ood_mi_np, ood_params["stats"], ood_params["lambda_weight"])

    energy_ood_metrics = compute_ood_metrics(in_s_e_np, ood_s_e_np)
    reliability_ood_metrics = compute_ood_metrics(r_in, r_ood)

    tau_open = float(ood_params["tau_open"])
    s_e_thr = float(ood_params["s_e_threshold"])
    ood_rejected_rate = float(np.mean((r_ood < tau_open) | (ood_s_e_np < s_e_thr)))
    id_retained_rate = float(np.mean(r_in >= tau_open))

    report = {
        "probe_type": "synthetic_far_ood_stress_probe",
        "note": "Synthetic noise/gradient/checkerboard patterns used to verify Energy + MC-Dropout OOD rejection behavior.",
        "num_id_test_samples": int(len(r_in)),
        "num_synthetic_ood_samples": int(len(r_ood)),
        "energy_only_ood_metrics": energy_ood_metrics,
        "reliability_score_ood_metrics": reliability_ood_metrics,
        "id_mean_s_e": float(np.mean(in_s_e_np)),
        "ood_mean_s_e": float(np.mean(ood_s_e_np)),
        "id_mean_mi": float(np.mean(in_mi_np)),
        "ood_mean_mi": float(np.mean(ood_mi_np)),
        "id_retained_at_tau_open": id_retained_rate,
        "synthetic_ood_rejected_rate": ood_rejected_rate,
    }

    out_path = Path(args.report_out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="Run SAFE-SORT synthetic far-OOD stress probe.")
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--checkpoint", default="backend/models/efficientnet_b0_medbin_calibrated.pth")
    parser.add_argument("--num-ood", type=int, default=150)
    parser.add_argument("--report-out", default="ml_training/reports/ood_probe_report.json")
    args = parser.parse_args()
    run_ood_probe(args)


if __name__ == "__main__":
    main()
