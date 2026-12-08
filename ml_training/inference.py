"""
Standalone SAFE-SORT inference utility under ml_training/ for local verification
and model bundle smoke testing.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.preprocessing.transforms import get_eval_transforms, load_rgb_image


class SafeSortPredictor:
    def __init__(self, checkpoint_path: str | Path = "backend/models/efficientnet_b0_medbin.pth"):
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bundle = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        self.class_names = self.bundle["class_names"]
        self.class_to_waste = self.bundle["class_to_waste_group"]
        self.input_size = int(self.bundle.get("input_size", 224))
        self.transform = get_eval_transforms(self.input_size)

        self.model = build_efficientnet_b0(
            num_classes=len(self.class_names),
            dropout_p=float(self.bundle.get("dropout_p", 0.3)),
            pretrained=False,
        ).to(self.device)
        self.model.load_state_dict(self.bundle["state_dict"])
        self.model.eval()

    def predict(self, image_path: str | Path) -> dict:
        rgb = load_rgb_image(image_path)
        tensor_in = self.transform(rgb).unsqueeze(0).to(self.device)

        calibration = self.bundle.get("calibration")
        temperature = float(calibration["temperature"]) if calibration else 1.0
        n_passes = int(self.bundle.get("mc_passes", 20))

        self.model.eval()
        with torch.no_grad():
            det_logits = self.model(tensor_in)
            raw_probs = F.softmax(det_logits, dim=1)[0].cpu().numpy()
            energy, s_e = compute_energy_scores(det_logits)

        set_mc_dropout_mode(self.model)
        pass_probs = []
        with torch.no_grad():
            for _ in range(n_passes):
                logits_n = self.model(tensor_in)
                probs_n = F.softmax(logits_n / temperature, dim=1)
                pass_probs.append(probs_n.unsqueeze(0))
        self.model.eval()

        stacked = torch.cat(pass_probs, dim=0)
        mean_probs = torch.mean(stacked, dim=0)[0]
        eps = 1e-12
        pred_ent = float(-torch.sum(mean_probs.clamp(min=eps) * torch.log(mean_probs.clamp(min=eps))).item())
        exp_ent = float(
            torch.mean(-torch.sum(stacked.clamp(min=eps) * torch.log(stacked.clamp(min=eps)), dim=-1)).item()
        )
        mutual_info = max(0.0, pred_ent - exp_ent)

        cal_probs_np = mean_probs.cpu().numpy()
        pred_idx = int(np.argmax(cal_probs_np))
        pred_class = self.class_names[pred_idx]

        return {
            "predicted_class": pred_class,
            "waste_category": self.class_to_waste.get(pred_class, "General"),
            "raw_confidence": float(raw_probs[pred_idx]),
            "calibrated_confidence": float(cal_probs_np[pred_idx]),
            "energy_score": float(energy[0]),
            "familiarity_s_e": float(s_e[0]),
            "predictive_entropy": pred_ent,
            "mutual_information": mutual_info,
        }


def main():
    parser = argparse.ArgumentParser(description="Run SAFE-SORT inference on a single image.")
    parser.add_argument("image_path")
    parser.add_argument("--checkpoint", default="backend/models/efficientnet_b0_medbin.pth")
    args = parser.parse_args()

    predictor = SafeSortPredictor(args.checkpoint)
    print(json.dumps(predictor.predict(args.image_path), indent=2))


if __name__ == "__main__":
    main()
