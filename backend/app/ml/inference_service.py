from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

from app.ml.decision_engine import make_decision
from app.ml.gradcam import generate_gradcam_overlay
from app.ml.preprocessing import (
    detect_uniform_background_foreground,
    normalize_clinical_foreground,
    preprocess_for_inference,
    validate_and_load_rgb,
)
from app.services.feature_ood_service import (
    compute_feature_space_similarity,
    extract_backbone_embedding,
)
from app.services.image_quality_service import assess_image_quality


def _build_inference_model(num_classes: int, dropout_p: float = 0.3) -> nn.Module:
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=False),
        nn.Linear(in_features, num_classes),
    )
    return model


def _set_mc_dropout_mode(model: nn.Module) -> None:
    """Keep BatchNorm in eval mode while enabling Dropout layers for MC passes."""
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


class SafeSortInferenceService:
    """Loads a trained EfficientNet-B0 bundle and executes full SAFE-SORT inference."""

    def __init__(self, checkpoint_path: str | Path):
        self.checkpoint_path = Path(checkpoint_path)
        self._lock = Lock()
        self._bundle = None
        self._model = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def is_ready(self) -> bool:
        return self.checkpoint_path.exists()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            if not self.checkpoint_path.exists():
                raise FileNotFoundError(
                    f"Trained model checkpoint not found at {self.checkpoint_path}."
                )
            bundle = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=False
            )
            class_names = bundle["class_names"]
            model = _build_inference_model(
                num_classes=len(class_names),
                dropout_p=float(bundle.get("dropout_p", 0.3)),
            )
            model.load_state_dict(bundle["state_dict"])
            model.to(self._device)
            model.eval()
            self._bundle = bundle
            self._model = model

    def analyze_image(
        self,
        image_path: str | Path,
        gradcam_output_path: str | Path,
    ) -> dict:
        self._ensure_loaded()

        bundle = self._bundle
        model = self._model
        class_names = bundle["class_names"]
        class_to_waste = bundle["class_to_waste_group"]
        calibration = bundle.get("calibration") or {}
        temperature = float(calibration.get("temperature", 1.0))
        ood_params = bundle.get("ood_params") or {}
        feature_bank = bundle.get("feature_bank")
        input_size = int(bundle.get("input_size", 224))
        n_passes = int(bundle.get("mc_passes", 20))

        rgb_image = validate_and_load_rgb(image_path)
        bg_info = detect_uniform_background_foreground(rgb_image)
        norm_rgb, fg_meta = normalize_clinical_foreground(rgb_image, bg_info=bg_info)
        quality_info = assess_image_quality(rgb_image, bg_info=bg_info)
        tensor_in = preprocess_for_inference(norm_rgb, input_size=input_size).to(
            self._device
        )

        # 1. Deterministic forward pass -> raw confidence & Energy OOD score
        model.eval()
        with torch.no_grad():
            det_logits = model(tensor_in)
            raw_probs = F.softmax(det_logits, dim=1)[0].cpu().numpy()
            s_e = float(torch.logsumexp(det_logits, dim=1)[0].item())
            energy_score = -s_e

        # 1b. Penultimate embedding similarity check against training feature bank
        embedding = extract_backbone_embedding(model, tensor_in)
        feat_info = compute_feature_space_similarity(embedding, feature_bank)

        # 2. MC Dropout stochastic forward passes (Dropout ON, BatchNorm EVAL)
        _set_mc_dropout_mode(model)
        pass_probs = []
        with torch.no_grad():
            for _ in range(n_passes):
                logits_n = model(tensor_in)
                probs_n = F.softmax(logits_n / temperature, dim=1)
                pass_probs.append(probs_n.unsqueeze(0))

        stacked = torch.cat(pass_probs, dim=0)  # [N, 1, C]
        mean_probs = torch.mean(stacked, dim=0)[0]  # [C]

        eps = 1e-12
        clamped_mean = mean_probs.clamp(min=eps, max=1.0)
        predictive_entropy = float(-torch.sum(clamped_mean * torch.log(clamped_mean)).item())

        clamped_passes = stacked.clamp(min=eps, max=1.0)
        per_pass_ent = -torch.sum(clamped_passes * torch.log(clamped_passes), dim=-1)
        expected_entropy = float(torch.mean(per_pass_ent, dim=0)[0].item())
        mutual_information = max(0.0, predictive_entropy - expected_entropy)

        cal_probs_np = mean_probs.cpu().numpy()
        pred_idx = int(np.argmax(cal_probs_np))
        pred_class = class_names[pred_idx]
        waste_group = class_to_waste.get(pred_class, "General")
        raw_conf = float(raw_probs[pred_idx])
        cal_conf = float(cal_probs_np[pred_idx])

        # 3. Intelligent rejection decision engine
        decision_info = make_decision(
            calibrated_probs=cal_probs_np,
            predicted_class_idx=pred_idx,
            class_names=class_names,
            class_to_waste_group=class_to_waste,
            energy_score=energy_score,
            s_e_score=s_e,
            predictive_entropy=predictive_entropy,
            mutual_information=mutual_information,
            ood_params=ood_params,
            feature_similarity=feat_info["feature_similarity"],
            mahalanobis_distance=feat_info["mahalanobis_distance"],
            image_quality=quality_info,
        )

        # 4. Grad-CAM visual explanation
        generate_gradcam_overlay(
            model=model,
            input_tensor=tensor_in,
            original_rgb_image=rgb_image,
            target_class_idx=pred_idx,
            output_path=gradcam_output_path,
            fg_meta=fg_meta,
        )

        withhold = bool(
            decision_info["final_decision"] == "REJECT-UNKNOWN"
            or decision_info.get("withhold_prediction", False)
        )
        return {
            "predicted_class": None if withhold else pred_class,
            "waste_category": None if withhold else waste_group,
            "raw_confidence": raw_conf,
            "calibrated_confidence": cal_conf,
            "energy_score": energy_score,
            "ood_score": decision_info.get("ood_score"),
            "ood_status": decision_info["ood_status"],
            "predictive_entropy": predictive_entropy,
            "normalized_entropy": decision_info.get("normalized_entropy"),
            "mutual_information": mutual_information,
            "feature_similarity": feat_info["feature_similarity"],
            "feature_distance": feat_info["feature_distance"],
            "reliability_score": decision_info.get("reliability_score"),
            "top_3_predictions": decision_info.get("top_3_predictions", []),
            "image_quality_status": quality_info["image_quality_status"],
            "decision_category": decision_info.get("decision_category"),
            "final_decision": decision_info["final_decision"],
            "rejection_reason": decision_info["reason"],
            "gradcam_path": str(gradcam_output_path),
        }
