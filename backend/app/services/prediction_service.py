import json
import logging
import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0

from app.extensions import db
from app.models import ModelMetadata, Prediction, Review
from app.services.calibration_service import apply_temperature_scaling
from app.services.feature_ood_service import (
    compute_feature_space_similarity,
    compute_feature_space_similarity_gpu,
    extract_backbone_embedding,
    prepare_gpu_feature_bank,
)
from app.services.gradcam_service import create_gradcam_visualization
from app.services.image_quality_service import assess_image_quality
from app.services.image_service import save_validated_upload
from app.services.ood_service import compute_energy_ood
from app.services.preprocessing_service import prepare_inference_input, preprocess_image
from app.services.rejection_service import evaluate_rejection_policy
from app.services.uncertainty_service import (
    estimate_mc_uncertainty,
    estimate_mc_uncertainty_from_pooled,
)
from app.utils.audit import log_activity

LOGGER = logging.getLogger(__name__)


def _build_inference_model(num_classes: int, dropout_p: float = 0.35) -> nn.Module:
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=False),
        nn.Linear(in_features, num_classes),
    )
    return model


class PredictionService:
    """Coordinates SAFE-SORT ML inference, OOD gating, Grad-CAM, and DB persistence."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        use_robust_foreground: bool = False,
        use_foreground_aware_quality: bool = False,
        use_calibrated_thresholds: bool = False,
        use_gpu_knn_and_batched_mc: bool = True,
        calibrated_thresholds: dict | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.use_robust_foreground = bool(use_robust_foreground)
        self.use_foreground_aware_quality = bool(use_foreground_aware_quality)
        self.use_calibrated_thresholds = bool(use_calibrated_thresholds)
        self.use_gpu_knn_and_batched_mc = bool(use_gpu_knn_and_batched_mc)
        self.calibrated_thresholds = calibrated_thresholds

        self._lock = Lock()
        self._bundle = None
        self._model = None
        self._gpu_feature_bank = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._loaded_mtime = None

    def is_ready(self) -> bool:
        return self.checkpoint_path.is_file()

    def get_device_telemetry(self) -> dict:
        return {
            "device": str(self._device),
            "device_type": self._device.type,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_name": (
                torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            ),
            "gpu_bank_cached": self._gpu_feature_bank is not None,
            "flags": {
                "USE_ROBUST_FOREGROUND_PREPROCESSING": self.use_robust_foreground,
                "USE_FOREGROUND_AWARE_QUALITY": self.use_foreground_aware_quality,
                "USE_CALIBRATED_THRESHOLDS": self.use_calibrated_thresholds,
                "USE_GPU_KNN_AND_BATCHED_MC": self.use_gpu_knn_and_batched_mc,
            },
        }

    def _ensure_loaded(self) -> None:
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Trained model checkpoint not found at {self.checkpoint_path}."
            )
        mtime = self.checkpoint_path.stat().st_mtime
        if self._model is not None and self._loaded_mtime == mtime:
            return

        with self._lock:
            mtime = self.checkpoint_path.stat().st_mtime
            if self._model is not None and self._loaded_mtime == mtime:
                return
            bundle = torch.load(
                self.checkpoint_path, map_location="cpu", weights_only=False
            )
            class_names = bundle["class_names"]
            model = _build_inference_model(
                num_classes=len(class_names),
                dropout_p=float(bundle.get("dropout_p", 0.35)),
            )
            model.load_state_dict(bundle["state_dict"])
            model.to(self._device)
            model.eval()
            if torch.cuda.is_available() and next(model.parameters()).device.type != "cuda":
                raise RuntimeError("CUDA is available but model parameters were not moved to CUDA.")
            self._bundle = bundle
            self._model = model
            self._gpu_feature_bank = (
                prepare_gpu_feature_bank(bundle.get("feature_bank"), self._device)
                if self.use_gpu_knn_and_batched_mc
                else None
            )
            self._loaded_mtime = mtime

    def run_and_store_prediction(
        self,
        user_id: int,
        file_storage,
        upload_dir: str | Path,
        gradcam_dir: str | Path,
    ) -> Prediction:
        self._ensure_loaded()
        bundle = self._bundle
        model = self._model

        class_names = bundle["class_names"]
        class_to_waste = bundle["class_to_waste_group"]
        calibration = bundle.get("calibration") or {}
        temperature = float(calibration.get("temperature", 1.0))
        ood_params = bundle.get("ood_params")
        feature_bank = bundle.get("feature_bank")
        input_size = int(bundle.get("input_size", 224))
        n_passes = int(bundle.get("mc_passes", 20))

        stored_name, saved_image_path, rgb_image = save_validated_upload(
            file_storage, upload_dir
        )
        gradcam_name = f"{Path(stored_name).stem}_gradcam.png"
        saved_gradcam_path = Path(gradcam_dir) / gradcam_name

        try:
            t_start = time.perf_counter()
            tensor_in, bg_info, fg_meta = prepare_inference_input(
                rgb_image,
                input_size=input_size,
                use_robust_foreground=self.use_robust_foreground,
                model=model if self.use_robust_foreground else None,
                device=self._device if self.use_robust_foreground else None,
            )
            quality_info = assess_image_quality(
                rgb_image,
                bg_info=bg_info,
                fg_meta=fg_meta,
                use_foreground_aware=self.use_foreground_aware_quality,
            )
            tensor_in = tensor_in.to(self._device, non_blocking=True)
            if torch.cuda.is_available() and tensor_in.device.type != "cuda":
                raise RuntimeError("CUDA is available but inference tensor is not on CUDA.")

            # 1. Single deterministic backbone pass -> pooled 1280-d features, logits & Energy OOD
            model.eval()
            can_split = (
                hasattr(model, "features")
                and hasattr(model, "avgpool")
                and hasattr(model, "classifier")
            )
            if self.use_gpu_knn_and_batched_mc and can_split:
                with torch.inference_mode():
                    pooled_t = torch.flatten(model.avgpool(model.features(tensor_in)), 1)
                    det_logits = model.classifier(pooled_t)
                    raw_probs = F.softmax(det_logits, dim=1)[0].cpu().numpy()
                    det_cal_probs = apply_temperature_scaling(det_logits, temperature)
                ood_info = compute_energy_ood(det_logits, ood_params=ood_params)
                feat_info = compute_feature_space_similarity_gpu(
                    pooled_t, self._gpu_feature_bank
                )
                mc_info = estimate_mc_uncertainty_from_pooled(
                    model=model,
                    pooled_features=pooled_t,
                    temperature=temperature,
                    n_passes=n_passes,
                    batched=True,
                )
            else:
                with torch.no_grad():
                    det_logits = model(tensor_in)
                    raw_probs = F.softmax(det_logits, dim=1)[0].cpu().numpy()
                    det_cal_probs = apply_temperature_scaling(det_logits, temperature)
                ood_info = compute_energy_ood(det_logits, ood_params=ood_params)
                embedding = extract_backbone_embedding(model, tensor_in)
                feat_info = compute_feature_space_similarity(embedding, feature_bank)
                mc_info = estimate_mc_uncertainty(
                    model=model,
                    input_tensor=tensor_in,
                    temperature=temperature,
                    n_passes=n_passes,
                    batched=False,
                )

            cal_probs = (
                mc_info["mean_probs"] if n_passes > 1 else det_cal_probs
            )

            pred_idx = int(np.argmax(cal_probs))
            pred_class = class_names[pred_idx]
            waste_group = class_to_waste.get(pred_class, "General")
            raw_conf = float(raw_probs[pred_idx])
            cal_conf = float(cal_probs[pred_idx])

            # 4. Calibrated Multi-Signal Intelligent Rejection Engine
            if ood_params:
                decision_info = evaluate_rejection_policy(
                    calibrated_probs=cal_probs,
                    predicted_class_idx=pred_idx,
                    class_names=class_names,
                    class_to_waste_group=class_to_waste,
                    energy_score=ood_info["energy_score"],
                    s_e_score=ood_info["s_e_score"],
                    predictive_entropy=mc_info["predictive_entropy"],
                    mutual_information=mc_info["mutual_information"],
                    ood_params=ood_params,
                    feature_similarity=feat_info["feature_similarity"],
                    mahalanobis_distance=feat_info["mahalanobis_distance"],
                    image_quality=quality_info,
                    use_calibrated_thresholds=self.use_calibrated_thresholds,
                    calibrated_overrides=self.calibrated_thresholds,
                    localization_uncertain=bool(fg_meta.get("localization_uncertain", False)),
                )
            else:
                order = np.argsort(-cal_probs)[: min(3, len(class_names))]
                top_3 = [
                    {
                        "class_name": class_names[int(i)],
                        "waste_group": class_to_waste.get(class_names[int(i)], "General"),
                        "probability": float(cal_probs[int(i)]),
                    }
                    for i in order
                ]
                decision_info = {
                    "final_decision": "HUMAN REVIEW",
                    "decision_category": "MANUAL REVIEW",
                    "ood_status": "NOT_CALIBRATED",
                    "reliability_score": None,
                    "ood_score": None,
                    "top_3_predictions": top_3,
                    "top2_margin": (
                        float(cal_probs[int(order[0])] - cal_probs[int(order[1])])
                        if len(order) >= 2
                        else 1.0
                    ),
                    "expected_misrouting_cost": None,
                    "signal_disagreement": False,
                    "reason": "OOD and calibration thresholds not configured yet; routed to manual review.",
                }

            # 5. Grad-CAM visual explanation (spatially aligned to original coordinates)
            create_gradcam_visualization(
                model=model,
                input_tensor=tensor_in,
                original_rgb_image=rgb_image,
                target_class_idx=pred_idx,
                output_path=saved_gradcam_path,
                fg_meta=fg_meta,
            )

            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            quality_info["foreground_normalized"] = bool(fg_meta.get("applied", False))
            quality_info["localization_mode"] = fg_meta.get("mode", "uniform_border")
            quality_info["localization_uncertain"] = bool(fg_meta.get("localization_uncertain", False))
            quality_info["inference_device"] = self._device.type
            quality_info["inference_ms"] = elapsed_ms
            if decision_info.get("recommended_action"):
                quality_info["recommended_action"] = decision_info["recommended_action"]
            if decision_info.get("case_type"):
                quality_info["case_type"] = decision_info["case_type"]

            withhold = bool(
                decision_info["final_decision"] == "REJECT-UNKNOWN"
                or decision_info.get("withhold_prediction", False)
            )
            prediction = Prediction(
                user_id=user_id,
                image_path=stored_name,
                predicted_class=None if withhold else pred_class,
                waste_category=None if withhold else waste_group,
                raw_confidence=raw_conf,
                calibrated_confidence=cal_conf,
                max_softmax_prob=cal_conf,
                energy_score=ood_info["energy_score"],
                ood_score=decision_info.get("ood_score"),
                ood_status=decision_info["ood_status"],
                predictive_entropy=mc_info["predictive_entropy"],
                normalized_entropy=mc_info.get("normalized_entropy"),
                mutual_information=mc_info["mutual_information"],
                feature_similarity=feat_info["feature_similarity"],
                feature_distance=feat_info["feature_distance"],
                mahalanobis_distance=feat_info["mahalanobis_distance"],
                reliability_score=decision_info.get("reliability_score"),
                top2_margin=decision_info.get("top2_margin"),
                expected_misrouting_cost=decision_info.get("expected_misrouting_cost"),
                image_quality_status=quality_info["image_quality_status"],
                signal_disagreement=bool(decision_info.get("signal_disagreement", False)),
                top_3_predictions=json.dumps(decision_info.get("top_3_predictions", [])),
                quality_details=json.dumps(quality_info),
                decision_category=decision_info.get("decision_category"),
                final_decision=decision_info["final_decision"],
                rejection_reason=decision_info["reason"],
                gradcam_path=gradcam_name,
            )
            db.session.add(prediction)
            db.session.flush()

            if prediction.final_decision == "HUMAN REVIEW":
                db.session.add(
                    Review(
                        prediction_id=prediction.id,
                        original_prediction=prediction.predicted_class,
                        review_status="pending",
                    )
                )

            log_activity(
                user_id,
                "OPERATOR_SUBMITTED_PREDICTION",
                f"Prediction #{prediction.id} decision='{prediction.final_decision}' class='{prediction.predicted_class}'.",
            )
            db.session.commit()
            return prediction
        except Exception:
            db.session.rollback()
            saved_image_path.unlink(missing_ok=True)
            saved_gradcam_path.unlink(missing_ok=True)
            raise
