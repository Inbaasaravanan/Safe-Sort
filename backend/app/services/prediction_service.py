import json
import logging
import shutil
import time
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import efficientnet_b0

from app.extensions import db
from app.ml.preprocessing import detect_uniform_background_foreground
from app.models import ModelMetadata, Prediction, PredictionObject, Review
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
    """Coordinates SAFE-SORT ML inference, multi-object detection, OOD gating, Grad-CAM, and DB persistence."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        use_robust_foreground: bool = False,
        use_foreground_aware_quality: bool = False,
        use_calibrated_thresholds: bool = False,
        use_gpu_knn_and_batched_mc: bool = True,
        calibrated_thresholds: dict | None = None,
        use_indian_bmw_rules: bool = False,
        use_context_dependent_bmw_review: bool = False,
        use_low_quality_decision: bool = False,
        use_localizer_detector: bool = False,
        use_v2_secondary_verifier: bool = False,
        use_multi_object_detection: bool = False,
        hazard_rejection_cost: float = 2.0,
        hazard_cost_matrix: list[list[float]] | np.ndarray | None = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.use_robust_foreground = bool(use_robust_foreground)
        self.use_foreground_aware_quality = bool(use_foreground_aware_quality)
        self.use_calibrated_thresholds = bool(use_calibrated_thresholds)
        self.use_gpu_knn_and_batched_mc = bool(use_gpu_knn_and_batched_mc)
        self.calibrated_thresholds = calibrated_thresholds
        self.use_indian_bmw_rules = bool(use_indian_bmw_rules)
        self.use_context_dependent_bmw_review = bool(use_context_dependent_bmw_review)
        self.use_low_quality_decision = bool(use_low_quality_decision)
        self.use_localizer_detector = bool(use_localizer_detector)
        self.use_v2_secondary_verifier = bool(use_v2_secondary_verifier)
        self.use_multi_object_detection = bool(use_multi_object_detection)
        self.hazard_rejection_cost = float(hazard_rejection_cost)
        self.hazard_cost_matrix = hazard_cost_matrix

        self._lock = Lock()
        self._bundle = None
        self._model = None
        self._gpu_feature_bank = None
        self._localizer_model = None
        self._localizer_input_size = 320
        self._localizer_error: str | None = None
        self._v2_verifier = None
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
                "USE_INDIAN_BMW_RULES": self.use_indian_bmw_rules,
                "USE_CONTEXT_DEPENDENT_BMW_REVIEW": self.use_context_dependent_bmw_review,
                "USE_LOW_QUALITY_DECISION": self.use_low_quality_decision,
                "USE_LOCALIZER_DETECTOR": self.use_localizer_detector,
                "USE_V2_SECONDARY_VERIFIER": self.use_v2_secondary_verifier,
                "USE_MULTI_OBJECT_DETECTION": self.use_multi_object_detection,
            },
            "v2_verifier_loaded": self._v2_verifier is not None,
            "localizer_loaded": self._localizer_model is not None,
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
            if self.use_localizer_detector or self.use_multi_object_detection:
                loc_candidates = [
                    self.checkpoint_path.parent / "medbin_localizer_v3.pth",
                    self.checkpoint_path.parent.parent / "v3" / "medbin_localizer_v3.pth",
                ]
                loc_ckpt = next((p for p in loc_candidates if p.is_file()), None)
                if loc_ckpt is not None:
                    try:
                        from app.ml.localizer_service import load_localizer_checkpoint

                        self._localizer_model, self._localizer_input_size = (
                            load_localizer_checkpoint(loc_ckpt, self._device)
                        )
                        self._localizer_error = None
                    except Exception as exc:
                        self._localizer_model = None
                        self._localizer_error = f"Failed to load object detector: {exc}"
                        LOGGER.warning("Localizer load failed: %s", exc)
                else:
                    self._localizer_model = None
                    self._localizer_error = (
                        "Object detector checkpoint medbin_localizer_v3.pth not found."
                    )
            else:
                self._localizer_model = None
                self._localizer_error = None

            if self.use_v2_secondary_verifier and "v3" in self.checkpoint_path.parts:
                v2_candidates = [
                    self.checkpoint_path.parent.parent / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth",
                    self.checkpoint_path.parent / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth",
                ]
                v2_ckpt = next((p for p in v2_candidates if p.is_file()), None)
                if v2_ckpt is not None and v2_ckpt.resolve() != self.checkpoint_path.resolve():
                    from app.ml.secondary_verifier import SecondaryV2Verifier

                    self._v2_verifier = SecondaryV2Verifier.from_checkpoint(v2_ckpt, self._device)
            else:
                self._v2_verifier = None
            self._loaded_mtime = mtime

    def _classify_rgb_crop(
        self,
        rgb_image: Image.Image,
        gradcam_output_path: Path | None,
        allow_low_quality_decision: bool | None = None,
        localization_uncertain_override: bool | None = None,
        extra_quality: dict | None = None,
    ) -> dict:
        """Run full SAFE-SORT preprocessing, uncertainty, OOD, BMW rules, V2 verifier & Grad-CAM on one RGB crop."""
        t0 = time.perf_counter()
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

        cal_probs = mc_info["mean_probs"] if n_passes > 1 else det_cal_probs
        pred_idx = int(np.argmax(cal_probs))
        pred_class = class_names[pred_idx]
        waste_group = class_to_waste.get(pred_class, "General")
        raw_conf = float(raw_probs[pred_idx])
        cal_conf = float(cal_probs[pred_idx])

        eff_allow_lq = (
            self.use_low_quality_decision
            if allow_low_quality_decision is None
            else bool(allow_low_quality_decision)
        )
        eff_loc_uncertain = (
            bool(fg_meta.get("localization_uncertain", False))
            if localization_uncertain_override is None
            else bool(localization_uncertain_override)
        )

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
                localization_uncertain=eff_loc_uncertain,
                allow_low_quality_decision=eff_allow_lq,
                c_rej=self.hazard_rejection_cost,
                cost_matrix=self.hazard_cost_matrix,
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

        if self.use_indian_bmw_rules or self.use_context_dependent_bmw_review:
            from app.ml.indian_bmw_rules import apply_indian_bmw_and_context_policy

            decision_info = apply_indian_bmw_and_context_policy(
                decision_info=decision_info,
                calibrated_probs=cal_probs,
                class_names=class_names,
                predicted_class=pred_class,
                waste_group=waste_group,
                enable_indian_bmw_rules=self.use_indian_bmw_rules,
                enable_context_review=self.use_context_dependent_bmw_review,
                calibrated_confidence=cal_conf,
            )

        v2_verifier_info = None
        if self.use_v2_secondary_verifier and self._v2_verifier is not None:
            decision_info, v2_verifier_info = self._v2_verifier.verify_prediction(
                tensor_in=tensor_in,
                v3_pred_class=pred_class,
                v3_confidence=cal_conf,
                decision_info=decision_info,
            )

        if gradcam_output_path is not None:
            create_gradcam_visualization(
                model=model,
                input_tensor=tensor_in,
                original_rgb_image=rgb_image,
                target_class_idx=pred_idx,
                output_path=gradcam_output_path,
                fg_meta=fg_meta,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        quality_info["foreground_normalized"] = bool(fg_meta.get("applied", False))
        quality_info["localization_mode"] = fg_meta.get("mode", "uniform_border")
        quality_info["localization_uncertain"] = eff_loc_uncertain
        quality_info["inference_device"] = self._device.type
        quality_info["inference_ms"] = elapsed_ms
        if decision_info.get("recommended_action"):
            quality_info["recommended_action"] = decision_info["recommended_action"]
        if decision_info.get("case_type"):
            quality_info["case_type"] = decision_info["case_type"]
        if decision_info.get("hazard_cost_policy") is not None:
            quality_info["hazard_cost_policy"] = decision_info["hazard_cost_policy"]
        if mc_info.get("predictive_variance") is not None:
            quality_info["mc_predictive_variance"] = float(mc_info["predictive_variance"])
        quality_info["model_version_used"] = bundle.get("model_version", self.checkpoint_path.stem)
        if v2_verifier_info is not None:
            quality_info["v2_verifier"] = v2_verifier_info
        for bmw_key in (
            "bmw_bin",
            "recommended_bin",
            "bmw_category",
            "context_dependent",
            "context_warning",
            "context_review_triggered",
        ):
            if bmw_key in decision_info and decision_info[bmw_key] is not None:
                quality_info[bmw_key] = decision_info[bmw_key]
        if extra_quality:
            quality_info.update(extra_quality)

        withhold = bool(
            decision_info["final_decision"] == "REJECT-UNKNOWN"
            or decision_info.get("withhold_prediction", False)
        )
        return {
            "pred_idx": pred_idx,
            "pred_class": None if withhold else pred_class,
            "raw_pred_class": pred_class,
            "waste_group": None if withhold else waste_group,
            "raw_waste_group": waste_group,
            "raw_conf": raw_conf,
            "cal_conf": cal_conf,
            "ood_info": ood_info,
            "mc_info": mc_info,
            "feat_info": feat_info,
            "quality_info": quality_info,
            "decision_info": decision_info,
            "withhold": withhold,
            "final_decision": decision_info["final_decision"],
            "decision_category": decision_info.get("decision_category"),
            "reason": decision_info["reason"],
            "elapsed_ms": elapsed_ms,
        }

    def _build_prediction_object(
        self,
        prediction_id: int,
        object_index: int,
        bbox: list[int],
        detector_confidence: float | None,
        crop_name: str,
        gradcam_name: str | None,
        res: dict,
    ) -> PredictionObject:
        d = res["decision_info"]
        qd = dict(res["quality_info"])
        qd["mahalanobis_distance"] = res["feat_info"].get("mahalanobis_distance")
        return PredictionObject(
            prediction_id=prediction_id,
            object_index=object_index,
            bbox_json=json.dumps([int(v) for v in bbox]),
            detector_confidence=detector_confidence,
            crop_path=crop_name,
            gradcam_path=gradcam_name,
            predicted_class=res["pred_class"],
            waste_category=res["waste_group"],
            raw_confidence=res["raw_conf"],
            calibrated_confidence=res["cal_conf"],
            energy_score=res["ood_info"]["energy_score"],
            ood_score=d.get("ood_score"),
            ood_status=d["ood_status"],
            predictive_entropy=res["mc_info"]["predictive_entropy"],
            normalized_entropy=res["mc_info"].get("normalized_entropy"),
            mutual_information=res["mc_info"]["mutual_information"],
            feature_similarity=res["feat_info"]["feature_similarity"],
            feature_distance=res["feat_info"]["feature_distance"],
            reliability_score=d.get("reliability_score"),
            top2_margin=d.get("top2_margin"),
            expected_misrouting_cost=d.get("expected_misrouting_cost"),
            image_quality_status=res["quality_info"]["image_quality_status"],
            signal_disagreement=bool(d.get("signal_disagreement", False)),
            top_3_predictions=json.dumps(d.get("top_3_predictions", [])),
            quality_details=json.dumps(qd),
            decision_category=res["decision_category"],
            final_decision=res["final_decision"],
            rejection_reason=res["reason"],
        )

    def _save_single_result_prediction(
        self,
        user_id: int,
        stored_name: str,
        gradcam_name: str | None,
        res: dict,
        bbox: list[int] | None = None,
        detector_confidence: float | None = None,
        crop_name: str | None = None,
        create_object_row: bool = False,
    ) -> Prediction:
        d = res["decision_info"]
        prediction = Prediction(
            user_id=user_id,
            image_path=stored_name,
            predicted_class=res["pred_class"],
            waste_category=res["waste_group"],
            raw_confidence=res["raw_conf"],
            calibrated_confidence=res["cal_conf"],
            max_softmax_prob=res["cal_conf"],
            energy_score=res["ood_info"]["energy_score"],
            ood_score=d.get("ood_score"),
            ood_status=d["ood_status"],
            predictive_entropy=res["mc_info"]["predictive_entropy"],
            normalized_entropy=res["mc_info"].get("normalized_entropy"),
            mutual_information=res["mc_info"]["mutual_information"],
            feature_similarity=res["feat_info"]["feature_similarity"],
            feature_distance=res["feat_info"]["feature_distance"],
            mahalanobis_distance=res["feat_info"]["mahalanobis_distance"],
            reliability_score=d.get("reliability_score"),
            top2_margin=d.get("top2_margin"),
            expected_misrouting_cost=d.get("expected_misrouting_cost"),
            image_quality_status=res["quality_info"]["image_quality_status"],
            signal_disagreement=bool(d.get("signal_disagreement", False)),
            top_3_predictions=json.dumps(d.get("top_3_predictions", [])),
            quality_details=json.dumps(res["quality_info"]),
            decision_category=res["decision_category"],
            final_decision=res["final_decision"],
            rejection_reason=res["reason"],
            gradcam_path=gradcam_name,
        )
        db.session.add(prediction)
        db.session.flush()

        if create_object_row and bbox is not None:
            db.session.add(
                self._build_prediction_object(
                    prediction_id=prediction.id,
                    object_index=1,
                    bbox=bbox,
                    detector_confidence=detector_confidence,
                    crop_name=crop_name or stored_name,
                    gradcam_name=gradcam_name,
                    res=res,
                )
            )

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

    def run_and_store_prediction(
        self,
        user_id: int,
        file_storage,
        upload_dir: str | Path,
        gradcam_dir: str | Path,
        inspection_mode: str = "auto",
    ) -> Prediction:
        mode = (inspection_mode or "auto").strip().lower()
        if mode not in {"auto", "single", "multi"}:
            raise ValueError(
                f"Invalid inspection_mode '{inspection_mode}'. Expected 'auto', 'single', or 'multi'."
            )

        self._ensure_loaded()
        bundle = self._bundle
        stored_name, saved_image_path, rgb_image = save_validated_upload(
            file_storage, upload_dir
        )
        gradcam_name = f"{Path(stored_name).stem}_gradcam.png"
        saved_gradcam_path = Path(gradcam_dir) / gradcam_name
        created_paths: list[Path] = [saved_image_path]

        try:
            t_start = time.perf_counter()
            multi_enabled = bool(self.use_multi_object_detection and mode != "single") or (
                mode == "multi"
            )

            if not multi_enabled:
                detected_rois = []
                if self.use_localizer_detector and self._localizer_model is not None and mode != "single":
                    from app.ml.localizer_service import propose_object_rois

                    detected_rois = propose_object_rois(
                        self._localizer_model,
                        np.array(rgb_image),
                        self._device,
                        input_size=self._localizer_input_size,
                        score_thresh=0.40,
                        max_boxes=5,
                    )
                created_paths.append(saved_gradcam_path)
                extra = {"multi_object_detections": detected_rois[:5]} if detected_rois else None
                res = self._classify_rgb_crop(
                    rgb_image,
                    saved_gradcam_path,
                    extra_quality=extra,
                )
                if len(detected_rois) >= 2:
                    res["quality_info"]["localization_uncertain"] = True
                res["quality_info"]["inference_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._save_single_result_prediction(
                    user_id=user_id,
                    stored_name=stored_name,
                    gradcam_name=gradcam_name,
                    res=res,
                    create_object_row=False,
                )

            if self._localizer_model is None:
                raise RuntimeError(
                    self._localizer_error
                    or "Multi-object detector is unavailable. Verify medbin_localizer_v3.pth or switch to Single Object mode."
                )

            orig_w, orig_h = rgb_image.size
            bg_info = detect_uniform_background_foreground(rgb_image)
            quality_probe = assess_image_quality(
                rgb_image,
                bg_info=bg_info,
                use_foreground_aware=self.use_foreground_aware_quality,
            )

            # Tiny corrupted dimensions or pitch-black unreadable camera frame -> preserve low quality / manual review
            if min(orig_w, orig_h) < 16 or (
                quality_probe["image_quality_status"] == "UNSUITABLE"
                and quality_probe["mean_brightness"] < 12.0
            ):
                created_paths.append(saved_gradcam_path)
                res = self._classify_rgb_crop(rgb_image, saved_gradcam_path)
                res["quality_info"]["inference_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._save_single_result_prediction(
                    user_id=user_id,
                    stored_name=stored_name,
                    gradcam_name=gradcam_name,
                    res=res,
                    bbox=[0, 0, orig_w, orig_h],
                    detector_confidence=None,
                    crop_name=stored_name,
                    create_object_row=True,
                )

            # Pre-cropped MedBin single specimen (#7C7468 neutral background) -> avoid fragmenting into parts in Auto mode
            if mode == "auto" and bg_info.get("already_neutral"):
                created_paths.append(saved_gradcam_path)
                res = self._classify_rgb_crop(
                    rgb_image,
                    saved_gradcam_path,
                    extra_quality={
                        "is_multi_object": False,
                        "detector": "MedBinSpatialLocalizer",
                        "detection_summary": {
                            "total_objects": 1,
                            "accepted_count": 0,
                            "rejected_count": 0,
                            "human_review_count": 0,
                            "low_quality_count": 0,
                            "pre_cropped_single": True,
                        },
                    },
                )
                dec = res["final_decision"]
                res["quality_info"]["detection_summary"].update(
                    {
                        "accepted_count": 1 if dec == "ACCEPT" else 0,
                        "rejected_count": 1 if dec in {"REJECT-UNKNOWN", "REJECT-UNCERTAIN"} else 0,
                        "human_review_count": 1 if dec == "HUMAN REVIEW" else 0,
                        "low_quality_count": 1 if dec == "LOW QUALITY" else 0,
                    }
                )
                res["quality_info"]["inference_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._save_single_result_prediction(
                    user_id=user_id,
                    stored_name=stored_name,
                    gradcam_name=gradcam_name,
                    res=res,
                    bbox=[0, 0, orig_w, orig_h],
                    detector_confidence=1.0,
                    crop_name=stored_name,
                    create_object_row=True,
                )

            try:
                from app.ml.localizer_service import extract_object_crop, propose_object_rois

                detected_rois, loc_stats = propose_object_rois(
                    self._localizer_model,
                    np.array(rgb_image),
                    self._device,
                    input_size=self._localizer_input_size,
                    score_thresh=0.30,
                    max_boxes=10,
                    nms_iou=0.42,
                    deduplicate_parts=True,
                    return_stats=True,
                )
            except Exception as exc:
                raise RuntimeError(f"Object detection failed: {exc}") from exc

            # Outcome 0: Zero objects detected
            if not detected_rois:
                has_subtle_fg = (
                    mode == "auto"
                    and (
                        loc_stats["max_heatmap_score"] >= 0.18
                        or (bg_info.get("uniform_border") and bg_info.get("fg_mask") is not None)
                    )
                )
                if has_subtle_fg:
                    created_paths.append(saved_gradcam_path)
                    res = self._classify_rgb_crop(
                        rgb_image,
                        saved_gradcam_path,
                        extra_quality={
                            "is_multi_object": False,
                            "detector": "MedBinSpatialLocalizer",
                            "max_heatmap_score": loc_stats["max_heatmap_score"],
                        },
                    )
                    res["quality_info"]["inference_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                    return self._save_single_result_prediction(
                        user_id=user_id,
                        stored_name=stored_name,
                        gradcam_name=gradcam_name,
                        res=res,
                        bbox=[0, 0, orig_w, orig_h],
                        detector_confidence=loc_stats["max_heatmap_score"],
                        crop_name=stored_name,
                        create_object_row=True,
                    )

                elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                no_obj_quality = {
                    **quality_probe,
                    "object_count": 0,
                    "is_multi_object": False,
                    "detector": "MedBinSpatialLocalizer",
                    "max_heatmap_score": loc_stats["max_heatmap_score"],
                    "inference_device": self._device.type,
                    "inference_ms": elapsed_ms,
                    "model_version_used": bundle.get("model_version", self.checkpoint_path.stem),
                    "detection_summary": {
                        "total_objects": 0,
                        "accepted_count": 0,
                        "rejected_count": 0,
                        "human_review_count": 0,
                        "low_quality_count": 0,
                        "no_objects_detected": True,
                    },
                    "recommended_action": (
                        "No biomedical waste objects detected. Place the waste specimen clearly inside the frame and retry."
                    ),
                }
                prediction = Prediction(
                    user_id=user_id,
                    image_path=stored_name,
                    predicted_class=None,
                    waste_category=None,
                    raw_confidence=0.0,
                    calibrated_confidence=0.0,
                    max_softmax_prob=0.0,
                    energy_score=0.0,
                    ood_score=1.0,
                    ood_status="NO_OBJECTS_DETECTED",
                    predictive_entropy=0.0,
                    normalized_entropy=0.0,
                    mutual_information=0.0,
                    feature_similarity=0.0,
                    feature_distance=1.0,
                    mahalanobis_distance=None,
                    reliability_score=0.0,
                    top2_margin=0.0,
                    expected_misrouting_cost=0.0,
                    image_quality_status=quality_probe["image_quality_status"],
                    signal_disagreement=False,
                    top_3_predictions=json.dumps([]),
                    quality_details=json.dumps(no_obj_quality),
                    decision_category="NO OBJECTS DETECTED",
                    final_decision="NO OBJECTS DETECTED",
                    rejection_reason="No biomedical waste objects detected.",
                    gradcam_path=None,
                )
                db.session.add(prediction)
                db.session.flush()
                log_activity(
                    user_id,
                    "OPERATOR_SUBMITTED_PREDICTION",
                    f"Prediction #{prediction.id} decision='NO OBJECTS DETECTED' (hm_max={loc_stats['max_heatmap_score']:.4f}).",
                )
                db.session.commit()
                return prediction

            # Outcome 1: Exactly one object detected -> crop tightly & classify cleanly
            if len(detected_rois) == 1:
                roi = detected_rois[0]
                crop_img, adj_bbox = extract_object_crop(rgb_image, roi["bbox"], pad_frac=0.06)
                crop_name = f"{Path(stored_name).stem}_obj1.png"
                crop_file_path = Path(upload_dir) / crop_name
                crop_img.save(crop_file_path, format="PNG")
                created_paths.append(crop_file_path)
                created_paths.append(saved_gradcam_path)

                res = self._classify_rgb_crop(
                    crop_img,
                    saved_gradcam_path,
                    extra_quality={
                        "bbox": adj_bbox,
                        "detector_confidence": roi["score"],
                        "object_number": 1,
                        "is_multi_object": False,
                        "detector": "MedBinSpatialLocalizer",
                        "max_heatmap_score": loc_stats["max_heatmap_score"],
                        "multi_object_detections": [{"bbox": adj_bbox, "score": roi["score"]}],
                    },
                )
                dec = res["final_decision"]
                res["quality_info"]["detection_summary"] = {
                    "total_objects": 1,
                    "accepted_count": 1 if dec == "ACCEPT" else 0,
                    "rejected_count": 1 if dec in {"REJECT-UNKNOWN", "REJECT-UNCERTAIN"} else 0,
                    "human_review_count": 1 if dec == "HUMAN REVIEW" else 0,
                    "low_quality_count": 1 if dec == "LOW QUALITY" else 0,
                }
                res["quality_info"]["inference_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                return self._save_single_result_prediction(
                    user_id=user_id,
                    stored_name=stored_name,
                    gradcam_name=gradcam_name,
                    res=res,
                    bbox=adj_bbox,
                    detector_confidence=roi["score"],
                    crop_name=crop_name,
                    create_object_row=True,
                )

            # Outcome 2+: Multiple distinct objects detected -> independent crop, inference, decision & Grad-CAM each
            ordered_rois = sorted(
                detected_rois,
                key=lambda item: (item["bbox"][1] // 80, item["bbox"][0]),
            )
            object_entries: list[tuple[int, list[int], float, str, str, dict]] = []
            for idx, roi in enumerate(ordered_rois, start=1):
                crop_img, adj_bbox = extract_object_crop(rgb_image, roi["bbox"], pad_frac=0.06)
                crop_name = f"{Path(stored_name).stem}_obj{idx}.png"
                crop_file_path = Path(upload_dir) / crop_name
                crop_img.save(crop_file_path, format="PNG")
                created_paths.append(crop_file_path)

                obj_gradcam_name = f"{Path(stored_name).stem}_obj{idx}_gradcam.png"
                obj_gradcam_path = Path(gradcam_dir) / obj_gradcam_name
                created_paths.append(obj_gradcam_path)

                res = self._classify_rgb_crop(
                    crop_img,
                    obj_gradcam_path,
                    allow_low_quality_decision=False,
                    extra_quality={
                        "bbox": adj_bbox,
                        "detector_confidence": roi["score"],
                        "object_number": idx,
                        "detector": "MedBinSpatialLocalizer",
                    },
                )
                object_entries.append((idx, adj_bbox, float(roi["score"]), crop_name, obj_gradcam_name, res))

            # Populate parent Grad-CAM path from object #1 so parent /gradcam endpoint stays valid
            first_gradcam_file = Path(gradcam_dir) / object_entries[0][4]
            if first_gradcam_file.is_file():
                created_paths.append(saved_gradcam_path)
                shutil.copy2(first_gradcam_file, saved_gradcam_path)

            total_objects = len(object_entries)
            accepted_items = [e for e in object_entries if e[5]["final_decision"] == "ACCEPT"]
            rejected_items = [
                e for e in object_entries if e[5]["final_decision"] in {"REJECT-UNKNOWN", "REJECT-UNCERTAIN"}
            ]
            review_items = [
                e for e in object_entries if e[5]["final_decision"] in {"HUMAN REVIEW", "LOW QUALITY"}
            ]
            accepted_count = len(accepted_items)
            rejected_count = len(rejected_items)
            human_review_count = len(review_items)

            if accepted_count == total_objects:
                summary_decision = "ACCEPT"
                summary_category = "ACCEPT"
                summary_reason = (
                    f"Multi-object inspection complete: all {total_objects} detected objects "
                    "passed safety, calibration, and OOD verification."
                )
                recommended_action = (
                    "Segregate each accepted item into its corresponding assigned biomedical waste bin."
                )
            elif rejected_count == total_objects:
                summary_decision = "REJECT-UNKNOWN"
                summary_category = "REJECT-UNKNOWN"
                summary_reason = (
                    f"Multi-object inspection rejected: all {total_objects} detected objects "
                    "fell outside known biomedical waste classes (OOD / unknown objects)."
                )
                recommended_action = (
                    "Reject automatic sorting; inspect non-biomedical or unknown items manually."
                )
            else:
                summary_decision = "HUMAN REVIEW"
                summary_category = "MANUAL REVIEW"
                summary_reason = (
                    f"Multi-object inspection detected {total_objects} objects "
                    f"({accepted_count} accepted, {human_review_count} human review, {rejected_count} rejected). "
                    "Supervisor verification required for flagged objects before disposal."
                )
                recommended_action = (
                    "Inspect individual object cards below; sort accepted items per bin and escalate flagged objects for supervisor verification."
                )

            unique_labels: list[str] = []
            unique_groups: list[str] = []
            for *_, r in object_entries:
                lbl = r["pred_class"]
                grp = r["waste_group"]
                if lbl and lbl not in unique_labels:
                    unique_labels.append(lbl)
                if grp and grp not in unique_groups:
                    unique_groups.append(grp)

            if summary_decision == "REJECT-UNKNOWN" or not unique_labels:
                summary_class = None
                summary_waste_group = None
            else:
                preview = ", ".join(unique_labels[:3])
                if len(unique_labels) > 3:
                    preview = f"{preview} (+{len(unique_labels) - 3})"
                summary_class = preview[:125]
                summary_waste_group = (
                    unique_groups[0]
                    if len(unique_groups) == 1
                    else ("Mixed Hazardous" if len(unique_groups) > 1 else None)
                )

            primary_res = accepted_items[0][5] if accepted_items else object_entries[0][5]
            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            detection_summary = {
                "total_objects": total_objects,
                "accepted_count": accepted_count,
                "rejected_count": rejected_count,
                "human_review_count": human_review_count,
                "low_quality_count": 0,
                "mixed_decisions": len({e[5]["final_decision"] for e in object_entries}) > 1,
                "unique_classes": unique_labels,
            }
            parent_quality = {
                **quality_probe,
                "is_multi_object": True,
                "object_count": total_objects,
                "detector": "MedBinSpatialLocalizer",
                "max_heatmap_score": loc_stats["max_heatmap_score"],
                "inference_device": self._device.type,
                "inference_ms": elapsed_ms,
                "model_version_used": bundle.get("model_version", self.checkpoint_path.stem),
                "detection_summary": detection_summary,
                "recommended_action": recommended_action,
                "multi_object_detections": [
                    {
                        "object_number": idx,
                        "bbox": adj_bbox,
                        "score": det_score,
                        "predicted_class": r["pred_class"],
                        "final_decision": r["final_decision"],
                    }
                    for idx, adj_bbox, det_score, _, _, r in object_entries
                ],
            }

            prediction = Prediction(
                user_id=user_id,
                image_path=stored_name,
                predicted_class=summary_class,
                waste_category=summary_waste_group,
                raw_confidence=float(np.mean([e[5]["raw_conf"] for e in object_entries])),
                calibrated_confidence=float(np.mean([e[5]["cal_conf"] for e in object_entries])),
                max_softmax_prob=primary_res["cal_conf"],
                energy_score=primary_res["ood_info"]["energy_score"],
                ood_score=primary_res["decision_info"].get("ood_score"),
                ood_status=(
                    "MULTI_OBJECT_MIXED"
                    if detection_summary["mixed_decisions"]
                    else primary_res["decision_info"]["ood_status"]
                ),
                predictive_entropy=primary_res["mc_info"]["predictive_entropy"],
                normalized_entropy=primary_res["mc_info"].get("normalized_entropy"),
                mutual_information=float(
                    np.mean([e[5]["mc_info"]["mutual_information"] for e in object_entries])
                ),
                feature_similarity=primary_res["feat_info"]["feature_similarity"],
                feature_distance=primary_res["feat_info"]["feature_distance"],
                mahalanobis_distance=primary_res["feat_info"]["mahalanobis_distance"],
                reliability_score=primary_res["decision_info"].get("reliability_score"),
                top2_margin=primary_res["decision_info"].get("top2_margin"),
                expected_misrouting_cost=float(
                    max(
                        (e[5]["decision_info"].get("expected_misrouting_cost") or 0.0)
                        for e in object_entries
                    )
                ),
                image_quality_status=quality_probe["image_quality_status"],
                signal_disagreement=any(
                    bool(e[5]["decision_info"].get("signal_disagreement", False))
                    for e in object_entries
                ),
                top_3_predictions=json.dumps(primary_res["decision_info"].get("top_3_predictions", [])),
                quality_details=json.dumps(parent_quality),
                decision_category=summary_category,
                final_decision=summary_decision,
                rejection_reason=summary_reason,
                gradcam_path=gradcam_name if saved_gradcam_path.is_file() else None,
            )
            db.session.add(prediction)
            db.session.flush()

            for idx, adj_bbox, det_score, crop_name, obj_gradcam_name, r in object_entries:
                db.session.add(
                    self._build_prediction_object(
                        prediction_id=prediction.id,
                        object_index=idx,
                        bbox=adj_bbox,
                        detector_confidence=det_score,
                        crop_name=crop_name,
                        gradcam_name=obj_gradcam_name,
                        res=r,
                    )
                )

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
                (
                    f"Multi-object prediction #{prediction.id} decision='{prediction.final_decision}' "
                    f"objects={total_objects} accepted={accepted_count} rejected={rejected_count} review={human_review_count}."
                ),
            )
            db.session.commit()
            return prediction
        except Exception:
            db.session.rollback()
            for p in created_paths:
                p.unlink(missing_ok=True)
            raise
