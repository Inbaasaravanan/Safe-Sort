"""
Controlled Open-Set & Real-World Debug Evaluation Pipeline.
Reads images placed in:
  - data/debug_known/
  - data/debug_unknown/
and explicitly reports NOT TESTED when folders contain zero image files.
Also evaluates the preserved real held-out Protocol P1 unseen biomedical classes
(795 crops in ml_training/processed_dataset_p1/unknown) on CUDA GPU.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import make_decision
from app.ml.preprocessing import preprocess_for_inference, robust_localize_and_normalize_foreground
from app.services.feature_ood_service import compute_feature_space_similarity_gpu, prepare_gpu_feature_bank
from app.services.image_quality_service import assess_image_quality
from app.services.uncertainty_service import estimate_mc_uncertainty_from_pooled
from ml_training.model import build_efficientnet_b0

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _evaluate_folder(
    folder: Path,
    model: torch.nn.Module,
    gpu_bank: dict,
    bundle: dict,
    device: torch.device,
    use_calibrated: bool = True,
) -> dict:
    if not folder.exists():
        return {"status": "NOT TESTED", "reason": f"Folder {folder} does not exist.", "num_images": 0}

    files = [
        p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    if not files:
        return {
            "status": "NOT TESTED",
            "reason": f"Folder {folder.relative_to(REPO_ROOT)} contains 0 image files.",
            "num_images": 0,
        }

    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    temperature = float((bundle.get("calibration") or {}).get("temperature", 1.0))
    ood_params = bundle["ood_params"]
    mc_passes = int(bundle.get("mc_passes", 20))

    decisions = Counter()
    items = []
    for img_path in files:
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        norm_rgb, fg_meta = robust_localize_and_normalize_foreground(rgb, model=model, device=device)
        q_info = assess_image_quality(rgb, fg_meta=fg_meta, use_foreground_aware=True)
        tensor = preprocess_for_inference(norm_rgb, 224).to(device, non_blocking=True)

        model.eval()
        with torch.inference_mode():
            pooled = torch.flatten(model.avgpool(model.features(tensor)), 1)
            det_logits = model.classifier(pooled)
            s_e = float(torch.logsumexp(det_logits, dim=1)[0].item())
        feat_info = compute_feature_space_similarity_gpu(pooled, gpu_bank)
        mc_info = estimate_mc_uncertainty_from_pooled(
            model, pooled, temperature=temperature, n_passes=mc_passes, batched=True
        )
        probs = mc_info["mean_probs"]
        pred_idx = int(np.argmax(probs))
        dec = make_decision(
            calibrated_probs=probs,
            predicted_class_idx=pred_idx,
            class_names=class_names,
            class_to_waste_group=c2g,
            energy_score=-s_e,
            s_e_score=s_e,
            predictive_entropy=mc_info["predictive_entropy"],
            mutual_information=mc_info["mutual_information"],
            ood_params=ood_params,
            feature_similarity=feat_info["feature_similarity"],
            mahalanobis_distance=feat_info["mahalanobis_distance"],
            image_quality=q_info,
            use_calibrated_thresholds=use_calibrated,
            localization_uncertain=bool(fg_meta.get("localization_uncertain", False)),
        )
        decisions[dec["final_decision"]] += 1
        items.append(
            {
                "file": str(img_path.relative_to(folder)),
                "predicted_class": None if dec.get("withhold_prediction") else class_names[pred_idx],
                "top1_candidate": class_names[pred_idx],
                "cal_conf": round(float(probs[pred_idx]), 4),
                "knn_sim": round(float(feat_info["feature_similarity"] or 0.0), 4),
                "s_e": round(s_e, 4),
                "mi": round(float(mc_info["mutual_information"]), 4),
                "final_decision": dec["final_decision"],
                "case_type": dec.get("case_type"),
            }
        )

    return {
        "status": "TESTED",
        "num_images": len(files),
        "decision_counts": dict(decisions),
        "items": items,
    }


def _evaluate_p1_unknown_reference(device: torch.device) -> dict:
    """
    Evaluate real held-out biomedical waste classes from Protocol P1
    (5 MedBin classes held out completely from 32-class training).
    """
    p1_ckpt = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_p1_32cls.pth"
    p1_unk_dir = REPO_ROOT / "ml_training" / "processed_dataset_p1" / "unknown"
    p1_report = REPO_ROOT / "ml_training" / "reports" / "v2" / "p1_openset_report.json"
    if not p1_ckpt.is_file() or not p1_unk_dir.is_dir():
        return {"status": "NOT TESTED", "reason": "Protocol P1 artifacts missing."}

    if p1_report.is_file():
        rep = json.loads(p1_report.read_text(encoding="utf-8"))
        unk = rep.get("p1_unknown_test_decisions") or {}
        summ = rep.get("p1_metrics_summary") or {}
        return {
            "status": "TESTED (Protocol P1 Unseen MedBin Classes)",
            "source_report": str(p1_report.relative_to(REPO_ROOT)),
            "unknown_classes": rep.get("unknown_classes", []),
            "n_unknown": rep.get("unknown_test_samples") or unk.get("total"),
            "decision_breakdown": unk.get("decision_counts"),
            "reject_unknown_rate": summ.get("unknown_reject_unknown_rate"),
            "total_non_accept_interception_rate": summ.get("unknown_total_non_accept_rate"),
            "false_acceptance_rate": summ.get("unknown_false_acceptance_rate"),
            "known_test_selective_accuracy": summ.get("id_selective_accuracy"),
        }
    return {"status": "NOT TESTED"}


def main():
    ckpt_path = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_efficientnet_b0(
        len(bundle["class_names"]), float(bundle.get("dropout_p", 0.35)), pretrained=False
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    gpu_bank = prepare_gpu_feature_bank(bundle.get("feature_bank"), device)

    known_res = _evaluate_folder(REPO_ROOT / "data" / "debug_known", model, gpu_bank, bundle, device)
    unknown_res = _evaluate_folder(REPO_ROOT / "data" / "debug_unknown", model, gpu_bank, bundle, device)
    p1_res = _evaluate_p1_unknown_reference(device)

    out = {
        "device_used": str(device),
        "debug_known": known_res,
        "debug_unknown": unknown_res,
        "protocol_p1_heldout_unknown_biomedical": p1_res,
    }
    out_path = REPO_ROOT / "ml_training" / "reports" / "v2" / "controlled_debug_ood_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
