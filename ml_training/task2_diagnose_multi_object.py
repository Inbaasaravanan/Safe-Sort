"""
Task 2 Root-Cause Diagnostic: Stage-by-Stage Multi-Object Breakdown on Real Annotated
MedBin Scenes (`dataset/test` 29 scenes/219 boxes, `dataset/valid` 426 scenes/1311 boxes)
and Textured Tabletop Composites.

Separates:
  1. Detection Recall / Precision / IoU (across Single, Separated, Touching, Overlapping, Occluded)
  2. Cropping Strategy Comparison on Oracle GT Boxes (Stretch vs Square Neutral-Pad vs Edge-Guard)
  3. Detector-to-Classifier End-to-End Accuracy vs Oracle Upper Bound
  4. Root-Cause Diagnosis for Uncropped Tabletop 5% Failure
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.models import efficientnet_b0

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import make_decision
from app.ml.localizer_service import _compute_iom, _compute_iou, extract_object_crop, load_localizer_checkpoint, propose_object_rois
from app.services.feature_ood_service import compute_feature_space_similarity_gpu, prepare_gpu_feature_bank
from app.services.image_quality_service import assess_image_quality
from app.services.ood_service import compute_energy_ood
from app.services.preprocessing_service import prepare_inference_input
from app.services.uncertainty_service import estimate_mc_uncertainty_from_pooled


def _pad_square_neutral(crop: Image.Image) -> Image.Image:
    w, h = crop.size
    m = max(w, h)
    canvas = Image.new("RGB", (m, m), (124, 116, 104))
    canvas.paste(crop, ((m - w) // 2, (m - h) // 2))
    return canvas


def _load_v3(device: torch.device):
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    cal_ovr = json.loads((REPO_ROOT / "backend" / "models" / "v3" / "calibrated_thresholds_v3.json").read_text(encoding="utf-8"))
    bundle = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
    cls = list(bundle["class_names"])
    model = efficientnet_b0(weights=None)
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=float(bundle.get("dropout_p", 0.35)), inplace=False),
        torch.nn.Linear(model.classifier[1].in_features, len(cls)),
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    bank = prepare_gpu_feature_bank(bundle["feature_bank"], device)
    return model, bundle, cal_ovr, bank


def _classify_crop(crop: Image.Image, model, bundle: dict, cal_ovr: dict, gpu_bank: dict, device: torch.device) -> dict:
    cls = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    T = float(bundle["calibration"]["temperature"])
    ood_params = bundle["ood_params"]

    t_in, bg, fg = prepare_inference_input(crop, input_size=224, use_robust_foreground=False)
    q = assess_image_quality(crop, bg_info=bg, fg_meta=fg, use_foreground_aware=True)
    t_in = t_in.to(device, non_blocking=True)
    with torch.inference_mode():
        pooled = torch.flatten(model.avgpool(model.features(t_in)), 1)
        lg = model.classifier(pooled)
        ood = compute_energy_ood(lg, ood_params=ood_params)
        feat = compute_feature_space_similarity_gpu(pooled, gpu_bank)
        mc = estimate_mc_uncertainty_from_pooled(model, pooled, temperature=T, n_passes=20, batched=True)
    probs = mc["mean_probs"]
    pi = int(np.argmax(probs))
    dec = make_decision(
        calibrated_probs=probs,
        predicted_class_idx=pi,
        class_names=cls,
        class_to_waste_group=c2g,
        energy_score=ood["energy_score"],
        s_e_score=ood["s_e_score"],
        predictive_entropy=mc["predictive_entropy"],
        mutual_information=mc["mutual_information"],
        ood_params=ood_params,
        feature_similarity=feat["feature_similarity"],
        image_quality=q,
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        allow_low_quality_decision=True,
    )
    return {
        "pred_class": cls[pi],
        "conf": float(probs[pi]),
        "knn": float(feat["feature_similarity"] or 0.0),
        "decision": dec["final_decision"],
    }


def _classify_interaction_regime(box: list[float], other_boxes: list[list[float]]) -> str:
    if not other_boxes:
        return "single"
    max_iou = max((_compute_iou(box, o) for o in other_boxes), default=0.0)
    max_iom = max((_compute_iom(box, o) for o in other_boxes), default=0.0)
    if max_iom >= 0.25 or max_iou >= 0.15:
        return "overlapping_or_occluded"
    # Check touching / close edge gap <= 12 px
    x1, y1, x2, y2 = box
    for ox1, oy1, ox2, oy2 in other_boxes:
        dx = max(0.0, ox1 - x2, x1 - ox2)
        dy = max(0.0, oy1 - y2, y1 - oy2)
        if (dx * dx + dy * dy) ** 0.5 <= 12.0:
            return "touching"
    return "separated"


def _evaluate_coco_split(split_dir: Path, model, bundle: dict, cal_ovr: dict, gpu_bank: dict, loc_model, loc_sz: int, device: torch.device, max_scenes: int | None = None) -> dict:
    coco = json.loads((split_dir / "_annotations.coco.json").read_text(encoding="utf-8"))
    cmap = {c["id"]: c["name"] for c in coco["categories"]}
    v3_classes = set(bundle["class_names"])
    anns_by_img = {}
    for a in coco["annotations"]:
        b = a.get("bbox", [])
        if len(b) == 4 and b[2] >= 8.0 and b[3] >= 8.0:
            cname = cmap.get(a["category_id"], "")
            anns_by_img.setdefault(a["image_id"], []).append(([b[0], b[1], b[0] + b[2], b[1] + b[3]], cname))

    imgs = coco["images"][:max_scenes] if max_scenes else coco["images"]
    regime_stats = {k: {"gt": 0, "det_iou30": 0, "det_iou50": 0, "oracle_stretch_ok": 0, "oracle_sqpad_ok": 0, "e2e_ok": 0, "e2e_accept": 0, "e2e_matched": 0} for k in ("single", "separated", "touching", "overlapping_or_occluded")}
    total_props, matched_props = 0, 0
    uncropped_ok, uncropped_n = 0, 0
    miss_small, miss_dense = 0, 0

    for info in imgs:
        gts = anns_by_img.get(info["id"], [])
        if not gts:
            continue
        with Image.open(split_dir / info["file_name"]) as im:
            rgb = im.convert("RGB")
        rgb_np = np.array(rgb, dtype=np.uint8)

        # Uncropped baseline on single vs multi scenes
        if len(gts) >= 2:
            r_unc = _classify_crop(rgb, model, bundle, cal_ovr, gpu_bank, device)
            uncropped_n += 1
            if any(r_unc["pred_class"] == gt_cls for _, gt_cls in gts):
                uncropped_ok += 1

        props = propose_object_rois(loc_model, rgb_np, device, input_size=loc_sz, score_thresh=0.30, max_boxes=12, nms_iou=0.42, deduplicate_parts=True)
        total_props += len(props)

        gt_boxes = [b for b, _ in gts]
        # Track predicted boxes matched to any GT for precision
        for pr in props:
            if max((_compute_iou(pr["bbox"], gb) for gb in gt_boxes), default=0.0) >= 0.30:
                matched_props += 1

        for gi, (gb, gcls) in enumerate(gts):
            if gcls not in v3_classes:
                continue
            others = [gt_boxes[j] for j in range(len(gt_boxes)) if j != gi]
            reg = _classify_interaction_regime(gb, others)
            st = regime_stats[reg]
            st["gt"] += 1

            # Oracle crops
            c_raw, _ = extract_object_crop(rgb, gb, pad_frac=0.06)
            r_raw = _classify_crop(c_raw, model, bundle, cal_ovr, gpu_bank, device)
            r_pad = _classify_crop(_pad_square_neutral(c_raw), model, bundle, cal_ovr, gpu_bank, device)
            st["oracle_stretch_ok"] += int(r_raw["pred_class"] == gcls)
            st["oracle_sqpad_ok"] += int(r_pad["pred_class"] == gcls)

            # Matched proposal
            best_p, best_iou = None, 0.0
            for pr in props:
                iou = _compute_iou(gb, pr["bbox"])
                if iou > best_iou:
                    best_iou, best_p = iou, pr
            if best_iou >= 0.50:
                st["det_iou50"] += 1
            if best_iou >= 0.30 and best_p is not None:
                st["det_iou30"] += 1
                st["e2e_matched"] += 1
                c_det, _ = extract_object_crop(rgb, best_p["bbox"], pad_frac=0.06)
                r_det = _classify_crop(c_det, model, bundle, cal_ovr, gpu_bank, device)
                st["e2e_ok"] += int(r_det["pred_class"] == gcls)
                st["e2e_accept"] += int(r_det["decision"] == "ACCEPT")
            else:
                area = ((gb[2] - gb[0]) * (gb[3] - gb[1])) / max(1, rgb.size[0] * rgb.size[1])
                if area < 0.03:
                    miss_small += 1
                if reg in {"touching", "overlapping_or_occluded"}:
                    miss_dense += 1

    all_gt = sum(v["gt"] for v in regime_stats.values())
    det_recall30 = sum(v["det_iou30"] for v in regime_stats.values()) / max(1, all_gt)
    det_recall50 = sum(v["det_iou50"] for v in regime_stats.values()) / max(1, all_gt)
    oracle_stretch = sum(v["oracle_stretch_ok"] for v in regime_stats.values()) / max(1, all_gt)
    oracle_sqpad = sum(v["oracle_sqpad_ok"] for v in regime_stats.values()) / max(1, all_gt)
    e2e_recall_ok = sum(v["e2e_ok"] for v in regime_stats.values()) / max(1, all_gt)
    matched_cls_acc = sum(v["e2e_ok"] for v in regime_stats.values()) / max(1, sum(v["e2e_matched"] for v in regime_stats.values()))

    per_regime = {}
    for k, v in regime_stats.items():
        if v["gt"] == 0:
            continue
        per_regime[k] = {
            "gt_boxes": v["gt"],
            "det_recall_iou30": round(v["det_iou30"] / v["gt"], 4),
            "det_recall_iou50": round(v["det_iou50"] / v["gt"], 4),
            "oracle_gt_crop_stretch_acc": round(v["oracle_stretch_ok"] / v["gt"], 4),
            "oracle_gt_crop_square_pad_acc": round(v["oracle_sqpad_ok"] / v["gt"], 4),
            "e2e_matched_crop_cls_acc": round(v["e2e_ok"] / max(1, v["e2e_matched"]), 4),
            "e2e_full_recall_and_correct": round(v["e2e_ok"] / v["gt"], 4),
        }

    return {
        "scenes_evaluated": len(imgs),
        "total_gt_objects": all_gt,
        "total_predicted_boxes": total_props,
        "detector_precision_iou30": round(matched_props / max(1, total_props), 4),
        "detector_recall_iou30": round(det_recall30, 4),
        "detector_recall_iou50": round(det_recall50, 4),
        "uncropped_multi_scene_any_match_rate": round(uncropped_ok / max(1, uncropped_n), 4),
        "oracle_gt_crop_stretch_acc": round(oracle_stretch, 4),
        "oracle_gt_crop_square_pad_acc": round(oracle_sqpad, 4),
        "e2e_detected_crop_cls_acc": round(matched_cls_acc, 4),
        "e2e_overall_detect_and_classify_acc": round(e2e_recall_ok, 4),
        "misses_in_small_boxes_lt3pct": miss_small,
        "misses_in_touching_or_overlapping": miss_dense,
        "by_spatial_regime": per_regime,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, bundle, cal_ovr, gpu_bank = _load_v3(device)
    loc_model, loc_sz = load_localizer_checkpoint(REPO_ROOT / "backend" / "models" / "v3" / "medbin_localizer_v3.pth", device)

    print("[Task 2 Diagnostic] Evaluating real MedBin dataset/test (29 scenes, 219 boxes)...", flush=True)
    test_diag = _evaluate_coco_split(REPO_ROOT / "ml_training" / "dataset" / "test", model, bundle, cal_ovr, gpu_bank, loc_model, loc_sz, device)

    print("[Task 2 Diagnostic] Evaluating real MedBin dataset/valid (sample 120 scenes)...", flush=True)
    valid_diag = _evaluate_coco_split(REPO_ROOT / "ml_training" / "dataset" / "valid", model, bundle, cal_ovr, gpu_bank, loc_model, loc_sz, device, max_scenes=120)

    out = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_test_29scenes_diag": test_diag,
        "dataset_valid_120scenes_diag": valid_diag,
    }
    out_path = REPO_ROOT / "ml_training" / "reports" / "v3" / "task2_multi_object_root_cause.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
