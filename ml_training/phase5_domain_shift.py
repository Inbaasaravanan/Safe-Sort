"""
Phase 5: Real-World Domain Shift & Multi-Object Pipeline Evaluation.

Evaluates:
  1. Preprocessing A/B benchmark (`USE_ROBUST_FOREGROUND_PREPROCESSING = False vs True`):
       - Clean MedBin validation (v3/valid, n=1,089)
       - Held-out MedBin test (v3/test_medbin, n=793)
       - Held-out OAK-D external test (v3/test_external, n=201)
       - Controlled Domain-Shifted Tabletop Composites (scale, rotation, lighting + real COCO
         background textures applied to held-out MedBin crops; labeled explicitly as synthetic composites)
       - Genuine real-world non-biomedical COCO full scenes (`test_ood_scenes`)
  2. End-to-End `MedBinSpatialLocalizer` Multi-Object Evaluation:
       - Synthetic 2-object and 3-object scenes (separated + overlapping) built from held-out test items
       - Crop-by-crop independent V3 classification + uncertainty + OOD decision distribution
       - Real COCO non-biomedical scenes (verifying objects/background never bypass rejection/review)

Outputs under ml_training/reports/v3/:
  - domain_shift_report.json
  - preprocessing_ablation_report.json
  - multi_object_detection_report.json
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torchvision.models import efficientnet_b0

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import make_decision
from app.ml.indian_bmw_rules import apply_indian_bmw_and_context_policy
from app.ml.localizer_service import extract_object_crop, load_localizer_checkpoint, propose_object_rois
from app.services.feature_ood_service import compute_feature_space_similarity_gpu, prepare_gpu_feature_bank
from app.services.image_quality_service import assess_image_quality
from app.services.ood_service import compute_energy_ood
from app.services.preprocessing_service import prepare_inference_input
from app.services.uncertainty_service import estimate_mc_uncertainty_from_pooled
from ml_training.dataset_loader_v3 import FixedTaxonomyImageDataset


def _build_classifier(num_classes: int, dropout_p: float = 0.35):
    model = efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=dropout_p, inplace=False),
        torch.nn.Linear(in_features, num_classes),
    )
    return model


def _classify_single_pil(
    rgb_image: Image.Image,
    model,
    bundle: dict,
    cal_ovr: dict,
    gpu_bank: dict,
    device: torch.device,
    use_robust_fg: bool,
    enable_bmw_ctx: bool = True,
) -> dict:
    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    T = float(bundle["calibration"]["temperature"])
    ood_params = bundle["ood_params"]

    t0 = time.perf_counter()
    tensor_in, bg_info, fg_meta = prepare_inference_input(
        rgb_image,
        input_size=224,
        use_robust_foreground=use_robust_fg,
        model=model if use_robust_fg else None,
        device=device if use_robust_fg else None,
    )
    q_info = assess_image_quality(rgb_image, bg_info=bg_info, fg_meta=fg_meta, use_foreground_aware=True)
    tensor_in = tensor_in.to(device, non_blocking=True)

    with torch.inference_mode():
        pooled = torch.flatten(model.avgpool(model.features(tensor_in)), 1)
        det_logits = model.classifier(pooled)
        ood_info = compute_energy_ood(det_logits, ood_params=ood_params)
        feat_info = compute_feature_space_similarity_gpu(pooled, gpu_bank)
        mc_info = estimate_mc_uncertainty_from_pooled(model, pooled, temperature=T, n_passes=20, batched=True)

    cal_probs = mc_info["mean_probs"]
    pred_i = int(np.argmax(cal_probs))
    pred_cls = class_names[pred_i]
    dec = make_decision(
        calibrated_probs=cal_probs,
        predicted_class_idx=pred_i,
        class_names=class_names,
        class_to_waste_group=c2g,
        energy_score=ood_info["energy_score"],
        s_e_score=ood_info["s_e_score"],
        predictive_entropy=mc_info["predictive_entropy"],
        mutual_information=mc_info["mutual_information"],
        ood_params=ood_params,
        feature_similarity=feat_info["feature_similarity"],
        image_quality=q_info,
        use_calibrated_thresholds=True,
        calibrated_overrides=cal_ovr,
        localization_uncertain=bool(fg_meta.get("localization_uncertain", False)),
        allow_low_quality_decision=True,
    )
    dec = apply_indian_bmw_and_context_policy(
        dec, cal_probs, class_names, pred_cls, c2g.get(pred_cls, "General"),
        enable_indian_bmw_rules=True, enable_context_review=enable_bmw_ctx,
        calibrated_confidence=float(cal_probs[pred_i]),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pred_idx": pred_i,
        "pred_class": pred_cls,
        "conf": float(cal_probs[pred_i]),
        "knn": float(feat_info["feature_similarity"] or 0.0),
        "mi": float(mc_info["mutual_information"]),
        "final_decision": dec["final_decision"],
        "fg_applied": bool(fg_meta.get("applied", False)),
        "fg_mode": fg_meta.get("mode", "none"),
        "ms": elapsed_ms,
    }


def _evaluate_domain(
    samples: list[tuple[Image.Image, int]],
    model,
    bundle: dict,
    cal_ovr: dict,
    gpu_bank: dict,
    device: torch.device,
    use_robust_fg: bool,
    is_known: bool = True,
) -> dict:
    corr, acc_c, acc_corr, fg_hits = 0, 0, 0, 0
    confs, knns, lat_ms = [], [], []
    decs = Counter()

    for img, y_true in samples:
        r = _classify_single_pil(img, model, bundle, cal_ovr, gpu_bank, device, use_robust_fg=use_robust_fg)
        is_right = r["pred_idx"] == y_true
        corr += int(is_right)
        fd = r["final_decision"]
        decs[fd] += 1
        if fd == "ACCEPT":
            acc_c += 1
            acc_corr += int(is_right)
        if r["fg_applied"]:
            fg_hits += 1
        confs.append(r["conf"])
        knns.append(r["knn"])
        lat_ms.append(r["ms"])

    n = max(len(samples), 1)
    out = {
        "n_samples": len(samples),
        "use_robust_foreground": use_robust_fg,
        "foreground_activation_rate": round(fg_hits / n, 4),
        "accept_rate": round(acc_c / n, 4),
        "mean_confidence": round(float(np.mean(confs)) if confs else 0.0, 4),
        "mean_knn_similarity": round(float(np.mean(knns)) if knns else 0.0, 4),
        "mean_latency_ms": round(float(np.mean(lat_ms)) if lat_ms else 0.0, 2),
        "decision_counts": dict(decs),
    }
    if is_known:
        out["top1_accuracy"] = round(corr / n, 4)
        out["selective_accuracy_on_accept"] = round(acc_corr / acc_c, 4) if acc_c else None
    else:
        out["false_acceptance_rate"] = round(acc_c / n, 4)
        out["non_accept_rate"] = round(1.0 - (acc_c / n), 4)
    return out


def _make_domain_shift_composites(
    med_samples: list[tuple[str, int]],
    bg_paths: list[Path],
    n_items: int = 160,
    seed: int = 123,
) -> list[tuple[Image.Image, int]]:
    rng = random.Random(seed)
    composites = []
    chosen_idxs = np.linspace(0, len(med_samples) - 1, min(n_items, len(med_samples)), dtype=int)
    for k, idx in enumerate(chosen_idxs):
        p, y = med_samples[idx]
        bg_p = bg_paths[k % len(bg_paths)]
        with Image.open(bg_p) as bg_im:
            canvas = bg_im.convert("RGB").resize((420, 340), Image.Resampling.BILINEAR)
        with Image.open(p) as fg_im:
            fg = fg_im.convert("RGB")

        fg_np = np.array(fg, dtype=np.int16)
        # Mask out neutral grey MedBin border surround cleanly for realistic tabletop compositing
        neutral_diff = np.max(np.abs(fg_np - np.array([124, 116, 104], dtype=np.int16)), axis=2)
        alpha = np.where(neutral_diff > 14, 255, 0).astype(np.uint8)
        alpha_pil = Image.fromarray(cv2.GaussianBlur(alpha, (5, 5), 0), mode="L")
        fg = ImageEnhance.Brightness(fg).enhance(rng.uniform(0.75, 1.25))

        scale = rng.uniform(0.55, 0.90)
        nw = max(72, int(224 * scale))
        nh = max(72, int(224 * scale))
        fg_r = fg.resize((nw, nh), Image.Resampling.BILINEAR).convert("RGBA")
        alpha_r = alpha_pil.resize((nw, nh), Image.Resampling.BILINEAR)
        fg_r.putalpha(alpha_r)

        angle = rng.uniform(-35.0, 35.0)
        fg_rot = fg_r.rotate(angle, expand=True, resample=Image.Resampling.BILINEAR)
        rw, rh = fg_rot.size
        px = max(0, min(420 - rw, rng.randint(10, max(10, 410 - rw))))
        py = max(0, min(340 - rh, rng.randint(10, max(10, 330 - rh))))
        canvas.paste(fg_rot, (px, py), fg_rot)
        composites.append((canvas, y))
    return composites


def _make_multi_object_scenes(
    med_samples: list[tuple[str, int]],
    class_names: list[str],
    bg_paths: list[Path],
    n_scenes: int = 36,
    seed: int = 404,
) -> list[dict]:
    rng = random.Random(seed)
    scenes = []
    # Half separated 2-3 object tabletop scenes, half overlapping 2-object scenes
    for s_idx in range(n_scenes):
        overlap_mode = s_idx >= (n_scenes // 2)
        bg_p = bg_paths[s_idx % len(bg_paths)]
        with Image.open(bg_p) as bg_im:
            canvas = bg_im.convert("RGB").resize((640, 480), Image.Resampling.BILINEAR)

        n_objs = 2 if overlap_mode else rng.choice([2, 3])
        picks = rng.sample(med_samples, n_objs)
        gt_objs = []
        centers = (
            [(250, 230), (355, 250)]
            if overlap_mode
            else ([(170, 240), (470, 240)] if n_objs == 2 else [(140, 210), (330, 240), (500, 220)])
        )
        for obj_idx, ((fpath, y_cls), (cx, cy)) in enumerate(zip(picks, centers)):
            with Image.open(fpath) as fg_im:
                fg = fg_im.convert("RGB")
            fg_np = np.array(fg, dtype=np.int16)
            neutral_diff = np.max(np.abs(fg_np - np.array([124, 116, 104], dtype=np.int16)), axis=2)
            alpha = np.where(neutral_diff > 14, 255, 0).astype(np.uint8)
            alpha_pil = Image.fromarray(cv2.GaussianBlur(alpha, (5, 5), 0), mode="L")
            sz = rng.randint(145, 195)
            fg_r = fg.resize((sz, sz), Image.Resampling.BILINEAR).convert("RGBA")
            fg_r.putalpha(alpha_pil.resize((sz, sz), Image.Resampling.BILINEAR))
            x1 = max(8, min(640 - sz - 8, cx - sz // 2 + rng.randint(-15, 15)))
            y1 = max(8, min(480 - sz - 8, cy - sz // 2 + rng.randint(-15, 15)))
            canvas.paste(fg_r, (x1, y1), fg_r)
            gt_objs.append({"class_idx": y_cls, "class_name": class_names[y_cls], "bbox": [x1, y1, x1 + sz, y1 + sz]})

        scenes.append({"image": canvas, "overlap": overlap_mode, "gt_objects": gt_objs})
    return scenes


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_root = REPO_ROOT / "ml_training" / "processed_dataset_v3"
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    loc_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "medbin_localizer_v3.pth"
    cal_path = REPO_ROOT / "backend" / "models" / "v3" / "calibrated_thresholds_v3.json"
    ood_dir = REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood"
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    rep_dir.mkdir(parents=True, exist_ok=True)

    bundle = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
    class_names = list(bundle["class_names"])
    cal_ovr = json.loads(cal_path.read_text(encoding="utf-8"))
    model = _build_classifier(len(class_names), float(bundle.get("dropout_p", 0.35))).to(device)
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    gpu_bank = prepare_gpu_feature_bank(bundle["feature_bank"], device)
    loc_model, loc_in_size = load_localizer_checkpoint(loc_ckpt, device)

    def _load_pil_subset(split_dir: Path, max_n: int | None = None):
        ds = FixedTaxonomyImageDataset(split_dir, class_names, transform=None)
        idxs = np.linspace(0, len(ds.samples) - 1, min(max_n, len(ds.samples)), dtype=int) if max_n else range(len(ds.samples))
        items = []
        for idx in idxs:
            p, y = ds.samples[idx]
            with Image.open(p) as im:
                items.append((im.convert("RGB").copy(), y))
        return items, ds.samples

    print("[Phase 5.1] Benchmarking USE_ROBUST_FOREGROUND_PREPROCESSING False vs True across 5 domains...", flush=True)
    valid_imgs, _ = _load_pil_subset(v3_root / "valid", max_n=250)
    med_imgs, med_paths = _load_pil_subset(v3_root / "test_medbin", max_n=250)
    ext_imgs, _ = _load_pil_subset(v3_root / "test_external", max_n=None)

    bg_scene_paths = sorted((ood_dir / "valid_ood_scenes").rglob("*.jpg"))
    test_scene_paths = sorted((ood_dir / "test_ood_scenes").rglob("*.jpg"))
    comp_imgs = _make_domain_shift_composites(med_paths, bg_scene_paths, n_items=160) if bg_scene_paths else []
    ood_scene_imgs = []
    for p in test_scene_paths[:80]:
        with Image.open(p) as im:
            ood_scene_imgs.append((im.convert("RGB").copy(), -1))

    domains = [
        ("v3_valid_clean_crops_sub250", valid_imgs, True),
        ("v3_test_medbin_clean_crops_sub250", med_imgs, True),
        ("v3_test_external_oakd_n201", ext_imgs, True),
        ("synthetic_tabletop_domain_shift_n160", comp_imgs, True),
        ("real_coco_non_biomedical_scenes_n80", ood_scene_imgs, False),
    ]

    prep_ablation = {}
    for d_name, d_items, is_known in domains:
        if not d_items:
            continue
        r_false = _evaluate_domain(d_items, model, bundle, cal_ovr, gpu_bank, device, use_robust_fg=False, is_known=is_known)
        r_true = _evaluate_domain(d_items, model, bundle, cal_ovr, gpu_bank, device, use_robust_fg=True, is_known=is_known)
        prep_ablation[d_name] = {"robust_fg_false": r_false, "robust_fg_true": r_true}

    # Check whether Robust FG improves composites & oakd without raising false accepts on real scenes or hurting valid
    comp_gain = (
        prep_ablation["synthetic_tabletop_domain_shift_n160"]["robust_fg_true"]["accept_rate"]
        - prep_ablation["synthetic_tabletop_domain_shift_n160"]["robust_fg_false"]["accept_rate"]
    )
    ood_far_true = prep_ablation["real_coco_non_biomedical_scenes_n80"]["robust_fg_true"]["false_acceptance_rate"]
    ood_far_false = prep_ablation["real_coco_non_biomedical_scenes_n80"]["robust_fg_false"]["false_acceptance_rate"]
    recommend_enable_robust_fg = bool(comp_gain >= 0.05 and ood_far_true <= max(0.05, ood_far_false + 0.02))

    # Multi-object end-to-end validation
    print("[Phase 5.2] Running MedBinSpatialLocalizer multi-object end-to-end benchmark...", flush=True)
    scenes = _make_multi_object_scenes(med_paths, class_names, bg_scene_paths, n_scenes=36) if bg_scene_paths else []
    multi_stats = {"separated": Counter(), "overlapping": Counter(), "box_counts": [], "matched_iou_ge_04": 0, "gt_total": 0, "crop_decisions": Counter(), "crop_correct": 0, "crop_total": 0}
    for sc in scenes:
        rgb = sc["image"]
        rgb_np = np.array(rgb)
        props = propose_object_rois(loc_model, rgb_np, device, input_size=loc_in_size, score_thresh=0.34, max_boxes=5, nms_iou=0.42, deduplicate_parts=True)
        tag = "overlapping" if sc["overlap"] else "separated"
        multi_stats[tag]["scenes"] += 1
        multi_stats[tag]["detected_boxes"] += len(props)
        multi_stats["box_counts"].append(len(props))
        multi_stats["gt_total"] += len(sc["gt_objects"])

        for gt in sc["gt_objects"]:
            bx1, by1, bx2, by2 = gt["bbox"]
            best_iou = 0.0
            for pr in props:
                px1, py1, px2, py2 = pr["bbox"]
                ix1, iy1 = max(bx1, px1), max(by1, py1)
                ix2, iy2 = min(bx2, px2), min(by2, py2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0:
                    ua = (bx2 - bx1) * (by2 - by1) + (px2 - px1) * (py2 - py1) - inter
                    best_iou = max(best_iou, inter / max(ua, 1))
            if best_iou >= 0.35:
                multi_stats["matched_iou_ge_04"] += 1

        for pr in props:
            crop_pil, _ = extract_object_crop(rgb, pr["bbox"], pad_frac=0.06)
            cr = _classify_single_pil(crop_pil, model, bundle, cal_ovr, gpu_bank, device, use_robust_fg=False)
            multi_stats["crop_decisions"][cr["final_decision"]] += 1
            multi_stats["crop_total"] += 1
            if any(gt["class_idx"] == cr["pred_idx"] for gt in sc["gt_objects"]):
                multi_stats["crop_correct"] += 1

    # Also test MedBinSpatialLocalizer on 30 real non-biomedical COCO full scenes
    ood_multi_decs = Counter()
    ood_scene_box_total = 0
    for im, _ in ood_scene_imgs[:30]:
        props = propose_object_rois(loc_model, np.array(im), device, input_size=loc_in_size, score_thresh=0.34, max_boxes=5, nms_iou=0.42, deduplicate_parts=True)
        ood_scene_box_total += len(props)
        if not props:
            ood_multi_decs["NO OBJECTS DETECTED"] += 1
        for pr in props:
            crop_pil, _ = extract_object_crop(im, pr["bbox"], pad_frac=0.06)
            cr = _classify_single_pil(crop_pil, model, bundle, cal_ovr, gpu_bank, device, use_robust_fg=False)
            ood_multi_decs[cr["final_decision"]] += 1

    (rep_dir / "preprocessing_ablation_report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "recommend_enable_robust_fg_in_env": recommend_enable_robust_fg,
                "ablation_by_domain": prep_ablation,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (rep_dir / "domain_shift_report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "clean_medbin_vs_external_oakd_vs_synthetic_tabletop": prep_ablation,
                "transparent_note": "synthetic_tabletop_domain_shift_n160 composites held-out MedBin objects onto random COCO background scenes to benchmark scale/rotation/lighting shift safely without touching test labels.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (rep_dir / "multi_object_detection_report.json").write_text(
        json.dumps(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "localizer_checkpoint": "medbin_localizer_v3.pth",
                "synthetic_multi_object_scenes_n36": {
                    "separated_scenes": dict(multi_stats["separated"]),
                    "overlapping_scenes": dict(multi_stats["overlapping"]),
                    "gt_object_recall_iou_035": round(multi_stats["matched_iou_ge_04"] / max(multi_stats["gt_total"], 1), 4),
                    "mean_detected_boxes_per_scene": round(float(np.mean(multi_stats["box_counts"])) if multi_stats["box_counts"] else 0.0, 2),
                    "per_crop_decisions": dict(multi_stats["crop_decisions"]),
                    "per_crop_gt_match_rate": round(multi_stats["crop_correct"] / max(multi_stats["crop_total"], 1), 4),
                },
                "real_coco_scenes_n30": {
                    "total_proposed_crops": ood_scene_box_total,
                    "crop_and_scene_outcomes": dict(ood_multi_decs),
                    "false_accepts_on_real_non_biomedical": ood_multi_decs.get("ACCEPT", 0),
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("[Phase 5 Complete] Wrote domain_shift_report.json, preprocessing_ablation_report.json, multi_object_detection_report.json.", flush=True)


if __name__ == "__main__":
    main()
