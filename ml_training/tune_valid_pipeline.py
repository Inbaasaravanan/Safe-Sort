"""
Fast Validation-Only Refinement Check (Step 4 & Step 5 Joint Calibration)
STRICTLY on ml_training/processed_dataset/valid (719 original + 719 composites) + 150 synth OOD.
Zero access to test split (743).
"""

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.decision_engine import DEFAULT_COST_MATRIX, WASTE_GROUPS
from app.ml.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    NEUTRAL_BG_RGB,
    detect_uniform_background_foreground,
    preprocess_for_inference,
)
from app.services.image_quality_service import assess_image_quality
from ml_training.audit_baseline_pipeline import (
    _load_split_items,
    extract_all_signals_gpu,
    make_synthetic_composite,
)
from ml_training.model import build_efficientnet_b0
from ml_training.ood.feature_ood import score_multisignal_ood
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors

_IMAGENET_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def robust_localize_v2(
    rgb_image: Image.Image,
    model: nn.Module | None = None,
    device: torch.device | None = None,
    work_max_side: int = 240,
) -> tuple[Image.Image, dict]:
    arr_orig = np.asarray(rgb_image, dtype=np.uint8)
    h, w = arr_orig.shape[:2]
    if min(h, w) < 24:
        return rgb_image, {"applied": False, "reason": "too_small", "localization_uncertain": True}

    bg_uniform = detect_uniform_background_foreground(rgb_image)
    if bg_uniform.get("already_neutral"):
        dist_n = np.linalg.norm(arr_orig.astype(np.float32) - NEUTRAL_BG_RGB.astype(np.float32), axis=2)
        fg_mask_neutral = dist_n >= 12.0
        return rgb_image, {
            "applied": False,
            "reason": "already_neutral",
            "localization_uncertain": False,
            "neutral_fg_mask": fg_mask_neutral if np.any(fg_mask_neutral) else None,
        }

    b = max(3, min(10, min(h, w) // 20))
    border_px = np.concatenate(
        [
            arr_orig[:b, :, :].reshape(-1, 3),
            arr_orig[-b:, :, :].reshape(-1, 3),
            arr_orig[:, :b, :].reshape(-1, 3),
            arr_orig[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    b_med = np.median(border_px, axis=0)
    b_mad = float(np.median(np.linalg.norm(border_px - b_med[None, :], axis=1)))
    if b_mad < 6.0 and bg_uniform.get("fg_mask") is not None:
        fg_u8 = cv2.dilate(
            bg_uniform["fg_mask"].astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        fg_mask = fg_u8 > 0
        ys, xs = np.where(fg_mask)
        if len(xs) >= 25 and 0.005 <= (len(xs) / (h * w)) <= 0.95:
            return _crop_neutralize_square(arr_orig, fg_mask, xs, ys, mode="uniform_studio_dilated")

    scale = min(1.0, float(work_max_side) / float(max(h, w)))
    wh, ww = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    work_rgb = cv2.resize(arr_orig, (ww, wh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    lab = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    rb = max(4, min(10, min(wh, ww) // 10))
    rim_lab = np.concatenate(
        [
            lab[:rb, :, :].reshape(-1, 3),
            lab[-rb:, :, :].reshape(-1, 3),
            lab[:, :rb, :].reshape(-1, 3),
            lab[:, -rb:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    rim_med = np.median(rim_lab, axis=0)
    rim_scale = np.maximum(np.percentile(np.abs(rim_lab - rim_med[None, :]), 75, axis=0), [6.0, 3.8, 3.8])

    # Chromatic vs Shadow distinction: cast shadows match rim [a*, b*] while L* drops smoothly
    chroma_dist = np.sqrt(
        ((lab[:, :, 1] - rim_med[1]) / max(rim_scale[1], 3.8)) ** 2
        + ((lab[:, :, 2] - rim_med[2]) / max(rim_scale[2], 3.8)) ** 2
    )
    blur_bg_l = cv2.GaussianBlur(lab[:, :, 0], (0, 0), sigmaX=max(ww, wh) * 0.14)
    local_l_diff = np.abs(lab[:, :, 0] - blur_bg_l) / max(rim_scale[0], 6.5)
    raw_lab_dist = np.linalg.norm((lab - rim_med[None, None, :]) / np.maximum(rim_scale[None, None, :], 4.5), axis=-1)

    color_sal = 0.45 * raw_lab_dist + 0.35 * chroma_dist + 0.20 * local_l_diff
    color_sal = np.clip(
        (color_sal - float(np.percentile(color_sal[:rb, :], 70))) / (float(np.percentile(color_sal, 98)) + 1e-5),
        0.0,
        1.0,
    )

    gray_w = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Scharr(gray_w, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray_w, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    rim_grad = np.concatenate([grad_mag[:rb, :].ravel(), grad_mag[-rb:, :].ravel(), grad_mag[:, :rb].ravel(), grad_mag[:, -rb:].ravel()])
    grad_floor = float(np.percentile(rim_grad, 78))
    edge_sal = np.clip((grad_mag - grad_floor) / (float(np.percentile(grad_mag, 99)) - grad_floor + 1e-4), 0.0, 1.0)
    edge_blur = cv2.GaussianBlur(edge_sal, (0, 0), sigmaX=max(1.8, min(wh, ww) * 0.02))

    # Mild cast-shadow penalty: dark achromatic soft region matching border chroma with tiny gradient
    likely_shadow = (
        (lab[:, :, 0] < rim_med[0] - 4.0)
        & (chroma_dist < 1.15)
        & (edge_sal < 0.14)
    )

    cnn_sal = None
    if model is not None:
        dev = device or next(model.parameters()).device
        pil_w = Image.fromarray(work_rgb).resize((224, 224), Image.Resampling.BICUBIC)
        t_w = torch.from_numpy(np.asarray(pil_w, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        t_w = ((t_w - _IMAGENET_MEAN_T) / _IMAGENET_STD_T).to(dev, non_blocking=True)
        model.eval()
        with torch.inference_mode():
            x_cur = t_w
            mid_maps = []
            for idx_blk, blk in enumerate(model.features):
                x_cur = blk(x_cur)
                if idx_blk in (4, 6, 8):
                    sp = torch.sqrt(torch.mean(x_cur.float() ** 2, dim=1, keepdim=True) + 1e-6)
                    sp_up = F.interpolate(sp, size=(wh, ww), mode="bilinear", align_corners=False)
                    sp_norm = (sp_up - sp_up.amin()) / (sp_up.amax() - sp_up.amin() + 1e-6)
                    mid_maps.append(sp_norm)
            fused_cnn = 0.25 * mid_maps[0] + 0.35 * mid_maps[1] + 0.40 * mid_maps[2]
            cnn_sal = fused_cnn[0, 0].cpu().numpy()

    if cnn_sal is not None:
        combined = 0.40 * cnn_sal + 0.38 * color_sal + 0.22 * (edge_blur / (edge_blur.max() + 1e-6))
    else:
        combined = 0.62 * color_sal + 0.38 * (edge_blur / (edge_blur.max() + 1e-6))
    combined = np.where(likely_shadow, combined * 0.55, combined)
    combined = cv2.GaussianBlur(combined.astype(np.float32), (0, 0), sigmaX=max(1.2, min(wh, ww) * 0.012))

    c_min, c_max = float(combined.min()), float(combined.max())
    if c_max - c_min < 0.12:
        return rgb_image, {"applied": False, "reason": "flat_saliency", "localization_uncertain": True}
    sal_norm = (combined - c_min) / (c_max - c_min)

    bin_high = (sal_norm >= 0.50).astype(np.uint8)
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(bin_high, connectivity=8)
    if num_lbl <= 1:
        return rgb_image, {"applied": False, "reason": "no_salient_component", "localization_uncertain": True}

    areas = stats[1:, cv2.CC_STAT_AREA]
    total_sal_area = float(np.sum(areas))
    max_area_idx = 1 + int(np.argmax(areas))
    largest_frac = float(areas[max_area_idx - 1] / max(total_sal_area, 1.0))

    gc_mask = np.full((wh, ww), cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[(sal_norm < 0.20) | likely_shadow] = cv2.GC_BGD
    gc_mask[:2, :] = cv2.GC_BGD
    gc_mask[-2:, :] = cv2.GC_BGD
    gc_mask[:, :2] = cv2.GC_BGD
    gc_mask[:, -2:] = cv2.GC_BGD

    gc_mask[sal_norm >= 0.40] = cv2.GC_PR_FGD
    core_mask = (lbl_map == max_area_idx) & (sal_norm >= 0.68)
    if np.sum(core_mask) < 12:
        core_mask = lbl_map == max_area_idx
    gc_mask[core_mask] = cv2.GC_FGD

    if not (np.any(gc_mask == cv2.GC_FGD) and np.any(gc_mask == cv2.GC_BGD)):
        return rgb_image, {"applied": False, "reason": "insufficient_seeds", "localization_uncertain": True}

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(work_rgb, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return rgb_image, {"applied": False, "reason": "grabcut_error", "localization_uncertain": True}

    fg_w = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    # Remove trailing soft shadows mistakenly absorbed
    fg_w[likely_shadow & (gc_mask == cv2.GC_PR_FGD)] = 0

    # Thin needle / sharp-tip edge recovery only immediately adjacent (5px) with genuine edge + contrast
    fg_dil = cv2.dilate(fg_w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    strong_edges = ((edge_sal > 0.32) & (fg_dil > 0) & (~likely_shadow)).astype(np.uint8)
    fg_w = np.maximum(fg_w, strong_edges)
    fg_w = cv2.morphologyEx(fg_w, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(fg_w, connectivity=8)
    if n_cc <= 1:
        return rgb_image, {"applied": False, "reason": "empty_fg", "localization_uncertain": True}
    cc_areas = cc_stats[1:, cv2.CC_STAT_AREA]
    dom_area = float(np.max(cc_areas))
    dom_idx = 1 + int(np.argmax(cc_areas))
    keep_mask_w = np.zeros_like(fg_w)
    for cid in range(1, n_cc):
        area = float(cc_stats[cid, cv2.CC_STAT_AREA])
        if cid == dom_idx or area >= 0.25 * dom_area:
            keep_mask_w[cc_lbl == cid] = 1

    fg_frac = float(np.sum(keep_mask_w) / max(wh * ww, 1))
    dom_ratio = float(dom_area / max(np.sum(cc_areas), 1.0))

    if fg_frac < 0.015 or fg_frac > 0.88:
        return rgb_image, {"applied": False, "reason": f"area_oob:{fg_frac:.3f}", "localization_uncertain": True}
    if dom_ratio < 0.48 or largest_frac < 0.35:
        return rgb_image, {"applied": False, "reason": f"fragmented:{dom_ratio:.2f}", "localization_uncertain": True}

    fg_pixels_lab = lab[keep_mask_w > 0]
    bg_pixels_lab = lab[keep_mask_w == 0]
    sep_dist = float(np.linalg.norm(np.median(fg_pixels_lab, axis=0) - np.median(bg_pixels_lab, axis=0)))
    if sep_dist < 8.5 and float(np.mean(edge_sal[keep_mask_w > 0])) < 0.14:
        return rgb_image, {"applied": False, "reason": f"low_sep:{sep_dist:.2f}", "localization_uncertain": True}

    fg_orig_u8 = cv2.resize(keep_mask_w * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_mask_orig = fg_orig_u8 >= 120
    fg_mask_orig = cv2.dilate(
        fg_mask_orig.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
    ) > 0
    ys, xs = np.where(fg_mask_orig)
    if len(xs) < 25:
        return rgb_image, {"applied": False, "reason": "upsample_empty", "localization_uncertain": True}

    return _crop_neutralize_square(arr_orig, fg_mask_orig, xs, ys, mode="cuda_saliency_grabcut_v2")


def _crop_neutralize_square(arr_orig, fg_mask, xs, ys, mode):
    h, w = arr_orig.shape[:2]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    obj_w, obj_h = x2 - x1, y2 - y1
    pad_x = max(6, int(round(obj_w * 0.08)))
    pad_y = max(6, int(round(obj_h * 0.08)))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    patch = arr_orig[cy1:cy2, cx1:cx2]
    patch_fg = fg_mask[cy1:cy2, cx1:cx2]
    neutral_patch = np.where(patch_fg[:, :, None], patch, NEUTRAL_BG_RGB[None, None, :])

    ph, pw = neutral_patch.shape[:2]
    side = max(ph, pw, 16)
    square = np.full((side, side, 3), NEUTRAL_BG_RGB, dtype=np.uint8)
    yo = (side - ph) // 2
    xo = (side - pw) // 2
    square[yo : yo + ph, xo : xo + pw] = neutral_patch
    return Image.fromarray(square), {
        "applied": True,
        "mode": mode,
        "localization_uncertain": False,
        "orig_size": (w, h),
        "fg_bbox": (cx1, cy1, cx2, cy2),
        "crop_box": (xo, yo, ph, pw, side),
    }


def _fg_quality(rgb_image: Image.Image, fg_meta: dict) -> dict:
    q = assess_image_quality(rgb_image, bg_info=None)
    neutral_fg = fg_meta.get("neutral_fg_mask")
    if neutral_fg is not None and np.sum(neutral_fg) >= 16:
        arr = np.asarray(rgb_image, dtype=np.uint8)
        gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        ys, xs = np.where(neutral_fg)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        fg_vals = gray[neutral_fg]
        fg_std = float(np.std(fg_vals))
        fg_crop = gray[y1:y2, x1:x2]
        fg_lap = float(cv2.Laplacian(fg_crop, cv2.CV_64F).var()) if fg_crop.size >= 16 else q["laplacian_var"]
        clipped_fg = float(np.mean((fg_vals <= 2) | (fg_vals >= 253)))
        issues = []
        w, h = rgb_image.size
        if min(w, h) < 16:
            issues.append(f"Extremely small image dimensions ({w}x{h}px < 16px).")
        elif min(w, h) < 32 and fg_lap < 80.0:
            issues.append(f"Low-resolution input ({w}x{h}px < 32px recommended).")
        if fg_std < 6.0 and float(np.std(gray)) < 6.0:
            issues.append(f"Near-blank foreground content (std={fg_std:.2f}).")
        if max(q["laplacian_var"], fg_lap) < 15.0:
            issues.append(f"Severe blur detected (Laplacian var={fg_lap:.2f} < 15.0).")
        if clipped_fg > 0.94:
            issues.append(f"Severe exposure clipping ({clipped_fg:.1%}).")
        status = "UNSUITABLE" if (min(w, h) < 16 or (fg_std < 2.0 and q["pixel_std"] < 2.0)) else ("QUESTIONABLE" if issues else "SUITABLE")
        return {
            **q,
            "pixel_std": round(fg_std, 3),
            "laplacian_var": round(max(q["laplacian_var"], fg_lap), 3),
            "clipped_ratio": round(clipped_fg, 4),
            "severe_unreadable": bool(min(w, h) < 16 or max(q["laplacian_var"], fg_lap) < 15.0 or clipped_fg > 0.94),
            "image_quality_status": status,
            "suitable_for_accept": status == "SUITABLE",
            "issues": issues,
        }
    return q


def main():
    ckpt_path = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = bundle["class_names"]
    c2g = bundle["class_to_waste_group"]
    temperature = float((bundle.get("calibration") or {}).get("temperature", 1.0))
    ood_params = bundle["ood_params"]
    feature_bank = bundle["feature_bank"]
    mc_passes = int(bundle.get("mc_passes", 20))

    model = build_efficientnet_b0(len(class_names), float(bundle.get("dropout_p", 0.35)), pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()

    gallery_t = torch.from_numpy(np.asarray(feature_bank["gallery_embeddings_f16"], dtype=np.float32)).to(device)
    val_paths, val_labels = _load_split_items(REPO_ROOT / "ml_training" / "processed_dataset" / "valid", class_names)

    t0 = time.perf_counter()
    rng = np.random.default_rng(123)
    val_orig_tensors, val_orig_q = [], []
    val_comp_tensors, val_comp_q, val_comp_meta = [], [], []
    for p in val_paths:
        with Image.open(p) as im:
            rgb_o = im.convert("RGB")
        norm_o, meta_o = robust_localize_v2(rgb_o, model=model, device=device)
        val_orig_tensors.append(preprocess_for_inference(norm_o, 224))
        val_orig_q.append(_fg_quality(rgb_o, meta_o))

        comp = make_synthetic_composite(p, rng)
        norm_c, meta_c = robust_localize_v2(comp, model=model, device=device)
        val_comp_tensors.append(preprocess_for_inference(norm_c, 224))
        val_comp_q.append(assess_image_quality(comp))
        val_comp_meta.append(meta_c)

    print(f"Prepared valid_orig & valid_comp (v2 shadow-aware GrabCut) in {time.perf_counter()-t0:.1f}s")
    val_orig_sig = extract_all_signals_gpu(model, val_orig_tensors, gallery_t, temperature, mc_passes, device)
    val_comp_sig = extract_all_signals_gpu(model, val_comp_tensors, gallery_t, temperature, mc_passes, device)

    # Synthetic OOD 150
    synth_t = _generate_synthetic_far_ood_tensors(150, 224, seed=42)
    mean_np = np.array(IMAGENET_MEAN, dtype=np.float32)
    std_np = np.array(IMAGENET_STD, dtype=np.float32)
    synth_proc = []
    for i in range(len(synth_t)):
        arr = np.clip((synth_t[i].permute(1, 2, 0).numpy() * std_np + mean_np) * 255.0, 0, 255).astype(np.uint8)
        norm_s, _ = robust_localize_v2(Image.fromarray(arr), model=model, device=device)
        synth_proc.append(preprocess_for_inference(norm_s, 224))
    synth_sig = extract_all_signals_gpu(model, synth_proc, gallery_t, temperature, mc_passes, device)

    print(f"[valid_comp v2] top1={np.mean(np.argmax(val_comp_sig['mc_probs'], axis=1)==val_labels):.4f} "
          f"conf={val_comp_sig['mc_probs'].max(axis=1).mean():.4f} knn={val_comp_sig['knn_sim'].mean():.4f} "
          f"s_e={val_comp_sig['s_e'].mean():.4f}")

    # ============================================================
    # STEP 5: JOINT CALIBRATION SEARCH STRICTLY ON VALIDATION (719)
    # ============================================================
    # Let's inspect error vs correct distributions across valid_orig & valid_comp
    g2i = {g: i for i, g in enumerate(WASTE_GROUPS)}
    RISK_RANK = {"General": 0, "Pharmaceutical": 1, "Infectious": 2, "Sharps": 3, "Radioactive": 4}

    def eval_candidate_policy(
        sig, labels, qualities, tau_knn, tau_knn_hard, tau_fam, tau_fam_hard,
        tau_rel, s_e_thr, acc_conf, min_margin, max_mi, c_rej=2.0
    ):
        scored = score_multisignal_ood(
            sig["knn_sim"], sig["s_e"], np.max(sig["mc_probs"], axis=1),
            sig["mi"], sig["norm_entropy"], ood_params,
        )
        ood_f = scored["ood_familiarity"]
        rel_v2 = scored["reliability_v2"]
        acc, rev, rej, acc_ok, safety_crit, wrong_acc = 0, 0, 0, 0, 0, 0
        n = len(sig["mc_probs"])
        for i in range(n):
            probs = sig["mc_probs"][i]
            order = np.argsort(-probs)
            pi = int(order[0])
            conf = float(probs[pi])
            margin = float(probs[pi] - probs[int(order[1])]) if len(order) > 1 else 1.0
            knn = float(sig["knn_sim"][i])
            se = float(sig["s_e"][i])
            mi = float(sig["mi"][i])
            of = float(ood_f[i])
            rv = float(rel_v2[i])
            q = qualities[i]
            pi_grp = c2g[class_names[pi]]
            cost = sum(float(probs[k]) * float(DEFAULT_COST_MATRIX[g2i[c2g[class_names[k]]], g2i[pi_grp]]) for k in range(len(class_names)))

            # Safety-preserving calibrated v2 policy:
            # Avoid double-counting s_e & ood_fam into strong REJECT-UNKNOWN for known biomedical items
            # Keep REJECT-UNKNOWN for genuinely non-MedBin out-of-distribution evidence:
            ev_knn_hard = knn < tau_knn_hard
            ev_knn_low = knn < tau_knn
            ev_fam_breach = of < tau_fam
            ev_fam_deep = of < tau_fam_hard
            ev_se_low = se < s_e_thr

            # Require feature knn below tau_knn to brand non-medical REJECT-UNKNOWN (unless extreme deep fam breach)
            strong_ood = bool(
                ev_knn_hard
                or (ev_fam_deep and ev_knn_low and conf < 0.85)
                or (ev_se_low and ev_knn_low and ev_fam_breach and conf < 0.80)
            )
            mild_ood = bool(ev_knn_low or ev_fam_breach)
            q_stat = q["image_quality_status"]
            severe_q = bool(q_stat == "UNSUITABLE" or q.get("severe_unreadable", False))

            if q_stat != "SUITABLE" and (severe_q or conf < acc_conf or mild_ood):
                rev += 1
            elif strong_ood:
                rej += 1
            elif (
                q_stat != "SUITABLE"
                or (conf >= acc_conf and mild_ood)  # disagreement
                or conf < acc_conf
                or margin < min_margin
                or mi > max_mi
                or rv < tau_rel
                or cost > c_rej
                or mild_ood
            ):
                rev += 1
            else:
                acc += 1
                if labels is not None:
                    if pi == int(labels[i]):
                        acc_ok += 1
                    else:
                        wrong_acc += 1
                        t_grp = c2g[class_names[int(labels[i])]]
                        if RISK_RANK[pi_grp] < RISK_RANK[t_grp]:
                            safety_crit += 1
        return {
            "accept_rate": round(acc / max(n, 1), 4),
            "review_rate": round(rev / max(n, 1), 4),
            "reject_rate": round(rej / max(n, 1), 4),
            "sel_acc": round(acc_ok / max(acc, 1), 4) if (labels is not None and acc > 0) else None,
            "wrong_acc": wrong_acc,
            "safety_crit": safety_crit,
        }

    # Jointly compute empirical validation quantiles strictly from val_orig_sig + val_comp_sig
    scored_val = score_multisignal_ood(
        val_orig_sig["knn_sim"], val_orig_sig["s_e"], np.max(val_orig_sig["mc_probs"], axis=1),
        val_orig_sig["mi"], val_orig_sig["norm_entropy"], ood_params,
    )
    print("\nValidation ID quantiles (val_orig, n=719):")
    for qv in (0.01, 0.02, 0.03, 0.05, 0.08):
        print(
            f"  q={qv:.2f}: knn={np.quantile(val_orig_sig['knn_sim'], qv):.4f} "
            f"fam={np.quantile(scored_val['ood_familiarity'], qv):.4f} "
            f"rel={np.quantile(scored_val['reliability_v2'], qv):.4f} "
            f"s_e={np.quantile(val_orig_sig['s_e'], qv):.4f}"
        )
    print("Synth far-OOD (n=150) max/p95:")
    scored_synth = score_multisignal_ood(
        synth_sig["knn_sim"], synth_sig["s_e"], np.max(synth_sig["mc_probs"], axis=1),
        synth_sig["mi"], synth_sig["norm_entropy"], ood_params,
    )
    print(
        f"  knn max={synth_sig['knn_sim'].max():.4f} p95={np.quantile(synth_sig['knn_sim'], 0.95):.4f} | "
        f"fam max={scored_synth['ood_familiarity'].max():.4f} | "
        f"rel max={scored_synth['reliability_v2'].max():.4f}"
    )

    candidates = [
        ("v2_baseline_exact", 0.530204, 0.443977, -1.401202, -2.051202, -1.406237, 1.549444, 0.70, 0.15, 0.25),
        ("joint_rho97_conf60", float(np.quantile(val_orig_sig["knn_sim"], 0.03)), 0.420, float(np.quantile(scored_val["ood_familiarity"], 0.03)), -2.20, float(np.quantile(scored_val["reliability_v2"], 0.03)), float(np.quantile(val_orig_sig["s_e"], 0.03)), 0.60, 0.12, 0.15),
        ("joint_rho96_conf62", float(np.quantile(val_orig_sig["knn_sim"], 0.04)), 0.430, float(np.quantile(scored_val["ood_familiarity"], 0.04)), -2.15, float(np.quantile(scored_val["reliability_v2"], 0.04)), float(np.quantile(val_orig_sig["s_e"], 0.04)), 0.62, 0.12, 0.15),
        ("joint_rho95_conf65", float(np.quantile(val_orig_sig["knn_sim"], 0.04)), 0.435, float(np.quantile(scored_val["ood_familiarity"], 0.05)), -2.10, float(np.quantile(scored_val["reliability_v2"], 0.05)), float(np.quantile(val_orig_sig["s_e"], 0.04)), 0.65, 0.14, 0.15),
    ]
    print("\nJoint Candidate Grid on Validation (orig / comp / synth_ood):")
    grid_res = {}
    for name, tk, tkh, tf, tfh, tr, se_t, ac, mm, mi_t in candidates:
        r_vo = eval_candidate_policy(val_orig_sig, val_labels, val_orig_q, tk, tkh, tf, tfh, tr, se_t, ac, mm, mi_t)
        r_vc = eval_candidate_policy(val_comp_sig, val_labels, val_comp_q, tk, tkh, tf, tfh, tr, se_t, ac, mm, mi_t)
        r_so = eval_candidate_policy(synth_sig, None, [{"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []}] * 150, tk, tkh, tf, tfh, tr, se_t, ac, mm, mi_t)
        print(f"  {name:20s} | vo={r_vo} | vc={r_vc} | synth={r_so}")
        grid_res[name] = {
            "params": {"tau_knn": round(tk, 6), "tau_knn_hard": round(tkh, 6), "tau_ood_familiarity": round(tf, 6), "tau_ood_familiarity_hard": round(tfh, 6), "tau_reliability_v2": round(tr, 6), "s_e_threshold": round(se_t, 6), "accept_conf": ac, "min_margin": mm, "max_mi": mi_t},
            "val_orig": r_vo, "val_comp": r_vc, "synth_ood": r_so,
        }
    Path("ml_training/reports/v2/valid_joint_calibration_search.json").write_text(json.dumps(grid_res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
