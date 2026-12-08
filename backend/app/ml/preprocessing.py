from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# Matches MedBin generate_crops.py NEUTRAL_BG_RGB so isolated items match training surrounds
NEUTRAL_BG_RGB = np.array([124, 116, 104], dtype=np.uint8)
_IMAGENET_MEAN_T = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD_T = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)


def detect_uniform_background_foreground(rgb_image: Image.Image) -> dict:
    """
    Detect exterior uniform studio/sheet backgrounds (e.g., white, black, clinical tray)
    using exterior border connected components so interior white object highlights are preserved.
    Returns metadata with optional foreground mask & bbox without altering textured scenes.
    """
    arr = np.asarray(rgb_image, dtype=np.uint8)
    h, w = arr.shape[:2]
    b = max(2, min(8, min(h, w) // 20))
    if b <= 0 or h < 8 or w < 8:
        return {"uniform_border": False, "already_neutral": False, "fg_mask": None}

    border = np.concatenate(
        [
            arr[:b, :, :].reshape(-1, 3),
            arr[-b:, :, :].reshape(-1, 3),
            arr[:, :b, :].reshape(-1, 3),
            arr[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bmed = np.median(border, axis=0)
    uniform_frac = float(np.mean(np.linalg.norm(border - bmed[None, :], axis=1) < 22.0))

    if uniform_frac < 0.65:
        return {
            "uniform_border": False,
            "already_neutral": False,
            "uniform_frac": round(uniform_frac, 4),
            "fg_mask": None,
        }

    dist_neutral = float(np.linalg.norm(bmed - NEUTRAL_BG_RGB.astype(np.float32)))
    if dist_neutral < 12.0:
        return {
            "uniform_border": True,
            "already_neutral": True,
            "uniform_frac": round(uniform_frac, 4),
            "fg_mask": None,
        }

    diff = np.linalg.norm(arr.astype(np.float32) - bmed[None, None, :], axis=2)
    _, labels = cv2.connectedComponents((diff < 16.0).astype(np.uint8), connectivity=8)
    border_labels = set(labels[0, :].tolist())
    border_labels.update(labels[-1, :].tolist())
    border_labels.update(labels[:, 0].tolist())
    border_labels.update(labels[:, -1].tolist())
    border_labels.discard(0)

    ext_bg = np.isin(labels, list(border_labels))
    fg_mask = ~ext_bg
    ys, xs = np.where(fg_mask)
    if len(xs) < 25:
        return {
            "uniform_border": True,
            "already_neutral": False,
            "empty_fg": True,
            "uniform_frac": round(uniform_frac, 4),
            "fg_mask": None,
        }

    fg_ratio = float(len(xs) / max(h * w, 1))
    if fg_ratio < 0.002 or fg_ratio > 0.98:
        return {
            "uniform_border": True,
            "already_neutral": False,
            "fg_ratio": round(fg_ratio, 4),
            "fg_mask": None,
        }

    return {
        "uniform_border": True,
        "already_neutral": False,
        "uniform_frac": round(uniform_frac, 4),
        "fg_ratio": round(fg_ratio, 4),
        "ext_bg": ext_bg,
        "fg_mask": fg_mask,
        "fg_bounds": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1),
    }


def normalize_clinical_foreground(
    rgb_image: Image.Image, bg_info: dict | None = None
) -> tuple[Image.Image, dict]:
    """
    Neutralize uniform non-MedBin exterior backgrounds to NEUTRAL_BG_RGB and square-pad
    around the object preserving aspect ratio (matching generate_crops.py). Already-neutral
    MedBin crops and textured scenes pass through untouched.
    """
    info = bg_info if bg_info is not None else detect_uniform_background_foreground(rgb_image)
    if (
        not info.get("uniform_border")
        or info.get("already_neutral")
        or info.get("fg_mask") is None
    ):
        return rgb_image, {
            "applied": False,
            "uniform_border": bool(info.get("uniform_border", False)),
            "already_neutral": bool(info.get("already_neutral", False)),
        }

    arr = np.asarray(rgb_image, dtype=np.uint8)
    h, w = arr.shape[:2]
    x1, y1, x2, y2 = info["fg_bounds"]
    pad_x = max(4, int((x2 - x1) * 0.05))
    pad_y = max(4, int((y2 - y1) * 0.05))
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

    ext_bg = info["ext_bg"]
    patch = arr[cy1:cy2, cx1:cx2]
    patch_bg = ext_bg[cy1:cy2, cx1:cx2]
    neutral_patch = np.where(patch_bg[:, :, None], NEUTRAL_BG_RGB[None, None, :], patch)

    ph, pw = neutral_patch.shape[:2]
    side = max(ph, pw, 16)
    square = np.full((side, side, 3), NEUTRAL_BG_RGB, dtype=np.uint8)
    yo = (side - ph) // 2
    xo = (side - pw) // 2
    square[yo : yo + ph, xo : xo + pw] = neutral_patch

    return Image.fromarray(square), {
        "applied": True,
        "uniform_border": True,
        "orig_size": (w, h),
        "fg_bbox": (cx1, cy1, cx2, cy2),
        "crop_box": (xo, yo, ph, pw, side),
    }


def validate_and_load_rgb(image_path: str | Path) -> Image.Image:
    """Validate image integrity via Pillow verify() and return an RGB Image."""
    path = Path(image_path)
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def preprocess_for_inference(image: Image.Image, input_size: int = 224):
    """Apply deterministic preprocessing matching training normalization."""
    pipeline = transforms.Compose(
        [
            transforms.Resize(
                (input_size, input_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return pipeline(image).unsqueeze(0)


def _crop_neutralize_square_patch(
    arr_orig: np.ndarray,
    fg_mask: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    mode: str,
    pad_frac: float = 0.08,
) -> tuple[Image.Image, dict]:
    h, w = arr_orig.shape[:2]
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    obj_w, obj_h = x2 - x1, y2 - y1
    pad_x = max(6, int(round(obj_w * pad_frac)))
    pad_y = max(6, int(round(obj_h * pad_frac)))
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
        "uniform_border": mode.startswith("uniform"),
        "localization_uncertain": False,
        "orig_size": (w, h),
        "fg_bbox": (cx1, cy1, cx2, cy2),
        "crop_box": (xo, yo, ph, pw, side),
    }


def robust_localize_and_normalize_foreground(
    rgb_image: Image.Image,
    bg_info: dict | None = None,
    model: nn.Module | None = None,
    device: torch.device | None = None,
    work_max_side: int = 240,
) -> tuple[Image.Image, dict]:
    """
    Robust configurable foreground localization using CUDA EfficientNet multi-scale
    spatial attention fused with CIE-Lab rim/shadow contrast and needle-preserving
    GrabCut boundary refinement. Preserves neutral MedBin crops unchanged and
    safely falls back to the original image whenever localization is uncertain.
    """
    arr_orig = np.asarray(rgb_image, dtype=np.uint8)
    h, w = arr_orig.shape[:2]
    if min(h, w) < 24:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_too_small",
            "reason": "too_small",
            "localization_uncertain": True,
        }

    bg_uniform = bg_info if bg_info is not None else detect_uniform_background_foreground(rgb_image)
    dist_n = np.linalg.norm(
        arr_orig.astype(np.float32) - NEUTRAL_BG_RGB.astype(np.float32), axis=2
    )
    fg_mask_neutral = dist_n >= 12.0
    if bg_uniform.get("already_neutral"):
        return rgb_image, {
            "applied": False,
            "mode": "already_neutral",
            "reason": "already_neutral",
            "uniform_border": True,
            "already_neutral": True,
            "localization_uncertain": False,
            "neutral_fg_mask": fg_mask_neutral if np.any(fg_mask_neutral) else None,
        }

    # Handle rotated/padded MedBin crops that already contain >=25% neutral #7C7468 canvas
    if float(np.mean(dist_n < 14.0)) >= 0.25:
        if bg_uniform.get("ext_bg") is not None:
            patched = np.where(bg_uniform["ext_bg"][:, :, None], NEUTRAL_BG_RGB[None, None, :], arr_orig)
            dist_p = np.linalg.norm(patched.astype(np.float32) - NEUTRAL_BG_RGB.astype(np.float32), axis=2)
            fg_p = dist_p >= 12.0
            ys_p, xs_p = np.where(fg_p)
            if len(xs_p) >= 25:
                return _crop_neutralize_square_patch(
                    patched, fg_p, xs_p, ys_p, mode="neutral_border_restored"
                )
        return rgb_image, {
            "applied": False,
            "mode": "already_mostly_neutral",
            "reason": "already_mostly_neutral",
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
        if len(xs) >= 25 and 0.005 <= (len(xs) / max(h * w, 1)) <= 0.95:
            return _crop_neutralize_square_patch(
                arr_orig, fg_mask, xs, ys, mode="uniform_studio_dilated"
            )

    scale = min(1.0, float(work_max_side) / float(max(h, w)))
    wh, ww = max(32, int(round(h * scale))), max(32, int(round(w * scale)))
    work_rgb = cv2.resize(
        arr_orig,
        (ww, wh),
        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR,
    )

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
    rim_scale = np.maximum(
        np.percentile(np.abs(rim_lab - rim_med[None, :]), 75, axis=0),
        [6.0, 3.8, 3.8],
    )

    chroma_dist = np.sqrt(
        ((lab[:, :, 1] - rim_med[1]) / max(rim_scale[1], 3.8)) ** 2
        + ((lab[:, :, 2] - rim_med[2]) / max(rim_scale[2], 3.8)) ** 2
    )
    blur_bg_l = cv2.GaussianBlur(lab[:, :, 0], (0, 0), sigmaX=max(ww, wh) * 0.14)
    local_l_diff = np.abs(lab[:, :, 0] - blur_bg_l) / max(rim_scale[0], 6.5)
    raw_lab_dist = np.linalg.norm(
        (lab - rim_med[None, None, :]) / np.maximum(rim_scale[None, None, :], 4.5),
        axis=-1,
    )

    color_sal = 0.45 * raw_lab_dist + 0.35 * chroma_dist + 0.20 * local_l_diff
    color_sal = np.clip(
        (color_sal - float(np.percentile(color_sal[:rb, :], 70)))
        / (float(np.percentile(color_sal, 98)) + 1e-5),
        0.0,
        1.0,
    )

    gray_w = cv2.cvtColor(work_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Scharr(gray_w, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray_w, cv2.CV_32F, 0, 1)
    grad_mag = np.sqrt(gx * gx + gy * gy)
    rim_grad = np.concatenate(
        [
            grad_mag[:rb, :].ravel(),
            grad_mag[-rb:, :].ravel(),
            grad_mag[:, :rb].ravel(),
            grad_mag[:, -rb:].ravel(),
        ]
    )
    grad_floor = float(np.percentile(rim_grad, 78))
    edge_sal = np.clip(
        (grad_mag - grad_floor)
        / (float(np.percentile(grad_mag, 99)) - grad_floor + 1e-4),
        0.0,
        1.0,
    )
    edge_blur = cv2.GaussianBlur(edge_sal, (0, 0), sigmaX=max(1.8, min(wh, ww) * 0.02))

    likely_shadow = (
        (lab[:, :, 0] < rim_med[0] - 4.0)
        & (chroma_dist < 1.15)
        & (edge_sal < 0.14)
    )

    cnn_sal = None
    if model is not None and hasattr(model, "features"):
        dev = device or next(model.parameters()).device
        pil_w = Image.fromarray(work_rgb).resize((224, 224), Image.Resampling.BICUBIC)
        t_w = (
            torch.from_numpy(np.asarray(pil_w, dtype=np.float32) / 255.0)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )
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
            if len(mid_maps) == 3:
                fused_cnn = 0.25 * mid_maps[0] + 0.35 * mid_maps[1] + 0.40 * mid_maps[2]
                cnn_sal = fused_cnn[0, 0].cpu().numpy()

    if cnn_sal is not None:
        combined = 0.40 * cnn_sal + 0.38 * color_sal + 0.22 * (edge_blur / (edge_blur.max() + 1e-6))
    else:
        combined = 0.62 * color_sal + 0.38 * (edge_blur / (edge_blur.max() + 1e-6))
    combined = np.where(likely_shadow, combined * 0.55, combined)
    combined = cv2.GaussianBlur(
        combined.astype(np.float32), (0, 0), sigmaX=max(1.2, min(wh, ww) * 0.012)
    )

    c_min, c_max = float(combined.min()), float(combined.max())
    if c_max - c_min < 0.12:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_flat_saliency",
            "reason": "flat_saliency",
            "localization_uncertain": True,
        }
    sal_norm = (combined - c_min) / (c_max - c_min)

    bin_high = (sal_norm >= 0.50).astype(np.uint8)
    num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(bin_high, connectivity=8)
    if num_lbl <= 1:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_no_component",
            "reason": "no_salient_component",
            "localization_uncertain": True,
        }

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
        return rgb_image, {
            "applied": False,
            "mode": "fallback_seeds",
            "reason": "insufficient_seeds",
            "localization_uncertain": True,
        }

    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)
    try:
        cv2.grabCut(work_rgb, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_grabcut_error",
            "reason": "grabcut_error",
            "localization_uncertain": True,
        }

    fg_w = np.where((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    fg_w[likely_shadow & (gc_mask == cv2.GC_PR_FGD)] = 0

    # Preserve delicate syringe needles, surgical tips, and thin glassware edges
    fg_dil = cv2.dilate(fg_w, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), iterations=1)
    strong_edges = ((edge_sal > 0.32) & (fg_dil > 0) & (~likely_shadow)).astype(np.uint8)
    fg_w = np.maximum(fg_w, strong_edges)
    fg_w = cv2.morphologyEx(fg_w, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    n_cc, cc_lbl, cc_stats, _ = cv2.connectedComponentsWithStats(fg_w, connectivity=8)
    if n_cc <= 1:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_empty_fg",
            "reason": "empty_fg",
            "localization_uncertain": True,
        }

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
        return rgb_image, {
            "applied": False,
            "mode": "fallback_area_oob",
            "reason": f"area_oob:{fg_frac:.3f}",
            "localization_uncertain": True,
        }
    if dom_ratio < 0.48 or largest_frac < 0.35:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_fragmented",
            "reason": f"fragmented:{dom_ratio:.2f}",
            "localization_uncertain": True,
        }

    fg_pixels_lab = lab[keep_mask_w > 0]
    bg_pixels_lab = lab[keep_mask_w == 0]
    sep_dist = float(
        np.linalg.norm(np.median(fg_pixels_lab, axis=0) - np.median(bg_pixels_lab, axis=0))
    )
    if sep_dist < 8.5 and float(np.mean(edge_sal[keep_mask_w > 0])) < 0.14:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_low_sep",
            "reason": f"low_sep:{sep_dist:.2f}",
            "localization_uncertain": True,
        }

    # Periodic / texture-filled frame check (e.g. checkerboard or noise covering outer rim)
    perim_pixels = np.concatenate(
        [keep_mask_w[:3, :].ravel(), keep_mask_w[-3:, :].ravel(), keep_mask_w[:, :3].ravel(), keep_mask_w[:, -3:].ravel()]
    )
    perim_fg_frac = float(np.mean(perim_pixels > 0))
    edges_touched = int(
        np.any(keep_mask_w[:2, :] > 0)
        + np.any(keep_mask_w[-2:, :] > 0)
        + np.any(keep_mask_w[:, :2] > 0)
        + np.any(keep_mask_w[:, -2:] > 0)
    )
    if perim_fg_frac > 0.35 or (edges_touched >= 4 and fg_frac > 0.45):
        return rgb_image, {
            "applied": False,
            "mode": "fallback_fullframe_texture",
            "reason": f"border_saturated:{perim_fg_frac:.2f}",
            "localization_uncertain": True,
        }

    fg_orig_u8 = cv2.resize(keep_mask_w * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    fg_mask_orig = (
        cv2.dilate(
            (fg_orig_u8 >= 120).astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        > 0
    )
    ys, xs = np.where(fg_mask_orig)
    if len(xs) < 25:
        return rgb_image, {
            "applied": False,
            "mode": "fallback_upsample_empty",
            "reason": "upsample_empty",
            "localization_uncertain": True,
        }

    return _crop_neutralize_square_patch(
        arr_orig, fg_mask_orig, xs, ys, mode="cuda_saliency_grabcut_v2"
    )
