import cv2
import numpy as np
from PIL import Image

from app.ml.preprocessing import detect_uniform_background_foreground


def assess_image_quality(
    rgb_image: Image.Image,
    min_side_reject: int = 16,
    min_side_warn: int = 32,
    min_blur_laplacian: float = 15.0,
    min_pixel_std: float = 8.0,
    bg_info: dict | None = None,
    fg_meta: dict | None = None,
    use_foreground_aware: bool = False,
) -> dict:
    """
    Evaluate uploaded image resolution, sharpness, dynamic range, and suitability
    before classification so unreadable, blank, tiny, or severely blurred inputs
    are never auto-accepted silently. Measures clipping over the foreground object
    when a uniform studio border is present so clean white backgrounds are not misflagged.
    """
    width, height = rgb_image.size
    arr = np.asarray(rgb_image, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    pixel_std = float(np.std(gray))
    mean_brightness = float(np.mean(gray))
    laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    aspect_ratio = float(max(width, height) / max(min(width, height), 1))

    # Detect clean studio/uniform background so pure white/dark margins don't look like sensor clipping
    bg_meta_probe = bg_info
    if bg_meta_probe is None and min(width, height) >= min_side_reject and pixel_std >= 2.0:
        bg_meta_probe = detect_uniform_background_foreground(rgb_image)

    if use_foreground_aware and fg_meta and fg_meta.get("neutral_fg_mask") is not None:
        neutral_fg = fg_meta["neutral_fg_mask"]
        if np.sum(neutral_fg) >= 16:
            ys_f, xs_f = np.where(neutral_fg)
            fx1, fy1, fx2, fy2 = int(xs_f.min()), int(ys_f.min()), int(xs_f.max()) + 1, int(ys_f.max()) + 1
            fg_vals = gray[neutral_fg]
            pixel_std = float(np.std(fg_vals))
            clipped_ratio = float(np.mean((fg_vals <= 2) | (fg_vals >= 253)))
            fg_crop = gray[fy1:fy2, fx1:fx2]
            fg_lap = float(cv2.Laplacian(fg_crop, cv2.CV_64F).var()) if fg_crop.size >= 16 else laplacian_var
            effective_laplacian = max(laplacian_var, fg_lap)
        else:
            clipped_ratio = float(np.mean((gray <= 2) | (gray >= 253)))
            effective_laplacian = laplacian_var
    elif bg_meta_probe and bg_meta_probe.get("fg_mask") is not None and not bg_meta_probe.get("already_neutral"):
        fg_mask = bg_meta_probe["fg_mask"]
        fg_vals = gray[fg_mask]
        clipped_ratio = float(np.mean((fg_vals <= 2) | (fg_vals >= 253))) if len(fg_vals) else 0.0
        x1, y1, x2, y2 = bg_meta_probe["fg_bounds"]
        fg_gray = gray[y1:y2, x1:x2]
        fg_lap = float(cv2.Laplacian(fg_gray, cv2.CV_64F).var()) if fg_gray.size else laplacian_var
        effective_laplacian = max(laplacian_var, fg_lap)
    else:
        clipped_ratio = float(np.mean((gray <= 2) | (gray >= 253)))
        effective_laplacian = laplacian_var

    issues: list[str] = []
    if min(width, height) < min_side_reject:
        issues.append(
            f"Extremely small image dimensions ({width}x{height}px < {min_side_reject}px minimum)."
        )
    elif min(width, height) < min_side_warn:
        issues.append(
            f"Low-resolution input ({width}x{height}px < {min_side_warn}px recommended)."
        )

    if pixel_std < min_pixel_std:
        issues.append(
            f"Near-blank or uniform image content (pixel std={pixel_std:.2f} < {min_pixel_std})."
        )

    if effective_laplacian < min_blur_laplacian:
        issues.append(
            f"Severe blur or low edge detail detected (Laplacian var={effective_laplacian:.2f} < {min_blur_laplacian})."
        )

    if clipped_ratio > 0.92:
        issues.append(
            f"Severe exposure clipping ({clipped_ratio:.1%} extreme dark/white pixels)."
        )

    severe_blur_or_blank = bool(
        min(width, height) < min_side_reject
        or pixel_std < min_pixel_std
        or effective_laplacian < min_blur_laplacian
        or clipped_ratio > 0.92
    )

    if min(width, height) < min_side_reject or pixel_std < 2.0:
        status = "UNSUITABLE"
    elif issues:
        status = "QUESTIONABLE"
    else:
        status = "SUITABLE"

    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": round(aspect_ratio, 3),
        "pixel_std": round(pixel_std, 3),
        "mean_brightness": round(mean_brightness, 3),
        "laplacian_var": round(effective_laplacian, 3),
        "clipped_ratio": round(clipped_ratio, 4),
        "severe_unreadable": severe_blur_or_blank,
        "image_quality_status": status,
        "suitable_for_accept": status == "SUITABLE",
        "issues": issues,
    }
