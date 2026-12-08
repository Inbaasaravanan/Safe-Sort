from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
# Matches MedBin generate_crops.py NEUTRAL_BG_RGB so isolated items match training surrounds
NEUTRAL_BG_RGB = np.array([124, 116, 104], dtype=np.uint8)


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
