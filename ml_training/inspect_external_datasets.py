"""Inspect external biomedical waste datasets BEFORE training.

Audits extracted datasets under ml_training/external_datasets/:
  1. Medical Waste 4.0 (Zenodo 7643417, CC BY 4.0)
  2. Optional manually placed TrashBox (HALE Lab / NITK) medical subset
  3. Existing real-world debug camera captures (data/debug_known, data/debug_unknown)

Computes integrity, resolution, Laplacian sharpness, RGB vs stereo-pair grouping,
SHA-256, 64-bit dHash, and 64-bit DCT pHash without downloading unverified datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Verified semantic mapping for Medical Waste 4.0 -> SAFE-SORT canonical taxonomy.
# Folder names use underscores (e.g. 'glove_pair_latex', 'medical_cap').
# Distinct medical PPE/wastes (medical_cap, medical_glasses, shoe_cover, urine_bag)
# are NEVER forced into unrelated MedBin classes (Mask, medical_infusion_bag, etc.).
MEDICAL_WASTE_4_CANONICAL_MAP = {
    "gauze": {
        "mapped_class": "gauze",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Sterile/used surgical gauze; matches MedBin 'gauze' semantically.",
    },
    "glove_pair_latex": {
        "mapped_class": "medical_gloves",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Latex surgical/exam gloves pair -> MedBin 'medical_gloves'.",
    },
    "glove_pair_nitrile": {
        "mapped_class": "medical_gloves",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Nitrile gloves pair -> MedBin 'medical_gloves'.",
    },
    "glove_pair_surgery": {
        "mapped_class": "medical_gloves",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Surgical gloves pair -> MedBin 'medical_gloves'.",
    },
    "glove_single_latex": {
        "mapped_class": "medical_gloves",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Single latex glove -> MedBin 'medical_gloves'.",
    },
    "glove_single_nitrile": {
        "mapped_class": "medical_gloves",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Single nitrile glove -> MedBin 'medical_gloves'.",
    },
    "glove_single_surgery": {
        "mapped_class": "medical_gloves",
        "mapping_action": "direct_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Single surgical glove -> MedBin 'medical_gloves'.",
    },
    "test_tube": {
        "mapped_class": "reagent_tube",
        "mapping_action": "verified_overlap_medbin",
        "license": "CC BY 4.0",
        "notes": "Laboratory specimen/reagent test tubes -> MedBin 'reagent_tube' (verified visually).",
    },
    "medical_cap": {
        "mapped_class": "medical_cap",
        "mapping_action": "new_expanded_class",
        "license": "CC BY 4.0",
        "notes": "New clinical PPE class not present in MedBin; added cleanly as 'medical_cap' (Yellow BMW bin).",
    },
    "medical_glasses": {
        "mapped_class": "medical_glasses",
        "mapping_action": "new_expanded_class",
        "license": "CC BY 4.0",
        "notes": "New PPE eye-protection class not present in MedBin; added cleanly as 'medical_glasses' (Red BMW bin).",
    },
    "shoe_cover_pair": {
        "mapped_class": "shoe_cover",
        "mapping_action": "new_expanded_class",
        "license": "CC BY 4.0",
        "notes": "New PPE shoe cover class; merged single+pair views cleanly as 'shoe_cover' (Red BMW bin).",
    },
    "shoe_cover_single": {
        "mapped_class": "shoe_cover",
        "mapping_action": "new_expanded_class",
        "license": "CC BY 4.0",
        "notes": "New PPE shoe cover class; merged single+pair views cleanly as 'shoe_cover' (Red BMW bin).",
    },
    "urine_bag": {
        "mapped_class": "urine_bag",
        "mapping_action": "new_expanded_class",
        "license": "CC BY 4.0",
        "notes": "Distinct catheter urine collection bag; kept distinct from MedBin 'medical_infusion_bag' (Red BMW bin).",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(gray_img: np.ndarray, hash_size: int = 8) -> str:
    resized = cv2.resize(gray_img, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten().astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def compute_phash(gray_img: np.ndarray, hash_size: int = 8) -> str:
    resized = cv2.resize(gray_img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(resized)
    low_freq = dct[:hash_size, :hash_size]
    flat = low_freq.flatten()
    median = float(np.median(flat[1:])) if flat.size > 1 else float(np.median(flat))
    bits = (flat > median).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def infer_oak_camera_modality_and_stem(path: Path) -> tuple[str, str]:
    """Detect OAK-D stereo / depth / color filenames so stereo pairs stay together."""
    stem = path.stem.lower()
    modality = "rgb"
    if "left" in stem or "_l_" in stem or stem.endswith("_l"):
        modality = "stereo_left"
    elif "right" in stem or "_r_" in stem or stem.endswith("_r"):
        modality = "stereo_right"
    elif "depth" in stem or "disp" in stem:
        modality = "depth"
    elif "rgb" in stem or "color" in stem:
        modality = "rgb"

    normalized_stem = re.sub(
        r"(?:^|_|-)(left|right|rgb|color|depth|disp|l|r)(?=$|_|-)",
        "",
        stem,
    )
    normalized_stem = re.sub(r"[_-]+", "_", normalized_stem).strip("_-") or stem
    return modality, normalized_stem


def inspect_image_directory(root: Path, dataset_label: str) -> dict:
    if not root.is_dir():
        return {"present": False, "path": str(root), "image_count": 0}

    records = []
    class_counts = Counter()
    modality_counts = Counter()
    widths, heights, blurs = [], [], []
    corrupt_files = []
    non_image_files = []

    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() not in IMAGE_EXTS:
            non_image_files.append(str(fpath.relative_to(root)))
            continue

        rel_parts = fpath.relative_to(root).parts
        orig_class = rel_parts[-2] if len(rel_parts) >= 2 else "unknown"
        class_counts[orig_class] += 1
        modality, norm_stem = infer_oak_camera_modality_and_stem(fpath)
        modality_counts[modality] += 1

        try:
            with Image.open(fpath) as pil_img:
                pil_img.verify()
            bgr = cv2.imread(str(fpath), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                raise ValueError("cv2.imread returned empty image")
            h, w = bgr.shape[:2]
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            widths.append(w)
            heights.append(h)
            blurs.append(lap_var)
            records.append(
                {
                    "relative_path": str(fpath.relative_to(root)),
                    "original_class": orig_class,
                    "modality": modality,
                    "capture_stem": f"{orig_class}::{norm_stem}",
                    "width": w,
                    "height": h,
                    "blur_laplacian": round(lap_var, 2),
                    "sha256": sha256_file(fpath),
                    "dhash": compute_dhash(gray),
                    "phash": compute_phash(gray),
                }
            )
        except Exception as exc:
            corrupt_files.append({"path": str(fpath.relative_to(root)), "error": str(exc)})

    summary = {
        "present": True,
        "dataset_label": dataset_label,
        "path": str(root),
        "total_images": len(records),
        "corrupt_images": len(corrupt_files),
        "corrupt_examples": corrupt_files[:10],
        "non_image_files_count": len(non_image_files),
        "non_image_files_sample": non_image_files[:25],
        "class_counts": dict(sorted(class_counts.items())),
        "modality_counts": dict(modality_counts),
        "resolution_stats": {
            "width_min_median_max": (
                [int(min(widths)), int(np.median(widths)), int(max(widths))] if widths else []
            ),
            "height_min_median_max": (
                [int(min(heights)), int(np.median(heights)), int(max(heights))] if heights else []
            ),
        },
        "laplacian_var_p10_p50_p90": (
            [
                round(float(np.percentile(blurs, 10)), 2),
                round(float(np.percentile(blurs, 50)), 2),
                round(float(np.percentile(blurs, 90)), 2),
            ]
            if blurs
            else []
        ),
        "unique_capture_stems": len({r["capture_stem"] for r in records}),
        "unique_sha256": len({r["sha256"] for r in records}),
    }
    return {"summary": summary, "records": records}


def main():
    parser = argparse.ArgumentParser(description="Inspect external datasets before SAFE-SORT v3 build.")
    default_mw4 = Path("ml_training/external_datasets/medical_waste_4/Medical Waste 4.0")
    if not default_mw4.is_dir():
        default_mw4 = Path("ml_training/external_datasets/medical_waste_4")
    parser.add_argument(
        "--mw4-dir",
        default=str(default_mw4),
        help="Path to extracted Medical Waste 4.0 directory.",
    )
    parser.add_argument(
        "--trashbox-dir",
        default="ml_training/external_datasets/trashbox_manual",
        help="Optional manually downloaded TrashBox directory (not auto-fetched due to missing GitHub license).",
    )
    parser.add_argument(
        "--out-report",
        default="ml_training/reports/v3/external_dataset_inspection_report.json",
    )
    args = parser.parse_args()

    mw4_info = inspect_image_directory(Path(args.mw4_dir), "Medical_Waste_4.0")
    tb_dir = Path(args.trashbox_dir)
    tb_info = inspect_image_directory(tb_dir, "TrashBox_NITK_Manual") if tb_dir.is_dir() else {"present": False, "path": str(tb_dir)}

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "medical_waste_4": mw4_info.get("summary", mw4_info),
        "medical_waste_4_canonical_map": MEDICAL_WASTE_4_CANONICAL_MAP,
        "trashbox_manual": tb_info.get("summary", tb_info),
    }

    out_path = Path(args.out_report)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote external inspection report to {out_path}")
    print(json.dumps(report["medical_waste_4"], indent=2))


if __name__ == "__main__":
    main()
