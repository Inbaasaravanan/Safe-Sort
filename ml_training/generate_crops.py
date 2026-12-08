"""
Generate segmentation-masked object crops from the downloaded MedBin COCO dataset.

Reads ml_training/dataset_config.json, preserves original dataset files untouched,
uses valid COCO polygon segmentation masks (with documented bbox fallback),
retains small/difficult biomedical items without silent dropping, and writes:
  - ml_training/processed_dataset/_all_crops/<class_name>/*.png
  - ml_training/processed_dataset/crop_manifest.json
  - ml_training/reports/crop_generation_report.json
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from ml_training.inspect_dataset import extract_source_prefix, sha256_file

# ImageNet RGB mean scaled to [0, 255] so masked background normalizes near 0.0
NEUTRAL_BG_RGB = (124, 116, 104)


def _rasterize_coco_polygons(segmentation, width: int, height: int) -> np.ndarray | None:
    if not isinstance(segmentation, list) or len(segmentation) == 0:
        return None

    mask = np.zeros((height, width), dtype=np.uint8)
    valid_polys = 0
    for poly in segmentation:
        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
            continue
        pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        pts_int = np.round(pts).astype(np.int32)
        cv2.fillPoly(mask, [pts_int], 255)
        valid_polys += 1

    if valid_polys == 0 or int(np.count_nonzero(mask)) == 0:
        return None
    return mask


def _extract_masked_square_crop(
    rgb_np: np.ndarray,
    ann: dict,
    margin_ratio: float = 0.05,
) -> tuple[Image.Image | None, str, int]:
    """
    Extract a segmentation-masked crop padded to a square on neutral background,
    preserving aspect ratio for thin objects (needles, blades, scalpels, swabs).
    Falls back to bounding-box crop if polygon rasterization yields 0 pixels.
    """
    height, width = rgb_np.shape[:2]
    mask = _rasterize_coco_polygons(ann.get("segmentation"), width, height)

    if mask is not None:
        ys, xs = np.where(mask > 0)
        x_min, x_max = int(xs.min()), int(xs.max()) + 1
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        method = "segmentation_mask"
        mask_area = int(np.count_nonzero(mask))
    else:
        bbox = ann.get("bbox", [])
        if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
            return None, "invalid_geometry", 0
        bx, by, bw, bh = bbox
        x_min = max(0, int(np.floor(bx)))
        y_min = max(0, int(np.floor(by)))
        x_max = min(width, int(np.ceil(bx + bw)))
        y_max = min(height, int(np.ceil(by + bh)))
        if x_max <= x_min or y_max <= y_min:
            return None, "invalid_geometry", 0
        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y_min:y_max, x_min:x_max] = 255
        method = "bbox_fallback"
        mask_area = int((x_max - x_min) * (y_max - y_min))

    box_w = x_max - x_min
    box_h = y_max - y_min
    pad_x = max(2, int(round(box_w * margin_ratio)))
    pad_y = max(2, int(round(box_h * margin_ratio)))

    cx1 = max(0, x_min - pad_x)
    cy1 = max(0, y_min - pad_y)
    cx2 = min(width, x_max + pad_x)
    cy2 = min(height, y_max + pad_y)

    patch_rgb = rgb_np[cy1:cy2, cx1:cx2]
    patch_mask = mask[cy1:cy2, cx1:cx2]

    # Compose foreground pixels onto neutral ImageNet-mean canvas
    bg = np.full_like(patch_rgb, NEUTRAL_BG_RGB, dtype=np.uint8)
    fg_3c = patch_mask[:, :, None] > 0
    masked_patch = np.where(fg_3c, patch_rgb, bg)

    # Pad to square preserving thin/small item aspect ratio
    ph, pw = masked_patch.shape[:2]
    side = max(ph, pw, 16)
    square = np.full((side, side, 3), NEUTRAL_BG_RGB, dtype=np.uint8)
    y_off = (side - ph) // 2
    x_off = (side - pw) // 2
    square[y_off : y_off + ph, x_off : x_off + pw] = masked_patch

    return Image.fromarray(square), method, mask_area


def generate_all_crops(config_path: Path, margin_ratio: float = 0.05) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    dataset_root = Path(cfg["dataset_root_path"])
    processed_root = Path(cfg["processed_dataset_path"])
    all_crops_dir = processed_root / "_all_crops"
    all_crops_dir.mkdir(parents=True, exist_ok=True)

    verified_classes = set(cfg["verified_classes"])
    class_to_waste = cfg["verified_class_mapping"]

    seen_image_hashes = {}
    duplicate_images_skipped = []
    manifest_records = []
    method_counts = Counter()
    crops_per_class = Counter()
    invalid_records = []

    for split_name in ("train", "valid", "test"):
        split_dir = dataset_root / split_name
        ann_path = Path(cfg["annotation_file_paths"][split_name])
        coco = json.loads(ann_path.read_text(encoding="utf-8"))

        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        anns_by_img = defaultdict(list)
        for ann in coco.get("annotations", []):
            anns_by_img[ann["image_id"]].append(ann)

        for img_meta in coco.get("images", []):
            fname = img_meta["file_name"]
            img_path = split_dir / fname
            if not img_path.is_file():
                invalid_records.append(
                    {"split": split_name, "file_name": fname, "reason": "missing_image_file"}
                )
                continue

            img_sha = sha256_file(img_path)
            if img_sha in seen_image_hashes:
                duplicate_images_skipped.append(
                    {
                        "split": split_name,
                        "file_name": fname,
                        "duplicate_of": seen_image_hashes[img_sha],
                        "sha256": img_sha,
                    }
                )
                continue
            seen_image_hashes[img_sha] = f"{split_name}/{fname}"

            src_prefix = extract_source_prefix(fname)
            with Image.open(img_path) as im:
                rgb_np = np.array(im.convert("RGB"))

            for ann in anns_by_img.get(img_meta["id"], []):
                cls_name = cats.get(ann["category_id"])
                if cls_name not in verified_classes:
                    invalid_records.append(
                        {
                            "split": split_name,
                            "file_name": fname,
                            "annotation_id": ann.get("id"),
                            "reason": f"unverified_category_{cls_name}",
                        }
                    )
                    continue

                crop_img, method, mask_area = _extract_masked_square_crop(
                    rgb_np, ann, margin_ratio=margin_ratio
                )
                if crop_img is None:
                    invalid_records.append(
                        {
                            "split": split_name,
                            "file_name": fname,
                            "annotation_id": ann.get("id"),
                            "reason": method,
                        }
                    )
                    continue

                crop_id = f"{split_name}_img{img_meta['id']}_ann{ann['id']}"
                cls_dir = all_crops_dir / cls_name
                cls_dir.mkdir(parents=True, exist_ok=True)
                crop_path = cls_dir / f"{crop_id}.png"
                crop_img.save(crop_path, format="PNG")

                method_counts[method] += 1
                crops_per_class[cls_name] += 1

                manifest_records.append(
                    {
                        "crop_id": crop_id,
                        "crop_rel_path": crop_path.relative_to(processed_root).as_posix(),
                        "original_split": split_name,
                        "source_image": fname,
                        "source_prefix": src_prefix,
                        "source_sha256": img_sha,
                        "image_id": img_meta["id"],
                        "annotation_id": ann["id"],
                        "category_id": ann["category_id"],
                        "category_name": cls_name,
                        "waste_group": class_to_waste.get(cls_name, "General"),
                        "extraction_method": method,
                        "crop_width": crop_img.width,
                        "crop_height": crop_img.height,
                        "mask_pixel_area": mask_area,
                    }
                )

    manifest_path = processed_root / "crop_manifest.json"
    manifest_path.write_text(json.dumps(manifest_records, indent=2), encoding="utf-8")

    report = {
        "dataset_name": cfg["dataset_name"],
        "unique_source_images_processed": len(seen_image_hashes),
        "exact_duplicate_source_images_skipped": len(duplicate_images_skipped),
        "duplicate_details": duplicate_images_skipped,
        "total_crops_generated": len(manifest_records),
        "extraction_methods": dict(method_counts),
        "invalid_or_skipped_annotations": len(invalid_records),
        "invalid_details": invalid_records,
        "crops_per_class": dict(sorted(crops_per_class.items())),
        "manifest_path": str(manifest_path),
    }

    report_path = Path("ml_training/reports/crop_generation_report.json").resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Generate COCO segmentation-masked crops for MedBin classification."
    )
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--margin", type=float, default=0.05)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        raise SystemExit(f"[ERROR] Dataset config not found: {config_path}. Run inspect_dataset.py first.")

    report = generate_all_crops(config_path, margin_ratio=args.margin)
    print(f"Unique source images processed : {report['unique_source_images_processed']}")
    print(f"Exact duplicate images skipped : {report['exact_duplicate_source_images_skipped']}")
    print(f"Total crops generated          : {report['total_crops_generated']}")
    print(f"Extraction methods             : {report['extraction_methods']}")
    print(f"Invalid/skipped annotations    : {report['invalid_or_skipped_annotations']}")
    print(f"Manifest saved                 : {report['manifest_path']}")


if __name__ == "__main__":
    main()
