"""
Validate MedBin COCO annotations, image readability, segmentation polygon
integrity, label consistency across splits, and leakage hazards without
modifying any original dataset files.
"""

import argparse
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ml_training.inspect_dataset import extract_source_prefix, sha256_file


def _polygon_area(coords: list[float]) -> float:
    """Compute polygon area via shoelace formula for [x1, y1, x2, y2, ...] coords."""
    xs = coords[0::2]
    ys = coords[1::2]
    n = len(xs)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += xs[i] * ys[j] - xs[j] * ys[i]
    return abs(area) * 0.5


def validate_dataset(dataset_dir: Path, config_path: Path | None = None) -> dict:
    errors = []
    warnings = []
    split_summaries = {}

    if not dataset_dir.is_dir():
        return {
            "valid": False,
            "errors": [f"Dataset directory does not exist: {dataset_dir}"],
            "warnings": [],
            "splits": {},
        }

    verified_classes = None
    if config_path and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        verified_classes = set(cfg.get("verified_classes", []))

    split_class_sets = {}
    hashes_by_split = {}
    prefixes_by_split = {}

    for split_name in ("train", "valid", "test"):
        split_dir = dataset_dir / split_name
        ann_path = split_dir / "_annotations.coco.json"
        if not split_dir.is_dir() or not ann_path.is_file():
            errors.append(f"Missing split directory or _annotations.coco.json for '{split_name}'.")
            continue

        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        for key in ("images", "annotations", "categories"):
            if key not in coco or not isinstance(coco[key], list):
                errors.append(f"{split_name}: missing or invalid COCO key '{key}'.")

        images = coco.get("images", [])
        annotations = coco.get("annotations", [])
        categories = {c["id"]: c for c in coco.get("categories", [])}
        image_map = {img["id"]: img for img in images}

        missing_files = 0
        unreadable_files = 0
        orphan_annotations = 0
        invalid_category_refs = 0
        invalid_bboxes = 0
        invalid_segmentations = 0
        zero_area_polygons = 0

        split_hashes = set()
        split_prefixes = set()
        active_cats_in_split = set()

        for img_meta in images:
            img_path = split_dir / img_meta["file_name"]
            if not img_path.is_file():
                missing_files += 1
                errors.append(f"{split_name}: missing image '{img_meta['file_name']}'.")
                continue

            split_hashes.add(sha256_file(img_path))
            split_prefixes.add(extract_source_prefix(img_meta["file_name"]))
            try:
                with Image.open(img_path) as im:
                    im.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                unreadable_files += 1
                errors.append(f"{split_name}: unreadable image '{img_meta['file_name']}'.")

        for ann in annotations:
            img_meta = image_map.get(ann.get("image_id"))
            if img_meta is None:
                orphan_annotations += 1
                errors.append(f"{split_name}: annotation id={ann.get('id')} references missing image_id.")
                continue

            cid = ann.get("category_id")
            if cid not in categories:
                invalid_category_refs += 1
                errors.append(f"{split_name}: annotation id={ann.get('id')} references unknown category_id={cid}.")
                continue

            cat_name = categories[cid]["name"]
            if verified_classes is not None and cat_name not in verified_classes:
                invalid_category_refs += 1
                errors.append(f"{split_name}: category '{cat_name}' not in verified_classes.")
            active_cats_in_split.add(cat_name)

            bbox = ann.get("bbox", [])
            if len(bbox) != 4 or bbox[2] <= 0 or bbox[3] <= 0:
                invalid_bboxes += 1
                errors.append(f"{split_name}: annotation id={ann.get('id')} has invalid bbox={bbox}.")

            seg = ann.get("segmentation")
            if not isinstance(seg, list) or len(seg) == 0:
                invalid_segmentations += 1
            else:
                valid_poly_found = False
                for poly in seg:
                    if isinstance(poly, list) and len(poly) >= 6 and len(poly) % 2 == 0:
                        if _polygon_area(poly) > 0:
                            valid_poly_found = True
                            break
                if not valid_poly_found:
                    zero_area_polygons += 1

        if invalid_segmentations > 0:
            warnings.append(
                f"{split_name}: {invalid_segmentations} annotations lack valid segmentation polygons (will require bbox fallback)."
            )
        if zero_area_polygons > 0:
            warnings.append(
                f"{split_name}: {zero_area_polygons} annotations have zero-area segmentation polygons (will use bbox fallback)."
            )

        split_class_sets[split_name] = active_cats_in_split
        hashes_by_split[split_name] = split_hashes
        prefixes_by_split[split_name] = split_prefixes

        split_summaries[split_name] = {
            "images": len(images),
            "annotations": len(annotations),
            "active_classes": len(active_cats_in_split),
            "missing_files": missing_files,
            "unreadable_files": unreadable_files,
            "orphan_annotations": orphan_annotations,
            "invalid_category_refs": invalid_category_refs,
            "invalid_bboxes": invalid_bboxes,
            "invalid_segmentations": invalid_segmentations,
            "zero_area_polygons": zero_area_polygons,
        }

    # Check split class completeness and cross-split leakage hazards
    all_classes = set().union(*split_class_sets.values()) if split_class_sets else set()
    for split_name, cls_set in split_class_sets.items():
        missing_cls = sorted(all_classes - cls_set)
        if missing_cls:
            warnings.append(
                f"Split '{split_name}' is missing {len(missing_cls)} active classes ({missing_cls}). "
                "Phase 3 leakage-aware re-splitting will ensure balanced class coverage."
            )

    for s1, s2 in (("train", "valid"), ("train", "test"), ("valid", "test")):
        if s1 in hashes_by_split and s2 in hashes_by_split:
            dup_h = len(hashes_by_split[s1] & hashes_by_split[s2])
            dup_p = len(prefixes_by_split[s1] & prefixes_by_split[s2])
            if dup_h > 0 or dup_p > 0:
                warnings.append(
                    f"Cross-split overlap between '{s1}' and '{s2}': "
                    f"{dup_h} identical image hashes, {dup_p} shared source filename prefixes. "
                    "Phase 3 must deduplicate and group by source image before splitting."
                )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "splits": split_summaries,
    }


def main():
    parser = argparse.ArgumentParser(description="Validate MedBin dataset & annotations.")
    parser.add_argument("--dataset-dir", default="ml_training/dataset")
    parser.add_argument("--config-path", default="ml_training/dataset_config.json")
    parser.add_argument(
        "--report-out",
        default="ml_training/reports/annotation_validation_report.json",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    config_path = Path(args.config_path).resolve()
    report_out = Path(args.report_out).resolve()

    report = validate_dataset(dataset_dir, config_path)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Validation passed : {report['valid']}")
    print(f"Errors            : {len(report['errors'])}")
    print(f"Warnings          : {len(report['warnings'])}")
    for w in report["warnings"]:
        print(f"  [WARN] {w}")
    for e in report["errors"]:
        print(f"  [ERR]  {e}")
    print(f"Saved report      : {report_out}")

    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
