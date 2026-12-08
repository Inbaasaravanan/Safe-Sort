"""
Inspect the downloaded MedBin COCO-Segmentation dataset and generate:
  1. ml_training/reports/dataset_inspection_report.json
  2. ml_training/dataset_config.json

Preserves all original images and annotations untouched.
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

WHO_FIVE_CATEGORY_MAPPING = {
    "Bloody_objects": "Infectious",
    "Electronic_thermometer": "General",
    "Mask": "Infectious",
    "N95": "Infectious",
    "Oxygen_cylinder": "General",
    "Radioactive_objects": "Radioactive",
    "bandage": "Infectious",
    "blade": "Sharps",
    "capsule": "Pharmaceutical",
    "cotton_swab": "Infectious",
    "covid_buffer": "Infectious",
    "covid_buffer_box": "General",
    "covid_test_case": "Infectious",
    "drug_packaging": "Pharmaceutical",
    "gauze": "Infectious",
    "glass_bottle": "Sharps",
    "harris_uni_core": "Infectious",
    "harris_uni_core_cap": "Infectious",
    "iodine_swab": "Infectious",
    "medical_gloves": "Infectious",
    "medical_infusion_bag": "Infectious",
    "mercury_thermometer": "Sharps",
    "needle": "Sharps",
    "paperbox": "General",
    "pill": "Pharmaceutical",
    "plastic_medical_bag": "Infectious",
    "plastic_medical_bottle": "Pharmaceutical",
    "reagent_tube": "Infectious",
    "reagent_tube_cap": "Infectious",
    "scalpel": "Sharps",
    "single_channel_pipette": "Infectious",
    "syringe": "Sharps",
    "transferpettor_glass": "Sharps",
    "transferpettor_plastic": "Infectious",
    "tweezer_metal": "Infectious",
    "tweezer_plastic": "Infectious",
    "unguent": "Pharmaceutical",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_source_prefix(filename: str) -> str:
    """Strip Roboflow export hash suffix (e.g. 'img_png.rf.<hash>.jpg' -> 'img_png')."""
    if ".rf." in filename:
        return filename.split(".rf.", 1)[0]
    return Path(filename).stem


def has_valid_polygon_segmentation(seg) -> bool:
    if not isinstance(seg, list) or len(seg) == 0:
        return False
    return any(isinstance(poly, list) and len(poly) >= 6 for poly in seg)


def inspect_medbin_dataset(dataset_dir: Path) -> dict:
    splits = ("train", "valid", "test")
    split_reports = {}
    all_categories = {}
    active_category_ids = set()

    hashes_by_split = defaultdict(set)
    prefixes_by_split = defaultdict(set)
    internal_duplicate_hashes = {}

    total_images = 0
    total_annotations = 0
    all_images_per_category = Counter()
    all_annotations_per_category = Counter()

    for split_name in splits:
        split_dir = dataset_dir / split_name
        ann_file = split_dir / "_annotations.coco.json"
        if not split_dir.is_dir() or not ann_file.exists():
            raise FileNotFoundError(
                f"Expected split directory and COCO annotation file at {ann_file}"
            )

        coco = json.loads(ann_file.read_text(encoding="utf-8"))
        local_cats = {c["id"]: c for c in coco.get("categories", [])}
        all_categories.update(local_cats)

        images = coco.get("images", [])
        annotations = coco.get("annotations", [])
        total_images += len(images)
        total_annotations += len(annotations)

        img_by_id = {img["id"]: img for img in images}
        anns_by_img_id = defaultdict(list)
        cat_counts = Counter()
        img_cat_sets = defaultdict(set)

        missing_ann_refs = 0
        valid_seg_count = 0
        invalid_seg_count = 0

        for ann in annotations:
            cid = ann["category_id"]
            active_category_ids.add(cid)
            cname = local_cats.get(cid, {}).get("name", f"unknown_{cid}")
            cat_counts[cname] += 1
            all_annotations_per_category[cname] += 1

            img_id = ann["image_id"]
            if img_id not in img_by_id:
                missing_ann_refs += 1
            else:
                anns_by_img_id[img_id].append(ann)
                img_cat_sets[cname].add(img_id)

            if has_valid_polygon_segmentation(ann.get("segmentation")):
                valid_seg_count += 1
            else:
                invalid_seg_count += 1

        for cname, img_ids in img_cat_sets.items():
            all_images_per_category[cname] += len(img_ids)

        missing_files = []
        corrupt_files = []
        unannotated_images = 0
        dimensions = Counter()
        seen_hashes_in_split = set()
        dup_hashes_in_split = 0

        for img_meta in images:
            fname = img_meta["file_name"]
            img_path = split_dir / fname
            if not img_path.exists():
                missing_files.append(fname)
                continue

            if len(anns_by_img_id[img_meta["id"]]) == 0:
                unannotated_images += 1

            digest = sha256_file(img_path)
            if digest in seen_hashes_in_split:
                dup_hashes_in_split += 1
            seen_hashes_in_split.add(digest)
            hashes_by_split[split_name].add(digest)
            prefixes_by_split[split_name].add(extract_source_prefix(fname))

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    dimensions[f"{im.width}x{im.height}"] += 1
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupt_files.append({"file": fname, "error": str(exc)})

        internal_duplicate_hashes[split_name] = dup_hashes_in_split
        split_reports[split_name] = {
            "image_dir": str(split_dir),
            "annotation_file": str(ann_file),
            "num_images": len(images),
            "unique_image_hashes": len(seen_hashes_in_split),
            "num_annotations": len(annotations),
            "active_categories_count": len(cat_counts),
            "valid_segmentation_annotations": valid_seg_count,
            "invalid_segmentation_annotations": invalid_seg_count,
            "missing_annotation_image_refs": missing_ann_refs,
            "unannotated_images": unannotated_images,
            "missing_image_files": missing_files,
            "corrupt_image_files": corrupt_files,
            "dimensions": dict(dimensions),
            "annotations_per_category": dict(sorted(cat_counts.items())),
        }

    # Distinguish unused Roboflow root container category (e.g., id=0 with 0 annotations)
    unused_categories = [
        {"id": cid, "name": meta["name"], "supercategory": meta.get("supercategory")}
        for cid, meta in sorted(all_categories.items())
        if cid not in active_category_ids
    ]
    active_classes = sorted(
        all_categories[cid]["name"] for cid in active_category_ids if cid in all_categories
    )

    cross_split_duplicates = {}
    for s1, s2 in (("train", "valid"), ("train", "test"), ("valid", "test")):
        cross_split_duplicates[f"{s1}_vs_{s2}"] = {
            "duplicate_sha256_hashes": len(hashes_by_split[s1] & hashes_by_split[s2]),
            "shared_source_prefixes": len(prefixes_by_split[s1] & prefixes_by_split[s2]),
        }

    return {
        "dataset_name": "MedBin",
        "dataset_version": "MedBin_dataset.v7i.coco-segmentation",
        "dataset_root": str(dataset_dir),
        "total_images": total_images,
        "total_annotations": total_annotations,
        "num_active_categories": len(active_classes),
        "active_categories": active_classes,
        "unused_container_categories": unused_categories,
        "images_per_category": dict(sorted(all_images_per_category.items())),
        "annotations_per_category": dict(sorted(all_annotations_per_category.items())),
        "internal_duplicate_hashes": internal_duplicate_hashes,
        "cross_split_duplicates": cross_split_duplicates,
        "splits": split_reports,
    }


def build_dataset_config(report: dict, dataset_dir: Path, processed_dir: Path) -> dict:
    active_classes = report["active_categories"]
    verified_mapping = {}
    unmapped = []
    for cls_name in active_classes:
        if cls_name in WHO_FIVE_CATEGORY_MAPPING:
            verified_mapping[cls_name] = WHO_FIVE_CATEGORY_MAPPING[cls_name]
        else:
            verified_mapping[cls_name] = "UNVERIFIED"
            unmapped.append(cls_name)

    return {
        "dataset_name": report["dataset_name"],
        "dataset_version": report["dataset_version"],
        "dataset_root_path": str(dataset_dir),
        "train_image_path": str(dataset_dir / "train"),
        "valid_image_path": str(dataset_dir / "valid"),
        "test_image_path": str(dataset_dir / "test"),
        "processed_dataset_path": str(processed_dir),
        "annotation_file_paths": {
            "train": str(dataset_dir / "train" / "_annotations.coco.json"),
            "valid": str(dataset_dir / "valid" / "_annotations.coco.json"),
            "test": str(dataset_dir / "test" / "_annotations.coco.json"),
        },
        "number_of_images": report["total_images"],
        "number_of_annotations": report["total_annotations"],
        "number_of_verified_classes": len(active_classes),
        "verified_classes": active_classes,
        "unused_container_categories": report["unused_container_categories"],
        "who_waste_groups": [
            "Infectious",
            "Sharps",
            "Pharmaceutical",
            "Radioactive",
            "General",
        ],
        "verified_class_mapping": verified_mapping,
        "mapping_verified": len(unmapped) == 0,
        "unmapped_classes": unmapped,
        "mapping_basis": (
            "Aligned to WHO 2014 healthcare waste guidance and the 5-category MedBin waste "
            "stream taxonomy (Infectious, Sharps, Pharmaceutical, Radioactive, General) for "
            "the 37 verified active classes in the downloaded COCO export."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description="Inspect the MedBin COCO dataset.")
    parser.add_argument(
        "--dataset-dir",
        default="ml_training/dataset",
        help="Root path containing train/, valid/, test/ COCO directories.",
    )
    parser.add_argument(
        "--processed-dir",
        default="ml_training/processed_dataset",
        help="Target processed dataset directory for Phase 3 crops.",
    )
    parser.add_argument(
        "--config-out",
        default="ml_training/dataset_config.json",
        help="Output path for dataset configuration JSON.",
    )
    parser.add_argument(
        "--report-out",
        default="ml_training/reports/dataset_inspection_report.json",
        help="Output path for inspection JSON report.",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve()
    processed_dir = Path(args.processed_dir).resolve()
    config_out = Path(args.config_out).resolve()
    report_out = Path(args.report_out).resolve()

    if not dataset_dir.exists():
        raise SystemExit(f"[ERROR] Dataset root not found: {dataset_dir}")

    report = inspect_medbin_dataset(dataset_dir)
    config = build_dataset_config(report, dataset_dir, processed_dir)

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"Dataset root          : {dataset_dir}")
    print(f"Total source images   : {report['total_images']}")
    print(f"Total annotations     : {report['total_annotations']}")
    print(f"Active classes        : {report['num_active_categories']}")
    print(f"Unused container cats : {[c['name'] for c in report['unused_container_categories']]}")
    print(f"Cross-split dupes     : {report['cross_split_duplicates']}")
    print(f"Inspection report     : {report_out}")
    print(f"Dataset config        : {config_out}")


if __name__ == "__main__":
    main()
