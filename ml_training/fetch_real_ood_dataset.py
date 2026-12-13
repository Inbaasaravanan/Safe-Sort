"""
Fetch a documented, open-license real-world non-biomedical OOD dataset from COCO val2017
(Creative Commons licensed photographs & official COCO annotations) for Phase 2 V3 Open-Set
evaluation. Never modifies or mixes with MedBin.

Target object categories (matching user's non-biomedical examples):
  - Electronics: cell phone, keyboard, mouse, laptop, remote
  - Cutlery / Kitchenware: fork, knife, spoon, cup, bowl
  - General household / stationery / plastic: bottle, scissors, book, toothbrush

Splits strictly by source image_id (40% valid_ood / 60% test_ood) so thresholds can be
checked on valid_ood without touching test_ood.
"""
from __future__ import annotations

import hashlib
import json
import random
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "ml_training" / "external_datasets" / "real_non_biomedical_ood"
DL_DIR = REPO_ROOT / "ml_training" / "external_datasets" / "downloads"
ANN_ZIP_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"

TARGET_COCO_CATEGORIES = [
    "cell phone",
    "keyboard",
    "mouse",
    "laptop",
    "remote",
    "fork",
    "knife",
    "spoon",
    "cup",
    "bowl",
    "bottle",
    "scissors",
    "book",
    "toothbrush",
]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ensure_coco_val_annotations() -> Path:
    DL_DIR.mkdir(parents=True, exist_ok=True)
    inst_json = DL_DIR / "instances_val2017.json"
    if inst_json.is_file() and inst_json.stat().st_size > 1_000_000:
        return inst_json

    zip_path = DL_DIR / "annotations_trainval2017.zip"
    if not zip_path.is_file():
        print(f"Downloading {ANN_ZIP_URL}...", flush=True)
        urllib.request.urlretrieve(ANN_ZIP_URL, zip_path)

    print("Extracting annotations/instances_val2017.json...", flush=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open("annotations/instances_val2017.json") as src, inst_json.open("wb") as dst:
            dst.write(src.read())

    # Remove bulky 252 MB zip archive after extracting the ~20 MB val2017 JSON cleanly
    zip_path.unlink(missing_ok=True)
    return inst_json


def fetch_real_coco_ood(per_category_images: int = 35, seed: int = 42) -> dict:
    inst_json = ensure_coco_val_annotations()
    coco = json.loads(inst_json.read_text(encoding="utf-8"))

    lic_map = {lic["id"]: lic for lic in coco.get("licenses", [])}
    cat_name_to_id = {c["name"]: c["id"] for c in coco["categories"] if c["name"] in TARGET_COCO_CATEGORIES}
    cat_id_to_name = {v: k for k, v in cat_name_to_id.items()}
    img_map = {im["id"]: im for im in coco["images"]}

    # Index clean single/distinct object annotations per target category
    by_cat: dict[str, list[dict]] = defaultdict(list)
    seen_img_per_cat: dict[str, set[int]] = defaultdict(set)

    for ann in coco["annotations"]:
        cid = ann["category_id"]
        if cid not in cat_id_to_name:
            continue
        if ann.get("iscrowd", 0) != 0:
            continue
        x, y, bw, bh = ann["bbox"]
        if bw < 56 or bh < 56 or (bw * bh) < 4200:
            continue
        ratio = max(bw, bh) / max(min(bw, bh), 1.0)
        if ratio > 3.2:
            continue
        im_info = img_map.get(ann["image_id"])
        if not im_info or not im_info.get("coco_url"):
            continue
        cname = cat_id_to_name[cid]
        if ann["image_id"] in seen_img_per_cat[cname]:
            continue
        seen_img_per_cat[cname].add(ann["image_id"])
        by_cat[cname].append({"ann": ann, "img": im_info})

    rng = random.Random(seed)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_ROOT / "provenance_manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("total_valid_ood", 0) >= 120 and existing.get("total_test_ood", 0) >= 180:
            print("Real COCO OOD dataset already fetched and verified.", flush=True)
            return existing

    # Assign image_id -> split FIRST across ALL selected images to guarantee 0 cross-split image leakage
    selected_records: list[dict] = []
    all_image_ids = set()
    for cname in TARGET_COCO_CATEGORIES:
        cands = list(by_cat.get(cname, []))
        rng.shuffle(cands)
        chosen = cands[:per_category_images]
        for item in chosen:
            all_image_ids.add(item["img"]["id"])
            selected_records.append({"category": cname, **item})

    sorted_ids = sorted(all_image_ids)
    rng.shuffle(sorted_ids)
    n_val_ids = int(round(len(sorted_ids) * 0.40))
    val_id_set = set(sorted_ids[:n_val_ids])

    manifest_entries = []
    downloaded_count = 0
    failed_count = 0
    split_counts = {"valid_ood": 0, "test_ood": 0}
    cat_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"valid_ood": 0, "test_ood": 0})

    for rec in selected_records:
        cname = rec["category"]
        safe_cat = cname.replace(" ", "_")
        im_info = rec["img"]
        ann = rec["ann"]
        img_id = im_info["id"]
        split = "valid_ood" if img_id in val_id_set else "test_ood"

        crop_dir = OUT_ROOT / split / safe_cat
        scene_dir = OUT_ROOT / f"{split}_scenes" / safe_cat
        crop_dir.mkdir(parents=True, exist_ok=True)
        scene_dir.mkdir(parents=True, exist_ok=True)

        crop_file = crop_dir / f"coco_{img_id}_ann{ann['id']}.jpg"
        scene_file = scene_dir / f"coco_{img_id}.jpg"

        try:
            if not scene_file.is_file():
                req = urllib.request.Request(im_info["coco_url"], headers={"User-Agent": "SAFE-SORT-Research/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    raw_bytes = resp.read()
                scene_file.write_bytes(raw_bytes)
            else:
                raw_bytes = scene_file.read_bytes()

            with Image.open(scene_file) as pil_im:
                rgb = pil_im.convert("RGB")
                w, h = rgb.size
                bx, by, bw, bh = ann["bbox"]
                pad_x = max(8, int(round(bw * 0.10)))
                pad_y = max(8, int(round(bh * 0.10)))
                x1 = max(0, int(round(bx)) - pad_x)
                y1 = max(0, int(round(by)) - pad_y)
                x2 = min(w, int(round(bx + bw)) + pad_x)
                y2 = min(h, int(round(by + bh)) + pad_y)
                crop = rgb.crop((x1, y1, x2, y2))
                if min(crop.size) < 32:
                    continue
                crop.save(crop_file, format="JPEG", quality=95)

            lic_info = lic_map.get(im_info.get("license"), {})
            manifest_entries.append(
                {
                    "coco_image_id": img_id,
                    "coco_annotation_id": ann["id"],
                    "category": safe_cat,
                    "split": split,
                    "crop_rel_path": str(crop_file.relative_to(REPO_ROOT).as_posix()),
                    "scene_rel_path": str(scene_file.relative_to(REPO_ROOT).as_posix()),
                    "coco_url": im_info["coco_url"],
                    "license_id": im_info.get("license"),
                    "license_name": lic_info.get("name", "Creative Commons"),
                    "license_url": lic_info.get("url", ""),
                    "scene_sha256": _sha256_bytes(raw_bytes),
                }
            )
            downloaded_count += 1
            split_counts[split] += 1
            cat_counts[safe_cat][split] += 1
        except Exception:
            failed_count += 1
            continue

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "COCO 2017 Validation (http://cocodataset.org)",
        "provenance_note": "Genuine photographs of non-biomedical household, electronic, cutlery, stationery, and plastic consumer objects; split strictly by COCO image_id.",
        "categories": sorted(cat_counts.keys()),
        "category_counts": dict(sorted(cat_counts.items())),
        "total_valid_ood": split_counts["valid_ood"],
        "total_test_ood": split_counts["test_ood"],
        "download_failures": failed_count,
        "entries": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Fetched COCO Non-Biomedical OOD: valid={split_counts['valid_ood']}, test={split_counts['test_ood']}, failed={failed_count}", flush=True)
    return manifest


if __name__ == "__main__":
    fetch_real_coco_ood()
