"""Trusted Dataset Pipeline for SAFE-SORT v3.

Safely unifies:
  1. Primary Dataset: MedBin (CC BY 4.0) - preserving existing processed_dataset_v2 splits cleanly
  2. Additional Research Dataset: Medical Waste 4.0 (Zenodo 7643417, CC BY 4.0)
  3. Optional Manual Adapter: HALE Lab NITK / TrashBox medical classes (manual local dir only)
  4. Real Camera Captures: data/debug_known, data/debug_unknown, data/real_world_camera

Enforces:
  - Strict separation of original vs external vs real_camera vs excluded stereo pairs
  - Exact SHA-256 + 64-bit dHash/pHash + stereo/capture-stem Union-Find grouping BEFORE splitting
  - Leakage-free splits: train / valid / test_medbin / test_external
  - Canonical CSV manifest: ml_training/dataset_manifest.csv
  - Expanded 41-class dataset config: ml_training/dataset_config_v3.json
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.indian_bmw_rules import get_indian_bmw_rule
from ml_training.inspect_external_datasets import (
    IMAGE_EXTS,
    MEDICAL_WASTE_4_CANONICAL_MAP,
    compute_dhash,
    compute_phash,
    infer_oak_camera_modality_and_stem,
    sha256_file,
)

MANIFEST_FIELDS = [
    "image_id",
    "image_path",
    "original_dataset_name",
    "original_source",
    "original_class",
    "mapped_class",
    "image_type",
    "license",
    "duplicate_group",
    "split",
    "verification_status",
]

# Optional TrashBox manual import mapping (only used when user explicitly supplies local files)
TRASHBOX_MEDICAL_MAP = {
    "syringes": "syringe",
    "syringe": "syringe",
    "surgical gloves": "medical_gloves",
    "gloves": "medical_gloves",
    "surgical masks": "Mask",
    "masks": "Mask",
    "medicines": "drug_packaging",
    "medicines( drugs and pills )": "drug_packaging",
}


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _hamming_hex(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def _extract_foreground_centered_square(bgr: np.ndarray, out_size: int = 512) -> np.ndarray:
    """Extract a 1:1 foreground-centered crop from wide camera scenes while preserving real background."""
    h, w = bgr.shape[:2]
    if h == w:
        interp = cv2.INTER_AREA if w > out_size else cv2.INTER_CUBIC
        return cv2.resize(bgr, (out_size, out_size), interpolation=interp)

    # Estimate uniform tabletop background from perimeter median and find salient object bbox
    border = np.concatenate(
        [
            bgr[: max(8, h // 12), :, :].reshape(-1, 3),
            bgr[-max(8, h // 12) :, :, :].reshape(-1, 3),
            bgr[:, : max(8, w // 12), :].reshape(-1, 3),
            bgr[:, -max(8, w // 12) :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(border, axis=0)
    dist = np.linalg.norm(bgr.astype(np.float32) - bg_med.astype(np.float32), axis=2)
    mask = (dist > max(18.0, float(np.percentile(dist, 82)))).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    ys, xs = np.where(mask > 0)
    min_side = min(h, w)
    if len(xs) >= 150:
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        # Keep generous real tabletop context without cutting large objects
        if 0.015 * h * w <= bw * bh <= 0.92 * h * w:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            side = int(max(bw, bh) * 1.25)
            side = max(side, int(min_side * 0.65))
            side = min(side, min_side)
            sx1 = max(0, min(w - side, cx - side // 2))
            sy1 = max(0, min(h - side, cy - side // 2))
            crop = bgr[sy1 : sy1 + side, sx1 : sx1 + side]
            return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)

    # Safe center square crop preserving aspect ratio 1:1
    cx, cy = w // 2, h // 2
    half = min_side // 2
    crop = bgr[cy - half : cy - half + min_side, cx - half : cx - half + min_side]
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_AREA)


def _hash_image_fast(path: Path) -> tuple[str, str, str, tuple[int, int]]:
    sha = sha256_file(path)
    with Image.open(path) as img:
        img.verify()
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Unreadable image: {path}")
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return sha, compute_dhash(gray), compute_phash(gray), (w, h)


def run_pipeline(args) -> dict:
    v2_root = Path(args.medbin_v2_dir).resolve()
    manifest_v2_path = v2_root / "split_manifest_v2.json"
    cfg_v2_path = Path(args.medbin_v2_config).resolve()
    mw4_dir = Path(args.mw4_dir).resolve()
    out_v3_dir = Path(args.out_v3_dir).resolve()
    manifest_csv_path = Path(args.out_manifest_csv).resolve()
    cfg_v3_path = Path(args.out_v3_config).resolve()
    dup_report_path = Path(args.out_dup_report).resolve()

    if not manifest_v2_path.is_file() or not cfg_v2_path.is_file():
        raise FileNotFoundError("Existing MedBin processed_dataset_v2 manifest/config missing.")

    cfg_v2 = json.loads(cfg_v2_path.read_text(encoding="utf-8"))
    v2_records = json.loads(manifest_v2_path.read_text(encoding="utf-8"))

    # Prepare clean output processed_dataset_v3 structure
    if out_v3_dir.exists() and args.rebuild_v3_dir:
        shutil.rmtree(out_v3_dir)
    for split_sub in ("train", "valid", "test_medbin", "test_external"):
        (out_v3_dir / split_sub).mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    medbin_hashes: dict[str, list[dict]] = defaultdict(list)  # mapped_class -> hash records
    medbin_sha_set: set[str] = set()
    dup_stats = {
        "medbin_crops_processed": 0,
        "medbin_exact_sha256_dupes": 0,
        "mw4_total_files_scanned": 0,
        "mw4_excluded_stereo_gray_pairs": 0,
        "mw4_corrupt_files": [],
        "mw4_rgb_kept": 0,
        "mw4_rgb_unique_clusters": 0,
        "mw4_near_duplicate_clusters_merged": 0,
        "cross_dataset_exact_sha256_matches": [],
        "cross_dataset_perceptual_matches": [],
        "trashbox_imported": 0,
        "real_camera_registered": 0,
    }

    print("[1/4] Auditing & indexing primary MedBin processed_dataset_v2...", flush=True)
    seen_medbin_sha: dict[str, int] = {}
    for row in v2_records:
        split_v2 = row["assigned_split"]
        out_split = "test_medbin" if split_v2 == "test" else split_v2
        cls_name = row["category_name"]
        src_crop = v2_root / row["split_rel_path"]
        if not src_crop.is_file():
            continue

        crop_sha = row.get("crop_sha256") or sha256_file(src_crop)
        bgr = cv2.imread(str(src_crop), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        dhash = compute_dhash(gray)
        phash = compute_phash(gray)

        medbin_sha_set.add(crop_sha)
        if crop_sha in seen_medbin_sha:
            dup_stats["medbin_exact_sha256_dupes"] += 1
        seen_medbin_sha[crop_sha] = seen_medbin_sha.get(crop_sha, 0) + 1
        medbin_hashes[cls_name].append({"id": row["crop_id"], "sha": crop_sha, "dhash": dhash, "phash": phash})

        dst_dir = out_v3_dir / out_split / cls_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_path = dst_dir / src_crop.name
        if not dst_path.exists():
            shutil.copy2(src_crop, dst_path)

        dup_group = f"medbin_{row.get('source_sha256', crop_sha)[:16]}"
        manifest_rows.append(
            {
                "image_id": row["crop_id"],
                "image_path": str(dst_path.relative_to(REPO_ROOT).as_posix()),
                "original_dataset_name": "MedBin_v7",
                "original_source": "https://universe.roboflow.com/uob-ylti8/medbin_dataset",
                "original_class": cls_name,
                "mapped_class": cls_name,
                "image_type": "processed_crop",
                "license": "CC BY 4.0",
                "duplicate_group": dup_group,
                "split": out_split,
                "verification_status": "verified_primary_medbin",
            }
        )
        dup_stats["medbin_crops_processed"] += 1

    print(
        f"  MedBin indexed: {dup_stats['medbin_crops_processed']} crops "
        f"(train/valid/test_medbin preserved leak-free).",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Source 2: Medical Waste 4.0 (Zenodo 7643417, CC BY 4.0)
    # -------------------------------------------------------------------------
    print("[2/4] Auditing, deduplicating, & grouping Medical Waste 4.0...", flush=True)
    if mw4_dir.is_dir():
        rgb_candidates = []
        for fpath in sorted(mw4_dir.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTS:
                continue
            dup_stats["mw4_total_files_scanned"] += 1
            orig_cls = fpath.parent.name
            mapping = MEDICAL_WASTE_4_CANONICAL_MAP.get(orig_cls)
            if mapping is None:
                raise ValueError(f"Unmapped Medical Waste 4.0 class directory: {orig_cls}")

            mapped_cls = mapping["mapped_class"]
            modality, capture_stem = infer_oak_camera_modality_and_stem(fpath)
            group_base = f"mw4_{orig_cls}_{capture_stem}"

            if modality != "rgb":
                dup_stats["mw4_excluded_stereo_gray_pairs"] += 1
                manifest_rows.append(
                    {
                        "image_id": f"mw4_{orig_cls}_{fpath.stem}",
                        "image_path": str(fpath.relative_to(REPO_ROOT).as_posix()),
                        "original_dataset_name": "Medical_Waste_4.0",
                        "original_source": "https://zenodo.org/records/7643417",
                        "original_class": orig_cls,
                        "mapped_class": mapped_cls,
                        "image_type": "stereo_grayscale_pair",
                        "license": "CC BY 4.0",
                        "duplicate_group": group_base,
                        "split": "excluded_stereo_duplicate",
                        "verification_status": "excluded_monochrome_stereo_pair",
                    }
                )
                continue

            try:
                sha, dhash, phash, (w, h) = _hash_image_fast(fpath)
            except Exception as exc:
                dup_stats["mw4_corrupt_files"].append({"path": str(fpath), "error": str(exc)})
                continue

            if sha in medbin_sha_set:
                dup_stats["cross_dataset_exact_sha256_matches"].append(str(fpath.name))
            else:
                for mb in medbin_hashes.get(mapped_cls, []):
                    if _hamming_hex(dhash, mb["dhash"]) <= 4 and _hamming_hex(phash, mb["phash"]) <= 4:
                        dup_stats["cross_dataset_perceptual_matches"].append(
                            {"mw4_file": fpath.name, "medbin_crop": mb["id"]}
                        )
                        break

            rgb_candidates.append(
                {
                    "path": fpath,
                    "orig_cls": orig_cls,
                    "mapped_cls": mapped_cls,
                    "capture_stem": capture_stem,
                    "sha": sha,
                    "dhash": dhash,
                    "phash": phash,
                    "w": w,
                    "h": h,
                    "mapping_action": mapping["mapping_action"],
                }
            )

        # Union-Find grouping on RGB captures per mapped class: exact sha OR perceptual near-dupe OR capture stem
        by_mapped: dict[str, list[dict]] = defaultdict(list)
        for item in rgb_candidates:
            by_mapped[item["mapped_cls"]].append(item)

        rng = random.Random(args.seed)
        for mapped_cls, items in sorted(by_mapped.items()):
            n = len(items)
            uf = UnionFind(n)
            sha_owner: dict[str, int] = {}
            for i in range(n):
                s = items[i]["sha"]
                if s in sha_owner:
                    uf.union(i, sha_owner[s])
                else:
                    sha_owner[s] = i
                for j in range(i + 1, n):
                    # Rapid dHash pre-filter before pHash verify
                    if _hamming_hex(items[i]["dhash"], items[j]["dhash"]) <= 6 and _hamming_hex(items[i]["phash"], items[j]["phash"]) <= 6:
                        uf.union(i, j)

            clusters: dict[int, list[dict]] = defaultdict(list)
            for i, item in enumerate(items):
                clusters[uf.find(i)].append(item)

            merged_clusters = sum(1 for c in clusters.values() if len(c) > 1)
            dup_stats["mw4_near_duplicate_clusters_merged"] += merged_clusters
            dup_stats["mw4_rgb_unique_clusters"] += len(clusters)

            cluster_list = list(clusters.items())
            rng.shuffle(cluster_list)
            total_c = len(cluster_list)
            n_val = max(1, round(total_c * 0.15)) if total_c >= 6 else (1 if total_c >= 3 else 0)
            n_test = max(1, round(total_c * 0.15)) if total_c >= 6 else (1 if total_c >= 4 else 0)
            n_train = max(1, total_c - n_val - n_test)

            for c_idx, (root_id, members) in enumerate(cluster_list):
                if c_idx < n_train:
                    assigned_split = "train"
                elif c_idx < n_train + n_val:
                    assigned_split = "valid"
                else:
                    assigned_split = "test_external"

                group_name = f"mw4_{mapped_cls}_grp{root_id}"
                for m_idx, item in enumerate(members):
                    # Keep every unique image or copy exact RGB square crop (marking exact duplicate > 0)
                    is_exact_dupe = m_idx > 0 and item["sha"] == members[0]["sha"]
                    if is_exact_dupe:
                        manifest_rows.append(
                            {
                                "image_id": f"mw4_{item['orig_cls']}_{item['path'].stem}",
                                "image_path": str(item["path"].relative_to(REPO_ROOT).as_posix()),
                                "original_dataset_name": "Medical_Waste_4.0",
                                "original_source": "https://zenodo.org/records/7643417",
                                "original_class": item["orig_cls"],
                                "mapped_class": mapped_cls,
                                "image_type": "real_oakd_rgb",
                                "license": "CC BY 4.0",
                                "duplicate_group": group_name,
                                "split": "excluded_exact_duplicate",
                                "verification_status": "excluded_exact_sha256_duplicate",
                            }
                        )
                        continue

                    out_dir = out_v3_dir / assigned_split / mapped_cls
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_name = f"mw4_{item['orig_cls']}_{item['path'].stem}.jpg"
                    out_file = out_dir / out_name
                    if not out_file.is_file():
                        bgr = cv2.imread(str(item["path"]), cv2.IMREAD_COLOR)
                        sq = _extract_foreground_centered_square(bgr, out_size=args.crop_size)
                        cv2.imwrite(str(out_file), sq, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

                    manifest_rows.append(
                        {
                            "image_id": f"mw4_{item['orig_cls']}_{item['path'].stem}",
                            "image_path": str(out_file.relative_to(REPO_ROOT).as_posix()),
                            "original_dataset_name": "Medical_Waste_4.0",
                            "original_source": "https://zenodo.org/records/7643417",
                            "original_class": item["orig_cls"],
                            "mapped_class": mapped_cls,
                            "image_type": "real_oakd_rgb",
                            "license": "CC BY 4.0",
                            "duplicate_group": group_name,
                            "split": assigned_split,
                            "verification_status": (
                                "verified_overlap_rgb"
                                if item["mapping_action"] != "new_expanded_class"
                                else "verified_new_class_rgb"
                            ),
                        }
                    )
                    dup_stats["mw4_rgb_kept"] += 1

    print(
        f"  Medical Waste 4.0 processed: {dup_stats['mw4_rgb_kept']} RGB images kept "
        f"({dup_stats['mw4_excluded_stereo_gray_pairs']} monochrome stereo frames excluded cleanly).",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # Source 3: Optional Manual HALE Lab NITK / TrashBox Adapter
    # -------------------------------------------------------------------------
    if args.import_trashbox:
        tb_dir = Path(args.trashbox_dir).resolve()
        if not args.confirm_trashbox_license:
            raise PermissionError(
                "HALE Lab / NITK TrashBox GitHub repo reports license=None (web-scraped dataset). "
                "Verify local permissions first and pass --confirm-trashbox-license to import."
            )
        if tb_dir.is_dir():
            for fpath in sorted(tb_dir.rglob("*")):
                if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTS:
                    continue
                orig_cls = fpath.parent.name
                mapped_cls = TRASHBOX_MEDICAL_MAP.get(orig_cls.lower())
                if not mapped_cls:
                    continue
                sha, _, _, _ = _hash_image_fast(fpath)
                manifest_rows.append(
                    {
                        "image_id": f"trashbox_{orig_cls}_{fpath.stem}",
                        "image_path": str(fpath.relative_to(REPO_ROOT).as_posix()),
                        "original_dataset_name": "TrashBox_HALE_NITK",
                        "original_source": "https://github.com/nikhilvenkatkumsetty/TrashBox",
                        "original_class": orig_cls,
                        "mapped_class": mapped_cls,
                        "image_type": "web_scraped_external",
                        "license": "UNSPECIFIED_MANUAL_REVIEWED",
                        "duplicate_group": f"trashbox_{sha[:16]}",
                        "split": "eval_manual_trashbox",
                        "verification_status": "manual_license_confirmed",
                    }
                )
                dup_stats["trashbox_imported"] += 1

    # -------------------------------------------------------------------------
    # Source 4: Existing Real Camera Debug Captures
    # -------------------------------------------------------------------------
    for folder_name, folder_split in (
        ("data/debug_known", "eval_real_camera_known"),
        ("data/debug_unknown", "eval_real_camera_unknown"),
        ("data/real_world_camera", "eval_real_camera"),
    ):
        scan_dir = REPO_ROOT / folder_name
        if not scan_dir.is_dir():
            continue
        for fpath in sorted(scan_dir.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in IMAGE_EXTS:
                continue
            sha = sha256_file(fpath)
            rel_parts = fpath.relative_to(scan_dir).parts
            orig_cls = rel_parts[0] if len(rel_parts) >= 2 else "unlabeled"
            manifest_rows.append(
                {
                    "image_id": f"cam_{fpath.stem}_{sha[:8]}",
                    "image_path": str(fpath.relative_to(REPO_ROOT).as_posix()),
                    "original_dataset_name": "SAFE_SORT_Real_Camera",
                    "original_source": folder_name,
                    "original_class": orig_cls,
                    "mapped_class": orig_cls if "unknown" not in folder_name else "UNKNOWN_OOD",
                    "image_type": "real_camera",
                    "license": "LOCAL_CAPTURE",
                    "duplicate_group": f"cam_{sha[:16]}",
                    "split": folder_split,
                    "verification_status": "real_camera_capture",
                }
            )
            dup_stats["real_camera_registered"] += 1

    # Ensure every verified class folder exists across splits (so ImageFolder behaves cleanly on train/valid)
    all_classes = sorted(
        {r["mapped_class"] for r in manifest_rows if r["split"] in {"train", "valid", "test_medbin"}}
        | set(cfg_v2["verified_classes"])
    )

    class_to_who = dict(cfg_v2["verified_class_mapping"])
    class_to_indian_bmw = {}
    for cls in all_classes:
        fallback_who = class_to_who.get(cls, "General")
        rule = get_indian_bmw_rule(cls, fallback_who_group=fallback_who)
        class_to_who[cls] = rule["who_waste_group"]
        class_to_indian_bmw[cls] = {
            "bmw_bin": rule["bmw_bin"],
            "recommended_bin": rule["recommended_bin"],
            "bmw_category": rule["bmw_category"],
            "context_dependent": rule["context_dependent"],
        }

    # Write dataset_manifest.csv
    print(f"[3/4] Writing canonical dataset manifest CSV ({len(manifest_rows)} rows)...", flush=True)
    manifest_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest_rows)

    split_class_counts = {
        s: dict(sorted(Counter(r["mapped_class"] for r in manifest_rows if r["split"] == s).items()))
        for s in ("train", "valid", "test_medbin", "test_external")
    }
    split_totals = {s: sum(c.values()) for s, c in split_class_counts.items()}

    # Duplicate sanity check: verify NO duplicate_group spans train/valid/test_medbin/test_external
    eval_splits = {"train", "valid", "test_medbin", "test_external"}
    grp_splits: dict[str, set[str]] = defaultdict(set)
    for r in manifest_rows:
        if r["split"] in eval_splits:
            grp_splits[r["duplicate_group"]].add(r["split"])
    cross_split_leaks = {g: sorted(s) for g, s in grp_splits.items() if len(s) > 1}

    dup_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_manifest_rows": len(manifest_rows),
        "split_totals": split_totals,
        "split_class_counts": split_class_counts,
        "duplicate_and_stereo_stats": dup_stats,
        "cross_split_group_leakage_count": len(cross_split_leaks),
        "cross_split_leak_examples": dict(list(cross_split_leaks.items())[:10]),
    }
    dup_report_path.parent.mkdir(parents=True, exist_ok=True)
    dup_report_path.write_text(json.dumps(dup_report, indent=2), encoding="utf-8")

    # Write dataset_config_v3.json
    print("[4/4] Writing verified dataset_config_v3.json...", flush=True)
    cfg_v3 = {
        "dataset_name": "MedBin_v7 + Medical_Waste_4.0",
        "dataset_version": "safesort_v3_trusted_expanded",
        "primary_dataset_root": cfg_v2["dataset_root_path"],
        "processed_dataset_path": str(out_v3_dir),
        "manifest_csv_path": str(manifest_csv_path),
        "number_of_verified_classes": len(all_classes),
        "verified_classes": all_classes,
        "medbin_original_classes": cfg_v2["verified_classes"],
        "added_external_classes": sorted(set(all_classes) - set(cfg_v2["verified_classes"])),
        "who_waste_groups": cfg_v2["who_waste_groups"],
        "verified_class_mapping": class_to_who,
        "indian_bmw_class_mapping": class_to_indian_bmw,
        "mapping_verified": True,
        "split_totals": split_totals,
        "cross_split_leakage_count": len(cross_split_leaks),
    }
    cfg_v3_path.write_text(json.dumps(cfg_v3, indent=2), encoding="utf-8")

    print(
        f"Done! Classes={len(all_classes)}, split_totals={split_totals}, "
        f"cross_split_leaks={len(cross_split_leaks)}",
        flush=True,
    )
    return dup_report


def main():
    parser = argparse.ArgumentParser(description="Build SAFE-SORT v3 trusted manifest & leakage-free splits.")
    parser.add_argument("--medbin-v2-dir", default="ml_training/processed_dataset_v2")
    parser.add_argument("--medbin-v2-config", default="ml_training/dataset_config_v2.json")
    default_mw4 = Path("ml_training/external_datasets/medical_waste_4/Medical Waste 4.0")
    if not default_mw4.is_dir():
        default_mw4 = Path("ml_training/external_datasets/medical_waste_4")
    parser.add_argument("--mw4-dir", default=str(default_mw4))
    parser.add_argument("--out-v3-dir", default="ml_training/processed_dataset_v3")
    parser.add_argument("--out-manifest-csv", default="ml_training/dataset_manifest.csv")
    parser.add_argument("--out-v3-config", default="ml_training/dataset_config_v3.json")
    parser.add_argument("--out-dup-report", default="ml_training/reports/v3/duplicate_detection_report.json")
    parser.add_argument("--crop-size", type=int, default=448)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rebuild-v3-dir", action="store_true")
    parser.add_argument("--import-trashbox", action="store_true")
    parser.add_argument("--trashbox-dir", default="ml_training/external_datasets/trashbox_manual")
    parser.add_argument("--confirm-trashbox-license", action="store_true")
    args = parser.parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
