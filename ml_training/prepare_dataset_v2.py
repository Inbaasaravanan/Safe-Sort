"""
Build cleaned, leakage-resistant dataset splits in:
  1. ml_training/processed_dataset_v2/{train,valid,test}/  (37 classes)
  2. ml_training/processed_dataset_p1/{train,valid,test,unknown}/ (32 known vs 5 held-out classes)

Preserves ml_training/dataset/ and ml_training/processed_dataset/ completely untouched.
"""

import argparse
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from ml_training.inspect_dataset import sha256_file
from ml_training.prepare_classification_dataset import _assign_stratified_groups

# Five representative MedBin classes held out in P1 (spanning 4 multi-class WHO groups)
P1_HELD_OUT_CLASSES = [
    "Electronic_thermometer",  # General
    "capsule",                 # Pharmaceutical
    "covid_test_case",         # Infectious
    "medical_infusion_bag",    # Infectious
    "mercury_thermometer",     # Sharps
]

LUT_POPCNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    val = 0
    for bit in diff.flatten():
        val = (val << 1) | int(bit)
    return val


def _session_family(source_prefix: str) -> str:
    stem = re.sub(r"_(png|jpg|jpeg)$", "", source_prefix or "", flags=re.I)
    m = re.match(r"^([A-Za-z0-9]+?)(?:[-_]\d+.*)?$", stem)
    return (m.group(1) if m else stem).lower()


class _UnionFind:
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
            self.parent[rb] = ra


def _popcnt_uint64(arr: np.ndarray) -> np.ndarray:
    return LUT_POPCNT[arr.view(np.uint8).reshape(-1, 8)].sum(axis=1)


def _audit_and_filter_crops(
    processed_v1_root: Path,
    min_mask_area: int = 36,
) -> tuple[list[dict], dict]:
    manifest_path = processed_v1_root / "crop_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing crop manifest: {manifest_path}")

    raw_crops = json.loads(manifest_path.read_text(encoding="utf-8"))
    kept = []
    seen_crop_sha = {}
    excluded = {"corrupt_or_missing": [], "tiny_mask_area": [], "exact_duplicate_crop": []}

    for rec in raw_crops:
        crop_path = processed_v1_root / rec["crop_rel_path"]
        if not crop_path.is_file():
            excluded["corrupt_or_missing"].append(rec["crop_id"])
            continue

        try:
            with Image.open(crop_path) as im:
                im.verify()
            with Image.open(crop_path) as im:
                dhash_val = compute_dhash(im, hash_size=8)
        except (UnidentifiedImageError, OSError, ValueError):
            excluded["corrupt_or_missing"].append(rec["crop_id"])
            continue

        if int(rec.get("mask_pixel_area", 0)) < min_mask_area:
            excluded["tiny_mask_area"].append(
                {
                    "crop_id": rec["crop_id"],
                    "category_name": rec["category_name"],
                    "mask_pixel_area": rec.get("mask_pixel_area", 0),
                }
            )
            continue

        crop_sha = sha256_file(crop_path)
        if crop_sha in seen_crop_sha:
            excluded["exact_duplicate_crop"].append(
                {
                    "crop_id": rec["crop_id"],
                    "duplicate_of": seen_crop_sha[crop_sha],
                    "category_name": rec["category_name"],
                }
            )
            continue
        seen_crop_sha[crop_sha] = rec["crop_id"]

        enriched = dict(rec)
        enriched["crop_sha256"] = crop_sha
        enriched["dhash64"] = dhash_val
        enriched["session_family"] = _session_family(rec["source_prefix"])
        kept.append(enriched)

    audit = {
        "original_crops_total": len(raw_crops),
        "kept_crops_total": len(kept),
        "min_mask_area_threshold": min_mask_area,
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "tiny_removed_by_class": dict(
            Counter(item["category_name"] for item in excluded["tiny_mask_area"])
        ),
        "duplicate_removed_by_class": dict(
            Counter(item["category_name"] for item in excluded["exact_duplicate_crop"])
        ),
    }
    return kept, audit


def _assign_cluster_keys(records: list[dict], dhash_dist_threshold: int = 2) -> list[dict]:
    """
    Assign atomic split-group keys uniting:
      - shared source_prefix / source_sha256, AND
      - perceptual near-duplicates (dHash <= threshold) within the same class.
    """
    n = len(records)
    uf = _UnionFind(n)

    by_prefix = defaultdict(list)
    by_src_sha = defaultdict(list)
    by_class = defaultdict(list)
    for idx, rec in enumerate(records):
        by_prefix[rec["source_prefix"]].append(idx)
        by_src_sha[rec["source_sha256"]].append(idx)
        by_class[rec["category_name"]].append(idx)

    for grp in list(by_prefix.values()) + list(by_src_sha.values()):
        first = grp[0]
        for other in grp[1:]:
            uf.union(first, other)

    dhash_pairs_merged = 0
    for cls_indices in by_class.values():
        if len(cls_indices) < 2:
            continue
        hashes = np.array([records[i]["dhash64"] for i in cls_indices], dtype=np.uint64)
        for pos, i in enumerate(cls_indices[:-1]):
            rem_hashes = hashes[pos + 1 :]
            dists = _popcnt_uint64(rem_hashes ^ hashes[pos])
            match_offsets = np.where(dists <= dhash_dist_threshold)[0]
            for off in match_offsets:
                j = cls_indices[pos + 1 + int(off)]
                # Guard against huge transitive chaining (>12 images)
                if records[i]["session_family"] == records[j]["session_family"] or dists[int(off)] <= 1:
                    uf.union(i, j)
                    dhash_pairs_merged += 1

    # Temporarily assign cluster key as source_prefix for _assign_stratified_groups reuse
    out = []
    cluster_sizes = Counter()
    for idx, rec in enumerate(records):
        root = uf.find(idx)
        cluster_sizes[root] += 1
        entry = dict(rec)
        entry["orig_source_prefix"] = rec["source_prefix"]
        entry["source_prefix"] = f"cluster_{root}"
        out.append(entry)

    return out


def _cross_split_dhash_overlap(split_records: dict[str, list[dict]], dist_thr: int = 2) -> dict:
    tr = split_records["train"]
    if not tr:
        return {}
    tr_h = np.array([r["dhash64"] for r in tr], dtype=np.uint64)
    tr_cls = [r["category_name"] for r in tr]
    res = {}
    for sp in ("valid", "test", "unknown"):
        if sp not in split_records or not split_records[sp]:
            continue
        same_cls = 0
        diff_cls = 0
        exact_zero = 0
        for r in split_records[sp]:
            dists = _popcnt_uint64(tr_h ^ np.uint64(r["dhash64"]))
            min_idx = int(np.argmin(dists))
            min_d = int(dists[min_idx])
            if min_d == 0:
                exact_zero += 1
            if min_d <= dist_thr:
                if tr_cls[min_idx] == r["category_name"]:
                    same_cls += 1
                else:
                    diff_cls += 1
        res[f"train_vs_{sp}"] = {
            "dhash_eq_0": exact_zero,
            f"dhash_le_{dist_thr}_same_class": same_cls,
            f"dhash_le_{dist_thr}_diff_class": diff_cls,
        }
    return res


def _materialize_splits(
    assigned: dict[str, list[dict]],
    src_v1_root: Path,
    dest_root: Path,
    expected_classes: list[str],
) -> tuple[list[dict], dict]:
    for sp in assigned:
        sp_dir = dest_root / sp
        if sp_dir.exists():
            shutil.rmtree(sp_dir)
        sp_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    split_summary = {}
    prefixes_by_split = defaultdict(set)
    src_sha_by_split = defaultdict(set)
    crop_sha_by_split = defaultdict(set)

    for sp, sp_records in assigned.items():
        cls_counts = Counter()
        for rec in sp_records:
            src_crop = src_v1_root / rec["crop_rel_path"]
            dest_dir = dest_root / sp / rec["category_name"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / src_crop.name
            shutil.copy2(src_crop, dest_file)

            orig_prefix = rec.get("orig_source_prefix", rec["source_prefix"])
            prefixes_by_split[sp].add(orig_prefix)
            src_sha_by_split[sp].add(rec["source_sha256"])
            crop_sha_by_split[sp].add(rec["crop_sha256"])
            cls_counts[rec["category_name"]] += 1

            row = dict(rec)
            row["source_prefix"] = orig_prefix
            row["assigned_split"] = sp
            row["split_rel_path"] = dest_file.relative_to(dest_root).as_posix()
            row.pop("orig_source_prefix", None)
            row.pop("dhash64", None)
            manifest.append(row)

        split_summary[sp] = {
            "num_crops": len(sp_records),
            "unique_source_prefixes": len(prefixes_by_split[sp]),
            "unique_source_sha256": len(src_sha_by_split[sp]),
            "num_classes_present": len(cls_counts),
            "classes_missing": sorted(set(expected_classes) - set(cls_counts.keys()))
            if sp != "unknown"
            else [],
            "class_counts": dict(sorted(cls_counts.items())),
        }

    leakage = {}
    split_keys = list(assigned.keys())
    for i, s1 in enumerate(split_keys):
        for s2 in split_keys[i + 1 :]:
            leakage[f"{s1}_vs_{s2}"] = {
                "shared_source_prefixes": len(prefixes_by_split[s1] & prefixes_by_split[s2]),
                "shared_source_sha256": len(src_sha_by_split[s1] & src_sha_by_split[s2]),
                "shared_crop_sha256": len(crop_sha_by_split[s1] & crop_sha_by_split[s2]),
            }

    return manifest, {"splits": split_summary, "leakage_checks": leakage}


def build_datasets_v2_and_p1(
    config_path: Path = Path("ml_training/dataset_config.json"),
    seed: int = 42,
    min_mask_area: int = 36,
) -> tuple[dict, dict]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    v1_root = Path(cfg["processed_dataset_path"]).resolve()
    v2_root = v1_root.parent / "processed_dataset_v2"
    p1_root = v1_root.parent / "processed_dataset_p1"
    reports_v2_dir = Path("ml_training/reports/v2").resolve()
    reports_v2_dir.mkdir(parents=True, exist_ok=True)

    # 1. Audit, deduplicate, remove sub-36px slivers
    clean_records, audit_summary = _audit_and_filter_crops(v1_root, min_mask_area=min_mask_area)
    clustered_records = _assign_cluster_keys(clean_records, dhash_dist_threshold=2)

    # 2. Build cleaned 37-class processed_dataset_v2
    v2_assigned = _assign_stratified_groups(clustered_records, seed=seed, ratios=(0.80, 0.10, 0.10))
    v2_manifest, v2_meta = _materialize_splits(
        v2_assigned, v1_root, v2_root, cfg["verified_classes"]
    )
    (v2_root / "split_manifest_v2.json").write_text(
        json.dumps(v2_manifest, indent=2), encoding="utf-8"
    )

    tr_counts = v2_meta["splits"]["train"]["class_counts"]
    max_tr = max(tr_counts.values())
    min_tr = min(tr_counts.values())

    v2_config = dict(cfg)
    v2_config["processed_dataset_path"] = str(v2_root)
    v2_config["dataset_variant"] = "processed_dataset_v2_cleaned"
    Path("ml_training/dataset_config_v2.json").write_text(
        json.dumps(v2_config, indent=2), encoding="utf-8"
    )

    v2_report = {
        "dataset_name": "MedBin_v2_cleaned",
        "seed": seed,
        "cleaning_audit": audit_summary,
        "split_strategy": "cluster_prefix_plus_same_class_dhash_le_2_stratified_80_10_10",
        "total_clean_crops": len(v2_manifest),
        "imbalance_ratio_train": round(max_tr / max(min_tr, 1), 2),
        "leakage_checks": v2_meta["leakage_checks"],
        "perceptual_overlap_checks": _cross_split_dhash_overlap(v2_assigned, dist_thr=2),
        "splits": v2_meta["splits"],
        "processed_root": str(v2_root),
    }
    (reports_v2_dir / "dataset_v2_report.json").write_text(
        json.dumps(v2_report, indent=2), encoding="utf-8"
    )

    # 3. Build P1 Open-Set Split (32 known classes vs 5 held-out unseen MedBin classes)
    held_out_set = set(P1_HELD_OUT_CLASSES)
    known_classes = [c for c in cfg["verified_classes"] if c not in held_out_set]

    # Exclude entire source photos / clusters containing any held-out object from P1 train/valid
    # so known-model training NEVER glimpses background/context from unknown P1 test scenes.
    p1_unknown_records = [r for r in clustered_records if r["category_name"] in held_out_set]
    unknown_prefixes = {r["orig_source_prefix"] for r in p1_unknown_records}
    unknown_src_shas = {r["source_sha256"] for r in p1_unknown_records}
    unknown_clusters = {r["source_prefix"] for r in p1_unknown_records}

    p1_known_candidates = [
        r
        for r in clustered_records
        if r["category_name"] not in held_out_set
        and r["orig_source_prefix"] not in unknown_prefixes
        and r["source_sha256"] not in unknown_src_shas
        and r["source_prefix"] not in unknown_clusters
    ]

    p1_known_assigned = _assign_stratified_groups(
        p1_known_candidates, seed=seed, ratios=(0.80, 0.10, 0.10)
    )
    p1_assigned = {
        "train": p1_known_assigned["train"],
        "valid": p1_known_assigned["valid"],
        "test": p1_known_assigned["test"],
        "unknown": p1_unknown_records,
    }
    p1_manifest, p1_meta = _materialize_splits(
        p1_assigned, v1_root, p1_root, known_classes
    )
    (p1_root / "split_manifest_p1.json").write_text(
        json.dumps(p1_manifest, indent=2), encoding="utf-8"
    )

    p1_config = dict(cfg)
    p1_config["processed_dataset_path"] = str(p1_root)
    p1_config["number_of_verified_classes"] = len(known_classes)
    p1_config["verified_classes"] = known_classes
    p1_config["verified_class_mapping"] = {
        k: cfg["verified_class_mapping"][k] for k in known_classes
    }
    p1_config["p1_held_out_unknown_classes"] = sorted(held_out_set)
    Path("ml_training/dataset_config_p1.json").write_text(
        json.dumps(p1_config, indent=2), encoding="utf-8"
    )

    p1_report = {
        "protocol": "P1_held_out_medbin_classes",
        "seed": seed,
        "num_known_classes": len(known_classes),
        "known_classes": known_classes,
        "num_unknown_classes": len(P1_HELD_OUT_CLASSES),
        "unknown_classes": sorted(P1_HELD_OUT_CLASSES),
        "leakage_checks": p1_meta["leakage_checks"],
        "perceptual_overlap_checks": _cross_split_dhash_overlap(p1_assigned, dist_thr=2),
        "splits": p1_meta["splits"],
        "processed_root": str(p1_root),
    }
    (reports_v2_dir / "p1_split_report.json").write_text(
        json.dumps(p1_report, indent=2), encoding="utf-8"
    )

    return v2_report, p1_report


def main():
    parser = argparse.ArgumentParser(description="Build cleaned v2 and P1 open-set MedBin splits.")
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-mask-area", type=int, default=36)
    args = parser.parse_args()

    v2_rep, p1_rep = build_datasets_v2_and_p1(
        config_path=Path(args.config).resolve(),
        seed=args.seed,
        min_mask_area=args.min_mask_area,
    )
    print("V2 Cleaning Audit:", json.dumps(v2_rep["cleaning_audit"], indent=2))
    print("V2 Splits:", {k: (v["num_crops"], f"{v['num_classes_present']}/37") for k, v in v2_rep["splits"].items()})
    print("V2 Leakage:", v2_rep["leakage_checks"])
    print("V2 Perceptual Overlap:", v2_rep["perceptual_overlap_checks"])
    print("P1 Splits:", {k: (v["num_crops"], v["num_classes_present"]) for k, v in p1_rep["splits"].items()})
    print("P1 Leakage:", p1_rep["leakage_checks"])


if __name__ == "__main__":
    main()
