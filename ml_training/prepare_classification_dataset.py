"""
Organize segmentation-extracted crops into leakage-free train / valid / test
classification folders under ml_training/processed_dataset/{train,valid,test}/.

Because the raw Roboflow export shares duplicate hashes and 92 source filename
prefixes between train and valid while its test split misses 11 active classes,
this script groups all crops atomically by source_prefix (source image identity)
and performs deterministic stratified group splitting (~80/10/10) across all 37 classes.
"""

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from ml_training.inspect_dataset import sha256_file


def _assign_stratified_groups(
    records: list[dict],
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.80, 0.10, 0.10),
) -> dict[str, list[dict]]:
    # Group atomically by source_prefix so crops from the same photo or its
    # augmented variants never cross split boundaries.
    groups = defaultdict(list)
    for rec in records:
        group_key = rec["source_prefix"] or rec["source_sha256"]
        groups[group_key].append(rec)

    total_class_counts = Counter(r["category_name"] for r in records)
    all_classes = sorted(total_class_counts.keys())

    # Target annotation counts per class per split
    split_names = ("train", "valid", "test")
    target_per_class = {
        sp: {c: total_class_counts[c] * r for c in all_classes}
        for sp, r in zip(split_names, ratios)
    }

    # Sort groups so groups containing the rarest classes are allocated first
    rng = random.Random(seed)
    group_items = list(groups.items())
    rng.shuffle(group_items)
    group_items.sort(
        key=lambda kv: min(total_class_counts[r["category_name"]] for r in kv[1])
    )

    assigned = {sp: [] for sp in split_names}
    current_class_counts = {sp: Counter() for sp in split_names}
    current_totals = Counter()
    total_records = len(records)

    for _group_key, grp_records in group_items:
        grp_cls_counts = Counter(r["category_name"] for r in grp_records)

        best_split = None
        best_score = -1e18

        for sp, target_ratio in zip(split_names, ratios):
            # Prioritize satisfying zero-count classes in valid/test first, then deficit ratio
            score = 0.0
            for cls_name, cnt in grp_cls_counts.items():
                rarity_weight = 1.0 / max(total_class_counts[cls_name], 1)
                cur = current_class_counts[sp][cls_name]
                tgt = target_per_class[sp][cls_name]
                if cur == 0 and total_class_counts[cls_name] >= 3:
                    # Strong incentive to guarantee every class appears in all 3 splits
                    score += 100.0 * rarity_weight * cnt
                deficit = (tgt - cur) / max(tgt, 1.0)
                score += deficit * (1.0 + 10.0 * rarity_weight) * cnt

            global_deficit = (target_ratio * total_records - current_totals[sp]) / max(
                total_records, 1
            )
            score += 0.25 * global_deficit

            if score > best_score:
                best_score = score
                best_split = sp

        assigned[best_split].extend(grp_records)
        current_totals[best_split] += len(grp_records)
        for cls_name, cnt in grp_cls_counts.items():
            current_class_counts[best_split][cls_name] += cnt

    return assigned


def prepare_classification_dataset(
    config_path: Path,
    seed: int = 42,
    clean_existing: bool = True,
) -> dict:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    processed_root = Path(cfg["processed_dataset_path"])
    manifest_path = processed_root / "crop_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Crop manifest not found at {manifest_path}. Run generate_crops.py first."
        )

    records = json.loads(manifest_path.read_text(encoding="utf-8"))

    for sp in ("train", "valid", "test"):
        sp_dir = processed_root / sp
        if clean_existing and sp_dir.exists():
            shutil.rmtree(sp_dir)
        sp_dir.mkdir(parents=True, exist_ok=True)

    assigned = _assign_stratified_groups(records, seed=seed)

    split_summary = {}
    prefixes_by_split = {}
    source_sha_by_split = {}
    crop_sha_by_split = {}
    split_manifest = []

    for sp in ("train", "valid", "test"):
        sp_records = assigned[sp]
        prefixes = set()
        src_shas = set()
        crop_shas = set()
        class_counts = Counter()

        for rec in sp_records:
            src_crop_file = processed_root / rec["crop_rel_path"]
            dest_dir = processed_root / sp / rec["category_name"]
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / src_crop_file.name
            shutil.copy2(src_crop_file, dest_file)

            prefixes.add(rec["source_prefix"])
            src_shas.add(rec["source_sha256"])
            crop_shas.add(sha256_file(dest_file))
            class_counts[rec["category_name"]] += 1

            entry = dict(rec)
            entry["assigned_split"] = sp
            entry["split_rel_path"] = dest_file.relative_to(processed_root).as_posix()
            split_manifest.append(entry)

        prefixes_by_split[sp] = prefixes
        source_sha_by_split[sp] = src_shas
        crop_sha_by_split[sp] = crop_shas
        split_summary[sp] = {
            "num_crops": len(sp_records),
            "unique_source_prefixes": len(prefixes),
            "unique_source_sha256": len(src_shas),
            "num_classes_present": len(class_counts),
            "classes_missing": sorted(
                set(cfg["verified_classes"]) - set(class_counts.keys())
            ),
            "class_counts": dict(sorted(class_counts.items())),
        }

    # Strict post-split leakage verification
    leakage_checks = {}
    for s1, s2 in (("train", "valid"), ("train", "test"), ("valid", "test")):
        leakage_checks[f"{s1}_vs_{s2}"] = {
            "shared_source_prefixes": len(prefixes_by_split[s1] & prefixes_by_split[s2]),
            "shared_source_sha256": len(source_sha_by_split[s1] & source_sha_by_split[s2]),
            "shared_crop_sha256": len(crop_sha_by_split[s1] & crop_sha_by_split[s2]),
        }

    split_manifest_path = processed_root / "split_manifest.json"
    split_manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")

    report = {
        "dataset_name": cfg["dataset_name"],
        "seed": seed,
        "split_strategy": "source_prefix_grouped_stratified_80_10_10",
        "total_crops": len(split_manifest),
        "leakage_checks": leakage_checks,
        "splits": split_summary,
        "split_manifest_path": str(split_manifest_path),
    }

    report_path = Path("ml_training/reports/classification_dataset_report.json").resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Build leakage-free train/valid/test folders from extracted crops."
    )
    parser.add_argument("--config", default="ml_training/dataset_config.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.is_file():
        raise SystemExit(f"[ERROR] Dataset config not found: {config_path}")

    report = prepare_classification_dataset(config_path, seed=args.seed)
    for sp, info in report["splits"].items():
        print(
            f"{sp.upper():5s} -> crops={info['num_crops']:4d} | "
            f"classes={info['num_classes_present']}/37 | "
            f"missing={info['classes_missing']} | "
            f"source_groups={info['unique_source_prefixes']}"
        )
    print("Leakage checks:", report["leakage_checks"])


if __name__ == "__main__":
    main()
