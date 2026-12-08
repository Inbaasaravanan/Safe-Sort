import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_training.inspect_dataset import inspect_medbin_dataset  # noqa: E402
from ml_training.validate_annotations import validate_dataset  # noqa: E402

DATASET_DIR = REPO_ROOT / "ml_training" / "dataset"
PROCESSED_DIR = REPO_ROOT / "ml_training" / "processed_dataset"
CONFIG_PATH = REPO_ROOT / "ml_training" / "dataset_config.json"
CROP_REPORT_PATH = REPO_ROOT / "ml_training" / "reports" / "crop_generation_report.json"
SPLIT_REPORT_PATH = (
    REPO_ROOT / "ml_training" / "reports" / "classification_dataset_report.json"
)


def test_medbin_dataset_inspection_and_validation():
    assert DATASET_DIR.is_dir(), "MedBin dataset directory must exist."
    assert CONFIG_PATH.is_file(), "dataset_config.json must be generated."

    report = inspect_medbin_dataset(DATASET_DIR)
    assert report["total_images"] == 2119
    assert report["total_annotations"] == 7038
    assert report["num_active_categories"] == 37
    assert len(report["unused_container_categories"]) == 1

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["number_of_verified_classes"] == 37
    assert cfg["mapping_verified"] is True
    assert set(cfg["verified_class_mapping"].values()).issubset(
        {"Infectious", "Sharps", "Pharmaceutical", "Radioactive", "General"}
    )

    val_report = validate_dataset(DATASET_DIR, CONFIG_PATH)
    assert val_report["valid"] is True
    assert len(val_report["errors"]) == 0


def test_processed_segmentation_crops_and_zero_leakage():
    assert PROCESSED_DIR.is_dir(), "ml_training/processed_dataset must exist."
    assert CROP_REPORT_PATH.is_file(), "crop_generation_report.json must exist."
    assert SPLIT_REPORT_PATH.is_file(), "classification_dataset_report.json must exist."

    crop_report = json.loads(CROP_REPORT_PATH.read_text(encoding="utf-8"))
    assert crop_report["unique_source_images_processed"] == 2115
    assert crop_report["exact_duplicate_source_images_skipped"] == 4
    assert crop_report["total_crops_generated"] == 7034
    assert crop_report["extraction_methods"]["segmentation_mask"] == 7034
    assert crop_report["invalid_or_skipped_annotations"] == 0

    split_report = json.loads(SPLIT_REPORT_PATH.read_text(encoding="utf-8"))
    assert split_report["total_crops"] == 7034

    for split_name in ("train", "valid", "test"):
        sp_info = split_report["splits"][split_name]
        assert sp_info["num_classes_present"] == 37
        assert sp_info["classes_missing"] == []
        assert (PROCESSED_DIR / split_name).is_dir()

    for pair, checks in split_report["leakage_checks"].items():
        assert checks["shared_source_prefixes"] == 0, f"{pair} leaked prefixes"
        assert checks["shared_source_sha256"] == 0, f"{pair} leaked source hashes"
        assert checks["shared_crop_sha256"] == 0, f"{pair} leaked crop hashes"
