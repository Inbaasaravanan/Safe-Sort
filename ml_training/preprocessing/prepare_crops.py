"""
Compatibility wrapper delegating to ml_training.generate_crops and
ml_training.prepare_classification_dataset so segmentation masking and
source-image-grouped splitting are used consistently.
"""

from pathlib import Path

from ml_training.generate_crops import generate_all_crops
from ml_training.prepare_classification_dataset import prepare_classification_dataset


def main():
    config_path = Path("ml_training/dataset_config.json").resolve()
    generate_all_crops(config_path)
    prepare_classification_dataset(config_path)


if __name__ == "__main__":
    main()
