"""
Dataset loader for the leakage-free processed MedBin classification splits
under ml_training/processed_dataset/{train,valid,test}.
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from ml_training.preprocessing.transforms import (
    DEFAULT_INPUT_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transforms,
    get_train_transforms,
)


def compute_class_weights(
    dataset: ImageFolder, device: torch.device, power: float = 0.5
) -> torch.Tensor:
    """
    Smoothed inverse-frequency class balancing weights computed strictly from
    training split counts: (max_count / count) ** power, normalized to mean 1.0.
    Avoids extreme weight spikes on rare classes like Radioactive_objects.
    """
    targets = np.array(dataset.targets)
    counts = np.bincount(targets, minlength=len(dataset.classes)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw = (np.max(counts) / counts) ** power
    weights = raw / np.mean(raw)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def create_dataloaders(
    config_path: str | Path = "ml_training/dataset_config.json",
    batch_size: int = 32,
    input_size: int = DEFAULT_INPUT_SIZE,
    num_workers: int | None = None,
) -> dict:
    cfg_file = Path(config_path).resolve()
    if not cfg_file.is_file():
        raise FileNotFoundError(
            f"Dataset config not found at {cfg_file}. Run inspect_dataset.py first."
        )

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    if not cfg.get("mapping_verified"):
        raise ValueError(
            "Dataset WHO 5-category mapping is not verified yet in dataset_config.json."
        )

    processed_root = Path(cfg["processed_dataset_path"])
    train_dir = processed_root / "train"
    valid_dir = processed_root / "valid"
    test_dir = processed_root / "test"

    for split_name, split_dir in (("train", train_dir), ("valid", valid_dir), ("test", test_dir)):
        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Processed split directory missing: {split_dir}. "
                "Run generate_crops.py and prepare_classification_dataset.py first."
            )

    if num_workers is None:
        # Windows CPU DataLoader performs fastest and most reliably with num_workers=0
        num_workers = 0 if os.name == "nt" else 2

    pin_memory = torch.cuda.is_available()

    train_ds = ImageFolder(str(train_dir), transform=get_train_transforms(input_size))
    valid_ds = ImageFolder(str(valid_dir), transform=get_eval_transforms(input_size))
    test_ds = ImageFolder(str(test_dir), transform=get_eval_transforms(input_size))

    if train_ds.classes != valid_ds.classes or train_ds.classes != test_ds.classes:
        raise ValueError(
            "Class folders do not match consistently across train, valid, and test splits."
        )

    verified_classes = cfg["verified_classes"]
    missing_from_mapping = [
        c for c in train_ds.classes if c not in cfg["verified_class_mapping"]
    ]
    if missing_from_mapping or len(train_ds.classes) != len(verified_classes):
        raise ValueError(
            f"Mismatch between processed dataset classes ({len(train_ds.classes)}) "
            f"and verified dataset_config classes ({len(verified_classes)})."
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "config": cfg,
        "class_names": train_ds.classes,
        "class_to_waste_group": cfg["verified_class_mapping"],
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "datasets": {"train": train_ds, "valid": valid_ds, "test": test_ds},
        "loaders": {"train": train_loader, "valid": valid_loader, "test": test_loader},
    }
