"""Leakage-free Dataset Loader for SAFE-SORT v3 (handles partial-class eval splits cleanly)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml_training.preprocessing.transforms import (
    DEFAULT_INPUT_SIZE,
    get_eval_transforms,
    get_train_transforms,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class FixedTaxonomyImageDataset(Dataset):
    """Loads images under <split_dir>/<class_name>/* using a fixed canonical class order."""

    def __init__(
        self,
        split_dir: Path,
        class_names: list[str],
        transform=None,
        preload_side: int | None = None,
    ):
        self.split_dir = Path(split_dir)
        self.classes = list(class_names)
        self.class_to_idx = {c: idx for idx, c in enumerate(self.classes)}
        self.transform = transform
        self.samples: list[tuple[str, int]] = []
        self.targets: list[int] = []
        self._cached_imgs: list[Image.Image] | None = [] if preload_side else None

        for cls_name in self.classes:
            cls_dir = self.split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            cls_idx = self.class_to_idx[cls_name]
            for fpath in sorted(cls_dir.iterdir()):
                if fpath.is_file() and fpath.suffix.lower() in IMAGE_EXTS:
                    self.samples.append((str(fpath), cls_idx))
                    self.targets.append(cls_idx)
                    if preload_side:
                        with Image.open(fpath) as img:
                            rgb = img.convert("RGB")
                            if max(rgb.size) != preload_side:
                                rgb = rgb.resize((preload_side, preload_side), Image.Resampling.BILINEAR)
                            self._cached_imgs.append(rgb)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        if self._cached_imgs is not None:
            rgb = self._cached_imgs[index]
        else:
            with Image.open(path) as img:
                rgb = img.convert("RGB")
        if self.transform is not None:
            rgb = self.transform(rgb)
        return rgb, target


def compute_balanced_class_weights_v3(
    dataset: FixedTaxonomyImageDataset, device: torch.device, power: float = 0.5
) -> torch.Tensor:
    targets = np.array(dataset.targets, dtype=np.int64)
    counts = np.bincount(targets, minlength=len(dataset.classes)).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    raw = (np.max(counts) / counts) ** power
    weights = raw / np.mean(raw)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def create_v3_dataloaders(
    config_path: str | Path = "ml_training/dataset_config_v3.json",
    batch_size: int = 24,
    input_size: int = DEFAULT_INPUT_SIZE,
    num_workers: int | None = None,
    preload_side: int | None = None,
) -> dict:
    cfg_path = Path(config_path).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not cfg.get("mapping_verified"):
        raise ValueError("dataset_config_v3.json mapping is not verified.")

    root = Path(cfg["processed_dataset_path"])
    class_names = list(cfg["verified_classes"])
    if num_workers is None:
        num_workers = 0 if os.name == "nt" else 2
    pin_memory = torch.cuda.is_available()

    train_ds = FixedTaxonomyImageDataset(
        root / "train", class_names, transform=get_train_transforms(input_size), preload_side=preload_side
    )
    train_eval_ds = FixedTaxonomyImageDataset(
        root / "train", class_names, transform=get_eval_transforms(input_size), preload_side=None
    )
    if preload_side:
        train_eval_ds._cached_imgs = train_ds._cached_imgs
    valid_ds = FixedTaxonomyImageDataset(
        root / "valid", class_names, transform=get_eval_transforms(input_size), preload_side=preload_side
    )
    test_medbin_ds = FixedTaxonomyImageDataset(
        root / "test_medbin", class_names, transform=get_eval_transforms(input_size)
    )
    test_external_ds = FixedTaxonomyImageDataset(
        root / "test_external", class_names, transform=get_eval_transforms(input_size)
    )

    loaders = {
        "train": DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory
        ),
        "train_eval": DataLoader(
            train_eval_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        ),
        "valid": DataLoader(
            valid_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        ),
        "test_medbin": DataLoader(
            test_medbin_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        ),
        "test_external": DataLoader(
            test_external_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory
        ),
    }

    return {
        "config": cfg,
        "class_names": class_names,
        "class_to_waste_group": cfg["verified_class_mapping"],
        "datasets": {
            "train": train_ds,
            "train_eval": train_eval_ds,
            "valid": valid_ds,
            "test_medbin": test_medbin_ds,
            "test_external": test_external_ds,
        },
        "loaders": loaders,
    }
