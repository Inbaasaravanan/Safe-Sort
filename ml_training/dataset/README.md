# MedBin Dataset Setup Guide

Status: **Awaiting dataset inspection (Phase 3)**

The MedBin dataset is NOT pre-bundled inside this repository. Before training or defining the 36 class labels and their five-category mapping:

1. Place the verified MedBin dataset directory inside `ml_training/dataset/medbin/` (or configure `MEDBIN_DATASET_PATH` in `.env`).
2. Run the dataset inspection script (implemented in Phase 3) to verify folder structure, image counts, annotations, and class names.
3. Verify the exact 36 MedBin class labels and their mapping to the five biomedical waste groups before running baseline training.

