# MedBin Dataset Setup & Inspection Guide

## Source & License

SAFE-SORT uses the **MedBin-Dataset** (2,119 original images spanning biomedical waste classes in COCO format, CC BY 4.0):
- Roboflow Universe: `https://universe.roboflow.com/uob-ylti8/medbin_dataset`
- Official MedBinNet Repository: `https://github.com/Wayne3918/MedbinNet`

## Local Setup Steps (Windows)

1. Download the **MedBin** dataset in **COCO JSON** format from Roboflow Universe (`uob-ylti8/medbin_dataset`).
2. Extract the archive into:
   ```text
   i:\Safe Sort Project\ml_training\dataset\
   ```
   Verify that `train/_annotations.coco.json` (and `valid/` / `test/`) exist inside that folder.

3. Run the inspection, annotation validation, crop generation, and split scripts:
   ```powershell
   cd "i:\Safe Sort Project"
   python -m ml_training.inspect_dataset
   python -m ml_training.validate_annotations
   python -m ml_training.generate_crops
   python -m ml_training.prepare_classification_dataset
   ```
   This verifies the `37` active classes (`id=0` root container filtered), extracts `7,034` segmentation-masked PNG crops, and builds the leak-free baseline splits under `ml_training/processed_dataset/`.

4. Optionally build the cleaned `v2` (`6,843` crops excluding `< 36px^2` degenerate slivers and `14` duplicates) and Open-Set `P1` splits cleanly without modifying original folders:
   ```powershell
   python -m ml_training.prepare_dataset_v2
   ```
