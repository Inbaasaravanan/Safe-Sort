# Model Training, Calibration & Evaluation Guide

## Prerequisites

1. Verify `ml_training/dataset/` (`train/`, `valid/`, `test/`) is present and run:
   ```powershell
   cd "i:\Safe Sort Project"
   python -m ml_training.inspect_dataset
   python -m ml_training.validate_annotations
   python -m ml_training.generate_crops
   python -m ml_training.prepare_classification_dataset
   ```
   This produces `ml_training/dataset_config.json` and the leakage-free segmentation-masked classification splits in `ml_training/processed_dataset/{train,valid,test}/`.

## Training Baseline vs. Improved EfficientNet-B0

- **Baseline EfficientNet-B0:**
  ```powershell
  python -m ml_training.train --mode baseline --stage1-epochs 12 --checkpoint-name efficientnet_b0_baseline.pth
  ```
- **Improved Two-Stage EfficientNet-B0 (Low-Power CPU or CUDA AMP):**
  ```powershell
  python -m ml_training.train --mode improved --cpu-threads 4 --aug-views 1 --stage1-epochs 10 --epochs 2 --unfreeze-from 6 --checkpoint-name efficientnet_b0_medbin.pth
  ```
  - Supports `--resume <checkpoint_path>` to continue Stage 2 fine-tuning from an existing valid checkpoint.
  - Automatically detects CUDA GPUs and caps live batch size (`<= 24`) with AMP FP16 when GPU VRAM is `<= 4.5 GB` (such as RTX 2050 4 GB) to prevent CUDA out-of-memory errors.

## Phase 5 Calibration (Validation Split Only)

Fits Temperature Scaling (`T*`), Energy-based OOD statistics (`s_E(x) = -E(x)`), and MC Dropout (`N=20`, BatchNorm eval) thresholds strictly on validation samples while preserving `efficientnet_b0_medbin.pth` unchanged:
```powershell
python -m ml_training.calibrate_safesort --rho 0.90 --lambda-weight 1.0
```
Outputs `backend/models/efficientnet_b0_medbin_calibrated.pth`, `backend/models/model_config.json`, and `ml_training/reports/calibration_report.json`.

## Upgraded v2 Dataset Cleaning, Multi-Signal OOD & P1 Open-Set Experiments

```powershell
python -m ml_training.prepare_dataset_v2
python -m ml_training.calibrate_v2
python -m ml_training.run_p1_and_benchmarks
python -m ml_training.run_uncertainty_ablation
```
Outputs separated under `ml_training/processed_dataset_v2/`, `ml_training/processed_dataset_p1/`, `backend/models/v2/`, and `ml_training/reports/v2/` while keeping original baselines intact.

## Honest Evaluation & OOD Stress Probe

```powershell
python -m ml_training.evaluate --checkpoint backend\models\efficientnet_b0_medbin_calibrated.pth --report-name evaluation_report_safesort.json
python -m ml_training.probe_ood
```

## Sync Trained Artifacts into MySQL

```powershell
cd "i:\Safe Sort Project\backend"
python -m flask --app run.py sync-ml-metadata --eval-report ..\ml_training\reports\evaluation_report_safesort.json
```
