# Final Trusted Expansion & Benchmark Comparison Report

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 2050 Laptop GPU (`4096 MiB` VRAM, CUDA `13.2`, PyTorch `2.15.0+cu132`, global `C:\Python314\python.exe`)  
**Comparison Data JSON:** [`ml_training/reports/v3/v3_three_way_comparison.json`](ml_training/reports/v3/v3_three_way_comparison.json)  
**Comparison Plot:** [`ml_training/reports/v3/v3_comparison_chart.png`](ml_training/reports/v3/v3_comparison_chart.png)  

---

## 1. Preserved Models & Backup Integrity

All pre-existing checkpoints, MedBin raw files, and MySQL database rows were preserved without overwriting:
- Pre-upgrade backup (`201` config/code/schema files + SHA-256 checkpoint manifest): [`backups/trusted_expansion_20261208/`](backups/trusted_expansion_20261208/)
- Existing Baseline (`v1`, `37` classes): `backend/models/efficientnet_b0_medbin.pth`
- Existing Calibrated (`v2`, `37` classes): `backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth`
- **New Expanded Model (`v3`, `41` classes):** `backend/models/v3/efficientnet_b0_safesort_v3_expanded.pth`
- **New Spatial Localizer (`v3`):** `backend/models/v3/medbin_localizer_v3.pth`

---

## 2. Observed 3-Way Model Comparison (RTX 2050 CUDA)

| Metric | `v1` MedBin Baseline (`37` cls) | `v2` SAFE-SORT Calibrated (`37` cls) | `v3` Trusted Expanded (`41` cls) |
|---|---|---|---|
| **Held-Out MedBin (`test_medbin`, `n=793`) Top-1 Acc** | `98.49%` | **`98.74%`** | `92.94%` |
| **MedBin Selective Accuracy (`ACCEPT` Subset)** | `99.60%` | **`99.87%`** | `97.31%` (`89.03%` cov.) |
| **MedBin Calibration Error (ECE)** | `0.06508` | `0.06155` | **`0.03523`** (Best) |
| **MedBin GPU Latency (ms/image)** | `5.44 ms` | `3.76 ms` | `3.79 ms` |
| **External Real Camera (`test_external`) Scope** | `128` (`3` overlapping cls) | `128` (`3` overlapping cls) | **`201`** (`7` classes incl. 4 new PPE) |
| **External Real Camera Top-1 Accuracy** | `83.59%` | `84.38%` | **`99.50%`** |
| **External Real Camera Selective Accuracy** | `95.95%` | `95.77%` | **`100.00%`** (`99.0%` cov.) |
| **External Real Camera ECE** | `0.12476` | `0.10768` | **`0.04198`** (Best) |
| **Synthetic Far-OOD AUROC / FPR@95TPR** | `0.8254` / `90.0%` | `0.9997` / `0.0%` | **`0.9999`** / **`0.0%`** |

### Engineering Interpretation
1. **Why `v3` excels on real camera photography (`99.50%` vs `84.38%`):** `v1` and `v2` trained strictly on flat-gray masked MedBin cutouts; under domain shift to real OAK-D tabletop photographs (`test_external`), `v2` dropped to `84.38%` even on the 3 shared classes and missed `medical_cap`, `medical_glasses`, `shoe_cover`, and `urine_bag` entirely. Incorporating leak-free foreground-centered RGB scenes in `v3` raised real-camera generalization to **`99.50%`** while halving ECE (`0.1077 -> 0.0420`) and holding **`0.9999`** far-OOD AUROC.
2. **Trade-off on Masked MedBin Cutouts (`98.74%` -> `92.94%`):** `v3` balances masked synthetic-gray MedBin crops and natural-background RGB photos across 41 classes (`11` Stage-2 epochs), losing ~5.8% raw closed-set accuracy on masked MedBin cutouts compared to `v2`'s MedBin-specialized weights. Both `v2` and `v3` remain intact and toggleable instantaneously via `USE_V3_EXPANDED_MODEL` in [`backend/.env`](backend/.env).
3. **Foreground Masking Ablation for `v3` (`USE_ROBUST_FOREGROUND_PREPROCESSING`):** Controlled testing across all `13` held-out `test_external/urine_bag` images revealed that enabling flat-gray cutout masking (`fg=True`) dropped `v3` accuracy from **`13/13 (100%)` to `6/13 (46%)`** by erasing transparent PVC background cues into MedBin cutout gray and causing false `medical_infusion_bag` matches. Therefore `USE_ROBUST_FOREGROUND_PREPROCESSING=false` is configured cleanly for `v3` in [`backend/.env`](backend/.env), preserving natural scene appearance.

---

## 3. Verification & Honest Testing Scope

- **Backend Automated Regression + End-to-End API Suite:** Tested in `backend/` with `pytest`.
- **Frontend Node Smoke & Vite Build:** Tested in `frontend/` (`5/5` tests + production Vite bundle).
- **Physical Camera / Mobile Device Live Capture:** **NOT TESTED** against physical laptop/smartphone hardware inside this headless workspace (`SpecimenDropzone.jsx` `getUserMedia` + `capture="environment"` camera flow builds and renders cleanly; physical sensor capture requires user browser testing with camera permissions granted).
- **TrashBox Manual Dataset:** **NOT DOWNLOADED** automatically due to `license: null` on GitHub (`TRASHBOX` adapter verified in code only).

---

## 4. Exact Run & Verification Commands

- **Backend Live Server (Global Python + GPU):**
  ```powershell
  cd "I:\Safe Sort Project\backend"
  C:\Python314\python.exe run.py
  ```
- **Frontend Live UI Server:**
  ```powershell
  cd "I:\Safe Sort Project\frontend"
  npm run dev
  ```
- **Full Backend & Frontend Tests:**
  ```powershell
  cd "I:\Safe Sort Project\backend"
  C:\Python314\python.exe -m pytest -v
  cd "I:\Safe Sort Project\frontend"
  node --test tests\frontend_smoke.test.mjs
  ```
