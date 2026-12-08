# SAFE-SORT: Complete Project Audit, Engineering Upgrade, CUDA Optimization & Verification Report

**Workspace:** `i:\Safe Sort Project`  
**Audit & Upgrade Date:** 2026-12-08  
**Baseline Backup Snapshot:** `backups/pre_audit_upgrade_20261208/` (`database_schema.sql`, `database_row_counts.json`, `checkpoint_sha256_manifest.json`)  
**Git Baseline Commit:** `f225ab9` (`chore: baseline pre-audit SAFE-SORT state with updated gitignore`)  
**Primary Preserved Model Weights (Bit-for-Bit Unchanged):**
- `backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth` — SHA-256: `E5FB1539C720AD33D5F18DD91FE05744B64DD57FE2AC7E600D879D4DF7F258BE`
- `backend/models/efficientnet_b0_medbin.pth` — SHA-256: `3236E46BAF13847F7C61000C6738D54A4E974E7E8B25F34A25D1DC1F6B29E476`

---

## 1. Executive Status Matrix (Deliverable Classifications)

| Component / Deliverable | Status | Verified Summary |
| :--- | :---: | :--- |
| **Backup, SHA-256 Integrity & Git Init** | **VERIFIED** | Full backup created (`backups/pre_audit_upgrade_20261208/`), MySQL `safe_sort` schema dumped, all `6` `.pth` SHA-256 hashes verified unchanged, Git initialized and committed cleanly (`f225ab9`). |
| **Rollback Config Flags (`settings.py`)** | **FIXED & VERIFIED** | Added `USE_ROBUST_FOREGROUND_PREPROCESSING`, `USE_FOREGROUND_AWARE_QUALITY`, `USE_CALIBRATED_THRESHOLDS`, and `USE_GPU_KNN_AND_BATCHED_MC`. `TestingConfig` isolates unit tests with behavioral flags `False`; `backend/.env` enables validated upgrades in live app runtime. |
| **GPU/CUDA Primary Acceleration (`RTX 2050`)** | **FIXED & VERIFIED** | Eliminated 3x redundant backbone passes, moved `5,572 x 1,280` k-NN & Mahalanobis tensors to CUDA cache, vectorized 20-pass MC Dropout on GPU (`BatchNorm2d` locked in `.eval()`). **`3.60x` single-image speedup** (`369.34 ms -> 102.55 ms`), **`4.35x` batch-64 speedup** (`20.26s -> 4.66s`). See [GPU_DIAGNOSTIC.md](file:///i:/Safe%20Sort%20Project/GPU_DIAGNOSTIC.md). |
| **Real-World Input Preprocessing (`USE_ROBUST_FOREGROUND_PREPROCESSING`)** | **PARTIALLY FIXED** | Added CUDA multi-scale EfficientNet spatial attention + CIE-Lab rim/shadow contrast + edge/needle-preserving GrabCut + perimeter/uncertainty fallback. Lifted synthetic composite `test` top-1 **`31.76% -> 71.60%`**, `ACCEPT` **`1.48% -> 47.11%`** (`97.14%` selective accuracy). Still trails clean studio masks (`91.79%`) on thin dark needles/cloth blends; real hospital camera validation awaits user photos. |
| **Joint Validation Threshold Calibration (`USE_CALIBRATED_THRESHOLDS`)** | **FIXED & VERIFIED** | Fitted strictly on `processed_dataset/valid` (`n=719`) without touching `test` (`n=743`) or `DEFAULT_COST_MATRIX` (`c_rej=2.0`). Cut false `REJECT-UNKNOWN` on clean `test` crops **`3.50% -> 1.35%`** (cut `syringe` false unknown rejection **`21.21% -> 3.03%`**), lifted `ACCEPT` **`79.95% -> 81.16%`**, kept synthetic far-OOD **`0.0%` false `ACCEPT`**. |
| **Frontend / Backend / DB Integration** | **FIXED & VERIFIED** | Fixed live `Model Unavailable` root cause (local Flask `:5000` & Vite `:5173` servers stopped + `CORS_ORIGINS` broadened to allow `localhost:5173` & `127.0.0.1:5173` + `OperatorUploadPage.jsx` surfaces network errors), fixed `laplacian_var` sharpness key mismatch, fixed `Withheld (Manual Review)` table labeling across 7 React pages, fixed `AdminDashboardPage.jsx` KPI fallback, added 0-byte upload validation (`400`), passed **`20/20` backend `pytest`** & **`5/5` frontend smoke tests** & **Vite production build (`2,123` modules)**. |
| **Real Clinical Camera / `debug_known` & `debug_unknown` Evaluation** | **NOT TESTED** | `data/debug_known/` & `data/debug_unknown/` pipeline built (`ml_training/evaluate_controlled_debug.py`) and explicitly reports `NOT TESTED` because both directories contain `0` user photographs. Unknown protection is verified on synthetic OOD (`150`), real Protocol `P1` (`795` held-out unseen MedBin classes), and `29` raw scenes. |
| **Underrepresented Classes (`<30` Test Samples)** | **REQUIRES MORE DATA** | `27` of `37` MedBin test classes have `<30` samples (`DATA-LIMITED`), notably `Radioactive_objects` (`4` test crops, Wilson 95% CI `[51.0%, 100.0%]`). |
| **Retraining / Merging Fine-Grained Classes / Altering Hazard Matrix** | **REQUIRES MY APPROVAL** | Preserved existing weights and `DEFAULT_COST_MATRIX` unchanged per policy. Retraining (`processed_dataset_v2` `94.20%` weights or domain-augmented background training) and hazard policy edits await explicit approval. |

---

## 2. Full Project Audit & Internal Dependency Map

### Verified Working Architecture
- **Frontend (`frontend/src/`):** React 18 + Vite 6 (`2,123` compiled modules), Axios JWT client (`api.js`), role-protected views (`Admin`, `Operator`, `Supervisor`), upload dropzone, inspection report with Recharts top-3 chart, Grad-CAM image viewer, review queue, and CSV exports.
- **Backend (`backend/app/`):** Flask 3.1.3 REST API mounted at `/api` (`auth`, `operator`, `reviewer`, `admin`, `system` blueprints), SQLAlchemy + PyMySQL connected to `MySQL 8.0` (`safe_sort`: `users=7`, `predictions=28`, `reviews=7`, `activity_logs=88`, `dataset_metadata=1`, `model_metadata=1`).
- **ML Inference (`PredictionService`):** EfficientNet-B0 (`37` classes, `T* = 0.978477`), `5,572 x 1,280` `float16` feature bank (`k=5`), `N=20` BatchNorm-eval MC Dropout, Energy `s_E = logsumexp(logits)`, Grad-CAM from `model.features[-1]`, and `5x5` WHO hazard cost matrix (`c_rej = 2.0`).

### Audit Bugs, Duplicates & Bottlenecks Found
1. **Duplicate / Unused Inference Module:** `SafeSortInferenceService` in `backend/app/ml/inference_service.py` duplicates inference logic with older CPU loops and is unreferenced anywhere in REST routes (kept intact for safety, unused at runtime). Similarly `ml_training/inference.py` is standalone CLI smoke utility only.
2. **Domain Shift Collapse on Uncropped Real Photos:** `generate_crops.py` trained/validated on polygon-masked crops over flat RGB `(124, 116, 104)`. Legacy `normalize_clinical_foreground()` only activated on uniform studio borders (`>= 65%` frame match), leaving textured tables/cloths/trays uncropped (`top1` collapsed `91.92% -> 31.76%`, `ACCEPT` collapsed `79.95% -> 1.48%`).
3. **3x Redundant GPU Forward Passes + CPU Gallery k-NN:** Previously `PredictionService` called `model.features()` 3 separate times before Grad-CAM, cast `[5572, 1280]` from `float16` to `float32` on **CPU NumPy** every request, and ran a 20-step Python loop for MC Dropout.
4. **Dead `MI > 0.25` Threshold & `s_E + ood_familiarity` Double-Counting:** On `valid` (`n=719`), 98th percentile MI was `0.1289` (`max=0.2376`), so `0.25` never fired (`0/743`). Meanwhile, `ood_familiarity` already embeds `s_E` (`r = 0.825`), so `(ev_energy_low AND ev_fam_breach)` branded borderline known biomedical sharps (e.g. `21.21%` of `syringe`) as `REJECT-UNKNOWN`.
5. **Studio Padding Quality False Positives:** Crisp slender objects padded with flat `#7C7468` (e.g., `Bloody_objects` `433x433`) had whole-image `pixel_std < 8.0` flagged as `"Near-blank"`.
6. **Frontend Field & Display Bugs Found & Fixed:**
   - `PredictionResultPage.jsx` read `quality_details.laplacian_variance` while backend wrote `laplacian_var`.
   - `OperatorHistoryPage`, `OperatorDashboardPage`, `AdminPredictionsPage`, `AdminReviewsPage`, `SupervisorDashboardPage`, `SupervisorPendingPage`, `SupervisorHistoryPage`, `SupervisorReviewDetailPage` rendered `"Rejected (Unknown)"` when `predicted_class === null` even for `HUMAN REVIEW` / `MANUAL REVIEW` rows.
   - `AdminDashboardPage.jsx` used `computed.rejectUnknownCount || stats.rejected_predictions`, falling back improperly when `rejectUnknownCount == 0`.
   - `validators.js` rejected dragged files lacking MIME `file.type` even with valid `.jpg/.png/.webp` extensions.
   - `OperatorUploadPage.jsx` swallowed `/api/model/status` connection errors silently (`modelInfo = null`), displaying `"Model Not Ready"` instead of surfacing the API offline/CORS error; `backend/.env` only whitelisted `http://localhost:5173` (omitting `http://127.0.0.1:5173`).

---

## 3. List of Modified & Created Files

### Modified Application Files
- [backend/config/settings.py](file:///i:/Safe%20Sort%20Project/backend/config/settings.py) — Feature flags (`BaseConfig` default `False` for new behavior, `TestingConfig` isolated `False`), `CALIBRATED_THRESHOLDS_PATH`.
- [backend/.env](file:///i:/Safe%20Sort%20Project/backend/.env) & [backend/.env.example](file:///i:/Safe%20Sort%20Project/backend/.env.example) — Flag configuration & `CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`.
- [.gitignore](file:///i:/Safe%20Sort%20Project/.gitignore) — Excluded `processed_dataset_v2/`, `processed_dataset_p1/`, `backups/`, and `data/debug_*/*` image files.
- [backend/app/ml/preprocessing.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/preprocessing.py) — Added `robust_localize_and_normalize_foreground()` (CUDA spatial attention + Lab contrast + GrabCut + needle preservation + perimeter/separation fallback).
- [backend/app/services/preprocessing_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/preprocessing_service.py) — Routed `use_robust_foreground` flag cleanly.
- [backend/app/services/image_quality_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/image_quality_service.py) — Added foreground-aware `#7C7468` contrast/blur masking (`use_foreground_aware=True`) keeping strict `<16px`/`<32px` protections.
- [backend/app/ml/decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py) & [backend/app/services/rejection_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/rejection_service.py) — Added `use_calibrated_thresholds` mode, calibrated MI (`0.125`), non-double-counted `is_strong_ood`, and `localization_uncertain` fallback guard without altering `DEFAULT_COST_MATRIX` (`c_rej = 2.0`).
- [backend/app/services/feature_ood_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/feature_ood_service.py) — Added `prepare_gpu_feature_bank()` & `compute_feature_space_similarity_gpu()`.
- [backend/app/services/uncertainty_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/uncertainty_service.py) — Added `estimate_mc_uncertainty_from_pooled(..., batched=True)` executing all 20 passes on CUDA in one batched call (`BatchNorm2d` locked in `.eval()`).
- [backend/app/services/prediction_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/prediction_service.py) — Cached GPU bank, consolidated backbone extraction, enforced CUDA placement verification & telemetry logging.
- [backend/app/services/image_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/image_service.py) — Rejected 0-byte empty uploads with explicit `ValueError` (`HTTP 400`).
- [backend/app/routes/operator_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/operator_routes.py) & [backend/app/routes/system_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/system_routes.py) — Wired flags cleanly and exposed `compute_device` & `feature_flags` in `/api/model/status`.
- [frontend/src/utils/analyticsHelpers.js](file:///i:/Safe%20Sort%20Project/frontend/src/utils/analyticsHelpers.js), [validators.js](file:///i:/Safe%20Sort%20Project/frontend/src/utils/validators.js), [OperatorUploadPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/OperatorUploadPage.jsx), [PredictionResultPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/PredictionResultPage.jsx), [OperatorDashboardPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/OperatorDashboardPage.jsx), [OperatorHistoryPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/OperatorHistoryPage.jsx), [AdminDashboardPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/admin/AdminDashboardPage.jsx), [AdminPredictionsPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/admin/AdminPredictionsPage.jsx), [AdminReviewsPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/admin/AdminReviewsPage.jsx), [SupervisorDashboardPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/supervisor/SupervisorDashboardPage.jsx), [SupervisorPendingPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/supervisor/SupervisorPendingPage.jsx), [SupervisorHistoryPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/supervisor/SupervisorHistoryPage.jsx), [SupervisorReviewDetailPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/supervisor/SupervisorReviewDetailPage.jsx), [frontend/tests/frontend_smoke.test.mjs](file:///i:/Safe%20Sort%20Project/frontend/tests/frontend_smoke.test.mjs).

### Newly Added Configs, Scripts, Tests & Reports
- [backend/models/v2/calibrated_thresholds_v2.json](file:///i:/Safe%20Sort%20Project/backend/models/v2/calibrated_thresholds_v2.json)
- [backend/tests/test_flagged_improvements_and_gpu.py](file:///i:/Safe%20Sort%20Project/backend/tests/test_flagged_improvements_and_gpu.py)
- [data/README.md](file:///i:/Safe%20Sort%20Project/data/README.md) (`data/debug_known/.gitkeep`, `data/debug_unknown/.gitkeep`)
- [ml_training/audit_baseline_pipeline.py](file:///i:/Safe%20Sort%20Project/ml_training/audit_baseline_pipeline.py), [tune_valid_pipeline.py](file:///i:/Safe%20Sort%20Project/ml_training/tune_valid_pipeline.py), [verify_valid_calibration.py](file:///i:/Safe%20Sort%20Project/ml_training/verify_valid_calibration.py), [evaluate_after_upgrade.py](file:///i:/Safe%20Sort%20Project/ml_training/evaluate_after_upgrade.py), [evaluate_controlled_debug.py](file:///i:/Safe%20Sort%20Project/ml_training/evaluate_controlled_debug.py), [benchmark_gpu_vs_cpu.py](file:///i:/Safe%20Sort%20Project/ml_training/benchmark_gpu_vs_cpu.py)
- [GPU_DIAGNOSTIC.md](file:///i:/Safe%20Sort%20Project/GPU_DIAGNOSTIC.md), [UPDATED_METHODOLOGY_AND_PAPER_CONSISTENCY.md](file:///i:/Safe%20Sort%20Project/UPDATED_METHODOLOGY_AND_PAPER_CONSISTENCY.md), [SAFE_SORT_FINAL_AUDIT_AND_EVALUATION.md](file:///i:/Safe%20Sort%20Project/SAFE_SORT_FINAL_AUDIT_AND_EVALUATION.md)

---

## 4. Before vs. After Evaluation (`processed_dataset` v1 Split Strictly)

*(Calibration fitted strictly on `processed_dataset/valid` $N=719$; final reporting evaluated on `processed_dataset/test` $N=743$. Synthetic composite simulations are generated in-memory with `seed=42` onto randomized wood desks, hospital cloth drapes, stainless steel clinical trays, speckled counters, and cluttered surfaces — clearly labeled **SYNTHETIC COMPOSITE TESTS, NOT ACTUAL CLINICAL CAMERA VALIDATION**.)*

| Evaluation Benchmark (`N`) | Condition | Top-1 Acc | `ACCEPT` Rate | `HUMAN REVIEW` Rate | `REJECT-UNKNOWN` Rate | Selective Acc | Foreground Crop Activation | Safety-Critical Errors\* | Mean `k-NN` Sim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test` Original Crops (`743`)** | **Before (Flags OFF)** | `91.92%` | `79.95%` (`594`) | `16.55%` (`123`) | `3.50%` (`26`) | `98.15%` | `0.0%` | `3` | `0.7072` |
| **`test` Original Crops (`743`)** | **After (Flags ON)** | `91.79%` | **`81.16%` (`603`)** | `17.50%` (`130`) | **`1.35%` (`10`)** | `97.84%` | `0.0%` | `3` | `0.7072` |
| **`test` Synthetic Composites (`743`)** *(synthetic)* | **Before (Flags OFF)** | `31.76%` | `1.48%` (`11`) | `13.06%` (`97`) | `85.46%` (`635`) | `90.91%` | `61.64%` | `1` | `0.4000` |
| **`test` Synthetic Composites (`743`)** *(synthetic)* | **After (Flags ON)** | **`71.60%`** | **`47.11%` (`350`)** | `30.15%` (`224`) | **`22.75%` (`169`)** | **`97.14%`** | **`95.69%`** | `3` *(out of 350 accepted vs 11)* | **`0.5562`** |
| **Synthetic Far-OOD (`150`)** | **Before (Flags OFF)** | — | `0.00%` (`0`) | `0.67%` (`1`) | `99.33%` (`149`) | — | — | `0` false accept | `0.3365` |
| **Synthetic Far-OOD (`150`)** | **After (Flags ON + Real Quality)** | — | **`0.00%` (`0`)** | `41.33%` (`62`, blur gradients) | `58.67%` (`88`) | — | `27.33%` | **`0` false accept** | `0.3562` |
| **Raw Uncropped Scenes (`29`)** | **Before (`v2` baseline)** | — | `0.00%` (`0`) | `3.45%` (`1`) | `96.55%` (`28`) | — | `0.0%` | `0` | — |
| **Raw Uncropped Scenes (`29`)** | **After (Flags ON)** | — | `13.79%` (`4`) | `20.69%` (`6`) | `65.52%` (`19`) | — | `58.62%` | `0` flagged (`4` `HWAC=0.44`) | `0.4801` |

*\*Safety-Critical Errors Detail (Accepted wrong-class predictions lowering WHO protection tier, zero matrix change):*
- **`test_original_after` (`3/603` accepted):** `plastic_medical_bag` (`Infectious`) -> `drug_packaging` (`Pharmaceutical`, conf `0.786`), `transferpettor_glass` (`Sharps`) -> `tweezer_metal` (`Infectious`, conf `0.916`), `tweezer_metal` (`Infectious`) -> `pill` (`Pharmaceutical`, conf `0.721`). (Identical `3` samples as `test_original_baseline`.)
- **`test_synthetic_composite_after` (`3/350` accepted):** `plastic_medical_bag` (`Infectious`) -> `paperbox` (`General`), `plastic_medical_bag` (`Infectious`) -> `drug_packaging` (`Pharmaceutical`), and `syringe` (`Sharps`) -> `Mask` (`Infectious`) under synthetic clutter. Notice **zero `Radioactive` misclassifications anywhere (`4/4` = `100%`)**.

---

## 5. Per-Gate Rejection & Ablation Analysis (`processed_dataset/test`, `N=743`)

| Gate Condition | Orig Baseline Fire (`Accept` if Removed) | Orig After Fire (`Accept` if Removed) | Composite After Fire (`Accept` if Removed) | Diagnostic Insight |
| :--- | :---: | :---: | :---: | :--- |
| `low_cal_conf` (`<0.70 -> <0.68`) | `13.19%` (`82.23%`) | `12.11%` (`83.98%`) | `43.88%` (`52.49%`) | Primary softmax confidence safety screen; highly correlated with `top2_margin` (`r=0.986`) and `-norm_ent` (`r=-0.966`). |
| `quality_not_suitable` | `9.02%` (`85.33%`) | `9.15%` (`87.21%`) | `3.23%` (`47.78%`) | Fires largely on genuine `<32px` slivers in test crops when `min_side_warn=32` is preserved cleanly. |
| `ev_fam_breach` (`ood_fam`) | `6.73%` (`80.35%`) | `4.31%` (`81.16%`) | `37.42%` (`47.24%`) | Multi-signal OOD gate (`r=0.960` w/ `knn_sim`). |
| `ev_knn_low` (`<0.5302 -> <0.5193`) | `4.44%` (`80.35%`) | `3.23%` (`81.56%`) | `40.38%` (`50.87%`) | Essential feature-geometry anchor separating OOD objects from training manifold (`0.9538` sel_acc drop to `0.9497` if removed on comp). |
| `low_reliability_v2` | `6.46%` (`79.95%`) | `3.90%` (`81.16%`) | `30.55%` (`47.11%`) | `r=0.973` with `ood_fam`; captures combined uncertainty + feature drift cleanly. |
| `low_top2_margin` (`<0.15 -> <0.14`) | `4.44%` (`79.95%`) | `3.90%` (`81.16%`) | `19.65%` (`47.11%`) | Ambiguous pair safeguard (`reagent_tube` vs `cap`, `tweezer` vs `scalpel`). |
| `high_expected_cost` (`>2.0`) | `3.90%` (`79.95%`) | `4.04%` (`81.16%`) | `14.80%` (`47.78%`) | Enforces asymmetric WHO hazard matrix (`Sharps`, `Radioactive`, `Infectious`). |
| `ev_energy_and_mild_conf` | `3.10%` (`79.95%`) | `0.94%` (`81.16%`) | `9.15%` (`47.11%`) | Double-counting removed when `USE_CALIBRATED_THRESHOLDS=True` unless `k-NN` also mismatches. |
| `high_mi` (`0.25 -> 0.125`) | **`0.00%` (dead)** | **`1.62%` (`12` samples)** | **`6.19%` (`46` samples)** | **Fixed:** Validation-calibrated `0.125` activates real MC Dropout epistemic uncertainty gating! |
| `ev_knn_hard` (`<0.444 -> <0.425`) | `0.13%` (`79.95%`) | `0.00%` (`81.16%`) | `9.83%` (`47.11%`) | Eliminated false hard-OOD hits on clean known test items while intercepting far-OOD. |

---

## 6. Complete 37-Class Metrics, Wilson 95% CIs & Data-Limitation Audit (`test`, `N=743`)

Classes with `<30` test samples are flagged **`DATA-LIMITED`**. `Radioactive_objects` has only **`n=4` test samples** (`[51.0%, 100.0%]` wide Wilson interval) — requires more data before reliable statistical class claims.

| Class Name | WHO Group | Test Support | Top-1 Acc (Before -> After) | Orig Accept (Before -> After) | After Accept Wilson 95% CI | Orig `REJECT-UNKNOWN` (B -> A) | Composite Accept (B -> A, Top-1 After) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bloody_objects` | Infectious | 15 (`DATA-LIMITED`) | 86.7% -> 86.7% | 73.3% -> 73.3% | [48.0%, 89.1%] | 0.0% -> 0.0% | 13.3% -> 60.0% (60.0% top1) |
| `Electronic_thermometer` | General | 12 (`DATA-LIMITED`) | 91.7% -> 91.7% | 91.7% -> 91.7% | [64.6%, 98.5%] | 0.0% -> 0.0% | 0.0% -> 50.0% (91.7% top1) |
| `Mask` | Infectious | 25 (`DATA-LIMITED`) | 96.0% -> 96.0% | 84.0% -> 92.0% | [75.0%, 97.8%] | 4.0% -> 0.0% | 0.0% -> 36.0% (68.0% top1) |
| `N95` | Infectious | 24 (`DATA-LIMITED`) | 95.8% -> 95.8% | 95.8% -> 95.8% | [79.8%, 99.3%] | 0.0% -> 0.0% | 0.0% -> 66.7% (91.7% top1) |
| `Oxygen_cylinder` | General | 10 (`DATA-LIMITED`) | 100.0% -> 100.0% | 100.0% -> 100.0% | [72.2%, 100.0%] | 0.0% -> 0.0% | 0.0% -> 70.0% (90.0% top1) |
| **`Radioactive_objects`** | **Radioactive** | **4 (`DATA-LIMITED`)** | 100.0% -> 100.0% | 100.0% -> 100.0% | **[51.0%, 100.0%]** | 0.0% -> 0.0% | 0.0% -> 50.0% (100.0% top1) |
| `bandage` | Infectious | 13 (`DATA-LIMITED`) | 100.0% -> 100.0% | 100.0% -> 61.5% | [35.5%, 82.3%] | 0.0% -> 0.0% | 0.0% -> 53.8% (100.0% top1) |
| `blade` | Sharps | 10 (`DATA-LIMITED`) | 100.0% -> 100.0% | 100.0% -> 100.0% | [72.2%, 100.0%] | 0.0% -> 0.0% | 0.0% -> 40.0% (90.0% top1) |
| `capsule` | Pharmaceutical | 22 (`DATA-LIMITED`) | 100.0% -> 100.0% | 68.2% -> 68.2% | [47.3%, 83.6%] | 0.0% -> 0.0% | 0.0% -> 68.2% (100.0% top1) |
| `cotton_swab` | Infectious | 28 (`DATA-LIMITED`) | 96.4% -> 96.4% | 75.0% -> 89.3% | [72.8%, 96.3%] | 0.0% -> 0.0% | 0.0% -> 21.4% (35.7% top1) |
| `covid_buffer` | Infectious | 14 (`DATA-LIMITED`) | 85.7% -> 85.7% | 71.4% -> 78.6% | [52.4%, 92.4%] | 14.3% -> 7.1% | 0.0% -> 35.7% (64.3% top1) |
| `covid_buffer_box` | General | 12 (`DATA-LIMITED`) | 100.0% -> 100.0% | 100.0% -> 100.0% | [75.8%, 100.0%] | 0.0% -> 0.0% | 8.3% -> 83.3% (100.0% top1) |
| `covid_test_case` | Infectious | 21 (`DATA-LIMITED`) | 95.2% -> 95.2% | 90.5% -> 95.2% | [77.3%, 99.2%] | 0.0% -> 0.0% | 0.0% -> 71.4% (85.7% top1) |
| `drug_packaging` | Pharmaceutical | 34 | 94.1% -> 94.1% | 85.3% -> 88.2% | [73.4%, 95.3%] | 0.0% -> 0.0% | 2.9% -> 58.8% (88.2% top1) |
| `gauze` | Infectious | 13 (`DATA-LIMITED`) | 84.6% -> 84.6% | 69.2% -> 61.5% | [35.5%, 82.3%] | 0.0% -> 0.0% | 0.0% -> 15.4% (38.5% top1) |
| `glass_bottle` | Sharps | 13 (`DATA-LIMITED`) | 100.0% -> 100.0% | 100.0% -> 100.0% | [77.2%, 100.0%] | 0.0% -> 0.0% | 7.7% -> 69.2% (92.3% top1) |
| `harris_uni_core` | Infectious | 14 (`DATA-LIMITED`) | 92.9% -> 92.9% | 92.9% -> 85.7% | [60.1%, 96.0%] | 0.0% -> 0.0% | 0.0% -> 71.4% (92.9% top1) |
| `harris_uni_core_cap` | Infectious | 12 (`DATA-LIMITED`) | 100.0% -> 100.0% | 91.7% -> 91.7% | [64.6%, 98.5%] | 0.0% -> 0.0% | 8.3% -> 58.3% (91.7% top1) |
| `iodine_swab` | Infectious | 10 (`DATA-LIMITED`) | 90.0% -> 90.0% | 60.0% -> 70.0% | [39.7%, 89.2%] | 10.0% -> 0.0% | 0.0% -> 40.0% (60.0% top1) |
| `medical_gloves` | Infectious | 43 | 93.0% -> 93.0% | 81.4% -> 65.1% | [50.2%, 77.6%] | 0.0% -> 0.0% | 2.3% -> 44.2% (72.1% top1) |
| `medical_infusion_bag` | Infectious | 16 (`DATA-LIMITED`) | 87.5% -> 87.5% | 81.2% -> 93.8% | [71.7%, 98.9%] | 6.2% -> 0.0% | 0.0% -> 6.2% (56.2% top1) |
| `mercury_thermometer` | Sharps | 11 (`DATA-LIMITED`) | 90.9% -> 90.9% | 90.9% -> 90.9% | [62.3%, 98.4%] | 0.0% -> 0.0% | 0.0% -> 45.5% (81.8% top1) |
| `needle` | Sharps | 11 (`DATA-LIMITED`) | 63.6% -> 63.6% | 63.6% -> 63.6% | [35.4%, 84.8%] | 9.1% -> 9.1% | 0.0% -> 27.3% (45.5% top1) |
| `paperbox` | General | 41 | 97.6% -> 97.6% | 80.5% -> 80.5% | [66.0%, 89.8%] | 9.8% -> 7.3% | 2.4% -> 48.8% (87.8% top1) |
| `pill` | Pharmaceutical | 44 | 100.0% -> 100.0% | 63.6% -> 63.6% | [48.9%, 76.2%] | 0.0% -> 0.0% | 2.3% -> 68.2% (79.5% top1) |
| `plastic_medical_bag` | Infectious | 31 | 80.7% -> 77.4% | 64.5% -> 67.7% | [50.1%, 81.4%] | 6.5% -> 3.2% | 0.0% -> 35.5% (61.3% top1) |
| `plastic_medical_bottle` | Pharmaceutical | 31 | 93.5% -> 93.5% | 77.4% -> 83.9% | [67.4%, 92.9%] | 0.0% -> 0.0% | 3.2% -> 48.4% (77.4% top1) |
| `reagent_tube` | Infectious | 38 | 97.4% -> 97.4% | 97.4% -> 97.4% | [86.5%, 99.5%] | 0.0% -> 0.0% | 0.0% -> 47.4% (73.7% top1) |
| `reagent_tube_cap` | Infectious | 36 | 97.2% -> 97.2% | 94.4% -> 94.4% | [81.9%, 98.5%] | 0.0% -> 0.0% | 0.0% -> 69.4% (86.1% top1) |
| `scalpel` | Sharps | 11 (`DATA-LIMITED`) | 63.6% -> 63.6% | 54.5% -> 54.5% | [28.0%, 78.7%] | 27.3% -> 18.2% | 0.0% -> 27.3% (45.5% top1) |
| `single_channel_pipette` | Infectious | 14 (`DATA-LIMITED`) | 92.9% -> 92.9% | 100.0% -> 100.0% | [78.5%, 100.0%] | 0.0% -> 0.0% | 0.0% -> 42.9% (71.4% top1) |
| **`syringe`** | **Sharps** | **33** | 87.9% -> 84.9% | 69.7% -> 69.7% | [52.7%, 82.6%] | **21.2% -> 3.0%** | **0.0% -> 21.2% (42.4% top1)** |
| `transferpettor_glass` | Sharps | 14 (`DATA-LIMITED`) | 71.4% -> 71.4% | 28.6% -> 57.1% | [32.6%, 78.6%] | 0.0% -> 0.0% | 0.0% -> 0.0% (7.1% top1) |
| `transferpettor_plastic` | Infectious | 13 (`DATA-LIMITED`) | 92.3% -> 92.3% | 53.8% -> 69.2% | [42.4%, 87.3%] | 0.0% -> 0.0% | 0.0% -> 7.7% (30.8% top1) |
| `tweezer_metal` | Infectious | 14 (`DATA-LIMITED`) | 57.1% -> 57.1% | 71.4% -> 78.6% | [52.4%, 92.4%] | 7.1% -> 7.1% | 0.0% -> 7.1% (21.4% top1) |
| `tweezer_plastic` | Infectious | 20 (`DATA-LIMITED`) | 95.0% -> 95.0% | 75.0% -> 80.0% | [58.4%, 91.9%] | 10.0% -> 0.0% | 0.0% -> 65.0% (80.0% top1) |
| `unguent` | Pharmaceutical | 16 (`DATA-LIMITED`) | 81.2% -> 87.5% | 81.2% -> 81.2% | [57.0%, 93.4%] | 6.2% -> 0.0% | 6.2% -> 56.2% (62.5% top1) |

---

## 7. Open-Set Unknown Evaluation (`controlled_debug_ood_report.json` & Protocol `P1`)

- **`data/debug_known/` & `data/debug_unknown/`:** `NOT TESTED` (`0` user image files currently stored). Run `python ml_training/evaluate_controlled_debug.py` after adding camera photographs.
- **Protocol `P1` Real Unseen Biomedical Waste (`ml_training/reports/v2/p1_openset_report.json`):** Evaluating `795` real held-out MedBin samples from `5` unseen classes (`Electronic_thermometer`, `capsule`, `covid_test_case`, `medical_infusion_bag`, `mercury_thermometer`): `711/795` (`89.43%`) direct `REJECT-UNKNOWN`, `49/795` (`6.16%`) `HUMAN REVIEW` (`95.60%` total interception, `4.40%` false `ACCEPT`).
- **Synthetic Far-OOD (`150` uniform noise, gradient, checkerboard):** `0/150` false `ACCEPT` (`58.67%` `REJECT-UNKNOWN` + `41.33%` `HUMAN REVIEW` quality-first intercept with all flags ON).

---

## 8. Exact Windows Commands to Run the Complete Project

Ensure MySQL 8.0 (`safe_sort`) is running, then launch two terminals (or run via background daemons):

### Terminal 1 — Backend API (`Flask + CUDA RTX 2050 + MySQL`)
```powershell
cd "i:\Safe Sort Project\backend"
python run.py
```
- API URL: `http://127.0.0.1:5000` (`/api/health`, `/api/model/status`, `/api/predictions`)
- One-time / optional verification tests:
```powershell
cd "i:\Safe Sort Project\backend"
python -m pytest -v
```

### Terminal 2 — Frontend UI (`React + Vite`)
```powershell
cd "i:\Safe Sort Project\frontend"
npm run dev
```
- Frontend URL: `http://localhost:5173`
- Frontend smoke tests & build:
```powershell
cd "i:\Safe Sort Project\frontend"
node --test tests/frontend_smoke.test.mjs
npm run build
```

### Offline Benchmark & Diagnostic Scripts (from `i:\Safe Sort Project`)
```powershell
python ml_training/benchmark_gpu_vs_cpu.py
python ml_training/evaluate_controlled_debug.py
python ml_training/audit_baseline_pipeline.py
python ml_training/evaluate_after_upgrade.py
```
