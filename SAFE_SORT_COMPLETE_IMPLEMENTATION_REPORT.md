# SAFE-SORT – Complete Implementation, Limitation Resolution & Research Validation Report

**Project Title:** *SAFE-SORT: An Uncertainty-Aware Open-Set Deep Learning Framework for Reliable Biomedical Waste Classification and Intelligent Rejection.*  
**Date:** December 12, 2026  
**Hardware / Runtime:** Python `3.14.7`, PyTorch `2.15.0+cu132`, Torchvision `0.29.2+cu132`, NVIDIA GeForce RTX 2050 (CUDA enabled), MySQL 8.0, Flask, React + Vite 6.4.6.

---

## 1. Executive Summary & Architectural Preservation

All existing SAFE-SORT production assets—including the 41-class EfficientNet-B0 checkpoint (`efficientnet_b0_safesort_v3_expanded.pth`, $T^* = 0.888552$), secondary 37-class MedBin verifier (`efficientnet_b0_medbin_v2_calibrated.pth`), spatial localizer (`medbin_localizer_v3.pth`), MedBin datasets, Indian BMW Rules 2016 engine, React UI, Flask API contracts, and MySQL schemas—were preserved intact with pre-upgrade snapshots archived under `backups/master_upgrade_20261212/` (including SHA-256 verification manifests across all 9 checkpoints).

Rather than tuning thresholds on test data or modifying production weights blindly, we audited data lineage, constructed real held-out biomedical and non-biomedical OOD evaluations, benchmarked deep spatial MC Dropout against head-only MC Dropout on validation data, upgraded multi-signal uncertainty and cost-matrix configurability, synchronized multi-object inspection in the supervisor review UI, removed dead legacy code (`backend/app/ml/inference_service.py`), and executed end-to-end automated and live-stack regression verification.

---

## 2. Phase 1 – Experimental Data Integrity & Leakage Resolution

- **Audit Artifact:** `ml_training/reports/v3/dataset_leakage_report.json`, `clean_dataset_manifest.json`
- **Leakage Discovery:** Intra-split SHA-256 exact duplicate overlap is `0` within V1 (`5,572` train / `719` valid / `743` test) and `0` within V3 (`6,175` train / `1,089` valid / `793` test MedBin / `201` external OAK-D), though same-class perceptual near-duplicates (`dhash <= 2`: `139` valid, `170` test MedBin) and frame source-prefix overlaps exist and are documented. Across model generations, `686 / 793` images in `v3/test_medbin` matched exact SHA-256 hashes from `v1/train` (`603`) or `v1/valid` (`83`), invalidating naive cross-checkpoint comparisons in `v3_three_way_comparison.json`. Only `n = 51` `test_medbin` images were strictly unseen by V1, V2, and V3 simultaneously.
- **Fair Zero-Leakage Comparison (`ml_training/reports/v3/updated_comparison_report.json`):**
  - **Track A (`test_medbin`, $n=793$):** A clean 37-class baseline (`backend/models/v3/clean_37cls_baseline_v3split.pth`, $T^* = 0.8547$) trained strictly on `v3/train` achieved `94.07%` top-1 `[92.21%, 95.51%]` (`ECE = 0.09733` raw), improving to **`97.87%` selective accuracy** (`ECE = 0.05819`) at `88.78%` accept coverage under SAFE-SORT calibration. Untouched 41-class V3 achieved `92.94%` `[90.94%, 94.52%]` (`macro F1 = 0.9224`, `ECE = 0.03420`) with **`97.72%` selective accuracy** at `88.52%` coverage (`97.98%` at `81.34%` coverage when Indian BMW context guards are enabled).
  - **Track A External OAK-D (`test_external`, $n=201$, 7 classes):** V3 achieved **`99.50%` top-1 `[97.24%, 99.91%]`** and **`100.0%` selective accuracy** at `99.0%` coverage.
  - **Track B Strictly Unseen Subset ($n=51$):** Legacy V1 `90.20%`, Legacy V2 `90.20%` closed / `97.78%` selective (`88.24%` coverage), V3 `88.24%` closed / **`100.0%` selective accuracy** (`84.31%` coverage).
  - **Underrepresented Caveat:** `32 / 41` classes have $<30$ test samples in the combined split. `Radioactive_objects` has only `train=16, valid=2, test=2` (F1 `1.0` with wide Wilson 95% CI `[0.3424, 1.0000]`), flagged explicitly as `DATA-LIMITED`.

---

## 3. Phase 2 – Real Open-Set & Unknown Object Evaluation

- **Unseen Biomedical Holdout Protocol (`ml_training/reports/v3/v3_unseen_class_report.json`):**
  - Isolated 36-class model (`experimental_v3_p1_36cls.pth`) evaluated on `907` known vs `167` held-out unseen biomedical samples (`Electronic_thermometer`, `capsule`, `covid_test_case`, `medical_infusion_bag`, `mercury_thermometer`):
  - Known closed accuracy **`96.25%`**, selective accuracy **`98.59%`** (`93.83%` accept coverage).
  - OOD AUROC: **Fused OOD Familiarity `0.9723`** (`FPR@95 = 0.1257`), Reliability $R(x)$ `0.9720`, Cosine k-NN `0.9657`, Energy `0.9621`, MSP `0.9564` (`FPR@95 = 0.1796`), MC MI `0.9554`.
  - Decision Engine intercepted **`90.42%`** of unseen biomedical samples (`100` `REJECT-UNKNOWN`, `51` `HUMAN REVIEW`, `16` false accept).
- **Real COCO `val2017` Non-Biomedical Objects (`ml_training/reports/v3/v3_real_ood_report.json`, `v3_ood_ablation_report.json`):**
  - Collected `valid_ood = 173` and `test_ood = 253` (crops + full scenes) across 14 documented Creative Commons object classes (`cell_phone`, `keyboard`, `mouse`, `laptop`, `remote`, `fork`, `knife`, `spoon`, `cup`, `bowl`, `bottle`, `scissors`, `book`, `toothbrush`), split strictly by `coco_image_id`.
  - Untouched 41-class V3 vs Real COCO Crops (`test_id=994` vs `test_ood_crops=253`):
    - **Fused OOD Familiarity:** **`0.9910` AUROC**, **`0.9663` AUPR-OOD**, **`0.0593` FPR@95**
    - Cosine k-NN: `0.9907` AUROC (`0.0435` FPR@95) | Reliability $R(x)$: `0.9838` | Energy: `0.9792` | MSP: `0.9576` (`0.2530` FPR@95) | MC MI: `0.9560`
  - Decision Engine intercepted **`94.86%`** of non-biomedical crops (`85.77%` direct `REJECT-UNKNOWN`, `9.09%` `HUMAN REVIEW`, `5.14%` FAR; `100%` intercepted on `bottle`, `keyboard`, `remote`, `scissors`, `spoon`, `toothbrush`) and **`95.65%`** of full scenes (`90.91%` direct `REJECT-UNKNOWN`, `4.35%` FAR) while retaining `90.64%` coverage and `97.89%` selective accuracy on known waste.

---

## 4. Phase 3 – Uncertainty Estimation & Calibration Strengthening

- **Implementation Enhancements:** Added `predictive_variance` ($\mathrm{tr}(\mathrm{Cov}) = \sum_c \mathrm{Var}(p_c)$) and `top_class_variance` to `ml_training/ood/mc_dropout.py` and `backend/app/services/uncertainty_service.py` (unified via shared `_summarize_mc_passes` helper) and surfaced `mc_predictive_variance` in `PredictionService` `quality_details`.
- **Head-Only MC vs Experimental Spatial-`Dropout2d` Variant (`uncertainty_ablation_report.json`, `uncertainty_calibration_report.json`, `risk_coverage_report.json`):**
  - On combined held-out test ($n=994$, `62` errors), Production V3 (20-pass head-only `Dropout(0.35)`, batched GPU latency **`2.52 ms`**) outperformed Experimental Spatial-MC (`experimental_v3_spatial_mc.pth`, `Dropout2d(0.15)` in `features[6:8]`, latency **`42.95 ms`** ~17× slower):
    - **Production V3 Misclassification AUROC / AURC:** `-Fused R(x) = 0.9212 / 0.00852`, `MC MI = 0.9122 / 0.01093`, `MC Predictive Variance = 0.9076 / 0.01114`, `1-MSP = 0.9047 / 0.01107`, `Entropy = 0.8970 / 0.01153`.
    - **Experimental Spatial-MC AUROC / AURC:** `MC MI = 0.9061 / 0.01050`, `-Fused R(x) = 0.9139 / 0.00968`; additionally Spatial-MC 20-pass averaging degraded calibration (`MC ECE = 0.06385` vs `0.02988`). Production V3 was therefore retained as primary model.
  - **Temperature Scaling Calibration ($T^* = 0.888552$):** Reduced combined test deterministic ECE from **`0.04807` → `0.02519`** (`-0.02288`) and Brier from `0.09769` → `0.09428`.
  - **MI Threshold Verification (`v3/valid`, $n=1,089$):** Legacy `max_acceptable_mi = 0.25` was empirically inert (`0.0%` validation error catch). Updated `backend/models/v3/calibrated_thresholds_v3.json` cleanly to the validation `p97.5` quantile (**`0.067465`**), increasing error catch to **`33.33%`** valid / **`35.48%`** test while flagging only `1.25%` of correct validation predictions (`97.43%` retention).

---

## 5. Phase 4 & Phase 6 – Intelligent Rejection Engine & Per-Class Reliability

- **Decision Engine Upgrades:** Added runtime-configurable `c_rej` (`HAZARD_REJECTION_COST`) and `cost_matrix` (`HAZARD_COST_MATRIX_JSON`) via `resolve_cost_matrix()` across `decision_engine.py`, `rejection_service.py`, `settings.py`, `PredictionService`, and `operator_routes.py`, plus explicit metadata (`"policy_origin": "Project-defined configurable safety policy (not an official WHO mandate)"`).
- **Rejection Ablations (`rejection_ablation_report.json`, `intelligent_rejection_validation.json`):**
  - Full SAFE-SORT (`c_rej = 2.0` + Indian BMW Context Guard) achieved **`98.01%` known selective accuracy** (`86.12%` coverage), halved hazard-weighted accepted cost (`HWAC = 0.01308` vs `0.02515` default without BMW guard and `0.10765` k-NN only), intercepted **`94.47%`** of COCO OOD crops (`5.53%` FAR vs `15.81%` for MSP-only), and routed `44 / 60` severely degraded/blurry stress samples away from auto-accept (`42 LOW QUALITY`, `2 HUMAN REVIEW`).
- **Per-Class Health (`classwise_metrics.json`, `failure_analysis_report.json`):** `34 / 41` classes achieve `F1 >= 0.85`, `5` moderate (`0.70 <= F1 < 0.85`: `tweezer_metal` 0.72, `bandage` 0.7692, `harris_uni_core_cap` 0.8148, `plastic_medical_bag` 0.8148, `covid_test_case` 0.8205), `0` classes `< 0.70`, and `2` data-limited (`< 10` test samples: `Radioactive_objects`, `needle`).

---

## 6. Phase 5 – Domain Shift & Multi-Object Pipeline Analysis

- **Preprocessing Ablation (`preprocessing_ablation_report.json`, `domain_shift_report.json`):**
  - Benchmarking `USE_ROBUST_FOREGROUND_PREPROCESSING = False vs True` proved **`False` is superior for production**: GrabCut normalization degraded clean valid accuracy (`96.0%` → `89.2%`), degraded OAK-D external accuracy (`98.51%` → `77.11%`), raised inference latency `5.2x` (`52.75 ms` → `272.69 ms`), and increased COCO non-biomedical scene false acceptance (`3.75%` → `8.75%`). Therefore `.env` retains `USE_ROBUST_FOREGROUND_PREPROCESSING=false`.
- **Limitation Honestly Confirmed:** Whole-image classification without localization on synthetic uncropped tabletop scenes dropped to `5.0%` top-1 (`16.88%` with GrabCut). Integrating `MedBinSpatialLocalizer` (`multi_object_detection_report.json`) achieved `52.56%` GT box recall (`IoU >= 0.35`, mean `3.42` boxes/scene, crop match `23.58%`) on synthetic separated/overlapping multi-object composites while keeping real COCO full-scene crop false accepts low at **`4 / 99`** boxes (`75 REJECT-UNKNOWN`, `18 HUMAN REVIEW`, `2 LOW QUALITY`). Collecting real annotated multi-object clinical tabletop photographs remains an essential future improvement for detector training.

---

## 7. Phase 7, 8 & 9 – Full-Stack Completion & End-to-End Verification

- **Frontend Multi-Object Synchronization:** Extracted shared `frontend/src/components/clinical/BoundingBoxOverlay.jsx` (reused by `PredictionResultPage.jsx`) and upgraded `frontend/src/pages/supervisor/SupervisorReviewDetailPage.jsx` with clickable bounding-box overlays, per-object Grad-CAM/crop inspection, and `MultiObjectResultsPanel`.
- **Dead Code Removal & DB Integrity:** Removed unused `backend/app/ml/inference_service.py` (verified 0 imports across codebase, preserved in backup). Live MySQL 8.0 (`database_integrity_report.json`) confirmed all 7 tables intact (`users=8`, `predictions=44`, `prediction_objects=15`, `reviews=12`, `activity_logs=135`, `model_metadata=1`) and `34` registered API routes (`api_integration_report.json`).
- **RTX 2050 Telemetry (`final_research_validation_report.json`):** Peak VRAM `90.4 MB`; classifier + 20-pass MC + GPU k-NN `27.59 ms` mean (`28.94 ms` p95); `MedBinSpatialLocalizer` `26.47 ms` mean (`27.92 ms` p95).
- **Verified Post-Edit Test Runs:**
  - `python -m py_compile`: Passed across all backend & `ml_training` Python modules.
  - `backend` `pytest -v tests`: **`35 passed in 63.44s`** (0 failed, 0 skipped), including 4 new decision-matrix / configurable cost-matrix / upload validation tests in `backend/tests/test_phase4_decision_matrix.py`.
  - `frontend`: `npm run build` (**`9.83s`**, 2,125 modules) and `node --test tests/frontend_smoke.test.mjs` (**`5 passed in 188.81ms`**).
  - **Live Stack E2E Probe (`MySQL 8.0 + Flask + Vite dev`):** `/api/health` (`200`, MySQL connected), `/api/model/status` (`200`, 41 classes), auth (`201/200`), single syringe (`201`, Grad-CAM `200`), COCO phone OOD (`201`, `REJECT-UNKNOWN`, withheld class `null`), multi-object scene (`201`, 2 objects `["ACCEPT", "HUMAN REVIEW"]`, supervisor object crop `200`), review escalation & submission (`200`), operator history (`200`), and Vite dev (`200`).

---

## 8. Key Files Modified or Added

- **Backend & Tests:** `backend/app/services/uncertainty_service.py`, `backend/app/ml/decision_engine.py`, `backend/app/services/rejection_service.py`, `backend/config/settings.py`, `backend/app/services/prediction_service.py`, `backend/app/routes/operator_routes.py`, `backend/models/v3/calibrated_thresholds_v3.json`, `backend/tests/test_phase4_decision_matrix.py` (new); removed unused `backend/app/ml/inference_service.py`.
- **Frontend:** `frontend/src/components/clinical/BoundingBoxOverlay.jsx` (new), `frontend/src/components/clinical/index.js`, `frontend/src/pages/operator/PredictionResultPage.jsx`, `frontend/src/pages/supervisor/SupervisorReviewDetailPage.jsx`.
- **Research Validation & Reports (`ml_training/`):** `ood/mc_dropout.py`, `fetch_real_ood_dataset.py`, `phase1_data_integrity.py`, `phase2_real_openset.py`, `phase3_uncertainty_validation.py`, `phase4_rejection_validation.py`, `phase5_domain_shift.py`, `phase6_classification_reliability.py`, `phase7_system_reports.py`, `phase8_final_research_validation.py`, plus all generated JSONs and charts under `ml_training/reports/v3/`.

---

## 9. Remaining Honest Limitations & Future Work

1. **Extreme Class Imbalance (`Radioactive_objects`, `needle`):** `Radioactive_objects` has only 2 test samples (`needle` has 9), producing wide binomial confidence intervals despite `100%` observed test recall.
2. **Real Clinical Tabletop / Cluttered Camera Data:** While `test_external` OAK-D (`99.50%`) and COCO OOD (`94.86%` intercepted) validate real photographs cleanly, `MedBinSpatialLocalizer` (`52.56%` IoU>=0.35 on synthetic composites) was trained on polygon-masked MedBin scenes; acquiring annotated in-situ hospital tray images would close the multi-object tabletop domain gap (`5.0%` uncropped composite baseline).
3. **ResNet-50 Backbone Comparison Not Run:** Local cache holds EfficientNet-B0 weights (`efficientnet_b0_rwightman-7f5810bc.pth`); comparative ResNet-50 benchmarking remains optional future work.

---

## 10. Exact Run Commands

```powershell
# Terminal 1 – Backend (Global Python + MySQL 8.0)
cd "I:\Safe Sort Project\backend"
python run.py

# Terminal 2 – Frontend (React + Vite)
cd "I:\Safe Sort Project\frontend"
npm run dev
```
