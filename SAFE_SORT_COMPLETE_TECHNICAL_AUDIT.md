# SAFE-SORT: Complete Technical Audit & Research Evaluation Report

**Project Title:** SAFE-SORT: An Uncertainty-Aware Open-Set Deep Learning Framework for Reliable Biomedical Waste Classification and Intelligent Rejection  
**Workspace Root:** [i:/Safe Sort Project](file:///i:/Safe%20Sort%20Project)  
**Audit Mode:** Strictly Read-Only Verification (No source code, dataset files, or trained checkpoints were modified or retrained)  
**Verified Primary Checkpoint Integrity (`efficientnet_b0_medbin.pth` SHA-256):** `3236E46BAF13847F7C61000C6738D54A4E974E7E8B25F34A25D1DC1F6B29E476`  
**Calibrated Checkpoint (`efficientnet_b0_medbin_calibrated.pth` SHA-256):** `28548E14438A301AEB5AFDE6538742FBEBA9E2A08F932D1D84B3F394627DE9C2`

---

> [!IMPORTANT]
> **Executive Audit Verdict**
>
> 1. **Closed-Set Classification Accuracy — `VERIFIED`:** Calibrated SAFE-SORT (`EfficientNet-B0`, deterministic single-pass) achieves **`92.06%` (`684/743`)** test accuracy (`90.98%` Macro F1, `95.56%` WHO 5-stream routing accuracy) on the leakage-free `743`-crop held-out MedBin test split — an absolute improvement of **`+1.75` percentage points** (`+1.94%` relative accuracy gain; **`-18.06%`** relative error-rate reduction) over our identically evaluated baseline `EfficientNet-B0` (`90.31%`, `671/743`). Notice that **`92.06%` closed-set accuracy does NOT prove open-set recognition**.
> 2. **Calibration, Epistemic Uncertainty & Selective Acceptance — `VERIFIED` (with caveats):** Validation-fitted Temperature Scaling (`T* = 0.9785`), 20-pass MC Dropout mutual information, and joint `make_decision` gating reduce test ECE (`0.0475 -> 0.0429`) and Brier Score (`0.1279 -> 0.1271`), achieve **`98.28%` (`627/638`) selective accuracy** at `85.87%` coverage, intercept **`81.97%` (`50/61`)** of misclassified in-distribution samples before auto-sorting, and cut accepted Hazard-Weighted Accepted Cost (`HWAC`) by **`87.9%`** (`0.2557 -> 0.0310`). However, stochastic 20-pass MC Dropout slightly reduces raw top-1 accuracy on `743` test crops (`91.79%–91.92%` vs deterministic `92.06%`).
> 3. **Open-Set Recognition & Unknown Waste Rejection — `NEEDS IMPROVEMENT` / `NOT VERIFIED` on Real Unseen Biomedical Waste:** Reliability scoring (`s_E + MI`) achieves `0.8520` AUROC against `150` *synthetic* far-OOD patterns (noise/gradients/checkerboards), but exhibits **`80.0%` FPR@95 TPR**. Worse, in the deployed [decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py#L81), the strict boolean **`AND`** rule (`is_ood and reliability < tau_open`) together with `s_e_threshold = 2.3798` triggers `REJECT-UNKNOWN` on only **`3.33%` (`5/150`)** of synthetic OOD inputs (`145/150` receive `ood_status = IN_DISTRIBUTION`!). Stage-2 uncertainty/confidence rules catch another `135/150` (`REJECT-UNCERTAIN: 76`, `HUMAN REVIEW: 59`), leaving a `6.67%` (`10/150`) synthetic OOD false acceptance rate (`checkerboard`). Held-out unknown-class open-set protocols (`P1`/`P2`) and external real-world unknown datasets (`P3`) were **not evaluated**.
> 4. **Deployment Domain Shift (Crop-Only Classifier vs Full-Scene Uploads) — `NEEDS IMPROVEMENT`:** Because the Flask pipeline resizes uploaded images directly without an object detector/segmenter, feeding the `29` uncropped multi-object MedBin test scene photos into the live decision engine causes `27/29` (`93.10%`) to be rejected/escalated (`mean_conf = 35.49%`, `mean s_E = 1.9046`).
> 5. **Full-Stack Software, MySQL & Automated Tests — `VERIFIED`:** All **`12 / 12`** backend/ML `pytest` tests pass (`0` failed, `0` skipped in `15.82s`), production Vite frontend builds with `0` errors (`801.89 kB` bundle), MySQL `8.0.44` (`safe_sort`) schema and `DatasetMetadata`/`ModelMetadata` are synchronized, and production Flask WSGI routes return expected `200`/`401` responses. Live runtime tables (`users`, `predictions`, `reviews`) currently contain `0` rows awaiting first administrator provisioning (`create_admin.py`).

---

## 1. Phase 1 — Existing vs. Proposed System Comparison

### 1.1 Exact Identification of Baselines and Proposed Framework

To maintain strict scientific rigor, three distinct artefacts must **never** be conflated:

1. **Published Literature System (*MedBin-Net*, Xu et al., *Waste Management*, vol. 200, Art. 114742, Jun. 2025, cited in `SAFE-SORT_Base_Paper.pdf`):**
   - **Task & Output:** End-to-end multi-object detection and instance segmentation (`2.51M` parameters) directly on full-scene `640x640` MedBin photographs (`2,119` images; stated `36` waste categories in the paper, `37` active annotated classes plus unused root container `id=0` in the public Roboflow v7 COCO archive).
   - **Published Detection Metrics:** Precision `0.91`, Recall `0.97`, F1 `0.94`, mAP `0.71`. *These are object-detection/segmentation metrics on the authors' split and are NOT directly comparable to 37-class single-crop image classification accuracy.*
2. **Academic Proposal (`C:\Users\inbaa\Downloads\SAFE-SORT_Base_Paper.pdf`):**
   - **Proposed Architecture:** Dual-backbone benchmark (`EfficientNet-B0` vs `ResNet-50`), temperature scaling, MC Dropout MI, Helmholtz energy OOD (`s_E(x) = -E(x)`), combined reliability `r(x)`, 2-stage hazard-cost routing across 5 WHO waste streams (`Infectious`, `Sharps`, `Pharmaceutical`, `Radioactive`, `General`), and open-set protocols `P1` (near-unknown), `P2` (random unknown class split), and `P3` (far-unknown). Explicitly notes: *"Actual results will be reported after implementation; no performance values are assumed in advance."*
3. **Experimental Baseline vs. Experimental SAFE-SORT Implemented in This Repository:**
   - **Experimental Baseline ([efficientnet_b0_baseline.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_baseline.pth)):** Single-stage `EfficientNet-B0` trained on clean frozen `features[:7]` + classifier/upper blocks with unweighted standard Cross-Entropy, zero augmentation views, `T = 1.0`, no OOD detector, no MC Dropout, and closed-set forced acceptance (`100%` coverage).
   - **Implemented SAFE-SORT ([efficientnet_b0_medbin_calibrated.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_medbin_calibrated.pth)):** Two-stage `EfficientNet-B0` (`Dropout(p=0.35)` + `Linear(1280, 37)`) with smoothed class balancing (`power = 0.5`), label smoothing (`0.05`), augmented Stage-1 feature caching, AdamW + CosineAnnealingLR, post-hoc validation L-BFGS Temperature Scaling (`T* = 0.9785`), 20-pass MC Dropout epistemic uncertainty (BatchNorm frozen in `eval()`), Energy OOD scoring, 4-way hazard-cost rejection engine (`make_decision`), Grad-CAM saliency maps, MySQL-backed Flask REST API, and React 18 role-based web application.

### 1.2 Detailed System Comparison Table

| Dimension | Published MedBin-Net (Xu et al., 2025) | Our Experimental Baseline (`efficientnet_b0_baseline.pth`) | Proposed Design (`SAFE-SORT_Base_Paper.pdf`) | Implemented SAFE-SORT (`i:\Safe Sort Project`) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Core Problem Solved** | Multi-object detection + instance segmentation | Closed-set 37-class isolated-crop classification | Uncertainty-aware open-set waste classification + hazard routing | Isolated-crop 37-class classification + OOD/uncertainty gate + clinical web workflow | `VERIFIED` |
| **Visual Backbone(s)** | Custom lightweight CNN (`2.51M` params) | `EfficientNet-B0` (Stage-1 clean features) | `EfficientNet-B0` **and** `ResNet-50` benchmark | `EfficientNet-B0` only (`ResNet-50` not trained/compared) | `NEEDS IMPROVEMENT` |
| **Scene Localization / Cropping** | Built-in detector/segmenter on raw photos | Offline COCO polygon mask crops ([generate_crops.py](file:///i:/Safe%20Sort%20Project/ml_training/generate_crops.py)) | Ground-truth/cropped waste items (`Processed MedBin`) | Offline COCO masks for train/test; **none in live Flask upload** ([preprocessing.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/preprocessing.py#L23-L34)) | `NEEDS IMPROVEMENT` |
| **Split Hygiene & Leakage** | Public Roboflow split (shares `2` hashes, `92` prefixes train/valid; `test` lacks `11` classes) | Leakage-free source-prefix grouped 80/10/10 (`5,572/719/743`, all `37` classes) | Image-level 80/10/10 split preventing leakage | Leakage-free source-prefix grouped 80/10/10 (`0` shared prefixes/hashes) ([classification_dataset_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/classification_dataset_report.json#L6-L22)) | `VERIFIED` |
| **Imbalance Handling** | Detection loss | Unweighted `CrossEntropyLoss()` | Class-balanced loss / rare-class protection | Smoothed inverse-freq `(max/cnt)^0.5` + Label Smoothing `0.05` ([train.py](file:///i:/Safe%20Sort%20Project/ml_training/train.py#L211-L212)) | `VERIFIED` |
| **Probability Calibration** | None | None (`T = 1.0`, Test ECE `0.0385`) | Validation Temperature Scaling | Validation L-BFGS `T* = 0.9785` (Test ECE `0.0475 -> 0.0429`) ([calibration_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/calibration_report.json#L5-L17)) | `VERIFIED` |
| **Uncertainty Estimation** | None | None | MC Dropout predictive entropy + Mutual Info | `N = 20` MC Dropout passes (`Dropout p=0.35`, BN eval) ([mc_dropout.py](file:///i:/Safe%20Sort%20Project/ml_training/ood/mc_dropout.py#L20-L70)) | `VERIFIED` |
| **Open-Set OOD Method** | None (closed-set) | None (closed-set) | Energy `s_E(x) = -logsumexp(z)` + `r(x)` + `P1`/`P2`/`P3` testing | Energy `s_E` + `r(x)` + synthetic 150-pattern stress probe (`AUROC 0.8520`, `FPR@95 0.80`; **no `P1/P2/P3`**) ([ood_probe_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/ood_probe_report.json#L1-L22)) | `NEEDS IMPROVEMENT` |
| **Rejection / Escalation Engine** | None | Forces `100%` `ACCEPT` (`HWAC 0.2840`) | 4-outcome risk-cost decision engine | `ACCEPT`, `REJECT-UNKNOWN`, `REJECT-UNCERTAIN`, `HUMAN REVIEW` (`5x5` WHO cost matrix, `HWAC 0.0310`) ([decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py#L13-L134)) | `VERIFIED` |
| **Explainability & Audit Stack** | None | None | Grad-CAM + operator/supervisor audit loop | `features[-1]` Grad-CAM + Flask 3.1 + MySQL 8.0 (`6` tables) + React 18 RBAC UI | `VERIFIED` |

### 1.3 Limitations Addressed vs. Still Unsolved

- **Limitations Genuine Addressed by SAFE-SORT:**
  1. *Dataset cross-split contamination & missing test classes:* Eliminated `2` cross-split duplicate SHA-256 images and `92` shared Roboflow augmentation prefixes between raw `train` and `valid`, and restored all `37/37` classes to validation (`719`) and held-out testing (`743`) (raw `test` only had `29` images and missed `11` classes).
  2. *Silent closed-set errors on ambiguous known items:* Instead of forcing `100%` closed-set labels (`72/743` errors in baseline; `59/743` deterministic errors in improved model), `make_decision` abstains/escalates `14.13%` (`105/743`) of uncertain or boundary test cases, catching **`81.97%` (`50/61`)** of MC-pass misclassifications and raising accepted test precision/accuracy to **`98.28%` (`627/638`)**.
  3. *Hazard-agnostic equal error weighting:* Misclassifying `Sharps -> General` (`cost 10.0`) or `Radioactive -> *` (`cost 10.0`) is explicitly penalized via expected misrouting cost (`c_rej = 2.0`), reducing `HWAC` from `0.2840` (baseline) / `0.2557` (improved closed-set) down to **`0.0310`** on automated `ACCEPT` decisions.
  4. *Clinical auditability gap:* Built full RBAC (`operator`, `supervisor`, `admin`), JWT session revocation (`token_version`), Grad-CAM visualization, human verification queue, and MySQL persistence.

- **Limitations Still NOT Solved (Verified Gaps):**
  1. **No Object Detection / Background Segmentation in Production Inference:** Training/testing used ground-truth polygon masks on neutral gray `(124, 116, 104)` padding. Live backend upload [preprocessing.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/preprocessing.py#L23-L34) performs raw resize only. Testing all `29` raw uncropped test images yields `27/29` (`93.10%`) rejections/escalations and `mean_conf = 35.49%`.
  2. **Stage-1 Energy OOD Failure Mode (`is_ood and reliability < tau_open`):** On `150` synthetic far-OOD inputs, `145/150` (`96.67%`) still produce `s_E >= 2.3798` (`IN_DISTRIBUTION`), resulting in only `3.33%` (`5/150`) `REJECT-UNKNOWN`. `AUROC = 0.8520` masks a **`80.0%` `FPR@95 TPR`**.
  3. **Absence of Realistic Open-Set Validation (`P1`, `P2`, `P3`):** Neither held-out MedBin class splits (`P1` near-OOD, `P2` random unknown subset) nor real non-MedBin natural images (`P3`) were evaluated.
  4. **Missing `ResNet-50` Comparative Benchmark:** Base paper specified comparing `EfficientNet-B0` and `ResNet-50`; only `EfficientNet-B0` exists.
  5. **Stage-2 Fine-Tuning Did Not Improve Validation Best Step:** Examination of [training_history_improved.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/training_history_improved.json#L2-L122) shows Stage 1 Step 8 (`val_acc = 0.90542`, `val_loss = 0.52968`) remained `best_step = 8`; Stage 2 epochs 1–2 scored `0.89847` and `0.89986`, so `best_state` reverted to Stage 1 weights.
  6. **Sequential Video/Burst Frame Similarity Across Splits & Degenerate Small Crops:** `train` vs `test` contains `105` perceptual `dHash <= 2` matches (`73` same-class from same lab-session sequences like `1A-*`, `Fourth-*`), and `crop_manifest.json` contains `188` tiny crops (`< 100 px^2`, min `2 px`).

---

## 2. Phase 2 — Accuracy and Performance Comparison

### 2.1 Fair Experimental Comparison vs. Published Benchmark

All experimental comparisons below use the **exact same `743`-crop held-out test set** ([ml_training/processed_dataset/test](file:///i:/Safe%20Sort%20Project/ml_training/processed_dataset/test)), identical `37` verified class definitions, identical deterministic `224x224` bicubic + ImageNet normalization, and identical `743`-sample evaluation code. Published *MedBin-Net* numbers are listed separately in Section 1.1 because object detection mAP on full scenes is non-comparable to 37-class crop accuracy.

### 2.2 Aggregate Quantitative Comparison (`N = 743` Held-Out Test Crops)

| Metric | Experimental Baseline (`efficientnet_b0_baseline.pth`) | SAFE-SORT Uncalibrated (`T=1.0`, det.) | SAFE-SORT Calibrated (`T*=0.9785`, det.) | SAFE-SORT Production MC (`N=20` passes, `T*`) | Absolute Delta (Det. vs Baseline) | Relative Delta (Det. vs Baseline) | Audit Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Test Accuracy** | `90.3096%` (`671/743`) | `92.0592%` (`684/743`) | **`92.0592%`** (`684/743`) | `91.7900%` (`682/743`)\* | **`+1.7497 pp`** | **`+1.9374%`** | `VERIFIED` |
| **Classification Error Rate** | `9.6904%` (`72/743`) | `7.9408%` (`59/743`) | **`7.9408%`** (`59/743`) | `8.2100%` (`61/743`)\* | **`-1.7497 pp`** | **`-18.0556%`** err cut | `VERIFIED` |
| **Balanced Accuracy / Macro Recall** | `89.2203%` | `90.7537%` | **`90.7537%`** | `90.4976%` | **`+1.5334 pp`** | `+1.7186%` | `VERIFIED` |
| **Macro Precision** | `89.7174%` | `91.7750%` | **`91.7750%`** | `91.5014%` | **`+2.0575 pp`** | `+2.2934%` | `VERIFIED` |
| **Macro F1-Score** | `89.1559%` | `90.9817%` | **`90.9817%`** | `90.7444%` | **`+1.8258 pp`** | `+2.0478%` | `VERIFIED` |
| **Weighted Precision** | `90.7229%` | `92.3753%` | **`92.3753%`** | `92.1356%` | `+1.6525 pp` | `+1.8214%` | `VERIFIED` |
| **Weighted F1-Score** | `90.2848%` | `91.9967%` | **`91.9967%`** | `91.7430%` | `+1.7119 pp` | `+1.8961%` | `VERIFIED` |
| **WHO 5-Stream Routing Acc.** | `94.6164%` (`703/743`) | `95.5585%` (`710/743`) | **`95.5585%`** (`710/743`) | `—` | **`+0.9421 pp`** | `+0.9957%` | `VERIFIED` |
| **Macro OvR ROC-AUC** | **`0.9911`** | `0.9850` | `0.9851` | `0.9853` | `-0.0060` | `-0.6042%` | `VERIFIED` |
| **Weighted OvR ROC-AUC** | **`0.9918`** | `0.9870` | `0.9871` | `0.9872` | `-0.0047` | `-0.4778%` | `VERIFIED` |
| **Macro PR-AUC (AP)** | **`0.9331`** | `0.9318` | `0.9318` | `0.9315` | `-0.0012` | `-0.1327%` | `VERIFIED` |
| **Weighted PR-AUC (AP)** | **`0.9435`** | `0.9414` | `0.9414` | `0.9410` | `-0.0021` | `-0.2221%` | `VERIFIED` |
| **ECE (15 bins)** | **`0.038535`** | `0.047469` | `0.042901` | `0.048557` | `+0.004366` | `+11.33%` | `VERIFIED` |
| **Brier Score** | `0.132978` | `0.127907` | **`0.127068`** | `0.128721` | **`-0.005910`** | **`-4.44%`** | `VERIFIED` |
| **Forced All-Accept HWAC** | `0.283984` | `—` | **`0.255720`** | `0.248991` (forced) / **`0.030956`** (`ACCEPT` only) | **`-0.253028`** (`ACCEPT` vs Base) | **`-89.10%`** | `VERIFIED` |

*\*Note on MC Dropout stochasticity: In [evaluation_report_safesort.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/evaluation_report_safesort.json#L3491-L3493), 20-pass MC mean probabilities gave `0.919246` accuracy; in our independent audit run (`task-759`), `0.917900`. Furthermore, Baseline exhibits marginally higher rank-order ROC-AUC (`0.9911` vs `0.9851`) and lower uncalibrated ECE (`0.0385` vs `0.0475`) because SAFE-SORT used label smoothing (`0.05`) + class-weighting (`0.5`), which boosts hard decision accuracy (`+1.75 pp`), Macro F1 (`+1.83 pp`), and Brier score (`0.1330 -> 0.1271`) at a tiny cost to far-tail probability sharpness.*

### 2.3 Confusion Matrix Analysis (`37x37` Summary & WHO `5x5` Matrix)

- **37x37 Test Confusion Matrices:** Stored verbatim in [evaluation_report_baseline.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/evaluation_report_baseline.json#L13-L1420) (`671` diagonal / `72` off-diagonal) and [evaluation_report_safesort.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/evaluation_report_safesort.json#L1704-L3150) (`684` diagonal / `59` off-diagonal), plus visual plot [confusion_matrix.png](file:///i:/Safe%20Sort%20Project/ml_training/reports/confusion_matrix.png).
- **Top Off-Diagonal Confused Pairs (SAFE-SORT Calibrated Deterministic):**
  - `tweezer_metal` -> `tweezer_plastic` (`2`), `scalpel` (`2`), `pill` (`2`) *[cross-stream Infectious->Sharps & Infectious->Pharmaceutical]*
  - `scalpel` -> `tweezer_metal` (`2`), `transferpettor_glass` -> `tweezer_metal` (`2`), `syringe` -> `harris_uni_core_cap` (`2`) / `covid_buffer` (`2`) *[high-hazard Sharps->Infectious errors before OOD/uncertainty gating]*
  - `needle` -> `paperbox` (`2`, *cost `10.0` per matrix — Sharps into General bin if unrejected*), `Bloody_objects` -> `medical_gloves` (`2`).
- **WHO 5-Stream Aggregated Confusion Matrix (Rows = True Group, Columns = Predicted Group):**

| True \ Pred (`SAFE-SORT` / `Baseline`) | Infectious | Sharps | Pharmaceutical | Radioactive | General | Row Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Infectious** | **402** / 396 | 5 / 11 | 6 / 3 | 0 / 0 | 1 / 4 | `414` |
| **Sharps** | 12 / 10 | **87** / 89 | 2 / 3 | 0 / 0 | 2 / 1 | `103` |
| **Pharmaceutical** | 2 / 6 | 1 / 0 | **144** / 141 | 0 / 0 | 0 / 0 | `147` |
| **Radioactive** | 0 / 0 | 0 / 0 | 0 / 0 | **4** / 4 | 0 / 0 | `4` |
| **General** | 1 / 2 | 1 / 0 | 0 / 0 | 0 / 0 | **73** / 73 | `75` |

*Key Safety Observation:* At forced `100%` coverage, `2` `needle` crops misclassified as `paperbox` (`Sharps -> General`) and `12` `Sharps -> Infectious` confusions still occurred; Section 3 shows how `make_decision` prevents `81.97%` of all model errors from being `ACCEPT`ed.

### 2.4 Per-Class Test Performance Across All 37 Verified MedBin Classes (`N = 743`)

*(In single-label classification, Per-Class Recall equals Per-Class Accuracy.)*

| Class Name | WHO Stream | Support | Baseline Acc (Rec) | Baseline F1 | SAFE-SORT Acc (Rec) | SAFE-SORT Prec | SAFE-SORT F1 | Delta F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Bloody_objects` | Infectious | 15 | 0.8667 | 0.9286 | 0.8000 | 1.0000 | 0.8889 | -0.0397 |
| `Electronic_thermometer` | General | 12 | 0.9167 | 0.9565 | 0.9167 | 1.0000 | 0.9565 | +0.0000 |
| `Mask` | Infectious | 25 | 0.9200 | 0.9200 | **0.9600** | 0.9231 | **0.9412** | +0.0212 |
| `N95` | Infectious | 24 | 0.9583 | 0.9020 | 0.9583 | 0.9200 | **0.9388** | +0.0368 |
| `Oxygen_cylinder` | General | 10 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | **1.0000** | +0.0000 |
| `Radioactive_objects` | Radioactive | 4 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | **1.0000** | +0.0000 |
| `bandage` | Infectious | 13 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | **1.0000** | +0.0000 |
| `blade` | Sharps | 10 | 1.0000 | 0.8696 | **1.0000** | 0.9091 | **0.9524** | +0.0828 |
| `capsule` | Pharmaceutical | 22 | 1.0000 | 0.9565 | 1.0000 | 0.8800 | 0.9362 | -0.0203 |
| `cotton_swab` | Infectious | 28 | 0.9286 | 0.9455 | **0.9643** | 0.9310 | **0.9474** | +0.0019 |
| `covid_buffer` | Infectious | 14 | 0.8571 | 0.8571 | 0.8571 | 0.7500 | 0.8000 | -0.0571 |
| `covid_buffer_box` | General | 12 | 1.0000 | 1.0000 | **1.0000** | 1.0000 | **1.0000** | +0.0000 |
| `covid_test_case` | Infectious | 21 | 0.8571 | 0.9231 | **0.9524** | 1.0000 | **0.9756** | +0.0525 |
| `drug_packaging` | Pharmaceutical | 34 | 0.9118 | 0.8986 | **0.9412** | 0.9143 | **0.9275** | +0.0289 |
| `gauze` | Infectious | 13 | 0.9231 | 0.8889 | 0.8462 | 1.0000 | **0.9167** | +0.0278 |
| `glass_bottle` | Sharps | 13 | 1.0000 | 0.8966 | **1.0000** | 0.9286 | **0.9630** | +0.0664 |
| `harris_uni_core` | Infectious | 14 | 0.9286 | 0.9286 | 0.9286 | 1.0000 | **0.9630** | +0.0344 |
| `harris_uni_core_cap` | Infectious | 12 | 0.9167 | 0.8148 | **1.0000** | 0.7500 | **0.8571** | +0.0423 |
| `iodine_swab` | Infectious | 10 | 0.7000 | 0.7368 | **0.9000** | 0.8182 | **0.8571** | +0.1203 |
| `medical_gloves` | Infectious | 43 | 0.8837 | 0.9048 | **0.9302** | 0.8696 | 0.8989 | -0.0059 |
| `medical_infusion_bag` | Infectious | 16 | 0.8125 | 0.8667 | **0.8750** | 0.9333 | **0.9032** | +0.0365 |
| `mercury_thermometer` | Sharps | 11 | 0.9091 | 0.9524 | 0.9091 | 1.0000 | 0.9524 | +0.0000 |
| `needle` | Sharps | 11 | 0.6364 | 0.7778 | 0.6364 | 0.8750 | 0.7368 | -0.0410 |
| `paperbox` | General | 41 | 0.9756 | 0.9302 | 0.9756 | 0.9302 | **0.9524** | +0.0222 |
| `pill` | Pharmaceutical | 44 | 1.0000 | 1.0000 | 1.0000 | 0.9565 | 0.9778 | -0.0222 |
| `plastic_medical_bag` | Infectious | 31 | 0.8387 | 0.8525 | 0.8065 | 0.9615 | **0.8772** | +0.0247 |
| `plastic_medical_bottle` | Pharmaceutical | 31 | 0.8710 | 0.9000 | **0.9355** | 0.9355 | **0.9355** | +0.0355 |
| `reagent_tube` | Infectious | 38 | 0.9737 | 0.9487 | 0.9737 | 0.9737 | **0.9737** | +0.0250 |
| `reagent_tube_cap` | Infectious | 36 | 0.9722 | 0.9589 | 0.9722 | 0.9722 | **0.9722** | +0.0133 |
| `scalpel` | Sharps | 11 | 0.6364 | 0.6364 | 0.6364 | 0.7000 | **0.6667** | +0.0303 |
| `single_channel_pipette` | Infectious | 14 | 0.9286 | 0.9286 | 0.9286 | 0.9286 | 0.9286 | +0.0000 |
| `syringe` | Sharps | 33 | 0.7879 | 0.8525 | **0.8788** | 0.9667 | **0.9206** | +0.0681 |
| `transferpettor_glass` | Sharps | 14 | 0.8571 | 0.8276 | 0.7143 | 0.9091 | 0.8000 | -0.0276 |
| `transferpettor_plastic` | Infectious | 13 | 0.6923 | 0.6923 | **0.9231** | 0.9231 | **0.9231** | **+0.2308** |
| `tweezer_metal` | Infectious | 14 | 0.7143 | 0.6897 | 0.5714 | 0.5714 | 0.5714 | -0.1183 |
| `tweezer_plastic` | Infectious | 20 | 0.9000 | 0.8780 | **0.9500** | 0.8261 | **0.8837** | +0.0057 |
| `unguent` | Pharmaceutical | 16 | 0.9375 | 0.9677 | 0.9375 | 1.0000 | 0.9677 | +0.0000 |

- **Weakest SAFE-SORT Classes:** `tweezer_metal` (`F1 0.5714`, dropped `-0.1183` from baseline), `scalpel` (`F1 0.6667`), `needle` (`F1 0.7368`), `covid_buffer` (`F1 0.8000`), and `transferpettor_glass` (`F1 0.8000`). Thin silvery metallic/glass profiles share silhouette geometry when padded to squares.
- **Strongest SAFE-SORT Classes (`F1 = 1.0000`):** `Oxygen_cylinder`, `Radioactive_objects` *(note: tiny support `n=4`)*, `bandage`, `covid_buffer_box`. Strongest gains: `transferpettor_plastic` (`+0.2308`), `iodine_swab` (`+0.1203`), `blade` (`+0.0828`), `syringe` (`+0.0681`).

---

## 3. Phase 3 — Open-Set Recognition and Uncertainty Audit

### 3.1 Feature-by-Feature Functional Audit

1. **Temperature Scaling Calibration — `VERIFIED`:** Implemented in [temperature_scaling.py](file:///i:/Safe%20Sort%20Project/ml_training/calibration/temperature_scaling.py#L45-L87), fitted via L-BFGS solely on the `719` validation split (`T* = 0.978477`). Preserves argmax accuracy (`92.06%`) while reducing validation NLL (`0.5357 -> 0.5349`), validation ECE (`0.03947 -> 0.03744`), test ECE (`0.04747 -> 0.04290`), and test Brier (`0.12791 -> 0.12707`).
2. **MC Dropout Uncertainty Estimation — `VERIFIED`:** Implemented identically in offline [mc_dropout.py](file:///i:/Safe%20Sort%20Project/ml_training/ood/mc_dropout.py#L20-L70) and online [uncertainty_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/uncertainty_service.py#L22-L75). Uses `N = 20` forward passes with `Dropout(p=0.35)` active and `BatchNorm2d` locked in `eval()` mode (explicitly tested in `pytest`). Separates ID test MI (`mean = 0.0213`) from synthetic far-OOD MI (`mean = 0.0794`).
3. **Energy-Based OOD Detection — `NEEDS IMPROVEMENT`:** Implemented in [energy_ood.py](file:///i:/Safe%20Sort%20Project/ml_training/ood/energy_ood.py#L5-L64) and [ood_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/ood_service.py#L4-L22) using $s_E(x) = \log\sum_k e^{z_k}$. Because `label_smoothing=0.05` regularizes logit magnitudes and unnormalized `logsumexp` stays moderately high even on random inputs (uniform noise `mean s_E = 4.6228`, gradient `3.4915`, checkerboard `3.2568` vs ID test `4.8013`), energy alone gives `AUROC = 0.7382` and **`FPR@95 = 1.0000` (`100%`)** against `s_e_threshold = 2.3798` (`rho = 0.90`).
4. **Unknown Biomedical Waste Detection — `NOT VERIFIED` (on Real Unknowns) / `NEEDS IMPROVEMENT` (Synthetic Stress Probe):** No real unseen biomedical waste categories (`P1` near-unknown / `P2`) or real external non-medical photos (`P3`) were evaluated. Even on the `150` synthetic patterns (`noise`/`gradient`/`checkerboard`), deployed `decision_engine.py` labels **`145/150` (`96.67%`)** as `IN_DISTRIBUTION` and fires `REJECT-UNKNOWN` on only **`5/150` (`3.33%`)** because line 81 requires **`if is_ood and reliability < tau_open:`** (boolean `AND`!) whereas `probe_ood.py` used `OR` (`38.67%`).
5. **Intelligent Rejection of Unsupported / Unreliable Inputs — `VERIFIED` (Mechanism Active; Relies on Stage-2 Uncertainty):** Although Stage 1 (`REJECT-UNKNOWN`) under-fires on synthetic far-OOD (`3.33%`), Stage-2 rules (`cal_conf < 0.45` or `MI > 0.50` -> `REJECT-UNCERTAIN`, `cal_conf < 0.70` or `expected_cost > 2.0` -> `HUMAN REVIEW`) prevent **`140/150` (`93.33%`)** of synthetic OOD inputs from reaching `ACCEPT`. On real uncropped full-scene MedBin photos (`29` images), `27/29` (`93.10%`) are blocked/escalated (`18 REJECT-UNKNOWN`, `6 REJECT-UNCERTAIN`, `3 HUMAN REVIEW`).
6. **Confidence-Based Acceptance & Selective Accuracy — `VERIFIED`:** On `743` held-out ID test crops, full `make_decision` accepts `638` (`85.87%` coverage) with **`98.28%` (`627/638`) selective accuracy**, cutting errors among accepted items from `61` down to `11` (`81.97%` error interception).

### 3.2 Measured Open-Set, Calibration & Decision Breakdown Metrics

*(Strictly measured on `743` real held-out test crops and `150` synthetic far-OOD stress patterns — no fabricated values.)*

| OOD / Uncertainty Metric | Value Measured | Evaluation Basis & Caveats | Status |
| :--- | :---: | :--- | :--- |
| **OOD AUROC (Reliability `r(x)`)** | **`0.8520`** (`0.851996`) | `743` ID test vs `150` synthetic far-OOD (`ood_probe_report.json`) | `VERIFIED` (Synthetic only) |
| **OOD AUROC (Energy `s_E` only)** | `0.7382` (`0.738223`) | Same `743` ID vs `150` synthetic far-OOD | `NEEDS IMPROVEMENT` |
| **OOD AUPR (Reliability `r(x)`)** | `0.9700` (`0.969962`) | *Positive class = ID (`83.2%` prevalence in `743+150`), inflating PR baseline* | `VERIFIED` |
| **OOD AUPR (Energy `s_E` only)** | `0.9450` (`0.945044`) | Same ID-positive PR encoding | `VERIFIED` |
| **FPR at 95% TPR (Reliability `r(x)`)** | **`0.8000` (`80.0%`)** | `80%` synthetic OOD false positives at `95%` ID recall | `NEEDS IMPROVEMENT` |
| **FPR at 95% TPR (Energy `s_E` only)** | **`1.0000` (`100.0%`)** | Zero threshold separation at `95%` ID TPR | `NEEDS IMPROVEMENT` |
| **Expected Calibration Error (ECE)** | Valid: `0.0395 -> 0.0374` / Test: `0.0475 -> 0.0429` | L-BFGS `T* = 0.9785` (`15` bins); MC-pass test ECE `0.0486` | `VERIFIED` |
| **Brier Score** | Valid: `0.1534 -> 0.1526` / Test: `0.1279 -> 0.1271` | Improved over Baseline test Brier (`0.1330`) | `VERIFIED` |
| **Stage-1 Unknown Detection Rate (`probe_ood.py` OR)** | `38.67%` (`58/150`) | `(r < -2.6868) \| (s_E < 2.3798)` on synthetic OOD | `NEEDS IMPROVEMENT` |
| **Deployed `REJECT-UNKNOWN` Rate (`decision_engine` AND)** | **`3.33%` (`5/150`)** | Strict `s_E < 2.3798 AND r < -2.6868` on synthetic OOD | `NEEDS IMPROVEMENT` |
| **Combined Non-`ACCEPT` Rate on Synthetic OOD** | **`93.33%` (`140/150`)** | `5 REJECT-UNKNOWN` + `76 REJECT-UNCERTAIN` + `59 HUMAN REVIEW` | `VERIFIED` (Stage 2 rescue) |
| **Synthetic OOD False Acceptance Rate (`ACCEPT`)** | **`6.67%` (`10/150`)** | All `10` false accepts occurred on synthetic **checkerboard** patterns (`mean conf 0.5647`, `mean s_E 3.2568`) | `NEEDS IMPROVEMENT` |
| **ID Test Error Interception / Correct Escalation Rate** | **`81.97%` (`50/61`)** | `24 REJECT-UNKNOWN` + `17 REJECT-UNCERTAIN` + `9 HUMAN REVIEW`; only `11` misclassified ID crops accepted | `VERIFIED` |
| **ID `make_decision` Distribution (`N = 743`)** | `ACCEPT: 638 (85.87%)`, `REJECT-UNKNOWN: 49 (6.60%)`, `HUMAN REVIEW: 34 (4.58%)`, `REJECT-UNCERTAIN: 22 (2.96%)` | Operational selective accuracy = **`98.28%` (`627/638`)**, Accepted `HWAC = 0.0310` | `VERIFIED` |
| **Real Unseen Waste OOD (`P1`/`P2`/`P3`)** | `N/A` | No held-out-class or external non-medical benchmark run | `NOT VERIFIED` |

### 3.3 Pattern Breakdown (`150` Synthetic OOD) & Coverage vs. Risk Curve (`743` ID Test)

**Synthetic OOD Pattern Behavior under `make_decision` (`N = 50` per pattern):**
- `Uniform Noise`: `50/50 REJECT-UNCERTAIN` (`0` falsely accepted; `mean_conf = 0.2506`, `mean_s_E = 4.6228`, `mean_MI = 0.0346`)
- `Smooth Gradient`: `36 HUMAN REVIEW`, `14 REJECT-UNCERTAIN` (`0` falsely accepted; `mean_conf = 0.5180`, `mean_s_E = 3.4915`, `mean_MI = 0.0981`)
- `Checkerboard`: `23 HUMAN REVIEW`, `12 REJECT-UNCERTAIN`, `5 REJECT-UNKNOWN`, **`10 ACCEPT` (`20%` FAR on checkerboard!)** (`mean_conf = 0.5647`, `mean_s_E = 3.2568`, `mean_MI = 0.1112`)

**Measured Risk-Coverage Operating Points ([evaluation_report_safesort.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/evaluation_report_safesort.json#L3387-L3495) + `make_decision` audit):**

| Operating Regime | Prediction Coverage | Selective Risk | Selective Accuracy |
| :--- | :---: | :---: | :---: |
| Top `10%` Reliability (`r(x)`) | `9.96%` | `0.00%` | `100.00%` |
| `~52%` Coverage | `52.49%` | `1.03%` | `98.97%` |
| `~71%` Coverage | `71.47%` | `0.94%` | `99.06%` |
| **Deployed `make_decision` `ACCEPT`** | **`85.87%` (`638/743`)** | **`1.72%`** | **`98.28%` (`627/638`)** |
| Stage-1 Reliability Gate (`r >= tau_open`) | `91.52%` (`680/743`) | `3.82%` | `96.18%` |
| `95%` Coverage | `95.15%` | `4.95%` | `95.05%` |
| Unrejected MC Baseline (`100%`) | `100.00%` | `8.08%` | `91.92%` (`92.06%` det.) |

---

## 4. Phase 4 — MedBin Dataset Quality and Quantity Audit

### 4.1 Raw Roboflow Export vs. Cleaned Processed Classification Dataset

1. **Raw Image & Annotation Totals:** `2,119` source `640x640` JPEG images (`2,115` unique SHA-256 files; `4` exact duplicate images inside/across `train`/`valid`) and `7,038` COCO polygon segmentation annotations (`100%` valid polygons; `0` missing/orphan refs).
2. **Cleaned Crop Totals ([crop_generation_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/crop_generation_report.json)):** Skipping the `4` duplicate source images left `2,115` unique source images generating **`7,034` segmentation-masked PNG crops** (`100% segmentation_mask`, `0 bbox_fallback`, `0` skipped annotations).
3. **Train / Validation / Test Counts:**
   - **Original Raw Roboflow Split (Flawed — Not Used Directly):** `train = 1,664 imgs / 5,508 anns` (`37` classes, `2` internal dup hashes), `valid = 426 imgs / 1,311 anns` (`37` classes), `test = 29 imgs / 219 anns` (**missing `11` active classes!**). Also leaked `2` duplicate hashes and `92` shared `*.rf.*` prefixes between `train` and `valid`.
   - **Processed Leakage-Free 80/10/10 Split ([classification_dataset_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/classification_dataset_report.json)):**
     - `train`: **`5,572` crops** (`1,469` unique `source_prefix`, `1,705` unique `source_sha256`, `37/37` classes)
     - `valid`: **`719` crops** (`163` unique `source_prefix`, `206` unique `source_sha256`, `37/37` classes)
     - `test`: **`743` crops** (`154` unique `source_prefix`, `204` unique `source_sha256`, `37/37` classes)
4. **Corrupted or Unreadable Files:** **`0` corrupt raw JPEGs** (`0/2,119`), **`0` corrupt processed PNG crops** (`0/7,034`).
5. **Duplicates & Perceptual Near-Duplicates (Audited Directly on All 7,034 Crops):**
   - **Cross-Split Exact Leakage:** `0` shared `source_prefix`, `0` shared `source_sha256`, `0` shared `crop_sha256` across `train`/`valid`/`test`.
   - **Exact Crop Duplicates Within Splits:** **`14` exact PNG SHA-256 duplicate pairs** exist across the `7,034` crops, all `14` **inside `train`** (`0` cross-split exact crop duplicates).
   - **Cross-Split Perceptual Near-Duplicates (`64-bit dHash`):** `train vs valid` has `31` `dist==0`, `93` `dist<=2` (`64` same-class, `29` diff-class); `train vs test` has `36` `dist==0`, **`105` `dist<=2`** (`73` same-class, `32` diff-class). *Root cause inspection reveals two distinct phenomena:* (a) **same-lab-session sequential frames** with distinct `source_prefix` names (e.g., `test` `scalpel` `1A-14_png` vs `train` `scalpel` `1A-6_png`; `test` `paperbox` `Fourth-15_png` vs `train` `paperbox` `Fourth-28_png`) photographed on the same tabletop surface, and (b) small thin silhouettes (`needle` vs `tweezer_plastic`) padded onto uniform neutral gray canvas collapsing at `8x8` dHash resolution.
6. **Label Anomalies & Suspicious Crops:**
   - **Unused Root Container Category (`id=0`):** Raw COCO JSON contains `38` categories where `id=0` (`MedicalWaste2-ECVu-MedicalWaste2-ECVu-Waste-MedicalWaste2`, `supercategory="none"`) has `0` annotations. Properly excluded, leaving `37` active classes (vs. `36` mentioned in the Xu et al. paper text).
   - **Tiny / Near-Empty Polygon Crops:** Across `7,034` crops (`median mask area = 5,847 px`, `p5 = 336.7 px`), **`188` crops have `mask_pixel_area < 100 px`**, with extreme tiny outliers down to **`2 pixels`** (`drug_packaging` on `1714885630100_jpg`), **`3 pixels`** (`medical_gloves`, `plastic_medical_bottle`, `reagent_tube_cap`), mostly tiny occluded fragments in multi-item trays padded into `16x16` squares.
7. **Severe Class & Stream Imbalance:**
   - **Fine-Grained Imbalance Ratio (`420 / 20 = 21.0x` total; `334 / 13 = 25.7x` in `train`):** `Radioactive_objects` has only **`20` total crops** (`13` train / `3` valid / `4` test), while `medical_gloves` has `420` (`334/43/43`) and `paperbox` has `393` (`313/39/41`). Other low-count critical classes (`< 110` total crops): `needle` (`102`: `82/9/11`), `blade` (`104`: `84/10/10`), `iodine_swab` (`104`), `scalpel` (`104`), `Oxygen_cylinder` (`105`).
   - **WHO 5-Stream Imbalance (`201.9x`):** `Infectious = 4,037` (`57.4%`), `Pharmaceutical = 1,286` (`18.3%`), `Sharps = 957` (`13.6%`), `General = 734` (`10.4%`), `Radioactive = 20` (`0.28%`).

### 4.2 Dataset Sufficiency Verdict & Targeted Collection Plan

- **Sufficiency Verdict — `NEEDS IMPROVEMENT` (Conditional Sufficiency):**
  - *Sufficient* for closed-set academic classification prototyping on isolated pre-masked crops (`92.06%`).
  - *Insufficient* for safe real-world hospital open-set deployment because of `Radioactive_objects` scarcity (`n = 20` across the entire archive -> `n = 4` test crops cannot reliably bound calibration or OOD tail statistics), lab-session burst correlation across splits, tiny occluded fragments, and zero external unseen/non-medical open-set samples.
- **Targeted Data Collection Recommendations (Not Blind Expansion):**
  1. **Radioactive Waste (`Radioactive_objects`):** Expand from `20` to **`>= 150–200`** diverse objects/signage/containers (strictly distinct physical specimens/lighting so validation/test `Radioactive` support exceeds `30+` items).
  2. **Confused Metallic & Thin Sharps (`tweezer_metal` [F1 `0.57`], `scalpel` [F1 `0.67`], `needle` [F1 `0.74`], `transferpettor_glass` [F1 `0.80`]):** Collect macro close-ups, specular glare variations, partially occluded sharps, and clear metallic vs plastic tweezer pairs (`200+` items per class) from *separate* physical hospital scenes (not sequential `1A-*` burst frames).
  3. **Open-Set Unknown & Non-Biomedical Benchmark Set (`>= 500` items):** Curate real out-of-distribution hospital/non-medical waste (alkaline batteries, broken electronics, food packaging, stainless tools not in the 37 classes, stained linens, liquid chemical containers) plus formal **held-out-class `P1`/`P2` splits** to tune `tau_open` and replace synthetic checkerboard/noise proxies.
  4. **Unmasked Real-Background & Multi-Object Detection Augmentation:** Collect/train a lightweight ROI detector (e.g., YOLOv8n/YOLACT) on full-scene images so deployment matches `generate_crops.py`'s isolated object assumption.

---

## 5. Phase 5 — Complete Functional & Full-Stack Testing

### 5.1 Test Execution & Verification Commands Run During This Audit

1. **Complete `pytest` Suite (`backend/.venv/Scripts/python.exe -m pytest -v`):**
   - **Result:** **`12 passed, 0 failed, 0 skipped`** (`15.82s`).
   - `tests/test_auth_and_rbac.py`: `5/5 passed` (`health/model/dataset` endpoints, admin self-reg blocked `403`, supervisor `pending_approval` gating & admin approval, operator cross-user RBAC `403` isolation & `logout` `token_version` revocation, honest `503` when weights absent, forgot/reset password flow).
   - `tests/test_dataset_pipeline.py`: `2/2 passed` (`2,119` images / `7,038` anns / `37` active classes + `id=0` filtered / WHO mapping verified; `7,034` segmentation crops & zero cross-split prefix/SHA-256 leakage verified).
   - `tests/test_ml_and_reviews.py`: `5/5 passed` (`temperature_scaling` argmax preservation & NLL drop, `MC Dropout` keeps `BatchNorm` in `eval()`, `Energy OOD + 4-way make_decision` outcomes, mocked E2E prediction + Grad-CAM + supervisor `corrected` review + admin analytics, and **real calibrated `efficientnet_b0_medbin_calibrated.pth` end-to-end prediction + Grad-CAM on a test `syringe` PNG**).
2. **Production Flask WSGI + MySQL 8.0.44 Live Probe (`create_app("production")`):**
   - `GET /api/health` -> **`200`** (`{"database": "connected", "engine": "mysql", "status": "ok"}`)
   - `GET /api/model/status` -> **`200`** (`model_ready: True`, `model_status: "calibrated_ready"`, `calibration_temperature: 0.978477`, `ood_threshold: -2.68675`, `verified_classes: 37`)
   - `GET /api/dataset/status` -> **`200`** (`dataset_ready: True`, `dataset_status: "verified"`, `processed_dataset_ready: True`, `verified_classes: 37`)
   - Unauthenticated `GET /api/admin/dashboard`, `POST /api/predictions`, `GET /api/reviewer/pending` -> **`401`** (`Authentication credentials were not provided.`)
3. **Live MySQL `safe_sort` Inspection:**
   - Synchronized Metadata Verified: `DatasetMetadata(id=1, verified, 37 classes)`, `ModelMetadata(id=1, calibrated_ready, T*=0.978477, tau_open=-2.68675)`.
   - Operational Tables Currently Empty: **`Users: 0 | Predictions: 0 | Reviews: 0 | ActivityLogs: 0`** *(runtime E2E prediction/review/analytics workflows passed in isolated `pytest` SQLite temp DB; production MySQL awaits initial `python create_admin.py` execution and live traffic).* Note also that `ModelMetadata.validation_metrics` in MySQL stores `test_accuracy` (`0.9206`) etc. under the column named `validation_metrics`.
4. **React Frontend Production Build (`npx vite build`):**
   - **Result:** **`2,117` modules transformed and built cleanly in `9.88s`** (`0` syntax/import errors; `index-RMJizfsG.js` `801.89 kB`). Live interactive browser click-through was not re-run during this read-only CLI audit; UI integration was verified via source inspection of Axios services, routes, and components + production build compilation.

### 5.2 Module-Wise Functionality Status Matrix (All 14 Requested Modules)

| # | Module | Implementation Evidence | Functional Check Outcome | Status |
| :---: | :--- | :--- | :--- | :--- |
| 1 | **Image Upload & Validation** | [operator_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/operator_routes.py#L84-L130), [OperatorUploadPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/OperatorUploadPage.jsx) | Tested via `pytest` (`test_real_calibrated_medbin_model_end_to_end_prediction`) & `preprocessing.py` Pillow `verify()` | `VERIFIED` *(assumes pre-cropped single item)* |
| 2 | **Biomedical Waste Classification** | [prediction_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/prediction_service.py#L102-L127) | `92.06%` det. / `91.79%–91.92%` MC test accuracy; `WHO 5-stream 95.56%`; tested E2E in `pytest` | `VERIFIED` *(isolated crops only)* |
| 3 | **Confidence Score Generation** | [calibration_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/calibration_service.py), [PredictionResultPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/PredictionResultPage.jsx#L175-L181) | Persists both `raw_confidence` and `calibrated_confidence` (`T* = 0.9785`); rendered in UI | `VERIFIED` |
| 4 | **Unknown Waste Rejection** | [decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py#L80-L91) | Unit tested, but `is_ood and reliability < tau_open` fires `REJECT-UNKNOWN` on only **`3.33%`** of synthetic OOD (`6.67%` FAR); untested on real unknowns | `NEEDS IMPROVEMENT` |
| 5 | **OOD Detection (`s_E(x)`)** | [ood_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/ood_service.py), [energy_ood.py](file:///i:/Safe%20Sort%20Project/ml_training/ood/energy_ood.py) | Reliability `AUROC 0.8520`, Energy `AUROC 0.7382`, high **`FPR@95 = 0.80` (`1.00` energy-only)** on synthetic OOD | `NEEDS IMPROVEMENT` |
| 6 | **Uncertainty Estimation (MC Dropout)** | [uncertainty_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/uncertainty_service.py) | `N=20` passes w/ BN `eval()`, computes entropy & MI; verified in `pytest` & separates ID/noise | `VERIFIED` |
| 7 | **Prediction History** | [operator_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/operator_routes.py#L73-L81), [OperatorHistoryPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/OperatorHistoryPage.jsx) | Role-scoped query & `403` isolation verified in `pytest`; React table & inspect route verified | `VERIFIED` |
| 8 | **Dashboard Analytics** | [admin_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/admin_routes.py#L287-L327), [AdminAnalyticsPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/admin/AdminAnalyticsPage.jsx) | SQLAlchemy aggregations (`decisions`, `categories`, `reviews`, `roles`) verified in `pytest` + Recharts build | `VERIFIED` |
| 9 | **MySQL Database Synchronization** | [bootstrap_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/bootstrap_service.py), `safe_sort` schema | `MySQL 8.0.44` connected (`SELECT 1`); `DatasetMetadata` & `ModelMetadata` synced; `Users/Predictions/Reviews = 0` in live schema | `VERIFIED` *(runtime rows `0` awaiting setup)* |
| 10 | **Flask Backend APIs** | [auth_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/auth_routes.py), `admin/operator/reviewer/system_routes.py` | Production WSGI routes tested (`200`/`401`), full CRUD/RBAC/error handlers pass `pytest` (`12/12`) | `VERIFIED` |
| 11 | **React Frontend Integration** | [App.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/App.jsx), [api.js](file:///i:/Safe%20Sort%20Project/frontend/src/services/api.js), `vite build` | Production build succeeds (`2,117` modules); UI text note in `AdminDatasetPage.jsx` still says `medbin/` subdir | `VERIFIED` *(browser runtime E2E not re-clicked in CLI audit)* |
| 12 | **Grad-CAM Visualization** | [gradcam.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/gradcam.py), [AuthorizedImage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/components/common/AuthorizedImage.jsx) | Real PNG heatmap generated on `model.features[-1]` and served via authorized binary endpoint (`200`) in `pytest` | `VERIFIED` |
| 13 | **Supervisor Review Workflow** | [reviewer_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/reviewer_routes.py), [SupervisorReviewDetailPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/supervisor/SupervisorReviewDetailPage.jsx) | Auto-queue on `HUMAN REVIEW`, operator escalation, `approved`/`corrected`/`rejected` persistence tested in `pytest` | `VERIFIED` |
| 14 | **Admin Analytics Persistence** | [admin_routes.py](file:///i:/Safe%20Sort%20Project/backend/app/routes/admin_routes.py#L28-L327), [AdminDashboardPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/admin/AdminDashboardPage.jsx) | Tested in `pytest` SQLite E2E (`decision_distribution`, `ActivityLog`); production MySQL awaits initial `admin` + predictions | `VERIFIED` |

---

## 6. Phase 6 — Final Research Evaluation, Limitations & Contributions

### 6.1 Summary of Verified Accuracy, Open-Set, and Software Metrics

- **Closed-Set Improvement:** `90.31%` Baseline -> **`92.06%`** deterministic SAFE-SORT (`+1.75 pp` absolute, `+1.94%` relative, `-18.06%` error reduction), Macro F1 `0.8916 -> 0.9098`, WHO 5-stream accuracy `94.62% -> 95.56%`.
- **Risk-Sensitive Operational Performance (`make_decision`):** **`98.28%` selective accuracy** (`627/638`) at `85.87%` automated acceptance coverage; accepted `HWAC = 0.0310` (`-89.10%` lower clinical hazard cost than baseline `0.2840`); `81.97%` of model errors caught by non-accept pathways.
- **Software Quality:** `12/12` `pytest` tests passing (`0` skipped), production React build error-free, MySQL `8.0.44` synchronized, SHA-256 checkpoint provenance intact.

### 6.2 Recommended Priority Improvements (Before Clinical / Publication Claims)

1. **Critical — Fix Stage-1 OOD Gating & Temperature/Energy Calibration:** Replace `if is_ood and reliability < tau_open:` in [decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py#L81) with an explicit `OR` condition or Mahalanobis/Cosine/k-NN penultimate feature-space OOD score (`features + avgpool`, which avoids `logsumexp` shift under label smoothing), targeting `FPR@95 <= 0.10` instead of `0.80`.
2. **Critical — Run Formal Open-Set Protocols (`P1`, `P2`, `P3`):** Hold out subset(s) of MedBin classes (e.g., 5 unseen classes as `P1`/`P2`) and evaluate against real non-MedBin natural/hospital waste images (`P3`) so OOD metrics (`AUROC`, `FPR@95`, `FAR`) reflect genuine unknown-waste generalization rather than synthetic noise/checkerboards.
3. **High — Add Lightweight Front-End Object Detector / Foreground Localizer in Inference:** Integrate a fast detector/segmenter (e.g., `YOLOv8n-seg` / `Mask` cropper) ahead of [preprocessing_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/preprocessing_service.py) so real multi-item bin photos are cropped onto clean patches matching training distribution.
4. **High — Complete `ResNet-50` Comparative Benchmark & Session-Level Splitting:** Implement and evaluate `ResNet-50` alongside `EfficientNet-B0` on identical splits as promised in `SAFE-SORT_Base_Paper.pdf`, and group sequential tabletop filenames (`1A-*`, `Fourth-*`, `wd-*`) atomically while filtering sub-`100 px^2` mask fragments.
5. **Medium — Targeted Data Augmentation/Collection for Scarce & Weak Classes:** Collect `Radioactive_objects` (`20 -> >=150`), `tweezer_metal`, `scalpel`, and `needle`.
6. **Operational — Live Deployment Housekeeping:** Run `python backend/create_admin.py` to seed the first MySQL `safe_sort` Administrator account, sync runtime demo cases, store true *validation* vs *test* metrics distinctly in `ModelMetadata`, and update `AdminDatasetPage.jsx` UI note (`ml_training/dataset/`).

### 6.3 Genuine Research Contributions & Novelty of SAFE-SORT

Even with the open-set gaps documented transparently above, SAFE-SORT delivers four authentic, verified engineering and research contributions beyond *MedBin-Net* (Xu et al., 2025) and standard closed-set waste classifiers:

1. **Empirical Discovery & Elimination of MedBin Export Contamination:** Identified and fixed undocumented Roboflow export defects (`id=0` empty root class, `2` duplicate hashes + `92` shared augmentation prefixes across `train`/`valid`, and `11` missing classes in raw `test`), establishing a reproducible `37`-class leakage-free benchmark (`7,034` masked crops).
2. **Hazard-Weighted Biomedical Misrouting Cost Formulation:** Mapped all `37` granular MedBin classes to `5` WHO waste groups with explicit asymmetric hazard costs (`Sharps/Radioactive -> General = 10.0`), demonstrating an **`87.9%–89.1%` reduction in expected accepted hazard cost (`0.2557 / 0.2840 -> 0.0310`)**.
3. **Hybrid Uncertainty + Selective Abstention (`98.28%` Accepted Accuracy):** Demonstrated that combining validation-fitted Temperature Scaling, BatchNorm-safe MC Dropout Mutual Information, and 4-way risk escalation intercepts `81.97%` of closed-set errors before bin sorting, cleanly dominating forced `100%`-coverage closed-set models.
4. **End-to-End Auditable Clinical Decision Support Architecture:** Bridged deep uncertainty research into a verifiable production architecture (Grad-CAM explainability, JWT/RBAC isolation, supervisor ground-truth correction persistence, and MySQL analytics) ready for human-in-the-loop hospital validation.
