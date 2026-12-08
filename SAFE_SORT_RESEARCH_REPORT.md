# SAFE-SORT: An Uncertainty-Aware Open-Set Deep Learning Framework for Reliable Biomedical Waste Classification and Intelligent Rejection

**Research & Engineering Technical Report (`v2` Validated Open-Set & Full-Stack Release)**  
**Workspace Root:** [i:/Safe Sort Project](file:///i:/Safe%20Sort%20Project)  
**Primary Preserved Classifier (`92.06%`):** [efficientnet_b0_medbin.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_medbin.pth) (`SHA-256: 3236E46BAF13847F7C61000C6738D54A4E974E7E8B25F34A25D1DC1F6B29E476`)  
**Calibrated `v2` Multi-Signal Production Bundle:** [efficientnet_b0_medbin_v2_calibrated.pth](file:///i:/Safe%20Sort%20Project/backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth) (`SHA-256: E5FB1539C720AD33D5F18DD91FE05744B64DD57FE2AC7E600D879D4DF7F258BE`)  
**Dataset:** MedBin-Dataset (`MedBin_dataset.v7i.coco-segmentation`, `2,119` images, `37` verified active biomedical waste classes mapped to `5` WHO-aligned streams)

> [!CAUTION]
> **Academic & Clinical Safety Disclaimer:** SAFE-SORT is an academic research and full-stack software engineering project. Its asymmetric hazard cost matrix and WHO stream mappings are configurable project safety policies designed for decision-support prototyping — **not** a certified medical device and **not** officially endorsed by the World Health Organization (WHO).

---

## Executive Summary

Closed-set convolutional classifiers always emit a normalized probability distribution across their known classes, silently misrouting novel, damaged, blurry, or out-of-distribution waste into inappropriate hospital bins. On high-hazard items such as sharps or radioactive material routed into general trash, a single silent false acceptance poses severe infection and injury risks.

To resolve these gaps without altering or retraining the verified `92.06%` baseline EfficientNet-B0 classifier ([efficientnet_b0_medbin.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_medbin.pth)), the upgraded **SAFE-SORT `v2`** framework replaces single-signal logit energy gating with a **validation-calibrated multi-signal open-set & epistemic uncertainty architecture** integrated end-to-end into Flask, MySQL 8.0, and React 18:

1. **Fixed Open-Set OOD Failure Mode (`3.33%` -> `100.00%` Synth / `95.60%` Real P1 Interception):** Diagnosed why legacy `v1` Energy-only + strict `AND` gating triggered `REJECT-UNKNOWN` on only `5/150` (`3.33%`) synthetic OOD patterns (`AUROC = 0.8520`, `FPR@95 = 80.0%`). Adding a training-only **1280-d penultimate Cosine `k-NN` feature bank** (`5,572` crops, `k = 5`), validation-fitted **Temperature Scaling** (`T* = 0.978477`), **BatchNorm-safe 20-pass MC Dropout MI**, and **Energy + Entropy fusion** lifts synthetic far-OOD detection to **`150/150` (`100.0%` `REJECT-UNKNOWN`, `0.9987 AUROC`, `0.0% FPR@95`, `0.0%` FAR)**.
2. **Verified on Real Held-Out Biomedical Waste (Protocol `P1`):** Evaluated cleanly by holding out `5` unseen MedBin classes (`795` crops) against `32` known classes (`3,387` train / `452` valid / `499` test). Known closed-set accuracy is `93.39%` (`Macro F1 = 0.9177`, `ECE = 0.0315`). Unknown items trigger **`711/795` (`89.43%`) direct `REJECT-UNKNOWN`** plus **`49/795` (`6.16%`) `MANUAL REVIEW`** — intercepting **`95.60%` of genuinely unseen waste categories** (`4.40%` false acceptance rate) while keeping **`87.98%` known-class coverage at `97.04%` selective accuracy**. Multi-signal OOD familiarity achieves **`0.9740 AUROC` and `12.33% FPR@95`**, strictly outperforming every single signal alone.
3. **Closed-Set & Risk-Sensitive Excellence Preserved & Measured:** On the `743`-crop leakage-free held-out MedBin test split, deterministic calibrated accuracy remains **`92.06%`** (`684/743`, `+1.75 pp` over our `90.31%` baseline; `Macro F1 = 0.9098`, `ROC-AUC = 0.9851`, `PR-AUC = 0.9318`, `ECE = 0.0429`). Under `v2` `make_decision`, automated `ACCEPT` (`635/743`, `85.46%` coverage) reaches **`97.95%` selective accuracy**, intercepts **`78.33%` (`47/60`)** of MC-pass misclassifications, and cuts accepted Hazard-Weighted Accepted Cost (**`HWAC`**) from `0.2840` (baseline) / `0.2490` (forced MC) down to **`0.0310`**. Separately, retraining on cleaned deduplicated [processed_dataset_v2](file:///i:/Safe%20Sort%20Project/ml_training/processed_dataset_v2) reaches **`94.20%` (`0.9420`) test accuracy** (`Macro F1 = 0.9332`, `ECE = 0.0425`, `Brier = 0.0981`).
4. **Image Quality Guard & Uncropped Full-Scene Safety:** Automated resolution, blur (Laplacian variance), dynamic range, and contrast screening prevents tiny (`< 16px`), blank, or blurry images from auto-sorting. On all `29` raw uncropped test photographs in [ml_training/dataset/test](file:///i:/Safe%20Sort%20Project/ml_training/dataset/test), `v2` blocks/escalates **`29/29` (`28 REJECT-UNKNOWN` + `1 MANUAL REVIEW`, `0/29` false auto-accepts)**.
5. **Full-Stack Persistence & Verified Test Suite:** Upgraded `predictions` MySQL 8.0 table (`29` columns), `/api/predictions/<id>/analysis` endpoint, React UI banners, probability charts, and documentation — passing **`16/16` backend `pytest` tests**, **`4/4` frontend Node smoke tests**, error-free **Vite production build** (`2,117` modules), and live **Flask WSGI + MySQL 8.0.44** status checks.

---

## 1. Abstract

Automated hospital waste sorting requires high closed-set accuracy alongside trustworthy uncertainty quantification and out-of-distribution (OOD) rejection so unfamiliar items are never silently placed into unsafe bins. We present **SAFE-SORT (`v2`)**, an end-to-end uncertainty-aware open-set biomedical waste classification and supervisor-in-the-loop software system built on the `37`-class **MedBin** dataset. We audit and remediate structural defects in the public MedBin COCO export (empty container `id=0`, cross-split Roboflow augmentation leakage, `< 36 px^2` mask slivers, and exact duplicates), constructing both a `7,034`-crop zero-leakage baseline split and a cleaned `6,843`-crop `v2` split plus a `32`-known / `5`-unknown real open-set benchmark (**Protocol `P1`**). Furthermore, we prove that label-smoothed classification shifts Helmholtz Energy (`logsumexp(z)`) upward on uniform/OOD inputs, causing naive energy-threshold `AND` logic to miss `96.67%` of synthetic far-OOD samples (`3.33%` `REJECT-UNKNOWN`). By uniting validation Temperature Scaling (`T* = 0.9785`), BatchNorm-locked Monte Carlo Dropout (`20` passes), Energy scoring, Normalized Entropy, and a training-only `1280`-dimensional penultimate **Cosine `k-NN`** reference gallery inside an asymmetric WHO hazard-cost decision policy, SAFE-SORT lifts synthetic OOD `REJECT-UNKNOWN` to **`100.00%`** (`0.9987 AUROC`) and intercepts **`95.60%`** of unseen held-out biomedical waste classes under Protocol `P1` (`0.9740 AUROC`, `12.33% FPR@95`) while achieving **`97.95%` selective accuracy** (`85.46%` coverage) on known waste (`92.06%` closed-set `v1` accuracy; `94.20%` on cleaned `v2`). The system is deployed as a role-based Flask + MySQL 8.0 + React 18 application with Grad-CAM visual explanations and verified end-to-end automated testing.

---

## 2. Introduction & Clinical Safety Motivation

Improper segregation of healthcare waste exposes hospital staff, waste handlers, and the public to needle-stick injuries, pathogen transmission, toxic pharmaceutical leaching, and radiation hazards. While deep learning classifiers can automate triage when test inputs strictly match closed-set training categories, clinical deployment violates the **closed-world assumption** daily:

- **Novel / Unknown Items:** Hospital trays frequently introduce devices, packaging, tools, or personal items absent from the `37` MedBin training classes.
- **Boundary & Visual Ambiguity:** Silver metallic scalpels vs. metal tweezers (`tweezer_metal`), needles vs. plastic forceps, or translucent pipettes share slender silhouettes when isolated.
- **Sensor & Crop Degradation:** Motion blur, near-blank background crops, extreme exposure clipping, or full multi-object tray uploads outside the single-crop training domain.

In safety-critical triage, **uncertainty-aware abstention** (`MANUAL REVIEW`) and **out-of-distribution rejection** (`REJECT-UNKNOWN`) are mandatory first-class outputs weighted by asymmetric hazard severity across the five World Health Organization (`WHO`) healthcare waste groups: **Infectious**, **Sharps**, **Pharmaceutical**, **Radioactive**, and **General**.

---

## 3. Problem Definition, Technical Audit & Root-Cause Diagnosis (`v1` -> `v2`)

A formal technical audit ([SAFE_SORT_COMPLETE_TECHNICAL_AUDIT.md](file:///i:/Safe%20Sort%20Project/SAFE_SORT_COMPLETE_TECHNICAL_AUDIT.md)) revealed six critical scientific and engineering gaps in `v1` that guided the `v2` overhaul:

1. **Stage-1 Energy + `AND` Rejection Collapse (`3.33%` on Synthetic OOD):**
   - With `K = 37` classes and `label_smoothing = 0.05`, flat logits $z_k \approx 0$ yield $s_E(x) = \log\sum_{k=1}^{37} e^0 = \log(37) = 3.6109$.
   - On `v1`, `s_e_threshold = 2.3798` (`mean_s_E = 4.8013` ID vs. `3.2568` checkerboard and `4.6228` uniform noise). Thus `145/150` (`96.67%`) synthetic OOD inputs scored `s_E >= 2.3798` (`IN_DISTRIBUTION`), and `v1` `decision_engine.py`'s `is_ood and reliability < tau_open` triggered `REJECT-UNKNOWN` on only **`5/150` (`3.33%`)** inputs (`6.67%` checkerboard FAR, `80.0%` `FPR@95`).
2. **Absence of Real Unknown-Class Open-Set Benchmarks (`P1`):**
   - `v1` only tested synthetic noise/gradient/checkerboard stress patterns and had no real held-out biomedical waste open-set evaluation.
3. **Public MedBin Export Defects:**
   - Raw `valid` shared `2` duplicate SHA-256 images and `92` Roboflow augmentation filename prefixes with `train`, while raw `test` contained only `29` images and lacked `11` active classes. Even after prefix splitting (`7,034` crops), `188` tiny fragments (`< 100 px^2`, down to `2 px`), `14` exact PNG duplicates inside `train`, and `73` same-class sequential-frame `dHash <= 2` cross-split pairs remained.
4. **No Pre-Classification Image Suitability Screening:**
   - Resizing a `12x12` pixel crop or solid blank patch silently to `224x224` could yield arbitrary predictions.
5. **Crop-Only Training vs. Full-Scene Upload Domain Shift:**
   - Feeding raw `640x640` multi-object photos without localization caused `27/29` (`93.10%`) `v1` escalations/rejections.
6. **UI / Backend Signal Granularity Gap:**
   - Prediction records lacked `top_3_predictions`, `feature_similarity`, `ood_score`, `image_quality_status`, `signal_disagreement`, and a clean `ACCEPT / MANUAL REVIEW / REJECT-UNKNOWN` breakdown view.

---

## 4. Literature Context & System Comparison

| Dimension | Published *MedBin-Net* (Xu et al., *Waste Management*, 2025) | Experimental Baseline (`efficientnet_b0_baseline.pth`) | SAFE-SORT `v1` (`efficientnet_b0_medbin_calibrated.pth`) | **Upgraded SAFE-SORT `v2` (`efficientnet_b0_medbin_v2_calibrated.pth`)** |
| :--- | :--- | :--- | :--- | :--- |
| **Core Task** | Multi-object detection + instance segmentation (`640x640`) | Closed-set `37`-class crop classification | Crop classification + Energy OOD & MC gate | **Open-set crop classification + multi-signal OOD + quality gate + clinical web workflow** |
| **Reported Literature Metrics** | Detection Precision `0.91`, Recall `0.97`, F1 `0.94`, mAP `0.71` *(not comparable to crop accuracy)* | Closed-set Test Acc `90.31%`, Macro F1 `0.8916` | Det Test Acc **`92.06%`**, Macro F1 `0.9098` | Det Test Acc **`92.06%`** (`v1` preserved) / **`94.20%`** (retrained clean `v2` crop model) |
| **Dataset Hygiene & Split** | Public Roboflow split (`2` dup hashes, `92` prefixes shared, `11` classes missing in raw `test`) | Source-prefix grouped (`7,034` crops, `37/37` classes) | Source-prefix grouped (`5,572 / 719 / 743`) | **Both `7,034` (`v1`) & cleaned `6,843` (`v2`, `<36px^2` & dupes removed, cluster+dHash grouped) + `P1` (`32` known / `5` unseen)** |
| **Calibration** | None | None (`T = 1.0`, Test ECE `0.0385`, Brier `0.1330`) | Validation L-BFGS `T* = 0.9785` (Test ECE `0.0429`) | **Validation `T* = 0.9785` (`ECE = 0.0429`, `Brier = 0.1271`, `ROC-AUC = 0.9851`, `PR-AUC = 0.9318`)** |
| **Epistemic Uncertainty** | None | None | `N = 20` MC Dropout (BN in `eval`) | **`N = 20` MC Dropout + Dropout sensitivity sweep (`p = 0.20, 0.35, 0.50`)** |
| **OOD Detection Strategy** | None | None (forced `100% ACCEPT`) | Energy `s_E` + `r(x)` w/ strict `AND` (`3.33%` synth `REJECT-UNKNOWN`, `FPR@95 80%`) | **Penultimate Cosine `k-NN` (`5,572 x 1280`) + Energy `s_E` + Entropy + Checked Mahalanobis Audit (`100%` synth `REJECT-UNKNOWN`, `0.9740 AUROC` on real `P1`)** |
| **Decision Outcomes** | Detections only | `100% ACCEPT` (`HWAC 0.2840`) | 4 outcomes (`98.28%` sel. acc, `HWAC 0.0310`) | **3 UI Tiers (`ACCEPT` / `MANUAL REVIEW` [`HUMAN REVIEW`] / `REJECT-UNKNOWN`) w/ `97.95%` sel. acc, `HWAC 0.0310`, Disagreement Detection & Quality Screening** |
| **Image Quality Screening** | None | Resize only | Pillow decode check only | **Automated resolution (`<16`/`<32 px`), Laplacian blur, contrast std, clipping audit** |
| **Software Verification** | Academic repo | Offline scripts only | `12` pytest + Vite build | **`16` pytest + `4` frontend Node tests + Vite build + MySQL 8.0 (`29`-col schema) + `/analysis` API** |

---

## 5. System Architecture & Decision Workflow

### 5.1 Full-Stack Software & ML Architecture

```mermaid
flowchart LR
    UI["React 18 + Vite UI (Operator / Supervisor / Admin)"] -->|"HTTPS / REST + JWT"| API["Flask 3.1 REST API (Blueprints + RBAC)"]
    API -->|"Validate & Inspect Image"| IQ["Image Quality Audit (Resolution, Blur, Contrast)"]
    IQ -->|"224x224 RGB Tensor"| BB["EfficientNet-B0 Backbone (avgpool 1280-d)"]
    BB -->|"L2-Norm Embedding"| KNN["Cosine k-NN Bank (5,572 x 1280 Train Gallery) + LedoitWolf Audit"]
    BB -->|"20x MC Passes (BN eval)"| MC["MC Dropout & Temp Scaling (T* = 0.9785)"]
    BB -->|"Logits"| EN["Helmholtz Energy s_E = logsumexp(z)"]
    BB -->|"features[-1]"| GC["Grad-CAM Heatmap PNG Generator"]
    IQ --> DEC["Multi-Signal SAFE-SORT Decision Engine"]
    KNN --> DEC
    MC --> DEC
    EN --> DEC
    DEC -->|"WHO 5x5 Hazard Cost Matrix"| OUT["ACCEPT / MANUAL REVIEW / REJECT-UNKNOWN"]
    OUT -->|"SQLAlchemy ORM"| DB[("MySQL 8.0.44 / SQLite safe_sort (29-col predictions, reviews, logs)")]
```

### 5.2 End-to-End Prediction & Human-in-the-Loop Lifecycle

```mermaid
flowchart TD
    U["Operator Uploads Image"] --> V1{"Valid Format & Non-Empty?"}
    V1 -->|"No"| E400["Return HTTP 400 (Never Pollutes History)"]
    V1 -->|"Yes"| QUAL["Assess Image Quality (Width/Height, Laplacian Blur, Std, Clipping)"]
    QUAL --> INF["Extract 1280-d Feature Embedding + Det Logits + 20-Pass MC Probs"]
    INF --> OOD["Compute Cosine k-NN Sim, s_E, Normalized Entropy, MI, Reliability, OOD Score, WHO Cost"]
    OOD --> GATE{"v2 Decision Engine"}
    GATE -->|"Strong OOD Evidence"| REJ["REJECT-UNKNOWN (Predicted Class Hidden, Saved w/ Rejection Reasons)"]
    GATE -->|"Quality Issue / Disagreement / Low Conf / Close Top-2 / High MI or Cost"| REV["MANUAL REVIEW ('HUMAN REVIEW' in DB, Auto-Queued for Supervisor)"]
    GATE -->|"Suitable + Known Features + Low Cost & Uncertainty"| ACC["ACCEPT (High-Confidence Auto-Sorted to WHO Stream)"]
    REV --> SUP["Supervisor Reviews Crop, Top-3 & Grad-CAM -> Approve / Correct / Reject"]
    SUP --> DB2["Persisted Verified Label + Audit Log for Curated Retraining"]
```

### 5.3 Multi-Signal Open-Set Decision Flowchart

```mermaid
flowchart TD
    S["Inputs: knn_sim, s_E, cal_conf, norm_ent, MI, top2_margin, quality_status, expected_cost"] --> C1{"knn_sim < tau_knn_hard OR (evidence_cnt >= 2 AND (knn_low OR fam_breach) AND conf < 0.90)?"}
    C1 -->|"Yes"| R_UNK["REJECT-UNKNOWN (ood_status = OUT_OF_DISTRIBUTION)"]
    C1 -->|"No"| C2{"Unsuitable/Questionable Quality OR Signal Disagreement OR conf < 0.70 OR top2_margin < 0.15 OR MI > 0.25 OR rel < tau_rel OR cost > 2.0 OR mild OOD?"}
    C2 -->|"Yes"| R_MAN["MANUAL REVIEW / HUMAN REVIEW (Flagged w/ Specific Escalation Reasons)"]
    C2 -->|"No"| R_ACC["ACCEPT (High-Reliability Known MedBin Disposal)"]
```

---

## 6. Dataset Description, Cleaning & Splitting Protocols

### 6.1 Source MedBin Archive & Leakage Remediation ([dataset_inspection_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/dataset_inspection_report.json))

- **Archive:** `MedBin_dataset.v7i.coco-segmentation` contains `2,119` JPEG images (`640x640`, `2,115` unique SHA-256 hashes, `4` exact duplicate source images) and `7,038` valid COCO polygon segmentation annotations (`0` corrupt raw files, `0` invalid polygons).
- **Empty Root Container Class Removed:** Raw COCO metadata defines `38` categories where `id=0` (`MedicalWaste2-ECVu-MedicalWaste2-ECVu-Waste-MedicalWaste2`) has `0` annotations. Excluding `id=0` yields **`37` active biomedical waste classes**.
- **WHO-Aligned 5-Stream Mapping ([dataset_config.json](file:///i:/Safe%20Sort%20Project/ml_training/dataset_config.json)):** `Infectious` (`19` classes), `Sharps` (`7` classes), `Pharmaceutical` (`5` classes), `General` (`5` classes), `Radioactive` (`1` class: `Radioactive_objects`).

### 6.2 Comparison of Dataset Versions & Open-Set Splits Built

| Dataset Artifact | Purpose | Total Crops | Train / Valid / Test (or Unknown) | Classes (Train/Valid/Test) | Excluded / Remediation | Leakage Audit (Prefix / Src Hash / Crop Hash) |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Raw Roboflow Export** ([ml_training/dataset](file:///i:/Safe%20Sort%20Project/ml_training/dataset)) | Original archive | `7,038` anns | `1,664 / 426 / 29` raw imgs | `37 / 37 / 26` (`11` missing) | Unmodified (read-only) | Shares `2` SHA-256 + `92` prefixes `train`/`valid` |
| **Preserved `v1` Processed** ([processed_dataset](file:///i:/Safe%20Sort%20Project/ml_training/processed_dataset)) | Primary `92.06%` model & `v2` calibration | **`7,034`** | `5,572 / 719 / 743` | **`37 / 37 / 37`** | Skipped `4` exact dup source JPEGs | **`0 / 0 / 0`** cross-split |
| **Cleaned `v2` Dataset** ([processed_dataset_v2](file:///i:/Safe%20Sort%20Project/ml_training/processed_dataset_v2)) | Cleaned benchmark & imbalance check | **`6,843`** | `5,178 / 872 / 793` | **`37 / 37 / 37`** | Removed `177` tiny (`<36 px^2`) + `14` exact dupes; clustered same-class `dHash <= 2` | **`0 / 0 / 0`**; same-class `dHash <= 2` `train-test` cut `73 -> 18`, `train-valid` `64 -> 4`; train imbalance **`25.7x -> 19.12x`** |
| **Protocol `P1` Real Open-Set** ([processed_dataset_p1](file:///i:/Safe%20Sort%20Project/ml_training/processed_dataset_p1)) | Real unseen MedBin waste evaluation | **`5,133`** (`4,338` ID + `795` Unknown) | `3,387 / 452 / 499` Known + `795` Unknown | `32` Known + **`5` Held-Out Unknown** | Same `<36 px^2` & dup filter | **`0 / 0 / 0`** across all `6` split pairs |

> [!NOTE]
> **Protocol `P2` & Protocol `P3` Status (Strict No-External-Download Compliance):**
> - **Protocol `P2` (Unseen Non-MedBin Biomedical Waste Categories):** **`NOT AVAILABLE`** within the local workspace. MedBin-Dataset contains exactly `37` active classes (all accounted for), and rule-bound offline constraints prohibited downloading external biomedical datasets.
> - **Protocol `P3` (External Natural Non-Medical OOD Benchmarks such as CIFAR-10 / SVHN / DTD):** **`DEFERRED / NOT AUTHORIZED`** because strict project rules explicitly prohibited downloading CIFAR-10, SVHN, DTD, or any external dataset. Instead, open-set far-OOD stress testing relies on `150` synthetic patterns (`uniform noise`, `smooth gradient`, `checkerboard`), real held-out biomedical waste (`P1`, `N = 795`), and `29` full uncropped multi-object scene images.

### 6.3 Verified 37-Class Distribution ([classification_dataset_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/classification_dataset_report.json) & [dataset_v2_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/dataset_v2_report.json))

| Fine-Grained Class | WHO Stream | `v1` Train / Valid / Test | `v2` Train / Valid / Test | P1 Role |
| :--- | :--- | :---: | :---: | :--- |
| `Bloody_objects` | Infectious | `121 / 15 / 15` | `121 / 15 / 15` | Known |
| `Electronic_thermometer` | General | `99 / 11 / 12` | `98 / 13 / 11` | **Held-Out Unknown (`n=122`)** |
| `Mask` | Infectious | `207 / 26 / 25` | `199 / 24 / 26` | Known |
| `N95` | Infectious | `185 / 24 / 24` | `176 / 22 / 24` | Known |
| `Oxygen_cylinder` | General | `84 / 11 / 10` | `82 / 11 / 12` | Known |
| `Radioactive_objects` | Radioactive | `13 / 3 / 4` | `16 / 2 / 2` | Known |
| `bandage` | Infectious | `98 / 12 / 13` | `94 / 11 / 15` | Known |
| `blade` | Sharps | `84 / 10 / 10` | `84 / 10 / 10` | Known |
| `capsule` | Pharmaceutical | `166 / 20 / 22` | `154 / 21 / 28` | **Held-Out Unknown (`n=203`)** |
| `cotton_swab` | Infectious | `193 / 28 / 28` | `161 / 21 / 60` | Known |
| `covid_buffer` | Infectious | `106 / 13 / 14` | `103 / 15 / 15` | Known |
| `covid_buffer_box` | General | `88 / 14 / 12` | `86 / 17 / 11` | Known |
| `covid_test_case` | Infectious | `145 / 23 / 21` | `149 / 19 / 20` | **Held-Out Unknown (`n=188`)** |
| `drug_packaging` | Pharmaceutical | `265 / 34 / 34` | `254 / 32 / 33` | Known |
| `gauze` | Infectious | `113 / 15 / 13` | `108 / 15 / 14` | Known |
| `glass_bottle` | Sharps | `98 / 15 / 13` | `94 / 13 / 17` | Known |
| `harris_uni_core` | Infectious | `110 / 13 / 14` | `106 / 14 / 14` | Known |
| `harris_uni_core_cap` | Infectious | `101 / 13 / 12` | `97 / 14 / 12` | Known |
| `iodine_swab` | Infectious | `84 / 10 / 10` | `83 / 10 / 11` | Known |
| `medical_gloves` | Infectious | `334 / 43 / 43` | `306 / 44 / 40` | Known |
| `medical_infusion_bag` | Infectious | `133 / 18 / 16` | `133 / 16 / 16` | **Held-Out Unknown (`n=165`)** |
| `mercury_thermometer` | Sharps | `100 / 12 / 11` | `94 / 11 / 12` | **Held-Out Unknown (`n=117`)** |
| `needle` | Sharps | `82 / 9 / 11` | `77 / 9 / 9` | Known |
| `paperbox` | General | `313 / 39 / 41` | `297 / 38 / 37` | Known |
| `pill` | Pharmaceutical | `213 / 28 / 44` | `184 / 24 / 77` | Known |
| `plastic_medical_bag` | Infectious | `247 / 32 / 31` | `234 / 30 / 30` | Known |
| `plastic_medical_bottle` | Pharmaceutical | `244 / 33 / 31` | `235 / 30 / 29` | Known |
| `reagent_tube` | Infectious | `292 / 37 / 38` | `203 / 129 / 27` | Known |
| `reagent_tube_cap` | Infectious | `276 / 35 / 36` | `199 / 120 / 26` | Known |
| `scalpel` | Sharps | `82 / 11 / 11` | `81 / 11 / 12` | Known |
| `single_channel_pipette` | Infectious | `106 / 13 / 14` | `107 / 13 / 13` | Known |
| `syringe` | Sharps | `213 / 26 / 33` | `212 / 27 / 29` | Known |
| `transferpettor_glass` | Sharps | `100 / 12 / 14` | `96 / 11 / 17` | Known |
| `transferpettor_plastic` | Infectious | `102 / 13 / 13` | `96 / 13 / 13` | Known |
| `tweezer_metal` | Infectious | `94 / 13 / 14` | `94 / 11 / 13` | Known |
| `tweezer_plastic` | Infectious | `160 / 20 / 20` | `145 / 21 / 27` | Known |
| `unguent` | Pharmaceutical | `121 / 15 / 16` | `120 / 15 / 16` | Known |
| **Total** | **5 Streams** | **`5,572 / 719 / 743` (`7,034`)** | **`5,178 / 872 / 793` (`6,843`)** | `32` Known / `5` Unseen |

---

## 7. Mathematical Formulation & Algorithm Pseudocode

### 7.1 Temperature Scaling Calibration

Given pre-softmax logits $z(x) \in \mathbb{R}^K$, a scalar temperature $T > 0$ is fitted solely on the held-out validation set $\mathcal{D}_{\text{val}}$ by minimizing negative log-likelihood via L-BFGS:

$$q_k(x) = \frac{\exp(z_k(x) / T^*)}{\sum_{j=1}^{K} \exp(z_j(x) / T^*)}$$

Because scaling logits by $1 / T^*$ ($T^* = 0.978477$) is strictly monotonic, argmax classification accuracy is **mathematically preserved** (`92.06%`) while validation ECE (`0.0395 -> 0.0374`), test ECE (`0.0475 -> 0.0429`), and test Brier (`0.1279 -> 0.1271`) strictly improve.

### 7.2 BatchNorm-Safe Monte Carlo Dropout Uncertainty

To quantify epistemic uncertainty at inference without corrupting BatchNorm running statistics, all `BatchNorm2d` layers remain locked in `.eval()` while `Dropout(p = 0.35)` stays active for $N = 20$ stochastic head passes ([uncertainty_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/uncertainty_service.py#L7-L60)):

$$\bar{p}_k(x) = \frac{1}{N} \sum_{t=1}^{N} p_k^{(t)}(x), \quad H(\bar{p}) = -\sum_{k=1}^{K} \bar{p}_k \log(\bar{p}_k + \epsilon), \quad \text{NormEnt} = \frac{H(\bar{p})}{\log K}$$

$$\text{MI}(y; \omega \mid x) = H(\bar{p}(x)) - \frac{1}{N} \sum_{t=1}^{N} H\big(p^{(t)}(x)\big)$$

Because feature extraction `avgpool(features(x))` is deterministic when convolutional layers have no dropout, SAFE-SORT splits the pass into **one backbone forward pass + `20` linear classifier passes**, preserving mathematical equivalence while reducing CPU latency sharply.

### 7.3 Helmholtz Energy & Penultimate Feature-Space Cosine `k-NN`

Helmholtz free-energy familiarity is computed from uncalibrated logits:

$$s_E(x) = -E(x) = \log \sum_{k=1}^{K} \exp(z_k(x))$$

Because label smoothing creates an energy floor near $\log K$ even on unknown inputs, we extract the `1280`-dimensional penultimate embedding $f(x) = \text{avgpool}(\text{features}(x)) \in \mathbb{R}^{1280}$, L2-normalize it to $\hat{f}(x) = f(x) / \|f(x)\|_2$, and compare against the **training-only** normalized reference gallery $\mathcal{G}_{\text{train}}$ (`5,572 x 1280` stored in `float16`):

$$\text{knn\_sim}(x) = \frac{1}{k} \sum_{i \in \mathcal{N}_k(\hat{f}(x))} \langle \hat{f}(x), \hat{f}_i^{\text{train}} \rangle, \quad k = 5$$

**Checked Tied-Covariance Mahalanobis Distance Audit ([feature_ood.py](file:///i:/Safe%20Sort%20Project/ml_training/ood/feature_ood.py#L69-L110)):**  
On `5,572` training embeddings (`1280` dims), `LedoitWolf(assume_centered=True)` covariance is numerically well-conditioned (`condition_number = 380.98`, `shrinkage = 0.0521`). However, validation-probe evaluation measured `synth_probe_auroc = 0.8416` (`< 0.85`) and `P1 AUROC = 0.8760` (`FPR@95 = 0.6226`), trailing Cosine `k-NN` (`0.99996` synth / `0.9692 P1`). In accordance with mathematically principled design, Mahalanobis distance is logged strictly for audit diagnostics and excluded from active OOD familiarity scoring.

### 7.4 Validation-Calibrated Multi-Signal Fusion & Hazard Cost Formulation

Every signal direction is unified ("higher = more ID & reliable") and $z$-normalized using **validation-only** mean $\mu_j$ and standard deviation $\sigma_j$ ([calibration_v2_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/calibration_v2_report.json#L28-L70)):

$$F_{\text{ood}}(x) = 0.65\,z_{\text{knn}}(x) + 0.20\,z_{s_E}(x) + 0.15\,z_{-\text{NormEnt}}(x), \quad \text{ood\_score}(x) = \sigma(\tau_{\text{ood}} - F_{\text{ood}}(x))$$

$$R_{\text{v2}}(x) = 0.45\,z_{\text{knn}}(x) + 0.15\,z_{s_E}(x) + 0.15\,z_{\text{MSP}}(x) + 0.15\,z_{-\text{MI}}(x) + 0.10\,z_{-\text{NormEnt}}(x)$$

Validation empirical quantiles (`rho_knn = 0.95`, `rho_joint = 0.92`) yield exact cutoffs on the primary `92.06%` model: $\tau_{\text{knn}} = 0.5302$, $\tau_{\text{knn\_hard}} = 0.4440$, $\tau_{\text{ood}} = -1.4012$, $\tau_{\text{rel}} = -1.4062$, $s_{E,\text{thr}} = 1.5494$, $\tau_{\text{ent},95} = 0.5414$.

Expected WHO hazard misrouting cost under the configurable `5x5` penalty matrix $C$ ([decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py#L13-L22)) is:

$$\mathcal{R}(h(\hat{y}) \mid x) = \sum_{k=1}^{K} q_k(x)\, C\big[h(k),\, h(\hat{y})\big], \quad c_{\text{rej}} = 2.0$$

with penalties such as $C[\text{Sharps}, \text{General}] = 10.0$ and $C[\text{Radioactive}, *] = 10.0$.

### 7.5 SAFE-SORT `v2` Multi-Signal Decision Pseudocode ([decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py#L190-L333))

```text
ALGORITHM SAFE_SORT_V2_DECISION(x):
  1. q_info <- assess_image_quality(x)    // width/height, Laplacian blur, pixel std, clipping
  2. feat <- extract_backbone_embedding(model, x)
  3. knn_sim, maha_dist <- query_training_gallery(feat, bank, k=5)
  4. det_probs, s_E, gradcam <- forward_deterministic(model, x, T*)
  5. mc_probs, pred_ent, norm_ent, MI <- forward_mc_dropout(model, x, T*, passes=20)
  6. top_3, top2_margin <- extract_top_k(mc_probs, k=3)
  7. expected_cost <- sum_k mc_probs[k] * C[group(k), group(argmax(mc_probs))]
  8. Compute z-scores z_j, F_ood(x), R_v2(x), ood_score = sigmoid(tau_ood - F_ood)

  9. Evidence flags:
       ev_knn_hard   <- (knn_sim < tau_knn_hard)
       ev_knn_low    <- (knn_sim < tau_knn)
       ev_fam_breach <- (F_ood < tau_ood)
       ev_energy_low <- (s_E < s_e_threshold)
       ev_ent_msp    <- (norm_ent > tau_ent_95) AND (cal_conf < 0.55)
       evidence_cnt  <- ev_knn_low + ev_fam_breach + ev_energy_low + ev_ent_msp

 10. IF ev_knn_hard OR (evidence_cnt >= 2 AND (ev_knn_low OR ev_fam_breach) AND cal_conf < 0.90):
       RETURN decision = REJECT-UNKNOWN, predicted_class = None

 11. signal_disagreement <- (cal_conf >= 0.70 AND (ev_knn_low OR ev_fam_breach))
                            OR (knn_sim >= tau_knn AND (cal_conf < 0.70 OR top2_margin < 0.15 OR MI > 0.25))

 12. IF q_info.status != SUITABLE OR signal_disagreement OR cal_conf < 0.70
        OR top2_margin < 0.15 OR MI > 0.25 OR R_v2 < tau_rel OR expected_cost > 2.0
        OR (ev_knn_low OR ev_fam_breach OR ev_energy_low):
       RETURN decision = MANUAL REVIEW ("HUMAN REVIEW" DB key), escalate to Supervisor queue

 13. RETURN decision = ACCEPT, bin = group(argmax(mc_probs))
```

---

## 8. Closed-Set Classification, Calibration & Architecture Results

### 8.1 Aggregate Performance Comparison (`743` Preserved Test / `793` Cleaned `v2` Test)

| Metric | Experimental Baseline (`v1` test `743`) | Preserved `v1` Calibrated (`det`, `743`) | Upgraded `v2` Engine on Preserved Weights (`MC=20`, `743`) | **Retrained Clean `v2` Model (`det`, `793` `v2` test)** | Notes & Interpretation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Test Accuracy** | `90.31%` (`671/743`) | **`92.06%`** (`684/743`) | `91.92%` (`683/743`)\* | **`94.20%`** (`747/793`) | `+1.75 pp` (`v1` vs base); `v2` clean split boosts accuracy further to `94.20%` |
| **Balanced Accuracy / Recall** | `89.22%` | `90.75%` | `—` | **`92.84%`** | Rare-class protection + cleaned crop training |
| **Macro Precision** | `89.72%` | `91.77%` | `—` | **`94.22%`** | — |
| **Macro F1-Score** | `89.16%` | `90.98%` | `90.83%` | **`93.32%`** | Strong cross-class balance across `37` classes |
| **WHO 5-Stream Routing Acc.** | `94.62%` | **`95.56%`** | `—` | `—` | Before abstention; selective auto-sort is higher |
| **Macro OvR ROC-AUC** | `0.9911` | `0.9851` | `—` | `—` | High separability across `37` classes |
| **Macro PR-AUC (AP)** | `0.9331` | `0.9318` | `—` | `—` | Preserved rank precision |
| **ECE (15 bins)** | `0.0385` | `0.0429` | `0.0511` | **`0.0425`** | Validation `T* = 0.9785` improved `v1` test ECE `0.0475 -> 0.0429` |
| **Brier Score** | `0.1330` | `0.1271` | `0.1277` | **`0.0981`** | Clean `v2` cuts Brier score by `26.2%` vs baseline |
| **Operational `ACCEPT` Sel. Acc.** | `90.31%` (`100%` cov.) | `98.28%` (`v1` gate, `85.87%` cov.) | **`97.95%`** (`85.46%` cov., `635/743`) | Evaluated on `92.06%` primary bundle | Intercepts **`47/60` (`78.33%`)** MC test errors before bin sorting |
| **Accepted `HWAC` (Risk Cost)** | `0.2840` | `0.0310` | **`0.0310`** (vs `0.2490` forced) | `—` | **`87.6%–89.1%` reduction** in hazard-weighted misrouting cost |

*\*Note: Preserved `92.06%` checkpoint ([efficientnet_b0_medbin.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_medbin.pth)) weights remain bit-for-bit identical inside [efficientnet_b0_medbin_v2_calibrated.pth](file:///i:/Safe%20Sort%20Project/backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth). Clean retrained `v2` ([efficientnet_b0_retrained_v2.pth](file:///i:/Safe%20Sort%20Project/backend/models/v2/efficientnet_b0_retrained_v2.pth)) is preserved separately under `backend/models/v2/` because `v2` uses the stricter deduplicated `793`-crop split.*

### 8.2 WHO 5-Stream Aggregated Confusion (`N = 743`, SAFE-SORT `v1`/`v2` Classifier)

| True \ Predicted (`SAFE-SORT` / `Baseline`) | Infectious | Sharps | Pharmaceutical | Radioactive | General | Support |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Infectious** | **402** / 396 | 5 / 11 | 6 / 3 | 0 / 0 | 1 / 4 | `414` |
| **Sharps** | 12 / 10 | **87** / 89 | 2 / 3 | 0 / 0 | 2 / 1 | `103` |
| **Pharmaceutical** | 2 / 6 | 1 / 0 | **144** / 141 | 0 / 0 | 0 / 0 | `147` |
| **Radioactive** | 0 / 0 | 0 / 0 | 0 / 0 | **4** / 4 | 0 / 0 | `4` |
| **General** | 1 / 2 | 1 / 0 | 0 / 0 | 0 / 0 | **73** / 73 | `75` |

### 8.3 Visual Classification Matrix (`v2`)

![Confusion Matrix and WHO 5-Stream Heatmap](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/confusion_matrix_v2.png)

### 8.4 Model Architecture Comparison: EfficientNet-B0 vs. ResNet-50 ([model_benchmark_v2.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/model_benchmark_v2.json))

| Backbone | Parameters | Checkpoint / State Size | CPU Inference Latency (`batch=8`, ms/img) | ImageNet Weights Cached Offline? | Training Comparison Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`EfficientNet-B0` (Active)** | **`4,054,945`** | **`15.74 MB`** | **`27.17 ms/img`** | Yes | Trained & verified (`92.06%` `v1` / `94.20%` `v2`) |
| **`ResNet-50` (Benchmark)** | `23,583,845` (`5.82x`) | `89.97 MB` (`5.72x` est.) | `85.53 ms/img` (`3.15x` slower) | **No** | **`NOT RUN`** *(ImageNet weights unavailable in offline sandbox; prohibited from downloading externally; random-init training from scratch on `5,178` crops is non-comparable to transfer learning)* |

---

## 9. Open-Set Recognition, Signal Ablations & Sensitivity Experiments

### 9.1 Synthetic Far-OOD Breakthrough (`v1` vs. `v2`, `N = 743` ID vs. `N = 150` Synthetic Patterns)

| Metric | SAFE-SORT `v1` (Energy + Strict `AND`) | **SAFE-SORT `v2` (Cosine `k-NN` + Multi-Signal)** | Improvement |
| :--- | :---: | :---: | :--- |
| **`REJECT-UNKNOWN` Detection Rate** | `3.33%` (`5/150`) | **`100.00%` (`150/150`)** | **`+96.67 pp`** |
| **Synthetic False Acceptance Rate (`ACCEPT`)** | `6.67%` (`10/150` checkerboards) | **`0.00%` (`0/150`)** | **Eliminated (`-6.67 pp`)** |
| **OOD AUROC (`Reliability` / `Familiarity`)** | `0.8520` | **`0.9987`** (`k-NN` alone: `0.99996`) | **`+0.1467` AUROC** |
| **FPR at 95% TPR (Lower is Better)** | `80.00%` (`Energy`: `100.00%`) | **`0.00%`** (`Reliability v2`: `2.67%`) | **`-80.00 pp` FPR** |

### 9.2 Protocol `P1` Real Open-Set Evaluation (`32` Known vs. `5` Held-Out Unseen MedBin Classes, [p1_openset_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/p1_openset_report.json))

Trained strictly on the `32` known classes (`3,387` train / `452` valid; `T*` & `ood_params` fitted only on the `452` known validation crops) and evaluated jointly against `499` held-out known test crops and **`795` real held-out unknown MedBin waste items**:

- **Known Closed-Set Performance (`32` classes, `N = 499`):** Accuracy = **`93.39%`**, Macro F1 = **`0.9177`**, Calibration ECE = **`0.0315`**.
- **Known Operational `ACCEPT` (`N = 499`):** `439 ACCEPT` (**`87.98%` coverage**, **`97.04%` selective accuracy**), `31 MANUAL REVIEW` (`6.21%`), `29 REJECT-UNKNOWN` (`5.81%`). Intercepted `21/34` known errors; `HWAC = 0.0581` vs. `0.1283` forced.
- **Unseen Unknown Waste Performance (`N = 795`):** **`711/795` (`89.43%`) direct `REJECT-UNKNOWN`** + **`49/795` (`6.16%`) `MANUAL REVIEW`** = **`95.60%` total unknown interception** and only **`4.40%` (`35/795`) false acceptance rate (`FAR`)** (vs. `2.849` forced `HWAC`).

| Held-Out Unknown Class | WHO Group | Support | `REJECT-UNKNOWN` | `MANUAL REVIEW` | Total Non-Accept Interception | False `ACCEPT` Rate | Mean `k-NN` Sim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Electronic_thermometer` | General | `122` | **`97.54%`** (`119`) | `2.46%` (`3`) | **`100.00%`** | **`0.00%`** (`0`) | `0.4410` |
| `capsule` | Pharmaceutical | `203` | **`92.12%`** (`187`) | `6.90%` (`14`) | **`99.01%`** | **`0.99%`** (`2`) | `0.4678` |
| `medical_infusion_bag` | Infectious | `165` | **`92.12%`** (`152`) | `4.85%` (`8`) | **`96.97%`** | **`3.03%`** (`5`) | `0.4322` |
| `mercury_thermometer` | Sharps | `117` | **`88.03%`** (`103`) | `10.26%` (`12`) | **`98.29%`** | **`1.71%`** (`2`) | `0.4652` |
| `covid_test_case` *(hardest near-OOD)* | Infectious | `188` | `79.79%` (`150`) | `6.38%` (`12`) | `86.17%` | `13.83%` (`26`) | `0.4747` |
| **Overall P1 Unknowns** | **All 5 Held-Out** | **`795`** | **`89.43%` (`711`)** | **`6.16%` (`49`)** | **`95.60%` (`760`)** | **`4.40%` (`35`)** | `—` |

*Root cause of `covid_test_case` (`13.83%` FAR):* Visual similarity to known COVID rapid-test kit components (`covid_buffer` and `covid_buffer_box` remain in the `32` known training set), making this a genuine **near-OOD** stress case rather than random noise.

### 9.3 Signal Ablation Study (Synthetic Stress Probe vs. Real Protocol `P1`)

| OOD Detection Signal | Synth Probe AUROC | Synth `FPR@95` | Real `P1` AUROC | Real `P1` `FPR@95` | `P1` AUPR (ID Pos) | `P1` AUPR (OOD Pos) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `energy_s_e` (logit energy) | `0.7382` | `1.0000` | `0.9488` | `0.2931` | `0.9425` | `0.9446` |
| `mahalanobis_distance` (`LedoitWolf`) | `0.8416` | `0.3467` | `0.8760` | `0.6226` | `0.8546` | `0.9003` |
| `mc_mutual_information` (`20` passes) | `0.9011` | `0.5667` | `0.9378` | `0.4541` | `0.9368` | `0.9376` |
| `max_softmax_prob` (Calibrated MSP) | `0.9317` | `0.5533` | `0.9584` | `0.2390` | `0.9472` | `0.9696` |
| `predictive_entropy` | `0.9468` | `0.3467` | `0.9632` | `0.2038` | `0.9509` | `0.9737` |
| `feature_cosine_knn` (`1280-d`, `k=5`) | **`1.0000`** (`0.99996`) | **`0.0000`** | `0.9692` | `0.1786` | `0.9583` | **`0.9780`** |
| `multisignal_reliability_v2` | `0.9897` | `0.0267` | `0.9718` | `0.1610` | `0.9670` | `0.9733` |
| **`multisignal_ood_familiarity` (Fused)** | **`0.9987`** | **`0.0000`** | **`0.9740`** | **`0.1233`** | **`0.9683`** | `0.9778` |

Notice how **multi-signal fusion strictly dominates every individual signal on Real Protocol `P1`**: cutting `FPR@95` from `29.31%` (energy alone) and `17.86%` (`k-NN` alone) down to **`12.33%`**!

### 9.4 Visual Open-Set Ablation, Unknown Breakdown & Risk-Coverage Charts

![OOD Signal Ablation AUROC and FPR Comparison](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/signal_ablation_comparison.png)

![Protocol P1 Real Unknown Rejection Breakdown](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/p1_per_unknown_rejection.png)

![SAFE-SORT v2 Risk-Coverage Curve](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/risk_coverage_v2.png)

![P1 Signal AUROC Comparison Bar Chart](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/p1_ablation_auroc.png)

### 9.5 MC Dropout Sensitivity Sweep & Uncropped Full-Scene Guard ([uncertainty_and_scene_v2_report.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/uncertainty_and_scene_v2_report.json))

- **Dropout Probability Sweep (`743` test crops, `N = 20` passes, `T* = 0.9785`):**
  - `p = 0.20`: `mc_accuracy = 91.92%`, `ECE = 0.0436`, `mean_pred_ent = 0.5433`, `mean_MI = 0.0100`
  - `p = 0.35` *(trained rate, active)*: `mc_accuracy = 91.66%`, `ECE = 0.0483`, `mean_pred_ent = 0.5692`, `mean_MI = 0.0216`
  - `p = 0.50`: `mc_accuracy = 91.66%`, `ECE = 0.0562`, `mean_pred_ent = 0.6077`, `mean_MI = 0.0404`
  *(Higher evaluation dropout raises epistemic spread/MI linearly while slightly increasing ECE beyond the trained `0.35` equilibrium.)*
- **Raw Uncropped `29` Full-Scene Test Photos (`v2` Decision Engine):** **`28 REJECT-UNKNOWN` + `1 MANUAL REVIEW` (`HUMAN REVIEW`)**, **`0 / 29` auto-accepted** (`mean_feature_similarity = 0.4537`, `mean_calibrated_confidence = 0.3554`). This proves the open-set detector refuses to hallucinate isolated-crop labels when confronted with cluttered multi-object tray photos.

---

## 10. Full-Stack System Implementation, Database & API Reference

### 10.1 Backend Modules & Persistence (`backend/`)

- **Image Quality & Suitability:** [image_quality_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/image_quality_service.py) (`assess_image_quality` — resolution `<16 px` `UNSUITABLE` / `<32 px` `QUESTIONABLE`, Laplacian variance blur `<15.0`, pixel std `<8.0`, exposure clipping `>92%`).
- **Feature-Space OOD Extraction:** [feature_ood_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/feature_ood_service.py) (`extract_backbone_embedding`, `compute_feature_space_similarity` against the `5,572 x 1280` `float16` gallery).
- **Uncertainty, OOD & Rejection Pipeline:** [inference_service.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/inference_service.py), [decision_engine.py](file:///i:/Safe%20Sort%20Project/backend/app/ml/decision_engine.py), [uncertainty_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/uncertainty_service.py), [rejection_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/rejection_service.py), [prediction_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/prediction_service.py).
- **MySQL 8.0 Schema & Synchronization ([bootstrap_service.py](file:///i:/Safe%20Sort%20Project/backend/app/services/bootstrap_service.py), [prediction.py](file:///i:/Safe%20Sort%20Project/backend/app/models/prediction.py)):** Idempotent schema migration ensures `predictions` stores **`29` columns**, adding `max_softmax_prob`, `ood_score`, `normalized_entropy`, `feature_similarity`, `feature_distance`, `mahalanobis_distance`, `reliability_score`, `top2_margin`, `expected_misrouting_cost`, `image_quality_status`, `signal_disagreement`, `top_3_predictions`, `quality_details`, and `decision_category` while keeping `final_decision` backwards-compatible (`ACCEPT`, `HUMAN REVIEW`, `REJECT-UNCERTAIN`, `REJECT-UNKNOWN`).

### 10.2 Complete Verified REST API (`32` Routes, `docs/api_documentation.md`)

- **System & Health:** `GET /api/health`, `GET /api/model/status`, `GET /api/dataset/status`
- **Authentication:** `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `POST /api/auth/forgot-password`, `POST /api/auth/reset-password`
- **Operator:** `GET /api/operator/dashboard`, `GET /api/operator/predictions`, `POST /api/predictions`, `GET /api/predictions/<id>`, **`GET /api/predictions/<id>/analysis`**, `GET /api/predictions/<id>/image`, `GET /api/predictions/<id>/gradcam`, `POST /api/predictions/<id>/request-review`
- **Supervisor:** `GET /api/reviewer/dashboard`, `GET /api/reviewer/pending`, `GET /api/reviewer/history`, `POST /api/reviewer/review/<prediction_id>`
- **Administrator:** `GET /api/admin/dashboard`, `GET/POST /api/admin/users`, `PATCH /api/admin/users/<id>`, `GET /api/admin/predictions`, `GET /api/admin/reviews`, `GET /api/admin/model-status`, `GET/PATCH /api/admin/dataset`, `GET /api/admin/logs`, `GET /api/admin/analytics`

### 10.3 Frontend Decision & Uncertainty Workspace (`frontend/`)

- Upgraded [constants.js](file:///i:/Safe%20Sort%20Project/frontend/src/utils/constants.js) badge mappings (`ACCEPT` emerald, `MANUAL REVIEW` amber covering `'HUMAN REVIEW'`, `REJECT-UNKNOWN` crimson) across [PredictionResultPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/PredictionResultPage.jsx), [SupervisorReviewDetailPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/supervisor/SupervisorReviewDetailPage.jsx), [AdminPredictionsPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/admin/AdminPredictionsPage.jsx), [OperatorUploadPage.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/pages/operator/OperatorUploadPage.jsx), and [PipelineDiagram.jsx](file:///i:/Safe%20Sort%20Project/frontend/src/components/charts/PipelineDiagram.jsx).
- Result view renders color-coded decision banner, image suitability badge, Top-3 calibrated probability bar chart (Recharts), feature similarity vs. OOD score cards, Grad-CAM visual overlay, and itemized escalation reasons.

---

## 11. Verification Summary, Provenance & Reproducibility

### 11.1 Automated Tests & Live System Checks (Observed After Final Edit)

1. **Backend & ML `pytest` Suite (`backend\.venv\Scripts\python.exe -m pytest -v`):**
   - **Result:** **`16 passed, 0 failed, 0 skipped`** (`22.43s`).
   - Covers `test_auth_and_rbac.py` (`5`), `test_dataset_pipeline.py` (`2`), `test_ml_and_reviews.py` (`5` including legacy calibrated checkpoint & v1 `DecisionEngine` contracts), and `test_safesort_v2_features.py` (`4`: image quality screening, cosine `k-NN` separation, `v2` `ACCEPT` / `MANUAL REVIEW` / disagreement / `REJECT-UNKNOWN`, E2E API HTTP `400` bad upload guards, `12x12` unsuitable flagging, `224x224` checkerboard `REJECT-UNKNOWN`, `>=32px` suitable `pill` `ACCEPT`, `/analysis` JSON, and `v2`/`P1` leakage integrity assertions).
2. **Frontend Automated Smoke Suite (`node --test tests/frontend_smoke.test.mjs`) & Build (`npm run build`):**
   - **Smoke Tests:** **`4 passed, 0 failed`** (`decision badge metadata`, `validators`, `formatters`, and `PredictionResultPage` / built `dist/index.html` integrity).
   - **Vite Production Build:** **`2,117` modules transformed, `0` errors in `9.36s`** (`dist/assets/index-BFObeFCM.js`).
3. **Live Flask Production WSGI + MySQL `8.0.44` (`safe_sort`) Probe:**
   - `GET /api/health` -> **`200`** (`{"database": "connected", "engine": "mysql", "status": "ok"}`)
   - `GET /api/model/status` -> **`200`** (`model_ready: True`, `model_version: "efficientnet_b0_safesort_v2_calibrated"`, `calibration_temperature: 0.978477`, `ood_threshold: -1.40624`, `ood_version: "safesort_v2_multisignal"`, `feature_bank_samples: 5572`, `verified_classes: 37`)
   - `GET /api/dataset/status` -> **`200`** (`dataset_ready: True`, `processed_dataset_ready: True`, `verified_classes: 37`)
   - `GET /api/admin/dashboard` (unauthenticated) -> **`401`**

### 11.2 Checkpoints & Baseline Provenance (Bit-for-Bit Untouched)

| Artifact Path | Role | SHA-256 Checksum |
| :--- | :--- | :--- |
| [efficientnet_b0_baseline.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_baseline.pth) | Experimental baseline (`90.31%`, untouched) | `F6000391E7BA5A143BFFD68544298654526A8DE54E709E7F3655AFB39BC9E73C` |
| [efficientnet_b0_medbin.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_medbin.pth) | Primary `92.06%` trained classifier (untouched) | `3236E46BAF13847F7C61000C6738D54A4E974E7E8B25F34A25D1DC1F6B29E476` |
| [efficientnet_b0_medbin_calibrated.pth](file:///i:/Safe%20Sort%20Project/backend/models/efficientnet_b0_medbin_calibrated.pth) | Legacy `v1` calibrated bundle (untouched) | `28548E14438A301AEB5AFDE6538742FBEBA9E2A08F932D1D84B3F394627DE9C2` |
| [efficientnet_b0_medbin_v2_calibrated.pth](file:///i:/Safe%20Sort%20Project/backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth) | Upgraded `v2` Multi-Signal + Feature Bank bundle (`92.06%` weights preserved) | `E5FB1539C720AD33D5F18DD91FE05744B64DD57FE2AC7E600D879D4DF7F258BE` |
| [efficientnet_b0_p1_32cls.pth](file:///i:/Safe%20Sort%20Project/backend/models/v2/efficientnet_b0_p1_32cls.pth) | Protocol `P1` `32`-class model (`93.39%` known acc) | `248FCA617C4B839D386CA2E2BB68B1721BCE9AEEF33FB22E04EA79535D172A7B` |
| [efficientnet_b0_retrained_v2.pth](file:///i:/Safe%20Sort%20Project/backend/models/v2/efficientnet_b0_retrained_v2.pth) | Retrained clean `v2` model (`94.20%` test acc) | `C641EA6BF66D92ED48E58E41B6FDFCAAA6755160529B6AAA4473E3C37E0C5F97` |

*(Complete pre-upgrade snapshot archived at [backups/v1_baseline_9206](file:///i:/Safe%20Sort%20Project/backups/v1_baseline_9206).)*

### 11.3 Reproduction Commands (Windows PowerShell, from `i:\Safe Sort Project`)

```powershell
# 1. Upgraded Dataset Cleaning, P1 Split, Calibration, Benchmarking & Research Charts
python -m ml_training.prepare_dataset_v2
python -m ml_training.calibrate_v2
python -m ml_training.run_p1_and_benchmarks
python -m ml_training.run_uncertainty_ablation
python -m ml_training.generate_research_charts

# 2. Synchronize v2 Metadata & Schema into MySQL safe_sort (inside backend/)
cd "i:\Safe Sort Project\backend"
python -m flask --app run.py sync-ml-metadata --eval-report ..\ml_training\reports\v2\calibration_v2_report.json
python create_admin.py   # First-time admin provisioning if users=0

# 3. Run Automated Backend & Frontend Test Suites
python -m pytest -v
cd "i:\Safe Sort Project\frontend"
node --test tests/frontend_smoke.test.mjs
npm run build
```

---

## 12. Limitations, Failure Analysis & Future Work Roadmap

### 12.1 Honest Limitations Documented

1. **Multi-Object Scene Localization Not Yet Deployed (`YOLOv8` / ROI Extractor):** Classifier training uses COCO segmentation crops, whereas live uploads run full-frame classification. While `v2` safely rejects `28/29` and escalates `1/29` uncropped full-scene photos (`0` false auto-accepts), clinicians uploading cluttered tray photos currently need manual cropping for automatic `ACCEPT`.
2. **Protocol `P2` & `P3` External Benchmarks Unavailable Offline:** Strict rules forbidding external downloads prevented evaluating non-MedBin biomedical categories (`P2`) or natural non-medical benchmarks (`P3` CIFAR-10 / SVHN / DTD).
3. **`ResNet-50` Weights Unavailable Offline:** Architectural complexity (`23.58M` vs `4.05M` params) and CPU latency (`85.53` vs `27.17 ms/img`) were measured directly, while fine-tuning was omitted rather than misrepresenting random-init weights.
4. **Scarce & Visually Confused Fine-Grained Classes:** `Radioactive_objects` (`20` total crops across the entire dataset -> `4` test in `v1`, `2` in `v2`) limits tight tail statistics, and silver thin instruments (`tweezer_metal`, `scalpel`, `needle`) plus `covid_test_case` (`13.83%` near-OOD FAR due to shared `covid_buffer` visual features) remain the hardest discrimination boundaries.
5. **Initial Operational MySQL Tables:** Metadata and schema are synced to live MySQL 8.0.44 (`DatasetMetadata`, `ModelMetadata`), whereas operational `users`/`predictions`/`reviews` await first `create_admin.py` execution and live user sessions.

### 12.2 Future Work Roadmap

1. **Integrate Lightweight Two-Stage Detector (`YOLOv8n-seg` -> SAFE-SORT `v2`):** Segment each biomedical item on conveyor/bin camera frames individually before per-ROI uncertainty/OOD scoring.
2. **Expand Scarce & Real-World OOD Datasets:** Collect `150+` physically distinct `Radioactive_objects`, metallic sharps under specular lighting, real hospital non-waste objects (`P3`), and unseen medical categories (`P2`).
3. **Human-in-the-Loop Active Fine-Tuning:** Periodically export supervisor `corrected` verdicts from MySQL `reviews` to fine-tune the feature gallery and softmax head without forgetting existing classes.
