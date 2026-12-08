# SAFE-SORT — Project Integration Audit Report

**Audit Date:** 2026-12-04  
**Workspace Root:** `i:\Safe Sort Project`  
**Phase:** PHASE 1 — Existing Project & MedBin Dataset Inspection (Read-Only Audit)

---

## 1. Existing Components Identified

### 1.1 React Frontend (`frontend/`)
- **Framework & Tooling:** React `18.3.1`, Vite `6.4.6`, React Router DOM `6.28.0`, Axios `1.7.9`, Recharts `2.15.4`, Lucide React `0.469.0` (`frontend/package.json`).
- **Centralized API Client & Auth State:**
  - `frontend/src/services/api.js` creates an Axios instance using `import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000/api'`, attaches `Authorization: Bearer <token>`, and normalizes network/HTTP error responses.
  - `frontend/src/services/authService.js`, `systemService.js`, `adminService.js`, `operatorService.js`, `reviewerService.js`.
  - `frontend/src/context/AuthContext.jsx` manages session restoration via `GET /api/auth/me`, token persistence (`localStorage` vs `sessionStorage` for Remember Me), login, registration, and logout.
  - `frontend/src/components/layout/ProtectedRoute.jsx` enforces authentication and role-based route authorization (`admin`, `operator`, `supervisor`).
- **Pages Implemented (`frontend/src/pages/`):**
  - **Public:** `LandingPage.jsx`, `AboutPage.jsx`, `LoginPage.jsx`, `RegisterPage.jsx`, `ForgotPasswordPage.jsx`, `ResetPasswordPage.jsx`, `UnauthorizedPage.jsx`, `NotFoundPage.jsx`.
  - **Admin (`/admin/*`):** `AdminDashboardPage.jsx`, `AdminUsersPage.jsx`, `AdminDatasetPage.jsx`, `AdminPredictionsPage.jsx`, `AdminReviewsPage.jsx`, `AdminModelPage.jsx`, `AdminAnalyticsPage.jsx`, `AdminSettingsPage.jsx`.
  - **Operator (`/operator/*`):** `OperatorDashboardPage.jsx`, `OperatorUploadPage.jsx`, `PredictionResultPage.jsx`, `OperatorHistoryPage.jsx`, `ProfilePage.jsx`.
  - **Supervisor (`/supervisor/*`):** `SupervisorDashboardPage.jsx`, `SupervisorPendingPage.jsx`, `SupervisorReviewDetailPage.jsx`, `SupervisorHistoryPage.jsx`, `ProfilePage.jsx`.

### 1.2 Flask Backend (`backend/`)
- **Entry & Configuration:**
  - `backend/run.py` and `backend/app/__init__.py` (`create_app` factory, CORS on `/api/*`, JSON error handlers, Flask CLI commands).
  - `backend/config/settings.py` loads `backend/.env` and configures SQLAlchemy, JWT expiry, upload size (`10 MB`), allowed extensions (`jpg`, `jpeg`, `png`, `webp`), and filesystem directories (`UPLOAD_FOLDER`, `GRADCAM_FOLDER`, `MODEL_DIR`, `MEDBIN_DATASET_PATH`).
  - Virtual environment `backend/.venv` (Python `3.14.7`) already contains `Flask 3.1.3`, `Flask-CORS 6.0.5`, `Flask-SQLAlchemy 3.1.1`, `SQLAlchemy 2.1.9`, `PyMySQL 1.2.4`, `PyJWT 2.15.1`, `torch 2.15.0`, `torchvision 0.29.2`, `numpy`, `pandas`, `scikit-learn`, `opencv-python`, `pillow`, `matplotlib`, and `pytest 9.2.0`.
- **Database Implementation:**
  - Configured via `backend/.env` to local **MySQL 8.0.44** (`safe_sort` schema) using portable SQLAlchemy models (compatible with SQLite for tests and MySQL for runtime).
  - Existing tables in MySQL (`safe_sort`): `users`, `predictions`, `reviews`, `dataset_metadata`, `model_metadata`, `activity_logs`.
  - Current row counts observed: `Users: 0 | Predictions: 0 | Reviews: 0 | Logs: 0`, plus initialized `DatasetMetadata` (`dataset_status: "not_configured"`) and `ModelMetadata` (`model_status: "not_ready"`).
- **Authentication & Role-Based Access (`backend/app/utils/security.py`, `backend/app/routes/auth_routes.py`):**
  - Werkzeug password hashing (`generate_password_hash` / `check_password_hash`).
  - HS256 JWT tokens carrying `sub`, `role`, and `token_version` (supporting immediate revocation on logout, password reset, role change, or deactivation).
  - Controlled registration: `operator` activates immediately; `supervisor` starts in `pending_approval`; public `admin` registration returns `403`.
  - Admin accounts provisioned via `backend/create_admin.py` / `flask create-admin`.
  - `@auth_required` and `@role_required(...)` enforce authorization on all protected routes.

### 1.3 Existing API Endpoints (`backend/app/routes/`)
- **System:** `GET /api/health`, `GET /api/model/status`
- **Auth:** `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `GET /api/auth/me`, `POST /api/auth/forgot-password`, `POST /api/auth/reset-password`
- **Operator:** `GET /api/operator/dashboard`, `GET /api/operator/predictions`, `POST /api/predictions`, `POST /api/predictions/:id/request-review`, `GET /api/predictions/:id`, `GET /api/predictions/:id/image`, `GET /api/predictions/:id/gradcam`
- **Supervisor:** `GET /api/reviewer/dashboard`, `GET /api/reviewer/pending`, `GET /api/reviewer/history`, `POST /api/reviewer/review/:id`
- **Admin:** `GET /api/admin/dashboard`, `GET/POST /api/admin/users`, `PATCH /api/admin/users/:id`, `GET /api/admin/predictions`, `GET /api/admin/reviews`, `GET /api/admin/model-status`, `GET/PATCH /api/admin/dataset`, `GET /api/admin/logs`, `GET /api/admin/analytics`

### 1.4 Existing ML Files & Trained Model Weights (`ml_training/` & `backend/app/ml/`)
- **Training Pipeline (`ml_training/`):** `inspect_dataset.py`, `preprocessing/prepare_crops.py`, `preprocessing/transforms.py`, `training/model.py`, `calibration/temperature_scaling.py`, `ood/energy_ood.py`, `ood/mc_dropout.py`, `evaluation/metrics.py`, `train.py`, `evaluate.py`, `notebooks/SAFE_SORT_Colab_Training.ipynb`.
- **Backend ML Modules (`backend/app/ml/`):** `preprocessing.py`, `gradcam.py`, `decision_engine.py`, `inference_service.py`.
- **Trained Model Weights (`backend/models/`):** **None** (only `.gitkeep` is present; no `.pth` checkpoint or `model_config.json` exists yet).

---

## 2. Downloaded MedBin Dataset Inspection

### 2.1 Dataset Location
- Extracted directly at: **`i:\Safe Sort Project\ml_training\dataset\`**
- Source archive observed in Downloads: `MedBin_dataset.v7i.coco-segmentation.zip` (Roboflow Universe `uob-ylti8/medbin_dataset`, v7, CC BY 4.0, resized to `640×640`).

### 2.2 Dataset Folder Structure
- `ml_training/dataset/train/` (`_annotations.coco.json` + JPEG images)
- `ml_training/dataset/valid/` (`_annotations.coco.json` + JPEG images)
- `ml_training/dataset/test/` (`_annotations.coco.json` + JPEG images)
- `ml_training/dataset/README.dataset.txt`, `README.roboflow.txt`, `README.md`

### 2.3 Verified Counts, Annotations & Image Integrity
- **Total Source Images:** `2,119` (`train`: `1,664`, `valid`: `426`, `test`: `29`) — all `640×640` resolution.
- **Missing or Corrupt Files:** `0` missing files, `0` unreadable/corrupt image files across all three splits.
- **Total Annotations:** `7,038` (`train`: `5,508`, `valid`: `1,311`, `test`: `219`).
- **COCO Segmentation Masks:** **100% (`7,038 / 7,038`)** annotations contain valid polygon `segmentation` masks (`0` invalid/empty segmentations).
- **Category IDs & Actual Category Names:**
  - `categories` in `_annotations.coco.json` contains **38 entries**, where `id=0` (`MedicalWaste2-ECVu-MedicalWaste2-ECVu-Waste-MedicalWaste2`, `supercategory="none"`) is a Roboflow root container category with **0 annotations**.
  - `id=1..37` represent **37 active biomedical waste classes**:
    `Bloody_objects`, `Electronic_thermometer`, `Mask`, `N95`, `Oxygen_cylinder`, `Radioactive_objects`, `bandage`, `blade`, `capsule`, `cotton_swab`, `covid_buffer`, `covid_buffer_box`, `covid_test_case`, `drug_packaging`, `gauze`, `glass_bottle`, `harris_uni_core`, `harris_uni_core_cap`, `iodine_swab`, `medical_gloves`, `medical_infusion_bag`, `mercury_thermometer`, `needle`, `paperbox`, `pill`, `plastic_medical_bag`, `plastic_medical_bottle`, `reagent_tube`, `reagent_tube_cap`, `scalpel`, `single_channel_pipette`, `syringe`, `transferpettor_glass`, `transferpettor_plastic`, `tweezer_metal`, `tweezer_plastic`, `unguent`.

---

## 3. Existing API Connections & ML Integration Status

- **Frontend ↔ Backend API Connection:** Wired in `frontend/src/services/api.js` using `VITE_API_BASE_URL` (`frontend/.env` currently sets `http://localhost:5000/api`). All dashboard, auth, upload, review, and analytics views consume Axios services (`authService`, `systemService`, `adminService`, `operatorService`, `reviewerService`).
- **ML Integration Status:** **Not Ready (`MODEL_NOT_READY`)**. `SafeSortInferenceService` exists in `backend/app/ml/inference_service.py` and `POST /api/predictions` is wired, but no trained checkpoint exists in `backend/models/`, and `ModelMetadata.model_status` is `"not_ready"`. Submitting an image currently returns HTTP `503`.

---

## 4. Missing Components & Problems That Need Fixing

1. **Dataset Path Mismatch in Backend Config & Database:**
   - `backend/.env` and `backend/config/settings.py` default `MEDBIN_DATASET_PATH` to `../ml_training/dataset/medbin`, whereas the actual downloaded dataset resides directly in `../ml_training/dataset`. `DatasetMetadata` in MySQL currently shows `"not_configured"`.
2. **Unused Root Category (`id=0`) in COCO Annotations:**
   - `ml_training/inspect_dataset.py` currently collects every entry in `categories`, which would mistakenly treat unused container `id=0` (`MedicalWaste2-ECVu-...`) as a 38th class unless filtered by active annotation usage.
3. **Bounding-Box-Only Cropping vs. Required COCO Segmentation Cropping:**
   - Existing `ml_training/preprocessing/prepare_crops.py` uses bounding-box crops (`image.crop(...)`) and ignores COCO polygon `segmentation` masks. For stacked/cluttered MedBin images, segmentation-masked object extraction is required (with bbox fallback only if invalid).
4. **Missing Required ML Validation & Dataset Scripts (`ml_training/`):**
   - Missing required top-level scripts: `validate_annotations.py`, `generate_crops.py`, `prepare_classification_dataset.py`, `dataset_loader.py`, `inference.py`, dataset configuration JSON, and `ml_training/processed_dataset/`.
5. **Cross-Split Duplicates & Unbalanced Official `test/` Coverage:**
   - `train` contains 2 internal duplicate SHA-256 hashes (`1664` images vs `1662` unique hashes), and `train` vs `valid` shares `2` duplicate SHA-256 hashes and `92` shared base filename prefixes (`*.rf.*`).
   - Official `test/` has only `29` images and omits **11 classes** (`Bloody_objects`, `Oxygen_cylinder`, `Radioactive_objects`, `bandage`, `blade`, `glass_bottle`, `medical_infusion_bag`, `mercury_thermometer`, `needle`, `scalpel`, `transferpettor_glass`). A **source-image-grouped stratified split** (deduplicated by image content hash & base source prefix) is required so all 37 classes can be evaluated cleanly without source-image leakage.
6. **Unverified 5-Category WHO Waste Mapping:**
   - Must verify the official MedBin 5-category WHO mapping (`Infectious`, `Sharps`, `Pharmaceutical`, `Radioactive`, `General`) against the MedBin paper/codebase for all 37 active classes before training/mapping.
7. **Backend Service Modularization & Missing Endpoint (`backend/app/services/`):**
   - Logic currently sits inside `backend/app/ml/`. Section 7 specifies structured service modules under `backend/app/services/`: `image_service.py`, `preprocessing_service.py`, `prediction_service.py`, `ood_service.py`, `uncertainty_service.py`, `calibration_service.py`, `rejection_service.py`, `gradcam_service.py`.
   - `GET /api/dataset/status` endpoint is currently missing (only admin-scoped `/api/admin/dataset` exists).
8. **Frontend Env Base URL & Model-Not-Ready Text Alignment:**
   - `frontend/src/services/api.js` expects `VITE_API_BASE_URL` with `/api` suffix (`http://localhost:5000/api`), whereas if configured as `http://localhost:5000` (Section 8 example), requests would miss the `/api` prefix unless normalized automatically.
   - `OperatorUploadPage.jsx` should display the exact message `"Machine learning model is not configured. Please contact the administrator."` when the model is not ready.
9. **No Trained Model Checkpoint or Calibrated Parameters Yet:**
   - `backend/models/` has no `efficientnet_b0_medbin.pth` checkpoint or `model_config.json`, and `ModelMetadata` / `DatasetMetadata` in MySQL are unpopulated.

---

## 5. Next Execution Phase

- **Next Phase:** **PHASE 2 — MedBin dataset inspection and validation.**
  - Update dataset path config (`ml_training/dataset`), verify the official 5-category WHO mapping from MedBin references, implement `inspect_dataset.py` (fixing `id=0` filtering and base-prefix duplicate detection) + `validate_annotations.py` + dataset config JSON, and verify all dataset inspection/validation checks pass before generating segmentation crops in Phase 3.
