# SAFE-SORT

**An Uncertainty-Aware Open-Set Deep Learning Framework for Reliable Biomedical Waste Classification and Intelligent Rejection**

## Overview

SAFE-SORT is a full-stack healthcare AI software framework trained on the **MedBin** COCO-segmentation biomedical waste dataset (`37` verified active classes, `7,034` segmentation-masked crops split without source-image leakage) using **EfficientNet-B0**, **Energy-Based OOD Detection**, **Monte Carlo Dropout**, **Temperature Scaling**, **Risk-Sensitive Rejection**, and **Grad-CAM** explanations with **Human-in-the-Loop Verification**.

> **Disclaimer:** SAFE-SORT is an academic research and software engineering project. It is not officially endorsed by the World Health Organization (WHO) or any medical institution.

## Architecture Overview

- `frontend/` — React.js + Vite + Recharts + Lucide React web application (Public landing, auth, and protected role-based workspaces for Admin, Operator, and Supervisor).
- `backend/` — Python + Flask REST API + SQLAlchemy ORM (MySQL 8.0 / SQLite) + modular ML services (`image_service`, `preprocessing_service`, `ood_service`, `uncertainty_service`, `calibration_service`, `rejection_service`, `gradcam_service`, `prediction_service`) + JWT & RBAC authorization.
- `ml_training/` — MedBin dataset inspection, annotation validation, COCO polygon segmentation crop generation, leak-free split builder, EfficientNet-B0 trainer (with `--resume` and CUDA 4 GB VRAM support), Temperature Scaling, Energy OOD + MC Dropout calibration, honest evaluation, and Google Colab GPU notebook.
- `docs/` — Setup, MedBin dataset setup, model training, and REST API documentation.

## Completed Integration Phases

- [x] Phase 1: Project audit ([PROJECT_INTEGRATION_AUDIT.md](PROJECT_INTEGRATION_AUDIT.md)).
- [x] Phase 2: MedBin dataset inspection (`2,119` images, `7,038` annotations, `37` active classes) and annotation validation.
- [x] Phase 3: COCO segmentation-masked crop extraction (`7,034` crops, `0` skipped) and zero-leakage source-grouped splits (`5,572` train / `719` valid / `743` test).
- [x] Phase 4: EfficientNet-B0 training and test evaluation (`90.31%` baseline -> `92.06%` improved test accuracy).
- [x] Phase 5: Temperature Scaling (`T* = 0.9785`, test ECE `0.0475 -> 0.0429`), Energy OOD + MC Dropout uncertainty (`96.18%` selective accuracy at `91.52%` coverage; `0.8520` OOD probe AUROC).
- [x] Phase 6–8: MySQL 8.0 (`safe_sort`) synchronization, Flask service endpoints, and React frontend integration.
- [x] Phase 9: Complete `pytest` backend, dataset, ML, and end-to-end tests + frontend production build verification.
- [x] Upgraded Open-Set & Uncertainty Release (`v2`): Clean deduplicated `processed_dataset_v2`, Real Open-Set Protocol `P1` (`32` known vs `5` held-out unseen MedBin classes), training-only penultimate feature-space cosine `k-NN` + Mahalanobis check + MC Dropout + Energy OOD multi-signal fusion, image suitability audit, Top-3 class probabilities & `ACCEPT / MANUAL REVIEW / REJECT-UNKNOWN` React UI, and MySQL persistence ([SAFE_SORT_RESEARCH_REPORT.md](SAFE_SORT_RESEARCH_REPORT.md)).

## Quick Start (Windows 11 — Global Python)

Terminal 1 — Backend (`http://127.0.0.1:5000`):
```powershell
cd "I:\Safe Sort Project\backend"
python run.py
```

Terminal 2 — Frontend (`http://localhost:5173`):
```powershell
cd "I:\Safe Sort Project\frontend"
npm run dev
```

See [docs/setup.md](docs/setup.md) and [docs/model_training.md](docs/model_training.md) for MySQL configuration, dependency installation (`python -m pip install -r backend\requirements.txt`), and training/evaluation commands.
