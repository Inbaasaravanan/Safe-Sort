# Localization and Multi-Object Detection Report

**Model Checkpoint:** [`backend/models/v3/medbin_localizer_v3.pth`](backend/models/v3/medbin_localizer_v3.pth)  
**Training Script:** [`ml_training/train_medbin_localizer.py`](ml_training/train_medbin_localizer.py)  
**Inference Service:** [`backend/app/ml/localizer_service.py`](backend/app/ml/localizer_service.py)  
**Evaluation JSON:** [`ml_training/reports/v3/localizer_evaluation_report.json`](ml_training/reports/v3/localizer_evaluation_report.json)  

---

## 1. Real-World Localization Rationale

MedBin images (`640x640`) are predominantly **multi-object cluttered biomedical scenes** (`1,147` multi-object images in train, `269` in valid, `28` in test covering `7,038` COCO annotations total; test averages `~7.2` objects per image), whereas closed-set classifiers operate best on isolated single-object crops. Similarly, real-world tabletop captures (such as Medical Waste 4.0 `1920x1080` RGB frames or webcam captures) feature substantial background around the waste object.

We investigated two complementary localization tiers without disturbing any existing `v1`/`v2` models:
1. **Training-Free Uniform / GrabCut Foreground Normalization (`USE_ROBUST_FOREGROUND_PREPROCESSING`):** Tightly isolates single items on uniform or mildly textured trays before `224x224` classification.
2. **Trained Anchor-Free Spatial ROI Localizer (`MedBinSpatialLocalizer`, `USE_LOCALIZER_DETECTOR`):** A lightweight FPN-lite center-heatmap + box `(w, h)` + sub-cell `(dx, dy)` head over `EfficientNet-B0` strides 16 & 32 (`320x320 -> 20x20` grid), trained directly on MedBin's `1,664` COCO scene images on RTX 2050 CUDA.

---

## 2. Measured Multi-Object Localization Benchmarks (RTX 2050 CUDA)

Trained for `16` epochs (`best_val_loss = 0.2747` at Epoch 8):

| MedBin COCO Scene Split | Scene Images | GT Bounding Boxes (`>= 8px`) | Recall @ IoU=0.50 | Recall @ IoU=0.30 | Mean Best IoU | Mean GPU Latency |
|---|---|---|---|---|---|---|
| **Validation (`valid`)** | `426` | `1,283` | **`73.03%`** | **`84.80%`** | `0.5982` | `26.45 ms` |
| **Test (`test`)** | `29` | `209` (~`7.2` items/scene) | **`54.07%`** | **`72.25%`** | `0.4823` | `25.84 ms` |

---

## 3. Clinical Multi-Object Runtime Safety Integration

When `USE_LOCALIZER_DETECTOR=true` in [`PredictionService`](backend/app/services/prediction_service.py):
- `propose_object_rois()` runs on every uploaded image with NMS (`iou=0.45`, `score_thresh=0.40`, `max_boxes=5`).
- Detected object bounding boxes are persisted in `quality_details["multi_object_detections"]` and exposed via `prediction.multi_object_detections`.
- If `>= 2` distinct spatial objects are detected in a single capture frame, `localization_uncertain=True` flags the prediction for operator inspection (`Multiple Objects Localized` notice in UI) so mixed-waste trays are separated rather than binned blindly into a single bin.
