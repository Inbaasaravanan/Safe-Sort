# SAFE-SORT GPU & CUDA Diagnostic Report

Generated directly from synchronized hardware execution and benchmark runs (`ml_training/benchmark_gpu_vs_cpu.py`) against the preserved production checkpoint (`backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth`).

---

## 1. Hardware, Driver & Environment Verification

| Property | Measured Value |
| :--- | :--- |
| **GPU Model** | `NVIDIA GeForce RTX 2050` |
| **NVIDIA Driver Version** | `617.42` |
| **Total GPU VRAM** | `4096 MiB` (`4095.5 MB` via PyTorch CUDA properties) |
| **Free GPU VRAM (Pre-Benchmark)** | `3251 MiB` (`712 MiB` system display/desktop baseline) |
| **Python Interpreter** | `C:\Python314\python.exe` (`Python 3.14.7`, global system environment) |
| **PyTorch Version** | `2.15.0+cu132` |
| **CUDA Build Reported by PyTorch** | `13.2` (`torch.cuda.is_available() == True`) |
| **TorchVision / OpenCV / scikit-learn** | `0.29.2+cu132` / `5.1.0` / `1.9.1` |

---

## 2. Actual Device Placement & GPU Memory Footprint

Verified directly inside live PyTorch assertions (`test_flagged_improvements_and_gpu.py` & `benchmark_gpu_vs_cpu.py`):

- **Configured Runtime Device:** `device = torch.device("cuda" if torch.cuda.is_available() else "cpu")` (`active_device == "cuda"`).
- **Model Parameters (`EfficientNet-B0`, `37` classes):** `cuda` (`next(model.parameters()).device.type == "cuda"`).
- **Feature Reference Bank (`5,572 x 1,280` gallery + Mahalanobis centroids & precision matrix):** Cached on `cuda` (`gallery_tensor_device == "cuda"`) once at checkpoint load via `prepare_gpu_feature_bank()` in `backend/app/services/feature_ood_service.py`.
- **VRAM Progression During Lifecycle:**
  - Before model load (`PyTorch process init`): **`0.00 MB`**
  - After loading EfficientNet-B0 weights + caching normalized `5,572 x 1,280` gallery + Mahalanobis tensors on CUDA: **`50.75 MB`**
  - Peak GPU memory during single-image inference (`backbone + Energy + kNN + 20x batched MC Dropout + Grad-CAM`): **`143.50 MB`**
  - Peak GPU memory during `batch=64` dataset inference (`valid`, `719` crops): **`740.08 MB`** (`18.1%` of `4095.5 MB` total VRAM)

---

## 3. CPU vs. CUDA Benchmark (Warmed-Up + `torch.cuda.synchronize()`)

All timings measured with explicit warmup passes (`3` CPU / `5` CUDA), synchronized CUDA timing (`torch.cuda.synchronize()` before and after each run), and `non_blocking=True` pinned-memory transfers for batch evaluation:

### 3.1 Single-Image End-to-End Inference (`batch=1`)
*(Includes deterministic `EfficientNet-B0` forward pass, Energy `s_E`, Cosine `k-NN` against `5,572` gallery vectors + Mahalanobis distance, `N=20` BatchNorm-locked MC Dropout uncertainty, and `Grad-CAM` overlay generation + PNG save)*

| Execution Mode | Mean Latency (ms) | Median Latency (ms) | Peak VRAM | Speedup vs. CPU |
| :--- | :---: | :---: | :---: | :---: |
| **CPU Baseline (`model.to("cpu")`, loop MC, NumPy k-NN)** | `369.34 ms` | `371.27 ms` | — | `1.00x` |
| **CUDA Primary (`NVIDIA GeForce RTX 2050`, single-pass backbone, GPU k-NN, batched 20x MC)** | **`102.55 ms`** | **`98.14 ms`** | `143.50 MB` | **`3.60x`** |

*(Note: `~102 ms` end-to-end single-image time includes CPU OpenCV colormap blending and PNG disk encoding inside Grad-CAM visualization.)*

### 3.2 Batch Dataset Inference (`valid` Split, `719` Images, `batch_size=64`)

| Execution Mode | Total Elapsed (ms) | Throughput (img/s) | Peak VRAM | Speedup vs. CPU | Max Prob Diff vs. FP32 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CPU (`batch=64`)** | `20,258.98 ms` | `35.49 img/s` | — | `1.00x` | `0.0` (ref) |
| **CUDA FP32 (`pin_memory=True`, `non_blocking=True`)** | **`4,655.07 ms`** | **`154.46 img/s`** | `740.08 MB` | **`4.35x`** | `0.0` (ref) |
| **CUDA `torch.amp.autocast('cuda')` (Evaluated & Disabled)** | `11,080.40 ms` | `64.89 img/s` | `740.08 MB` | `1.83x` | **`0.01938` (`1.94 pp` drift)** |

> **Why Inference Runs in CUDA FP32 Rather Than AMP FP16:**  
> Empirically, `torch.amp.autocast('cuda')` on EfficientNet-B0's `224x224` depthwise separable convolutions on RTX 2050 ran **`2.38x` slower** (`11.08s` vs `4.66s`) due to FP16/FP32 cast overhead on small kernels and introduced up to **`0.01938`** (`1.94 percentage points`) probability deviation relative to FP32 — which can alter temperature-scaled softmax margins and Helmholtz energy (`logsumexp`) near calibrated OOD boundaries. Keeping production inference in **CUDA FP32** is strictly both **faster** and **numerically exact**.

---

## 4. GPU vs. CPU Operation Audit

### Operations Executing on CUDA GPU (`RTX 2050`)
1. **EfficientNet-B0 model weights & forward inference** (`PredictionService._ensure_loaded()` -> `.to(self._device)`).
2. **Single-pass backbone penultimate pooling (`1280-d`) + deterministic classification logits** inside `torch.inference_mode()` (eliminating the previous 3x redundant `model.features()` passes per upload).
3. **Batch dataset evaluation & validation/test signal extraction** (`audit_baseline_pipeline.py`, `tune_valid_pipeline.py`, `evaluate_after_upgrade.py`, `benchmark_gpu_vs_cpu.py`).
4. **Batched 20-pass MC Dropout** (`estimate_mc_uncertainty_from_pooled(..., batched=True)` executes `[20, 1280]` stochastic classifier passes in one vectorized GPU pass while keeping every `BatchNorm2d` module strictly in `.eval()` mode).
5. **Cosine `k-NN` (`5,572 x 1,280`) gallery similarity & Mahalanobis diagnostics** (`compute_feature_space_similarity_gpu()` on GPU-resident tensors).
6. **Helmholtz Energy (`logsumexp(logits)`) & Temperature Scaling (`softmax(logits / T*)`)** (`ood_service.py`, `calibration_service.py`).
7. **Grad-CAM forward activations & backward spatial gradients (`features[-1]`)** (`backend/app/ml/gradcam.py`).
8. **Multi-scale spatial CNN attention maps (`features[4, 6, 8]`)** inside `robust_localize_and_normalize_foreground()` (`backend/app/ml/preprocessing.py`).

### Operations Remaining on CPU (and Why)
1. **Uploaded File I/O & Validation (`Pillow`, `image_service.py`):** Compressed JPEG/PNG/WEBP byte decoding and EXIF/integrity verification run on CPU.
2. **Image Quality Metrics (`image_quality_service.py`):** OpenCV `Laplacian`, exposure clipping counts, and pixel std run quickly on CPU (`< 2 ms`).
3. **GrabCut Boundary Refinement & Scharr/Lab Morphology (`preprocessing.py`):** OpenCV `cv2.grabCut`, `cv2.connectedComponentsWithStats`, and `cv2.Scharr` on `<= 240px` frames have no native PyTorch/CUDA equivalent in OpenCV `5.1.0` CPU wheels and take CPU execution cleanly as fallbacks while CNN spatial saliency runs on CUDA.
4. **Grad-CAM Heatmap Colormap & PNG Overlay Encoding (`gradcam.py`):** `cv2.applyColorMap` + PNG disk write happen on CPU after receiving the `[7, 7]` CAM tensor from CUDA.
5. **Hazard Cost Matrix Aggregation (`decision_engine.py`), Flask HTTP Routing & MySQL Persistence (`SQLAlchemy` / `PyMySQL`):** Scalar arithmetic (`37` floats) and relational DB I/O belong strictly on CPU.

---

## 5. Reproduction Command

```powershell
python ml_training/benchmark_gpu_vs_cpu.py
```
Results are saved automatically to [ml_training/reports/v2/gpu_benchmark_results.json](file:///i:/Safe%20Sort%20Project/ml_training/reports/v2/gpu_benchmark_results.json).
