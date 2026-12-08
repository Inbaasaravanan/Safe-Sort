"""
Synchronized GPU vs CPU Benchmark & Diagnostics for SAFE-SORT (Section 13).
Verifies:
  - GPU hardware, NVIDIA driver version, PyTorch + CUDA build
  - Actual CUDA parameter/tensor device placement & VRAM usage delta
  - Warmed-up, cuda.synchronize()-guarded CPU vs GPU timings:
      * Single-image end-to-end ML pipeline (backbone + kNN + 20x MC Dropout + Grad-CAM)
      * Batch=64 inference over held-out validation split (719 crops)
      * FP32 vs torch.amp.autocast('cuda') precision agreement check
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.gradcam import generate_gradcam_overlay
from app.ml.preprocessing import preprocess_for_inference, validate_and_load_rgb
from app.services.feature_ood_service import (
    compute_feature_space_similarity,
    compute_feature_space_similarity_gpu,
    extract_backbone_embedding,
    prepare_gpu_feature_bank,
)
from app.services.ood_service import compute_energy_ood
from app.services.uncertainty_service import (
    estimate_mc_uncertainty,
    estimate_mc_uncertainty_from_pooled,
)
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.preprocessing.transforms import get_eval_transforms


def _query_nvidia_smi() -> dict:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "gpu_name": parts[0] if len(parts) > 0 else "Unknown",
            "driver_version": parts[1] if len(parts) > 1 else "Unknown",
            "memory_total": parts[2] if len(parts) > 2 else "Unknown",
            "memory_free": parts[3] if len(parts) > 3 else "Unknown",
            "memory_used": parts[4] if len(parts) > 4 else "Unknown",
        }
    except Exception as exc:
        return {"error": str(exc)}


def _single_image_cpu_pipeline(model_cpu, tensor_cpu, rgb, feature_bank, temperature, n_passes, ood_params, tmp_cam):
    model_cpu.eval()
    with torch.no_grad():
        det_logits = model_cpu(tensor_cpu)
    _ = compute_energy_ood(det_logits, ood_params)
    emb = extract_backbone_embedding(model_cpu, tensor_cpu)
    _ = compute_feature_space_similarity(emb, feature_bank)
    mc = estimate_mc_uncertainty(
        model_cpu, tensor_cpu, temperature=temperature, n_passes=n_passes, batched=False
    )
    pred_idx = int(np.argmax(mc["mean_probs"]))
    generate_gradcam_overlay(model_cpu, tensor_cpu, rgb, pred_idx, tmp_cam)
    return pred_idx


def _single_image_gpu_pipeline(model_gpu, tensor_gpu, rgb, gpu_bank, temperature, n_passes, ood_params, tmp_cam):
    model_gpu.eval()
    with torch.inference_mode():
        pooled = torch.flatten(model_gpu.avgpool(model_gpu.features(tensor_gpu)), 1)
        det_logits = model_gpu.classifier(pooled)
    _ = compute_energy_ood(det_logits, ood_params)
    _ = compute_feature_space_similarity_gpu(pooled, gpu_bank)
    mc = estimate_mc_uncertainty_from_pooled(
        model_gpu, pooled, temperature=temperature, n_passes=n_passes, batched=True
    )
    pred_idx = int(np.argmax(mc["mean_probs"]))
    generate_gradcam_overlay(model_gpu, tensor_gpu, rgb, pred_idx, tmp_cam)
    return pred_idx


def main():
    ckpt_path = REPO_ROOT / "backend" / "models" / "v2" / "efficientnet_b0_medbin_v2_calibrated.pth"
    bundle = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    class_names = bundle["class_names"]
    temperature = float((bundle.get("calibration") or {}).get("temperature", 1.0))
    ood_params = bundle["ood_params"]
    feature_bank = bundle["feature_bank"]
    n_passes = int(bundle.get("mc_passes", 20))
    dropout_p = float(bundle.get("dropout_p", 0.35))

    smi = _query_nvidia_smi()
    cuda_avail = torch.cuda.is_available()

    # Sample syringe test image
    sample_path = next((REPO_ROOT / "ml_training" / "processed_dataset" / "test" / "syringe").glob("*.png"))
    rgb = validate_and_load_rgb(sample_path)
    tensor_cpu = preprocess_for_inference(rgb, 224)

    # 1. CPU Single-image benchmark
    model_cpu = build_efficientnet_b0(len(class_names), dropout_p, pretrained=False)
    model_cpu.load_state_dict(bundle["state_dict"])
    model_cpu.to("cpu").eval()

    tmp_dir = Path(tempfile.mkdtemp())
    tmp_cam = tmp_dir / "cam.png"

    for _ in range(3):
        _single_image_cpu_pipeline(model_cpu, tensor_cpu, rgb, feature_bank, temperature, n_passes, ood_params, tmp_cam)
    cpu_times = []
    for _ in range(20):
        t0 = time.perf_counter()
        _single_image_cpu_pipeline(model_cpu, tensor_cpu, rgb, feature_bank, temperature, n_passes, ood_params, tmp_cam)
        cpu_times.append((time.perf_counter() - t0) * 1000.0)

    # CPU Batch=64 benchmark on valid (719)
    val_ds = ImageFolder(str(REPO_ROOT / "ml_training" / "processed_dataset" / "valid"), transform=get_eval_transforms(224))
    val_loader_cpu = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    t_b0 = time.perf_counter()
    with torch.no_grad():
        for xb, _ in val_loader_cpu:
            _ = model_cpu(xb)
    cpu_batch_ms = (time.perf_counter() - t_b0) * 1000.0

    results = {
        "python_exe": sys.executable,
        "python_version": sys.version.split()[0],
        "pytorch_version": torch.__version__,
        "cuda_available": cuda_avail,
        "torch_cuda_version": torch.version.cuda,
        "nvidia_smi": smi,
        "single_image_cpu_ms_mean": round(float(np.mean(cpu_times)), 2),
        "single_image_cpu_ms_median": round(float(np.median(cpu_times)), 2),
        "valid_batch64_cpu_ms": round(cpu_batch_ms, 2),
    }

    if cuda_avail:
        dev = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(dev)
        vram_before_mb = torch.cuda.memory_allocated(dev) / (1024 ** 2)

        model_gpu = build_efficientnet_b0(len(class_names), dropout_p, pretrained=False)
        model_gpu.load_state_dict(bundle["state_dict"])
        model_gpu.to(dev).eval()
        gpu_bank = prepare_gpu_feature_bank(feature_bank, dev)
        tensor_gpu = tensor_cpu.to(dev, non_blocking=True)

        vram_loaded_mb = torch.cuda.memory_allocated(dev) / (1024 ** 2)

        # Warmup + verify actual device placement
        assert next(model_gpu.parameters()).device.type == "cuda"
        assert tensor_gpu.device.type == "cuda"
        assert gpu_bank["gallery_t"].device.type == "cuda"

        for _ in range(5):
            _single_image_gpu_pipeline(model_gpu, tensor_gpu, rgb, gpu_bank, temperature, n_passes, ood_params, tmp_cam)
        torch.cuda.synchronize(dev)

        gpu_times = []
        for _ in range(30):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _single_image_gpu_pipeline(model_gpu, tensor_gpu, rgb, gpu_bank, temperature, n_passes, ood_params, tmp_cam)
            torch.cuda.synchronize(dev)
            gpu_times.append((time.perf_counter() - t0) * 1000.0)

        vram_peak_single_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

        # Batch=64 pinned-memory CUDA benchmark on valid (719) FP32 vs AMP
        val_loader_gpu = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0, pin_memory=True)
        # Warmup one batch
        xb0, _ = next(iter(val_loader_gpu))
        with torch.inference_mode():
            _ = model_gpu(xb0.to(dev, non_blocking=True))
        torch.cuda.synchronize(dev)

        t_g0 = time.perf_counter()
        probs_fp32 = []
        with torch.inference_mode():
            for xb, _ in val_loader_gpu:
                lg = model_gpu(xb.to(dev, non_blocking=True))
                probs_fp32.append(F.softmax(lg / temperature, dim=1).cpu())
        torch.cuda.synchronize(dev)
        gpu_batch_fp32_ms = (time.perf_counter() - t_g0) * 1000.0

        t_a0 = time.perf_counter()
        probs_amp = []
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            for xb, _ in val_loader_gpu:
                lg = model_gpu(xb.to(dev, non_blocking=True))
                probs_amp.append(F.softmax(lg.float() / temperature, dim=1).cpu())
        torch.cuda.synchronize(dev)
        gpu_batch_amp_ms = (time.perf_counter() - t_a0) * 1000.0

        p32 = torch.cat(probs_fp32, dim=0)
        pamp = torch.cat(probs_amp, dim=0)
        max_amp_diff = float(torch.max(torch.abs(p32 - pamp)).item())
        vram_peak_batch_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)

        results.update(
            {
                "cuda_device_name": torch.cuda.get_device_name(0),
                "cuda_total_vram_mb": round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 2), 2),
                "model_param_device": next(model_gpu.parameters()).device.type,
                "gallery_tensor_device": gpu_bank["gallery_t"].device.type,
                "vram_before_load_mb": round(vram_before_mb, 2),
                "vram_after_model_and_bank_mb": round(vram_loaded_mb, 2),
                "vram_peak_single_infer_mb": round(vram_peak_single_mb, 2),
                "vram_peak_batch64_mb": round(vram_peak_batch_mb, 2),
                "single_image_gpu_ms_mean": round(float(np.mean(gpu_times)), 2),
                "single_image_gpu_ms_median": round(float(np.median(gpu_times)), 2),
                "single_image_speedup": round(float(np.mean(cpu_times)) / max(float(np.mean(gpu_times)), 1e-3), 2),
                "valid_batch64_gpu_fp32_ms": round(gpu_batch_fp32_ms, 2),
                "valid_batch64_gpu_amp_ms": round(gpu_batch_amp_ms, 2),
                "batch64_speedup_fp32": round(cpu_batch_ms / max(gpu_batch_fp32_ms, 1e-3), 2),
                "amp_vs_fp32_max_prob_diff": round(max_amp_diff, 6),
            }
        )

    out_path = REPO_ROOT / "ml_training" / "reports" / "v2" / "gpu_benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
