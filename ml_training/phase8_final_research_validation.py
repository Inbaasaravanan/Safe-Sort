"""
Phase 8: Unified Research Ablation Consolidation, GPU Telemetry & Final Charting.

Combines verified empirical metrics across Phases 1–6 and benchmarks actual
RTX 2050 CUDA VRAM & inference latency without fabricated numbers.

Outputs under ml_training/reports/v3/:
  - final_research_validation_report.json
  - v3_final_ablation_chart.png
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchvision.models import efficientnet_b0

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.ml.localizer_service import load_localizer_checkpoint, propose_object_rois
from app.services.feature_ood_service import compute_feature_space_similarity_gpu, prepare_gpu_feature_bank
from app.services.ood_service import compute_energy_ood
from app.services.uncertainty_service import estimate_mc_uncertainty_from_pooled


def _measure_gpu_telemetry(device: torch.device) -> dict:
    v3_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "efficientnet_b0_safesort_v3_expanded.pth"
    loc_ckpt = REPO_ROOT / "backend" / "models" / "v3" / "medbin_localizer_v3.pth"
    bundle = torch.load(v3_ckpt, map_location="cpu", weights_only=False)
    cls_n = len(bundle["class_names"])

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model = efficientnet_b0(weights=None)
    in_f = model.classifier[1].in_features
    model.classifier = torch.nn.Sequential(
        torch.nn.Dropout(p=float(bundle.get("dropout_p", 0.35)), inplace=False),
        torch.nn.Linear(in_f, cls_n),
    )
    model.load_state_dict(bundle["state_dict"])
    model.to(device).eval()
    gpu_bank = prepare_gpu_feature_bank(bundle["feature_bank"], device)
    loc_model, loc_size = load_localizer_checkpoint(loc_ckpt, device)

    x_dummy = torch.randn(1, 3, 224, 224, device=device)
    loc_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    T = float(bundle["calibration"]["temperature"])

    # Warm-up
    for _ in range(3):
        with torch.inference_mode():
            p = torch.flatten(model.avgpool(model.features(x_dummy)), 1)
            lg = model.classifier(p)
            _ = compute_energy_ood(lg, ood_params=bundle["ood_params"])
            _ = compute_feature_space_similarity_gpu(p, gpu_bank)
            _ = estimate_mc_uncertainty_from_pooled(model, p, temperature=T, n_passes=20, batched=True)
            _ = propose_object_rois(loc_model, loc_rgb, device, input_size=loc_size)

    if device.type == "cuda":
        torch.cuda.synchronize()

    cls_times, loc_times = [], []
    for _ in range(30):
        t0 = time.perf_counter()
        with torch.inference_mode():
            p = torch.flatten(model.avgpool(model.features(x_dummy)), 1)
            lg = model.classifier(p)
            _ = compute_energy_ood(lg, ood_params=bundle["ood_params"])
            _ = compute_feature_space_similarity_gpu(p, gpu_bank)
            _ = estimate_mc_uncertainty_from_pooled(model, p, temperature=T, n_passes=20, batched=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        cls_times.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        _ = propose_object_rois(loc_model, loc_rgb, device, input_size=loc_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        loc_times.append((time.perf_counter() - t1) * 1000.0)

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "peak_vram_mb": peak_vram_mb,
        "classifier_plus_mc20_plus_knn_mean_ms": round(float(np.mean(cls_times)), 2),
        "classifier_plus_mc20_plus_knn_p95_ms": round(float(np.percentile(cls_times, 95)), 2),
        "spatial_localizer_mean_ms": round(float(np.mean(loc_times)), 2),
        "spatial_localizer_p95_ms": round(float(np.percentile(loc_times, 95)), 2),
    }


def _plot_ablation_chart(cmp_data: dict, rej_data: dict, ood_ab_data: dict, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Known Selective Accuracy vs Coverage across models (test_medbin n=793)
    ta = cmp_data["track_a_v3_split_test_medbin_n793"]
    labels = ["Clean 37-cls\nClosed", "Clean 37-cls\nSAFE-SORT", "V3 41-cls\nSAFE-SORT", "V3 41-cls\n+ BMW Guard"]
    accs = [
        ta["clean_37cls_closed_baseline"]["selective_accuracy"] * 100,
        ta["clean_37cls_safesort_calibrated"]["selective_accuracy"] * 100,
        ta["v3_safesort_expanded_41cls_no_ctx_guard"]["selective_accuracy"] * 100,
        ta["v3_safesort_expanded_41cls_with_ctx_guard"]["selective_accuracy"] * 100,
    ]
    covs = [
        ta["clean_37cls_closed_baseline"]["accept_rate"] * 100,
        ta["clean_37cls_safesort_calibrated"]["accept_rate"] * 100,
        ta["v3_safesort_expanded_41cls_no_ctx_guard"]["accept_rate"] * 100,
        ta["v3_safesort_expanded_41cls_with_ctx_guard"]["accept_rate"] * 100,
    ]
    x = np.arange(len(labels))
    w = 0.36
    axes[0].bar(x - w / 2, accs, w, label="Selective Accuracy (%)", color="#1D4ED8")
    axes[0].bar(x + w / 2, covs, w, label="Accept Coverage (%)", color="#10B981")
    axes[0].set_ylim(70, 102)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Clean Zero-Leakage Selective Accuracy vs Coverage (MedBin Test)")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8)

    # Right: Real Non-Biomedical COCO OOD AUROC across methods
    ab = ood_ab_data.get("independent_test_id_vs_coco_crops", {})
    methods = [
        k
        for k in (
            "max_softmax_probability",
            "energy_based_ood",
            "mc_mutual_information",
            "cosine_knn",
            "fused_ood_familiarity",
            "fused_reliability_v2",
        )
        if k in ab
    ]
    m_names = {
        "max_softmax_probability": "MSP",
        "energy_based_ood": "Energy",
        "mc_mutual_information": "MC MI",
        "cosine_knn": "Cosine k-NN",
        "fused_ood_familiarity": "Fused Fam.",
        "fused_reliability_v2": "Rel. R(x)",
    }
    if methods:
        aurocs = [ab[m]["auroc"] * 100 for m in methods]
        bars = axes[1].bar([m_names[m] for m in methods], aurocs, color="#0F766E")
        axes[1].set_ylim(45, 103)
        axes[1].set_ylabel("OOD AUROC (%)")
        axes[1].set_title("Real Non-Biomedical OOD Separation (COCO val2017 vs V3 Known)")
        axes[1].grid(axis="y", alpha=0.25)
        for b, v in zip(bars, aurocs):
            axes[1].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rep_dir = REPO_ROOT / "ml_training" / "reports" / "v3"
    rep_dir.mkdir(parents=True, exist_ok=True)

    def _load(name: str):
        p = rep_dir / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}

    leak = _load("dataset_leakage_report.json")
    cmp_rep = _load("updated_comparison_report.json")
    real_ood = _load("v3_real_ood_report.json")
    real_ood_ab = _load("v3_ood_ablation_report.json")
    unseen_ood = _load("v3_unseen_class_report.json")
    unc_rep = _load("uncertainty_ablation_report.json")
    rej_rep = _load("rejection_ablation_report.json")
    dom_rep = _load("domain_shift_report.json")
    multi_rep = _load("multi_object_detection_report.json")
    cls_rep = _load("classification_reliability_report.json")

    telemetry = _measure_gpu_telemetry(device)
    _plot_ablation_chart(cmp_rep, rej_rep, real_ood_ab, rep_dir / "v3_final_ablation_chart.png")

    unified = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "gpu_and_latency_telemetry": telemetry,
        "phase1_data_integrity": {
            "cross_gen_leakage_detected_in_legacy_report": leak.get("cross_generation_v1_fit_vs_v3_test", {}).get("v1_train_valid_vs_v3_test_medbin_sha256_count"),
            "track_a_v3_test_medbin": cmp_rep.get("track_a_v3_split_test_medbin_n793"),
            "track_a_external_oakd": cmp_rep.get("track_a_external_oakd_camera_n201"),
            "track_b_strictly_unseen": cmp_rep.get("track_b_strictly_unseen_across_all_models"),
        },
        "phase2_real_openset_recognition": {
            "unseen_biomedical_36_vs_5_metrics": unseen_ood.get("signal_ablation"),
            "unseen_biomedical_36_vs_5_decisions": unseen_ood.get("decision_engine_summary"),
            "real_coco_non_biomedical_ood": real_ood_ab.get("independent_test_id_vs_coco_crops"),
            "engine_decisions_on_real_coco_test_ood": real_ood.get("decision_engine_known_vs_real_ood_crops"),
            "engine_decisions_on_full_coco_scenes": real_ood.get("decision_engine_full_ood_scenes"),
        },
        "phase3_uncertainty_estimation": {
            "production_v3_summary": unc_rep.get("production_v3_head_mc"),
            "experimental_spatial_mc_summary": unc_rep.get("experimental_v3_spatial_mc"),
            "adoption_decision": unc_rep.get("model_adoption_decision"),
        },
        "phase4_intelligent_rejection_ablations": rej_rep.get("ablations"),
        "phase5_domain_shift_and_multi_object": {
            "preprocessing_ablation": dom_rep.get("clean_medbin_vs_external_oakd_vs_synthetic_tabletop"),
            "multi_object_detection": multi_rep,
        },
        "phase6_classification_reliability": cls_rep,
    }
    (rep_dir / "final_research_validation_report.json").write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print("[Phase 8 Complete] Wrote final_research_validation_report.json & v3_final_ablation_chart.png.", flush=True)


if __name__ == "__main__":
    main()
