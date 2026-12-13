"""Side-by-side Evaluation: Baseline (v1) vs SAFE-SORT (v2) vs Expanded SAFE-SORT (v3).

Evaluates all three preserved models identically on RTX 2050 CUDA across:
  1. Held-out MedBin test split (test_medbin, n=793)
  2. Held-out external OAK-D camera split (test_external, n=201:
       overlap classes + new Medical Waste 4.0 PPE classes)
  3. Far-OOD synthetic probe (n=150)

Generates:
  - ml_training/reports/v3/v3_three_way_comparison.json
  - ml_training/reports/v3/v3_comparison_chart.png
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.ml.decision_engine import make_decision
from app.ml.indian_bmw_rules import apply_indian_bmw_and_context_policy
from ml_training.calibration.temperature_scaling import compute_brier_score, compute_ece
from ml_training.dataset_loader_v3 import FixedTaxonomyImageDataset
from ml_training.evaluation.metrics import (
    compute_closed_set_metrics,
    compute_ood_metrics,
    compute_risk_coverage_curve,
)
from ml_training.model import build_efficientnet_b0, set_mc_dropout_mode
from ml_training.ood.energy_ood import compute_energy_scores
from ml_training.ood.feature_ood import (
    compute_cosine_knn_scores,
    extract_penultimate_features,
    score_multisignal_ood,
)
from ml_training.preprocessing.transforms import get_eval_transforms
from ml_training.probe_ood import _generate_synthetic_far_ood_tensors


def _eval_model_on_dataset(
    bundle_path: Path,
    split_dir: Path,
    device: torch.device,
    calibrated_overrides: dict | None = None,
    use_calibrated_thresholds: bool = False,
    enable_indian_bmw_rules: bool = False,
    mc_passes: int = 20,
    batch_size: int = 24,
) -> dict:
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    class_names = list(bundle["class_names"])
    c2g = dict(bundle["class_to_waste_group"])
    input_size = int(bundle.get("input_size", 224))
    dropout_p = float(bundle.get("dropout_p", 0.35))
    temperature = float((bundle.get("calibration") or {}).get("temperature", 1.0))
    ood_params = bundle.get("ood_params") or {}
    feature_bank = bundle.get("feature_bank")

    model = build_efficientnet_b0(len(class_names), dropout_p=dropout_p, pretrained=False)
    model.load_state_dict(bundle["state_dict"])
    model.to(device)
    model.eval()

    ds = FixedTaxonomyImageDataset(split_dir, class_names, transform=get_eval_transforms(input_size))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    feats_l, probs_l, labels_l, se_l, mi_l = [], [], [], [], []
    latencies = []

    with torch.inference_mode():
        for imgs, lbls in loader:
            t0 = time.perf_counter()
            x = imgs.to(device, non_blocking=True)
            feats = extract_penultimate_features(model, x)
            det_logits = model.classifier(feats)
            _, se = compute_energy_scores(det_logits)

            set_mc_dropout_mode(model)
            drop, lin = model.classifier[0], model.classifier[1]
            p_list = [F.softmax(lin(drop(feats)) / temperature, dim=1).unsqueeze(0) for _ in range(mc_passes)]
            stacked = torch.cat(p_list, dim=0)
            mean_p = torch.mean(stacked, dim=0)
            eps = 1e-12
            p_ent = -torch.sum(mean_p.clamp(min=eps) * torch.log(mean_p.clamp(min=eps)), dim=-1)
            e_ent = torch.mean(-torch.sum(stacked.clamp(min=eps) * torch.log(stacked.clamp(min=eps)), dim=-1), dim=0)
            mi = torch.clamp(p_ent - e_ent, min=0.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(((time.perf_counter() - t0) * 1000.0) / max(1, len(x)))

            feats_l.append(feats.cpu().numpy())
            probs_l.append(mean_p.cpu().numpy())
            labels_l.append(lbls.numpy())
            se_l.append(np.asarray(se))
            mi_l.append(mi.cpu().numpy())
            model.eval()

    feats_np = np.concatenate(feats_l, axis=0)
    probs_np = np.concatenate(probs_l, axis=0)
    labels_np = np.concatenate(labels_l, axis=0)
    se_np = np.concatenate(se_l, axis=0)
    mi_np = np.concatenate(mi_l, axis=0)

    knn_sim = (
        compute_cosine_knn_scores(feats_np, feature_bank)["feature_knn_sim"]
        if feature_bank
        else [None] * len(labels_np)
    )

    preds = np.argmax(probs_np, axis=1)
    decisions = {"ACCEPT": 0, "HUMAN REVIEW": 0, "REJECT-UNKNOWN": 0, "REJECT-UNCERTAIN": 0, "LOW QUALITY": 0}
    accepted_correct = 0
    accepted_total = 0

    for i in range(len(labels_np)):
        eps = 1e-12
        pe = float(-np.sum(np.clip(probs_np[i], eps, 1.0) * np.log(np.clip(probs_np[i], eps, 1.0))))
        dec = make_decision(
            calibrated_probs=probs_np[i],
            predicted_class_idx=int(preds[i]),
            class_names=class_names,
            class_to_waste_group=c2g,
            energy_score=-float(se_np[i]),
            s_e_score=float(se_np[i]),
            predictive_entropy=pe,
            mutual_information=float(mi_np[i]),
            ood_params=ood_params,
            feature_similarity=float(knn_sim[i]) if knn_sim[i] is not None else None,
            image_quality={"image_quality_status": "SUITABLE", "suitable_for_accept": True, "issues": []},
            use_calibrated_thresholds=use_calibrated_thresholds,
            calibrated_overrides=calibrated_overrides,
            allow_low_quality_decision=True,
        )
        if enable_indian_bmw_rules:
            dec = apply_indian_bmw_and_context_policy(
                dec, probs_np[i], class_names, class_names[int(preds[i])], c2g.get(class_names[int(preds[i])], "General"),
                enable_indian_bmw_rules=True, enable_context_review=False,
            )
        fd = dec["final_decision"]
        decisions[fd] = decisions.get(fd, 0) + 1
        if fd == "ACCEPT":
            accepted_total += 1
            if int(preds[i]) == int(labels_np[i]):
                accepted_correct += 1

    # Closed-set metrics only across samples whose folder existed inside class_names
    present_idx = sorted(set(labels_np.tolist()))
    closed = compute_closed_set_metrics(labels_np, probs_np, class_names)
    ece_val = float(compute_ece(probs_np, labels_np))
    brier_val = float(compute_brier_score(probs_np, labels_np))

    # Risk-coverage AURC sorted by max confidence / reliability
    rel_proxy = np.max(probs_np, axis=1)
    if feature_bank and "stats_v2" in ood_params:
        norm_ent = -np.sum(np.clip(probs_np, 1e-12, 1.0) * np.log(np.clip(probs_np, 1e-12, 1.0)), axis=1) / np.log(max(len(class_names), 2))
        rel_proxy = score_multisignal_ood(knn_sim, se_np, np.max(probs_np, axis=1), mi_np, norm_ent, ood_params)["reliability_v2"]
    rc = compute_risk_coverage_curve(labels_np, probs_np, rel_proxy)
    covs = [p["coverage"] for p in rc]
    risks = [p["selective_risk"] for p in rc]
    aurc_val = sum(0.5 * (risks[idx] + risks[idx + 1]) * (covs[idx + 1] - covs[idx]) for idx in range(len(rc) - 1)) if len(rc) >= 2 else 0.0

    return {
        "n_samples": int(len(labels_np)),
        "num_model_classes": len(class_names),
        "classes_evaluated": len(present_idx),
        "top1_accuracy": round(float(closed["accuracy"]), 4),
        "macro_f1": round(float(closed["macro_f1"]), 4),
        "ece": round(ece_val, 5),
        "brier_score": round(brier_val, 5),
        "aurc": round(float(aurc_val), 5),
        "decision_counts": {k: v for k, v in decisions.items() if v > 0},
        "selective_accuracy": round(accepted_correct / max(1, accepted_total), 4),
        "accept_rate": round(accepted_total / max(1, len(labels_np)), 4),
        "mean_latency_ms_per_image": round(float(np.mean(latencies)), 2),
        "_raw_probs": probs_np,
        "_raw_feats": feats_np,
        "_raw_se": se_np,
        "_raw_mi": mi_np,
        "_knn_sim": np.array(knn_sim) if knn_sim[0] is not None else None,
        "_ood_params": ood_params,
        "_feature_bank": feature_bank,
        "_model": model,
        "_temperature": temperature,
        "_input_size": input_size,
        "_mc_passes": mc_passes,
    }


def _compute_synth_ood_metrics(res: dict, device: torch.device, seed: int = 42) -> dict:
    model = res["_model"]
    ood_params = res["_ood_params"]
    feature_bank = res["_feature_bank"]
    synth = _generate_synthetic_far_ood_tensors(150, res["_input_size"], seed=seed).to(device)
    model.eval()
    with torch.inference_mode():
        f = extract_penultimate_features(model, synth)
        logits = model.classifier(f)
        _, se = compute_energy_scores(logits)
        set_mc_dropout_mode(model)
        p_l = [F.softmax(model.classifier[1](model.classifier[0](f)) / res["_temperature"], dim=1).unsqueeze(0) for _ in range(res["_mc_passes"])]
        stacked = torch.cat(p_l, dim=0)
        mp = torch.mean(stacked, dim=0)
        pe = -torch.sum(mp.clamp(min=1e-12) * torch.log(mp.clamp(min=1e-12)), dim=-1)
        ee = torch.mean(-torch.sum(stacked.clamp(min=1e-12) * torch.log(stacked.clamp(min=1e-12)), dim=-1), dim=0)
        mi = torch.clamp(pe - ee, min=0.0)

    f_np = f.cpu().numpy()
    se_np = np.asarray(se)
    mi_np = mi.cpu().numpy()
    mp_np = mp.cpu().numpy()

    if feature_bank and "stats_v2" in ood_params:
        id_ne = -np.sum(np.clip(res["_raw_probs"], 1e-12, 1.0) * np.log(np.clip(res["_raw_probs"], 1e-12, 1.0)), axis=1) / np.log(max(res["num_model_classes"], 2))
        ood_ne = (pe / np.log(max(res["num_model_classes"], 2))).cpu().numpy()
        id_fam = score_multisignal_ood(res["_knn_sim"], res["_raw_se"], np.max(res["_raw_probs"], axis=1), res["_raw_mi"], id_ne, ood_params)["ood_familiarity"]
        ood_knn = compute_cosine_knn_scores(f_np, feature_bank)["feature_knn_sim"]
        ood_fam = score_multisignal_ood(ood_knn, se_np, np.max(mp_np, axis=1), mi_np, ood_ne, ood_params)["ood_familiarity"]
        return compute_ood_metrics(id_fam, ood_fam)
    return compute_ood_metrics(res["_raw_se"], se_np)


def _strip_private(d: dict) -> dict:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def main():
    parser = argparse.ArgumentParser(description="Compare SAFE-SORT v1 vs v2 vs v3 cleanly on GPU.")
    parser.add_argument("--v3-dir", default="ml_training/processed_dataset_v3")
    parser.add_argument("--out-json", default="ml_training/reports/v3/v3_three_way_comparison.json")
    parser.add_argument("--out-chart", default="ml_training/reports/v3/v3_comparison_chart.png")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    v3_root = Path(args.v3_dir).resolve()
    v2_cal_path = Path("backend/models/v2/calibrated_thresholds_v2.json")
    v3_cal_path = Path("backend/models/v3/calibrated_thresholds_v3.json")
    v2_cal = json.loads(v2_cal_path.read_text(encoding="utf-8")) if v2_cal_path.is_file() else None
    v3_cal = json.loads(v3_cal_path.read_text(encoding="utf-8")) if v3_cal_path.is_file() else None

    models_spec = [
        ("v1_medbin_baseline", Path("backend/models/efficientnet_b0_medbin.pth"), None, False, False),
        ("v2_safesort_calibrated", Path("backend/models/v2/efficientnet_b0_medbin_v2_calibrated.pth"), v2_cal, True, False),
        ("v3_safesort_expanded", Path("backend/models/v3/efficientnet_b0_safesort_v3_expanded.pth"), v3_cal, True, True),
    ]

    comparison = {"generated_at": datetime.now(timezone.utc).isoformat(), "device": str(device), "models": {}}
    for label, ckpt, overrides, use_cal, use_bmw in models_spec:
        if not ckpt.is_file():
            continue
        print(f"Evaluating {label} on test_medbin & test_external...", flush=True)
        res_med = _eval_model_on_dataset(
            ckpt, v3_root / "test_medbin", device, overrides, use_cal, use_bmw
        )
        ood_metrics = _compute_synth_ood_metrics(res_med, device)

        # Notice for v1/v2, FixedTaxonomyImageDataset automatically evaluates the overlapping MW4 classes in test_external!
        res_ext = _eval_model_on_dataset(
            ckpt, v3_root / "test_external", device, overrides, use_cal, use_bmw
        )
        comparison["models"][label] = {
            "checkpoint": str(ckpt),
            "test_medbin": _strip_private(res_med),
            "test_external_supported_classes": _strip_private(res_ext),
            "synth_far_ood": ood_metrics,
        }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")

    # Save clean visual comparison bar chart
    names = list(comparison["models"].keys())
    med_accs = [comparison["models"][m]["test_medbin"]["top1_accuracy"] * 100.0 for m in names]
    ext_accs = [comparison["models"][m]["test_external_supported_classes"]["top1_accuracy"] * 100.0 for m in names]
    sel_accs = [comparison["models"][m]["test_medbin"]["selective_accuracy"] * 100.0 for m in names]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, med_accs, w, label="Held-Out MedBin Acc (%)", color="#0F766E")
    ax.bar(x, sel_accs, w, label="MedBin Selective Acc (%)", color="#0369A1")
    ax.bar(x + w, ext_accs, w, label="External OAK-D Camera Acc (%)", color="#D97706")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("SAFE-SORT Benchmark: Baseline (v1) vs Calibrated (v2) vs Trusted Expanded (v3)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    out_chart = Path(args.out_chart)
    fig.savefig(out_chart, dpi=150)
    plt.close(fig)
    print(f"Wrote 3-way comparison to {out_json}", flush=True)


if __name__ == "__main__":
    main()
